# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Watch a Panda learn from fresh expert corrections supplied by ODS."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any
from collections.abc import Callable
import webbrowser

import torch
from embodichain.learning.il import (
    BetaScheduleCfg,
    CollectionRequest,
    DaggerCfg,
    DaggerPhaseCfg,
    DaggerPhaseController,
    DaggerCollector,
    DaggerDataset,
    DaggerTrainer,
    StreamingDaggerCfg,
    StreamingDaggerTrainer,
    TorchPolicyAdapter,
)
from embodichain.learning.il.ods import ODSDaggerCollector, dagger_record_spec
from embodichain.learning.sl import SupervisedLearner, SupervisedBatch
from examples.learning.dagger.standard import PointLoss
from ._reach import WIDTH, STEPS, TOLERANCE, Servo, Reach, deployment, Student


def make_env() -> Any:
    """Create the consumer's independent evaluation world."""
    import gymnasium as gym
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
    from embodichain.lab.gym.utils.registration import discover_task_packages

    discover_task_packages()
    cfg = config_to_cfg(deployment(), manager_modules=get_manager_modules())
    cfg.init_rollout_buffer = False
    cfg.filter_dataset_saving = True
    cfg.sim_cfg.headless = True
    cfg.sim_cfg.render_cfg.renderer = "no-render"
    cfg.sim_cfg.device = "cpu"
    return gym.make("EmbodiedEnv-v1", cfg=cfg).unwrapped


def online(dataset: DaggerDataset, root: Path) -> ODSDaggerCollector:
    """Two complete groups share a bounded CPU ring. History stays on disk."""
    from embodichain.data_pipeline.engine import OnlineDataEngineCfg

    cfg = OnlineDataEngineCfg(
        gym_config=deployment(),
        buffer_size=2 * WIDTH,
        state_dim=7,
        action_dim=7,
        max_episode_steps=STEPS + 1,
        buffer_device="cpu",
    )
    return ODSDaggerCollector(
        cfg,
        dataset,
        root / "snapshots",
        worker_factory="examples.learning.dagger.streaming._reach:build_worker",
        record_spec=dagger_record_spec({"shape": [13], "dtype": "float32"}, (7,)),
    )


@torch.no_grad()
def evaluate(task: Reach, model: torch.nn.Module, seed: int) -> dict:
    """Replay fixed evaluation goals independently of collection or beta."""
    obs, _ = task.reset(seed=seed)
    traces = []
    for step in range(STEPS + 1):
        traces.append(task.robot.body_data.body_link_pose[:, :, :3].clone())
        if step < STEPS:
            obs, *_ = task.step(model(obs))
    error = task.distance()
    return dict(
        success=float((error <= TOLERANCE).float().mean()),
        error_mm=(error * 1000).tolist(),
        goal_mm=(task.xyz * 1000).tolist(),
        trace=(torch.stack(traces, dim=1) * 1000).round().int().tolist(),
    )


def write_report(directory: Path, report: dict) -> None:
    """Publish complete snapshots for both file and HTTP readers."""
    text = json.dumps(report, allow_nan=False, separators=(",", ":"))
    tmp = directory / "progress.tmp"
    tmp.write_text("window.observeRun(" + text + ");\n", encoding="utf8")
    tmp.replace(directory / "progress.js")


class ObservedLearner(SupervisedLearner):
    """Report only committed optimizer steps, using a separate evaluation seed."""

    def __init__(
        self, model: torch.nn.Module, callback: Callable[[int, float, int], None]
    ) -> None:
        super().__init__(
            model, PointLoss(), torch.optim.Adam(model.parameters(), lr=0.009)
        )
        self.callback = callback
        self.used: set[tuple[int, int]] = set()

    def update(self, batch: SupervisedBatch) -> dict[str, float | int]:
        """Count each successfully sampled episode/frame pair only once."""
        metrics = super().update(batch)
        self.used.update(
            zip(
                batch.metadata["episode_id"].tolist(),
                batch.metadata["frame_index"].tolist(),
                strict=True,
            )
        )
        self.callback(self.num_updates, metrics["loss"], len(self.used))
        return metrics


def train(task: Reach, args: argparse.Namespace, report: dict, method: str) -> None:
    """Control model, seed, label budget, batch size and updates across methods."""
    root = args.output / method
    torch.manual_seed(args.seed)
    model = Student()
    dataset = DaggerDataset(
        root / "data",
        schema=dict(
            observation="panda_error3_current3_home7_rad",
            action="panda_qpos7_rad",
            step_dt=task.env.step_dt,
        ),
    )
    initial = evaluate(task, model, report["eval_seed"])
    run = report["runs"][method] = dict(
        initial=initial, history=[], loss=[], status="collecting"
    )
    write_report(args.output, report)
    started = time.monotonic()
    schedule = BetaScheduleCfg(rampdown_rounds=2)

    backend = online(dataset, root) if method in ("streaming", "ods") else None

    def progress(step: int, loss: float, used: int) -> None:
        run["loss"].append(loss)
        if step % args.updates_per_group:
            return
        # Read delivery counters before evaluation gives the producer more time.
        flow = backend.engine.get_flow_status() if backend is not None else None
        evaluation = evaluate(task, model, report["eval_seed"])
        view = dataset.view()
        labels = view.size
        group = step // args.updates_per_group - 1
        # Each ODS request freezes a new student before the corresponding block.
        version = 0 if method == "bc" else group
        generations = int(view.index["round_index"].max()) + 1
        corrected = int(view.index["source_kind"].sum())
        elapsed = time.monotonic() - started
        run["history"].append(
            dict(
                update=step,
                labels=labels,
                used=used,
                after_student=corrected,
                version=version,
                beta=1.0 if method in ("ods", "bc") else schedule.value(version),
                groups=generations,
                flow=flow,
                seconds=elapsed,
                **evaluation,
            )
        )
        print(
            f"{method} · update {step}, {labels} labels, held-out success {evaluation['success']:.0%}"
        )
        write_report(args.output, report)

    learner = ObservedLearner(model, progress)
    expert = Servo()
    common = dict(batch_size=64, seed=args.seed)
    total = args.groups * args.updates_per_group
    if backend is not None:
        run["capacity"] = backend.cfg.buffer_size
        phase = None
        if method == "ods":
            phase = DaggerPhaseController(
                DaggerPhaseCfg(
                    total_updates=total, warmup_updates=0, feedback_enabled=False
                ),
                bootstrap_complete=True,
            )
        result = StreamingDaggerTrainer(
            StreamingDaggerCfg(
                **common,
                total_updates=total,
                max_updates_per_snapshot=args.updates_per_group,
                beta=schedule,
                drain_pending_on_completion=True,
            ),
            backend,
            expert,
            learner,
            root / "run",
            phase_controller=phase,
        ).run()
        run["drained"] = result["completion_drain"]["samples_added"]
    elif method == "standard":
        DaggerTrainer(
            DaggerCfg(
                **common,
                rounds=args.groups,
                episodes_per_round=WIDTH,
                updates_per_round=args.updates_per_group,
                beta=schedule,
            ),
            DaggerCollector(task, max_episode_steps=STEPS),
            expert,
            learner,
            dataset,
            root / "run",
        ).run()
    else:
        collector = DaggerCollector(task, max_episode_steps=STEPS)
        for i in range(args.groups):
            collector.collect_into(
                TorchPolicyAdapter(model),
                expert,
                CollectionRequest(i, 0, WIDTH, 1.0, args.seed + 1009 * i),
                dataset,
            )
        dataset.commit()
        view = dataset.view()
        rng = torch.Generator().manual_seed(args.seed + 104729)
        for _ in range(total):
            learner.update(view.sample(64, generator=rng))
        torch.save(model.state_dict(), root / "weights.pt")
    view = dataset.view()
    if view.size != args.groups * WIDTH * STEPS or learner.num_updates != total:
        raise RuntimeError("Incomplete collection or update budget")
    run.update(
        status="done",
        seconds=time.monotonic() - started,
        labels=view.size,
        used=len(learner.used),
        after_student=int(view.index["source_kind"].sum()),
    )
    if method in ("streaming", "ods"):
        # Publication, archival and training are separate receipts. Keep the
        # original events available alongside the compact browser summary.
        snapshots = root / "snapshots"
        events = [
            json.loads(line)
            for line in (snapshots / "events.jsonl").read_text().splitlines()
        ]
        labels = [
            json.loads(line)
            for line in (snapshots / "label_events.jsonl").read_text().splitlines()
        ]
        run["published"] = sum(len(e["episode_ids"]) for e in labels)
        if run["published"] != view.size:
            raise RuntimeError("Label and archive counts differ")
        run["generations"] = [
            e["generation"] for e in events if e["event"] == "archived"
        ]
        run["versions"] = [
            e["policy_version"] for e in events if e["event"] == "snapshot"
        ]
        run["first_uses"] = sum(
            len(e["sample_ids"]) for e in events if e["event"] == "first_update"
        )
        if run["first_uses"] != len(learner.used):
            raise RuntimeError("First-use telemetry disagrees with sampled anchors")

    write_report(args.output, report)


def main() -> None:
    """Run a live comparison and leave a self-contained replay directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--groups", type=int, default=5)
    parser.add_argument("--updates-per-group", type=int, default=48)
    parser.add_argument(
        "--mode",
        choices=["compare", "streaming", "standard", "bc", "ods"],
        default="compare",
    )
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if args.groups < 3 or args.updates_per_group < 1 or args.seed < 0:
        parser.error(
            "Use at least three groups, positive updates and a nonnegative seed."
        )
    # A normal worker return lets multiprocessing release its semaphores.
    # The CLI owns the worker lifetime and respects an explicit SDK override.
    os.environ.setdefault("EMBODICHAIN_SIM_EXIT_PROCESS", "0")
    torch.set_num_threads(2)
    if args.output.exists():
        parser.error("Choose a new --output directory for this run.")
    args.output.mkdir(parents=True, exist_ok=False)
    page = args.output / "index.html"
    shutil.copyfile(Path(__file__).parent / "_static/streaming/index.html", page)
    report = dict(
        status="running",
        mode=args.mode,
        eval_seed=args.seed + 1000000,
        seed=args.seed,
        width=WIDTH,
        steps=STEPS,
        groups=args.groups,
        updates=args.updates_per_group,
        threshold_mm=TOLERANCE * 1000,
        runs={},
    )
    write_report(args.output, report)
    print(f"Dashboard: {page.resolve().as_uri()}")
    if args.open:
        webbrowser.open(page.resolve().as_uri())
    env = None
    try:
        env = make_env()
        for method in (
            ["streaming", "bc", "standard"] if args.mode == "compare" else [args.mode]
        ):
            train(Reach(env), args, report, method)
        report["status"] = "done"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        if env is not None:
            from embodichain.lab.sim import SimulationManager

            env.close(exit_process=False)
            SimulationManager.flush_cleanup_queue()
        write_report(args.output, report)
        (args.output / "report.json").write_text(
            json.dumps(report, allow_nan=False), encoding="utf8"
        )


if __name__ == "__main__":
    main()
