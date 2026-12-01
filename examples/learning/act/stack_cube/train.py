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

"""Train dual-view ACT from an online stream of nominal and corrective demonstrations."""

from __future__ import annotations
import argparse
import math
from pathlib import Path
import yaml
import torch
from lerobot.utils.constants import OBS_IMAGES
from embodichain.data_pipeline.engine import OnlineDataEngine, OnlineDataEngineCfg
from examples.learning.act._grouped_replay import GroupReplay
from ._producer import FIELDS, RGB, STATE
from ._policy import HORIZON, KEY, Transform, init, new_policy, load, save, sha

__all__ = ["main"]


def update(policy, optimizer, transform, sample, grad_limit: float) -> float:
    input_data = transform.inputs(
        [sample[key] for key in RGB], sample[STATE], sample["ods_frame_index"]
    )
    target = sample["actions"].cuda()
    target = (target - transform.mean["actions"]) / transform.std["actions"]
    valid = ~sample["action_is_pad"].cuda()
    input_data.update(
        {OBS_IMAGES: [input_data[KEY]], "action": target, "action_is_pad": ~valid}
    )
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predicted, _ = policy.model(input_data)
        loss = ((predicted - target).abs() * valid[..., None]).sum() / (7 * valid.sum())
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        policy.parameters(), grad_limit, error_if_nonfinite=True
    )
    optimizer.step()
    torch.cuda.synchronize()
    return float(loss.detach())


def set_rate(optimizer, original_rates: list[float], step: int, total: int) -> None:
    factor = (
        step / 300
        if step <= 300
        else 0.2 + 0.4 * (1 + math.cos(math.pi * (step - 300) / (total - 300)))
    )
    for group, value in zip(optimizer.param_groups, original_rates, strict=True):
        group["lr"] = factor * value


def checkpoint(
    output: Path, step: int, seed: int, policy, stats: Path, loss: float
) -> None:
    folder = output / f"ck{step}"
    folder.mkdir()
    weights = folder / "weights.pt"
    torch.save(policy.state_dict(), weights)
    save(
        folder / "checkpoint.json",
        {
            "step": step,
            "seed": seed,
            "loss": loss,
            "sha256": sha(weights),
            "stats_sha256": sha(stats),
        },
    )
    print(f"Checkpoint {step} written, loss {loss:.6f}", flush=True)


def main() -> None:
    """Collect, train and publish student snapshots on a single visible GPU."""
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "panda-urdf", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--calibration", type=Path)
    p.add_argument(
        "--mode", choices=("nominal", "staged", "autonomous"), default="staged"
    )
    p.add_argument("--updates", type=int, default=24000)
    p.add_argument("--seed", type=int, default=611201)
    p.add_argument(
        "--collection-steps",
        nargs="*",
        type=int,
        default=[3000, 6000, 12000, 18000],
        help="Updates that refresh the rollout policy; pass an empty list to freeze the initial student.",
    )
    p.add_argument("--initial-weights", type=Path)
    p.add_argument("--stats", type=Path)
    args = p.parse_args()
    if args.updates < 1 or (args.initial_weights is None) != (args.stats is None):
        p.error(
            "Specify a positive update budget and supply warm-start weights and statistics together"
        )
    requests = load(args.requests)["requests"]
    ids = {r["request_id"] for r in requests}
    if len(ids) != len(requests) or len(ids) < 10:
        p.error("Expected at least ten distinct training requests")
    if args.mode == "staged":
        if args.calibration is None:
            p.error("Staged collection requires --calibration")
        checks = load(args.calibration)["requests"]
        check_ids = {r["request_id"] for r in checks}
        if len(checks) != 50 or len(check_ids) != 50 or check_ids & ids:
            p.error("Expected 50 distinct calibration requests disjoint from training")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    templates = Path(__file__).with_name("expert")
    task = yaml.safe_load((templates / "task.yaml").read_text())
    body = yaml.safe_load((templates / "embodiment.yaml").read_text())
    body["simulation"]["fpath"] = str(args.panda_urdf.resolve(strict=True))
    embodiment = root / "embodiment.yaml"
    embodiment.write_text(yaml.safe_dump(body))
    task["embodiment"]["component"] = str(embodiment)
    for key, ref in task["task_program"].items():
        task["task_program"][key] = str(templates / ref)
    wrist = next(s for s in body["sensor"] if s["uid"] == "wrist")
    task["env"]["extensions"] = {
        "stack_ods": dict(
            output=str(root),
            manifest=str(args.requests.resolve()),
            calibration=str(args.calibration.resolve()) if args.calibration else None,
            mode=args.mode,
            offset=0,
            attempts=str(root / "expert_attempts.jsonl"),
            wrist=wrist["extrinsics"],
            controls=300,
            stable_controls=20,
            query_period=5,
            grasp_consecutive_controls=5,
        )
    }
    producer = root / "producer.yaml"
    producer.write_text(yaml.safe_dump(task))
    init(args.seed)
    policy = new_policy().train()
    if args.initial_weights:
        policy.load_state_dict(
            torch.load(args.initial_weights, map_location="cpu", weights_only=True)
        )
    cfg = policy.config.get_optimizer_preset()
    optimizer = cfg.build(policy.get_optim_params())
    rates = [g["lr"] for g in optimizer.param_groups]
    engine = OnlineDataEngine(
        OnlineDataEngineCfg(
            gym_config_path=str(producer),
            state_dim=9,
            action_dim=7,
            buffer_size=20,
            max_episode_steps=300,
            camera_color_channels=3,
            refill_policy="manual",
            group_min_draws=192,
            include_provenance=True,
            action_semantics="policy_request",
            action_contracts=("eef_pose.relative_substep_dls@1", "gripper.parallel@1"),
            labelled_group_runner="examples.learning.act.stack_cube._producer:fill",
            initialization_timeout=600,
            shutdown_timeout=45,
        )
    )
    replay = GroupReplay(
        engine,
        args.seed,
        True,
        32,
        HORIZON,
        FIELDS,
        torch.Generator().manual_seed(args.seed + 123456),
    )
    engine.start()
    try:
        stats = root / "norm_stats.json"
        if args.stats:
            save(stats, load(args.stats))
        else:
            first = engine.snapshot_group(1, ["valid", STATE, "actions"])
            values = {}
            for name, key in [("state", STATE), ("actions", "actions")]:
                frames = first[key][first["valid"].bool()].double()
                values[name] = dict(
                    mean=frames.mean(0).tolist(),
                    std=frames.std(0, correction=0).tolist(),
                )
            save(stats, dict(norm_stats=values))
        transform = Transform(stats)

        def publish(step: int, loss: float) -> None:
            checkpoint(root, step, args.seed, policy, stats, loss)
            weights = root / f"ck{step}" / "weights.pt"
            save(
                root / "collection_policy.json",
                dict(
                    step=step,
                    checkpoint=str(weights),
                    checkpoint_sha256=sha(weights),
                    norm=str(stats),
                    norm_sha256=sha(stats),
                ),
            )

        publish(0, 0.0)
        for step in range(1, args.updates + 1):
            replay.refill()
            set_rate(optimizer, rates, step, args.updates)
            with replay.draw() as sample:
                loss = update(policy, optimizer, transform, sample, cfg.grad_clip_norm)
            if step in args.collection_steps:
                publish(step, loss)
            elif step == args.updates:
                checkpoint(root, step, args.seed, policy, stats, loss)
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
