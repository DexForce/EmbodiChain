# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Compare four ways to collect labels on the same Panda turn."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import gymnasium as gym

from embodichain.data_pipeline.engine import OnlineDataEngineCfg
from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
from embodichain.lab.gym.utils.registration import discover_task_packages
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
from embodichain.learning.sl import LossResult, SupervisedBatch, SupervisedLearner

if __package__:
    from . import panda
else:
    import panda

GROUPS = 3
UPDATES = 30
BATCH = 32
SEED = 7


class ActionLoss:
    """Compare all seven student commands with their expert labels."""

    def compute_loss(
        self, model: torch.nn.Module, batch: SupervisedBatch
    ) -> LossResult:
        """Average the squared joint error over the batch."""
        error = model(batch.inputs) - batch.targets
        return LossResult(error.square().mean(), weight=len(batch.targets))


def online(data: DaggerDataset, output: Path) -> ODSDaggerCollector:
    """Keep two episode groups in the ring and archive labels to disk."""
    engine = OnlineDataEngineCfg(
        gym_config=panda.deployment(),
        buffer_size=2 * panda.ARENAS,
        state_dim=7,
        action_dim=7,
        max_episode_steps=panda.HORIZON + 1,
        buffer_device="cpu",
    )
    return ODSDaggerCollector(
        engine,
        data,
        output / "snapshots",
        worker_factory=f"{panda.__name__}:build_worker",
        record_spec=dagger_record_spec({"shape": [8], "dtype": "float32"}, (7,)),
    )


@torch.no_grad()
def evaluate(task: panda.Turn, policy: panda.Student) -> float:
    """Replay a held-out set of goals without the expert."""
    obs, _ = task.reset(seed=9001)
    for _ in range(panda.HORIZON):
        obs, *_ = task.step(policy(obs))
    return obs[:, 0].abs().mean().item()


def train(task: panda.Turn, mode: str, output: Path) -> None:
    """Hold the label budget, optimizer and initial policy fixed across runs."""
    torch.manual_seed(SEED)
    student = panda.Student()
    learner = SupervisedLearner(
        student, ActionLoss(), torch.optim.Adam(student.parameters(), lr=0.02)
    )
    data = DaggerDataset(
        output / "data",
        schema={
            "observation": "base_error_and_seven_references_rad",
            "action": "panda_qpos7_rad",
            "step_dt": task.env.step_dt,
        },
    )
    expert = panda.Servo()
    collector = DaggerCollector(task, max_episode_steps=panda.HORIZON)
    initial = evaluate(task, student)
    beta = BetaScheduleCfg(rampdown_rounds=2)
    drained = 0
    if mode == "bc":
        # Collect the entire teacher dataset before the first update.
        for i in range(GROUPS):
            request = CollectionRequest(i, 0, panda.ARENAS, 1.0, SEED + 1009 * i)
            collector.collect_into(TorchPolicyAdapter(student), expert, request, data)
        data.commit()
        view = data.view()
        rng = torch.Generator().manual_seed(SEED)
        for _ in range(GROUPS * UPDATES):
            learner.update(view.sample(BATCH, generator=rng))
    elif mode == "standard":
        # Alternate collection and learning at explicit round boundaries.
        cfg = DaggerCfg(
            rounds=GROUPS,
            episodes_per_round=panda.ARENAS,
            updates_per_round=UPDATES,
            beta=beta,
            batch_size=BATCH,
            seed=SEED,
        )
        DaggerTrainer(cfg, collector, expert, learner, data, output / "run").run()
    else:
        # The same online transport supports expert-only and mixed behavior.
        phase = None
        if mode == "ods":
            phase = DaggerPhaseController(
                DaggerPhaseCfg(
                    total_updates=GROUPS * UPDATES,
                    warmup_updates=0,
                    feedback_enabled=False,
                ),
                bootstrap_complete=True,
            )
        stream = StreamingDaggerCfg(
            total_updates=GROUPS * UPDATES,
            max_updates_per_snapshot=UPDATES,
            beta=beta,
            batch_size=BATCH,
            seed=SEED,
            drain_pending_on_completion=True,
        )
        result = StreamingDaggerTrainer(
            stream,
            online(data, output),
            expert,
            learner,
            output / "run",
            phase_controller=phase,
        ).run()
        drained = result["completion_drain"]["samples_added"]
        print("Labels archived in final drain", drained)

    history = data.view()
    print("Archived labels", history.size, "updates", learner.num_updates)
    after_student = int(history.index["source_kind"].sum())
    if drained:
        print(
            "Frames after a student action (archive total, incl. final drain)",
            after_student,
        )
    else:
        print("Frames after a student action", after_student)
    print(f"Mean held-out error: {initial:.4f} -> {evaluate(task, student):.4f} rad")


def main() -> None:
    """Create a separate evaluation world on the CPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("bc", "standard", "ods", "streaming"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Use a fresh output directory for each experiment.")
    discover_task_packages()
    cfg = config_to_cfg(panda.deployment(), manager_modules=get_manager_modules())
    cfg.init_rollout_buffer = False
    cfg.filter_dataset_saving = True
    cfg.sim_cfg.headless = True
    cfg.sim_cfg.render_cfg.renderer = "no-render"
    cfg.sim_cfg.device = "cpu"
    with gym.make("EmbodiedEnv-v1", cfg=cfg) as env:
        train(panda.Turn(env), args.mode, args.output)


if __name__ == "__main__":
    main()
