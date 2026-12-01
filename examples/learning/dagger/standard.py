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

"""Small CPU DAgger recipe with an analytic expert and independently seeded evaluation.

Run: python -m examples.learning.dagger.standard --output /tmp/dagger-example
This is a numerical control example, not a robot-task learning qualification.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import torch
from embodichain.learning.il import (
    CollectionRequest,
    DaggerCfg,
    DaggerCollector,
    DaggerDataset,
    DaggerTrainer,
    ExpertLabels,
    PolicyAdapter,
    StageReplayCfg,
    StageReplayPolicy,
)
from embodichain.learning.sl import SupervisedLearner, LossResult, SupervisedBatch


class PointEnv:
    """Vector point control with bounded action requests and state-dependent drift."""

    def __init__(self, num_envs: int = 8, horizon: int = 24) -> None:
        self.num_envs, self.horizon = num_envs, horizon
        self.state = torch.zeros(num_envs, 2)
        self.ticks = torch.zeros(num_envs, dtype=torch.long)
        self.rng = torch.Generator()
        self.distribution: dict[int, float] = {}

    def set_distribution(self, probabilities: dict[int, float]) -> None:
        self.distribution = dict(probabilities)

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[torch.Tensor, dict]:
        if seed is not None:
            self.rng.manual_seed(seed)
        ids = torch.arange(self.num_envs) if options is None else options["reset_ids"]
        values = torch.rand(len(ids), 2, generator=self.rng) * 4 - 2
        if self.distribution:
            keys = sorted(self.distribution)
            selected = torch.multinomial(
                torch.tensor([self.distribution[k] for k in keys]),
                len(ids),
                replacement=True,
                generator=self.rng,
            )
            near = torch.tensor([keys[i] == 1 for i in selected])
            values[near] *= 0.15
        self.state[ids] = values
        self.ticks[ids] = 0
        return self.state, {}

    def step(self, action: torch.Tensor) -> tuple:
        self.state.add_(action.clamp(-0.25, 0.25) + 0.02 * (3 * self.state).sin())
        self.ticks += 1
        terminated = self.state.norm(dim=-1) < 0.04
        truncated = (self.ticks >= self.horizon) & ~terminated
        info = {"success": terminated.clone()}
        done = terminated | truncated
        if done.any():
            self.reset(options={"reset_ids": done.nonzero().flatten()})
        return self.state, torch.zeros(self.num_envs), terminated, truncated, info


class AnalyticExpert:
    expert_id = "point-goal-analytic-v1"

    def begin_collection(self, request: CollectionRequest) -> None:
        """This analytic oracle has no hidden random state."""

    def reset(self, env_ids: torch.Tensor) -> None:
        """This oracle has no per-episode memory."""

    def label(self, observation: torch.Tensor, env_ids: torch.Tensor) -> ExpertLabels:
        action = (-0.5 * observation - 0.02 * (3 * observation).sin()).clamp(
            -0.25, 0.25
        )
        return ExpertLabels(action, torch.ones(len(env_ids), dtype=torch.bool))


class PointLoss:
    def compute_loss(
        self, model: torch.nn.Module, batch: SupervisedBatch
    ) -> LossResult:
        return LossResult(
            (model(batch.inputs) - batch.targets).square().mean(),
            weight=len(batch.targets),
        )


@torch.no_grad()
def evaluate(policy: PolicyAdapter, seed: int) -> dict[str, float]:
    env = PointEnv(num_envs=64)
    obs, _ = env.reset(seed=seed)
    ids = torch.arange(env.num_envs)
    policy.begin_collection(CollectionRequest(0, 0, env.num_envs, 0, seed))
    policy.reset(ids)
    finished = torch.zeros(env.num_envs, dtype=torch.bool)
    successful = torch.zeros_like(finished)
    for _ in range(env.horizon):
        obs, _, terminated, truncated, _ = env.step(policy.act(obs, ids))
        successful |= terminated & ~finished
        finished |= terminated | truncated
        policy.reset(ids[terminated | truncated])
    return {"success_rate": float(successful.float().mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--updates-per-round", type=int, default=200)
    parser.add_argument("--episodes-per-round", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stage-replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(2, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 64),
        torch.nn.Tanh(),
        torch.nn.Linear(64, 2),
    )
    learner = SupervisedLearner(
        model, PointLoss(), torch.optim.Adam(model.parameters(), lr=0.001)
    )
    env = PointEnv()
    collector = DaggerCollector(
        env,
        max_episode_steps=env.horizon,
        stage=lambda obs: (obs.norm(dim=-1) < 0.5).long(),
        request_stages=env.set_distribution,
    )
    dataset = DaggerDataset(
        args.output / "data",
        schema={
            "observation": "point_xy",
            "action": "requested_delta_xy",
            "action_clip": [-0.25, 0.25],
            "step_dt": 1.0,
        },
        cache_bytes=8 << 20,
        shard_bytes=1 << 20,
    )
    cfg = DaggerCfg(
        rounds=args.rounds,
        episodes_per_round=args.episodes_per_round,
        updates_per_round=args.updates_per_round,
        batch_size=64,
        seed=args.seed,
    )
    replay = StageReplayPolicy(StageReplayCfg(enabled=args.stage_replay))

    # Independent synthetic stage calibration, deliberately separate from test evaluation.
    def calibrate(policy: PolicyAdapter) -> dict[int, tuple[int, int]]:
        result = {}
        for stage in (0, 1):
            check = PointEnv(num_envs=64)
            check.set_distribution({stage: 1.0})
            obs, _ = check.reset(seed=2**41 + stage)
            ids = torch.arange(check.num_envs)
            policy.begin_collection(CollectionRequest(0, 0, len(ids), 0, 2**41 + stage))
            policy.reset(ids)
            done = torch.zeros(len(ids), dtype=torch.bool)
            passed = torch.zeros_like(done)
            for _ in range(check.horizon):
                with torch.no_grad():
                    obs, _, terminated, truncated, _ = check.step(policy.act(obs, ids))
                passed |= terminated & ~done
                done |= terminated | truncated
                policy.reset(ids[terminated | truncated])
            result[stage] = (int(passed.sum()), len(ids))
        return result

    trainer = DaggerTrainer(
        cfg,
        collector,
        AnalyticExpert(),
        learner,
        dataset,
        args.output / "run",
        evaluate=lambda policy: evaluate(policy, 2**40),
        replay_policy=replay,
        calibrate=calibrate if args.stage_replay else None,
        signature={"recipe": "point-goal-dagger-v1", "normalization": "identity"},
    )
    if args.resume:
        trainer.resume(args.resume)
    result: dict[str, Any] = trainer.run()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "round": result["round"],
                "updates": result["updates"],
                "samples": result["samples"],
                "final": result["history"][-1]["evaluation"],
                "checkpoint": result["checkpoint"],
            }
        )
    )


if __name__ == "__main__":
    main()
