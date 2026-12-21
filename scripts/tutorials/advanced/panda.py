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

"""Control the base joint of a Panda. Hold the other six joints at home."""

from __future__ import annotations

from typing import Any
import torch
from torch import nn

from embodichain.learning.il import (
    CollectionRequest,
    DaggerCollector,
    ExpertLabels,
    TorchPolicyAdapter,
)

ARENAS = 4
HORIZON = 16


def deployment() -> dict[str, Any]:
    """Use the same action space and physics clock for local and worker rollouts."""
    return {
        "id": "EmbodiedEnv-v1",
        "num_envs": ARENAS,
        "physics": "newton",
        "physics_config": {"physics_dt": 0.01, "solver_cfg": {"solver_type": "dexuni"}},
        "max_episode_steps": HORIZON + 1,
        "device": "cpu",
        "renderer": "no-render",
        "headless": True,
        "enable_sensor": False,
        "robot": {"uid": "arm", "class_type": "Franka", "arm_model": "panda"},
        "env": {"sim_steps_per_control": 4, "events": {}},
    }


class Turn:
    """Expose a signed angular error and the seven current drive references."""

    def __init__(self, env: Any) -> None:
        self.env = env.unwrapped
        self.num_envs = self.env.num_envs

    def reset(self, seed: int) -> tuple[torch.Tensor, dict]:
        """Choose one goal offset per arena without changing the global RNG."""
        self.env.reset(seed=seed, options={"save_data": False})
        self.home = self.env.robot.get_qpos().clone()
        self.goal = (
            self.home[:, :1]
            + torch.rand(
                (self.num_envs, 1), generator=torch.Generator().manual_seed(seed)
            )
            - 0.5
        )
        self.ticks = 0
        return self.observe(), {}

    def observe(self) -> torch.Tensor:
        """Update only the measured base angle, leaving the other targets fixed."""
        current = self.env.robot.get_qpos()[:, :1]
        return torch.cat([self.goal - current, current, self.home[:, 1:]], dim=1)

    def step(self, action: torch.Tensor) -> tuple:
        """Stop after a fixed number of control commands, before Gym resets."""
        _, reward, terminated, truncated, _ = self.env.step(action)
        if terminated.any() or truncated.any():
            raise RuntimeError("Gym reset before the lesson horizon")
        self.ticks += 1
        obs = self.observe()
        return (
            obs,
            reward,
            terminated,
            torch.full_like(truncated, self.ticks == HORIZON),
            {"success": obs[:, 0].abs() < 0.02},
        )


class Servo:
    """Label every measured state, including states reached by the student."""

    expert_id = "panda-turn-v1"

    def begin_collection(self, request: CollectionRequest) -> None:
        """This feedback law has no internal state."""

    def reset(self, env_ids: torch.Tensor) -> None:
        """No history to discard on reset."""

    def label(self, observation: torch.Tensor, env_ids: torch.Tensor) -> ExpertLabels:
        """Convert the signed error into a bounded change of the base angle."""
        action = observation[:, 1:].clone()
        action[:, 0] += (0.6 * observation[:, 0]).clamp(-0.08, 0.08)
        return ExpertLabels(action, torch.ones(len(env_ids), dtype=torch.bool))


class Student(nn.Module):
    """Learn the first joint correction from the measured error."""

    def __init__(self) -> None:
        super().__init__()
        self.controller = nn.Sequential(
            nn.Linear(1, 8), nn.Tanh(), nn.Linear(8, 1), nn.Tanh()
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Express an incremental prediction as seven absolute joint targets."""
        base = obs[:, 1:2] + 0.08 * self.controller(obs[:, :1])
        return torch.cat([base, obs[:, 2:]], dim=1)


def build_worker(
    env: Any, policy_state: dict, factory_options: dict
) -> tuple[DaggerCollector, TorchPolicyAdapter, Servo]:
    """Rebuild the frozen collection policy in the ODS worker."""
    student = Student()
    student.load_state_dict(policy_state)
    collector = DaggerCollector(Turn(env), max_episode_steps=HORIZON)
    return collector, TorchPolicyAdapter(student.eval()), Servo()
