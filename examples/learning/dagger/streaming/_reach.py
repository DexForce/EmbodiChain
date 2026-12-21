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

"""A bounded Panda posture task shared by the ODS worker and the evaluator."""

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

WIDTH = 8
STEPS = 24
INCREMENT = 0.08  # radians per policy command
TOLERANCE = 0.025  # metres


def deployment() -> dict[str, Any]:
    """Use the same unmodified Gym environment in both processes."""
    return {
        "id": "EmbodiedEnv-v1",
        "num_envs": WIDTH,
        "physics": "newton",
        "physics_config": {"physics_dt": 0.01, "solver_cfg": {"solver_type": "dexuni"}},
        "max_episode_steps": STEPS + 1,
        "device": "cpu",
        "renderer": "no-render",
        "headless": True,
        "enable_sensor": False,
        "robot": {"uid": "arm", "class_type": "Franka", "arm_model": "panda"},
        "env": {"sim_steps_per_control": 4, "events": {}},
    }


def targets(observation: torch.Tensor, correction: torch.Tensor) -> torch.Tensor:
    """Use the same bounded drive interface for the student and teacher."""
    current = observation[:, 3:6]
    home = observation[:, 6:]
    command = home.clone()
    delta = current - home[:, :3] + correction * INCREMENT
    command[:, :3] = home[:, :3] + delta.clamp(-0.65, 0.65)
    return command


class Student(nn.Module):
    """Learn three corrections and emit seven absolute position targets."""

    def __init__(self) -> None:
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 3), nn.Tanh()
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """Use angular errors as the only learned features."""
        return targets(observation, self.actor(observation[:, :3]))


class Servo:
    """Label the actual pre-action state, including off-expert states."""

    expert_id = "panda-three-joint-servo-v1"

    def begin_collection(self, request: CollectionRequest) -> None:
        """No episode memory is needed."""

    def reset(self, env_ids: torch.Tensor) -> None:
        """The feedback law is stateless."""

    def label(self, observation: torch.Tensor, env_ids: torch.Tensor) -> ExpertLabels:
        """Convert remaining joint angles to bounded proportional corrections."""
        command = targets(
            observation, (observation[:, :3] * (0.65 / INCREMENT)).clamp(-1, 1)
        )
        return ExpertLabels(command, torch.ones(len(env_ids), dtype=torch.bool))


class Reach:
    """Keep the last four joints at home. Each lane gets a separate goal."""

    def __init__(self, env: Any) -> None:
        self.env = env.unwrapped
        self.robot = self.env.robot
        self.num_envs = self.env.num_envs

    def reset(self, seed: int) -> tuple[torch.Tensor, dict]:
        """Generate reachable targets from joint offsets with a local RNG."""
        self.env.reset(seed=seed, options={"save_data": False})
        self.step_index = 0
        self.home = self.robot.get_qpos().clone()
        self.goal = self.home.clone()
        offsets = (
            torch.rand(
                (self.num_envs, 3), generator=torch.Generator().manual_seed(seed)
            )
            * 2
            - 1
        )
        self.goal[:, :3] += offsets * torch.tensor([0.48, 0.25, 0.32])
        self.xyz = self.robot.compute_fk(qpos=self.goal, name="arm", to_matrix=True)[
            :, :3, 3
        ].clone()
        return self.observe(), {}

    def observe(self) -> torch.Tensor:
        """Return measured joint errors in radians."""
        q = self.robot.get_qpos()
        return torch.cat(((self.goal - q)[:, :3], q[:, :3], self.home), dim=1)

    def distance(self) -> torch.Tensor:
        """Measure flange position error in metres after execution."""
        return (self.robot.get_link_pose("ee_link")[:, :3] - self.xyz).norm(dim=1)

    def step(self, action: torch.Tensor) -> tuple:
        """Execute bounded commands, stopping before Gym would automatically reset."""
        _, reward, terminated, truncated, _ = self.env.step(action)
        if terminated.any() or truncated.any():
            raise RuntimeError("Unexpected Gym reset before the evaluation boundary")
        self.step_index += 1
        end = self.step_index == STEPS
        return (
            self.observe(),
            reward,
            torch.zeros(self.num_envs, dtype=torch.bool),
            torch.full((self.num_envs,), end),
            {"success": self.distance() <= TOLERANCE},
        )


def build_worker(
    env: Any, policy_state: dict, factory_options: dict
) -> tuple[DaggerCollector, TorchPolicyAdapter, Servo]:
    """Reconstruct only the collecting snapshot in the simulator process."""
    model = Student()
    model.load_state_dict(policy_state)
    return (
        DaggerCollector(Reach(env), max_episode_steps=STEPS),
        TorchPolicyAdapter(model.eval()),
        Servo(),
    )
