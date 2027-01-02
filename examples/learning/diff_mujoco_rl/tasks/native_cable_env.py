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

"""Differentiable Isaac-Lift-Cable-Franka with an MJWarp arm and native VBD rod."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from gymnasium.spaces import Box

from embodichain.learning.rl.env import DifferentiationSpec
from ..core.fk import quat_wxyz_to_mat
from .cable_training import capture_bonus, rate_weight, limit_cable_adjoint
from .native_cable_arm import NativeCableArm
from .native_cable_task import NativeCableTask

if TYPE_CHECKING:
    from dexsim.engine.newton_physics.cable_adjoint import CableModel, CableVBD

__all__ = ["NativeCableEnv", "native_cable_model"]


def native_cable_model() -> CableModel:
    """Build the Isaac Lab v3.0.0 Franka cable scene in the VBD solver.

    Masses and body-frame inertias are effective values from the Newton
    coupler's destination view. The physical arm has its own inertia. The
    pads share a local transform because the right finger frame already
    includes the half turn. Quaternions are xyzw.
    """
    from dexsim.engine.newton_physics.cable_adjoint import CableModel, ProxyShape

    hand = ProxyShape(
        kind="capsule",
        half=(0.04, 0.06, 0.0),
        pose=(0.0, 0.0, 0.03, 0.70710678, 0.0, 0.0, 0.70710678),
        com=(-0.01, 0.0, 0.03),
        mass=13.147028923,
        inertia=(
            0.1283330172,
            0.0,
            0.0,
            0.0,
            0.3208325207,
            0.0,
            0.0,
            0.0,
            0.2181661129,
        ),
        contact=(2500.0, 100.0, 1.0),
        color=0,
    )
    pad = ProxyShape(
        kind="box",
        half=(0.00875, 0.0076, 0.00825),
        pose=(0.0, 0.00758, 0.04525, 0.0, 0.0, 0.0, 1.0),
        com=(0.0, 0.0, 0.0),
        mass=0.3360153735,
        inertia=(
            0.3334886134,
            0.0,
            0.0,
            0.0,
            0.3334886134,
            0.0,
            0.0,
            0.0,
            0.1053122059,
        ),
        contact=(10000.0, 200.0, 1.0),
        color=1,
    )
    return CableModel(
        count=12,
        half_length=0.015,
        radius=0.005,
        mass=0.0023561945,
        inertia=(2.814046e-7, 2.814046e-7, 2.838143e-8),
        stiffness=(2617.993657, 2617.993657, 0.00163624596, 0.00163624596),
        contact=(2500.0, 100.0, 10.0),
        table_center=(0.5, 0.0, -0.525),
        table_half=(0.65, 0.45, 0.525),
        table_contact=(2500.0, 100.0, 0.01),
        proxies=(hand, pad, pad),
        dt=1 / 480,
        iterations=10,
        pad_contact_gap=0.01,
        table_contact_gap=0.02,
        # Newton 1.6.1 USD import in FP32. Rounding every half-length to
        # 15 mm changes which contact features GJK selects on the tabletop.
        segment_half_lengths=(
            0.0150000006,
            0.0150000006,
            0.0150000006,
            0.0150000006,
            0.0150000006,
            0.0150000006,
            0.0149999857,
            0.0150000155,
            0.0150000155,
            0.0149999857,
            0.0149999857,
            0.0150000155,
        ),
        segment_masses=(
            0.00235619443,
            0.00235619443,
            0.00235619443,
            0.00235619443,
            0.00235619443,
            0.00235619443,
            0.0023561921,
            0.00235619675,
            0.00235619675,
            0.0023561921,
            0.0023561921,
            0.00235619675,
        ),
        segment_inertias=(
            (
                2.81404596e-07,
                2.81404596e-07,
                2.83814305e-08,
            ),
            (
                2.81404596e-07,
                2.81404596e-07,
                2.83814305e-08,
            ),
            (
                2.81404596e-07,
                2.81404596e-07,
                2.83814305e-08,
            ),
            (
                2.81404596e-07,
                2.81404596e-07,
                2.83814305e-08,
            ),
            (
                2.81404596e-07,
                2.81404596e-07,
                2.83814305e-08,
            ),
            (
                2.81404596e-07,
                2.81404596e-07,
                2.83814305e-08,
            ),
            (
                2.81403914e-07,
                2.81403914e-07,
                2.83814039e-08,
            ),
            (
                2.81405335e-07,
                2.81405335e-07,
                2.83814625e-08,
            ),
            (
                2.81405335e-07,
                2.81405335e-07,
                2.83814625e-08,
            ),
            (
                2.81403914e-07,
                2.81403914e-07,
                2.83814039e-08,
            ),
            (
                2.81403914e-07,
                2.81403914e-07,
                2.83814039e-08,
            ),
            (
                2.81405335e-07,
                2.81405335e-07,
                2.83814625e-08,
            ),
        ),
        joint_stiffness=(
            (
                2617.99365,
                2617.99365,
                0.00163624599,
                0.00163624599,
            ),
            (
                2617.99365,
                2617.99365,
                0.00163624599,
                0.00163624599,
            ),
            (
                2617.99365,
                2617.99365,
                0.00163624599,
                0.00163624599,
            ),
            (
                2617.99365,
                2617.99365,
                0.00163624599,
                0.00163624599,
            ),
            (
                2617.99365,
                2617.99365,
                0.00163624599,
                0.00163624599,
            ),
            (
                2617.99487,
                2617.99487,
                0.0016362468,
                0.0016362468,
            ),
            (
                2617.99365,
                2617.99365,
                0.00163624599,
                0.00163624599,
            ),
            (
                2617.99097,
                2617.99097,
                0.00163624436,
                0.00163624436,
            ),
            (
                2617.99365,
                2617.99365,
                0.00163624599,
                0.00163624599,
            ),
            (
                2617.99634,
                2617.99634,
                0.00163624762,
                0.00163624762,
            ),
            (
                2617.99365,
                2617.99365,
                0.00163624599,
                0.00163624599,
            ),
        ),
    )


def _cable_solver(device: torch.device) -> CableVBD:
    from dexsim.engine.newton_physics.cable_adjoint import CableVBD

    return CableVBD(native_cable_model(), device=device)


class NativeCableEnv:
    """Batched Franka and cable with same-step resets and replayable BPTT state.

    Args:
        num_envs: Number of independent scenes.
        device: Solver and policy device.
        seed: Reset generator seed.
        training: Enable the original reset-based curriculum. Evaluation
            starts with full Earth gravity and the base action-rate weight.
        capture_training: Add geometric training terms and smooth the action-rate schedule.
        adjoint_cap: Optional per-world bound at each of four servo boundaries.
        ablation: In no_coupling mode stop gradients in both directions
            across the arm-cable boundary while preserving forward dynamics.
    """

    robot = "native_cable"
    obs_dim = NativeCableTask.obs_dim
    action_dim = NativeCableTask.action_dim
    max_episode_steps = NativeCableTask.max_episode_steps
    hz = 30
    dt = 1 / 480
    control_substeps = 16
    differentiation_spec = DifferentiationSpec(
        mode="dynamics",
        lifecycle="same_step",
        step_dt=NativeCableTask.step_dt,
        recurrent_grad=True,
        terminal_batch=True,
        checkpoint_replay=True,
    )

    def __init__(
        self,
        num_envs: int,
        *,
        device: str | torch.device = "cuda:0",
        seed: int = 11,
        training: bool = True,
        ablation: Literal["full", "no_coupling"] = "full",
        capture_training: bool = False,
        adjoint_cap: float | None = None,
    ) -> None:
        if ablation not in ("full", "no_coupling"):
            raise ValueError(f"Unknown cable ablation {ablation!r}")
        self.num_envs = num_envs
        self.device = torch.device(device)
        if capture_training and not training:
            raise ValueError("Capture shaping is training-only")
        if adjoint_cap is not None and not 0 < adjoint_cap < float("inf"):
            raise ValueError("Expected a finite positive VBD adjoint cap")
        self.capture_training = capture_training
        self.adjoint_cap = adjoint_cap
        self.adjoint_counts = torch.zeros(3, dtype=torch.int64, device=self.device)
        self.training = training
        self.ablation = ablation
        self.task = NativeCableTask(self.device)
        self.arm = NativeCableArm(num_envs, self.device, self.dt)
        self.cable = _cable_solver(self.device)
        self.single_observation_space = Box(
            -np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = Box(
            -np.inf, np.inf, shape=(self.action_dim,), dtype=np.float32
        )
        self._rod_xyzw = torch.tensor(
            (0.0, 0.70710678, 0.0, 0.70710678), device=self.device, dtype=torch.float32
        )
        self._vertical = torch.tensor(
            (0.0, 0.0, 1.0), device=self.device, dtype=torch.float32
        )
        self._reset_rng = torch.Generator(device=self.device)
        self.reset(seed=seed)
        # PPO calls reset() without a seed on construction. Start that
        # first batch on the same stream as the APG seeded reset.
        self._reset_rng.manual_seed(seed)

    @property
    def interactions(self) -> int:
        """Number of transitions since the last full reset."""
        return self.common_step * self.num_envs

    @property
    def _phys_state(self) -> torch.Tensor:
        return torch.cat(
            (
                self.arm_state,
                self.poses.flatten(1),
                self.twists.flatten(1),
                self.wrench.flatten(1),
                self.proxy_pose.flatten(1),
            ),
            1,
        )

    def _sample(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        arm, points, goal = self.task.sample(self.num_envs, self._reset_rng)
        centers = 0.5 * (points[:, 1:] + points[:, :-1])
        poses = torch.cat(
            (centers, self._rod_xyzw.expand(self.num_envs, 12, -1)), dim=2
        )
        return arm, poses, goal

    def _proxy(self, arm: torch.Tensor) -> torch.Tensor:
        frame = self.arm.transforms(arm)
        return frame.detach() if self.ablation == "no_coupling" else frame

    def _observe(self) -> torch.Tensor:
        return self.task.observe(
            self.arm_state, self.poses[..., :3], self.goal, self._prev_action
        )

    def reset(
        self, *, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Start a new batch, including the curriculum clock and optional RNG seed."""
        del options
        if seed is not None:
            self._reset_rng.manual_seed(seed)
        self.common_step = 0
        self.arm_state, self.poses, self.goal = self._sample()
        self.proxy_pose = self._proxy(self.arm_state)
        self.twists = self.poses.new_zeros((self.num_envs, 12, 6))
        self.wrench = self.poses.new_zeros((self.num_envs, 3, 6))
        self.body_forces = self.poses.new_zeros((self.num_envs, 12, 3))
        self._prev_action = self.poses.new_zeros((self.num_envs, self.action_dim))
        self._step_count = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._succeeded = torch.zeros_like(self._step_count, dtype=torch.bool)
        gravity, rate = self.task.curriculum(0)
        self.gravity = (self._vertical * (gravity if self.training else -9.81)).repeat(
            self.num_envs, 1
        )
        self.action_rate_weight = self.poses.new_tensor(rate)
        return self._observe(), {}

    def _advance(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return the EE position, substep pad loads and optional training term."""
        cut = self.ablation == "no_coupling"
        frame = self.arm.transforms(self.arm_state)
        if self.capture_training:
            before = self.task.ee_position(
                frame[..., :3], quat_wxyz_to_mat(frame[..., 3:].roll(1, -1))
            )
        forces = []
        # Reapply the relative action at 120 Hz. Each absolute servo
        # target stays fixed for four coupled solver steps.
        for _ in range(4):
            target = self.task.targets(self.arm_state, action)
            for _ in range(4):
                reaction = self.wrench.detach() if cut else self.wrench
                self.arm_state = self.arm.step(
                    self.arm_state, target, reaction, self.gravity
                )
                next_frame, velocity = self.arm.kinematics(self.arm_state)
                # The proxy starts at the previous frame with the new velocity.
                # Its own wrench history stays on the cable side.
                self.poses, self.twists, self.wrench, self.proxy_pose = self.cable.step(
                    self.poses,
                    self.twists,
                    frame.detach() if cut else frame,
                    velocity.detach() if cut else velocity,
                    self.wrench,
                    self.gravity,
                    self.body_forces,
                    self.proxy_pose,
                )
                frame = next_frame
                forces.append(self.wrench[:, 1:, :3].detach())
            if self.adjoint_cap is not None and self.poses.requires_grad:
                self.poses, self.twists, self.wrench, self.proxy_pose = (
                    limit_cable_adjoint(
                        (self.poses, self.twists, self.wrench, self.proxy_pose),
                        self.adjoint_counts,
                        bound=self.adjoint_cap / self.num_envs,
                    )
                )
        rotation = quat_wxyz_to_mat(frame[..., 3:].roll(1, -1))
        ee = self.task.ee_position(frame[..., :3], rotation)
        bonus = (
            capture_bonus(
                ee, before, rotation[:, 0], self.arm_state[:, 7:9], self.poses
            )
            if self.capture_training
            else None
        )
        return ee, torch.linalg.vector_norm(torch.stack(forces, dim=1), dim=-1), bonus

    def _reset_rows(self, done: torch.Tensor) -> None:
        # Sample every row on every tick. Another row's termination cannot
        # affect this row's random stream, and there is no GPU-to-host sync.
        arm, poses, goal = self._sample()
        rows = done[:, None]
        bodies = rows[..., None]
        self.arm_state = torch.where(rows, arm, self.arm_state)
        self.poses = torch.where(bodies, poses, self.poses)
        self.twists = torch.where(bodies, 0.0, self.twists)
        self.wrench = torch.where(bodies, 0.0, self.wrench)
        self.proxy_pose = torch.where(bodies, self._proxy(arm), self.proxy_pose)
        self.body_forces = torch.where(bodies, 0.0, self.body_forces)
        self.goal = torch.where(rows, goal, self.goal)
        self._prev_action = torch.where(rows, 0.0, self._prev_action)
        self._step_count = torch.where(done, 0, self._step_count)
        self._succeeded = self._succeeded & ~done
        if self.training:
            gravity, rate = self.task.curriculum(self.common_step)
            self.gravity = torch.where(rows, self._vertical * gravity, self.gravity)
            # Only the original schedule waits for the first reset after
            # the threshold. The smooth variant advances each control tick.
            if self.capture_training:
                self.action_rate_weight = torch.full_like(
                    self.action_rate_weight, rate_weight(self.common_step)
                )
            else:
                self.action_rate_weight = torch.where(
                    done.any(), rate, self.action_rate_weight
                )

    def step(
        self, action: torch.Tensor
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]
    ]:
        """Advance 1/30 s. All info tensors refer to the step before row reset.

        Success accumulates hits within the episode. The finger_forces tensor
        records each pad's net reaction norm in N, shape (B,16,2). Neither
        force nor simultaneous contact is an extra success condition.
        """
        action = action.to(device=self.device, dtype=torch.float32)
        ee, finger_forces, bonus = self._advance(action)
        self.common_step += 1
        self._step_count = self._step_count + 1
        result = self.task.evaluate(
            self.arm_state,
            self.poses[..., :3],
            ee,
            self.goal,
            action,
            self._prev_action,
            self._step_count,
            self.action_rate_weight,
        )
        reward = result.reward
        if bonus is not None:
            reward = reward + self.task.step_dt * bonus
        self._prev_action = action
        self._succeeded = self._succeeded | result.hit
        info = {
            "terminal_observation": self._observe(),
            "arm_state": self.arm_state,
            "poses": self.poses,
            "twists": self.twists,
            "wrench": self.wrench,
            "proxy_pose": self.proxy_pose,
            "goal": self.goal,
            "finger_forces": finger_forces,
            "success": self._succeeded,
            "hit": result.hit.float(),
            "nearest": result.nearest,
            "distance": result.distance,
            "mean_z": result.mean_z,
            "finite": (
                torch.isfinite(self._phys_state.detach()).all(dim=1)
                & torch.isfinite(reward)
            ).float(),
        }
        self._reset_rows(result.terminated | result.truncated)
        return self._observe(), reward, result.terminated, result.truncated, info

    def _tensors(self) -> tuple[torch.Tensor, ...]:
        return (
            self.arm_state,
            self.poses,
            self.twists,
            self.wrench,
            self.proxy_pose,
            self._prev_action,
            self.goal,
            self.gravity,
            self.body_forces,
        )

    def _bind(self, values: tuple[torch.Tensor, ...]) -> torch.Tensor:
        (
            self.arm_state,
            self.poses,
            self.twists,
            self.wrench,
            self.proxy_pose,
            self._prev_action,
            self.goal,
            self.gravity,
            self.body_forces,
        ) = values
        return self._observe()

    def detach_state(self) -> torch.Tensor:
        """Cut all recurrent paths while preserving the episode and RNG."""
        return self._bind(tuple(x.detach() for x in self._tensors()))

    def capture_checkpoint_state(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, Any]]:
        """Capture live gradient paths and the exact same-step reset schedule."""
        return self._tensors(), {
            "step_count": self._step_count.clone(),
            "succeeded": self._succeeded.clone(),
            "common_step": self.common_step,
            "action_rate_weight": self.action_rate_weight.clone(),
            "rng": self._reset_rng.get_state(),
        }

    def restore_checkpoint_state(
        self, state_tensors: tuple[torch.Tensor, ...], metadata: Mapping[str, Any]
    ) -> torch.Tensor:
        """Restore a checkpoint without detaching any replay inputs."""
        self._step_count = metadata["step_count"].clone()
        self._succeeded = metadata["succeeded"].clone()
        self.common_step = metadata["common_step"]
        self.action_rate_weight = metadata["action_rate_weight"].clone()
        self._reset_rng.set_state(metadata["rng"])
        return self._bind(state_tensors)

    def close(self) -> None:
        """Solvers are owned by this instance and release resources on destruction."""
