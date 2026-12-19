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

"""Waypoint progress and synchronized groups for fixed NMG goal sequences."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from embodichain.neural_planning import NeuralPlanOutput
from embodichain.utils.math import quat_from_matrix
from ._bundle import ModelBundle
from ._model import NeuralMotionGenerator, TaskConfig, _runtime_grad


@dataclass(frozen=True)
class StepResult:
    """Single-step second-order command and goal progression flags."""

    joint_target: torch.Tensor
    joint_velocity_target: torch.Tensor
    arrived: torch.Tensor
    reached: torch.Tensor
    goal_index_before: torch.Tensor
    alive: torch.Tensor


def _goal_reached(
    q: torch.Tensor,
    v: torch.Tensor,
    tcp_pos: torch.Tensor,
    tcp_quat: torch.Tensor,
    win: dict[str, torch.Tensor],
    cfg: TaskConfig,
) -> torch.Tensor:
    valid = win["valid"][:, 0]
    pos_req = win["position_required"][:, 0] & valid
    ori_req = win["orientation_required"][:, 0] & valid
    jnt_req = win["joint_required"][:, 0] & valid
    stop_req = win["stop_required"][:, 0] & valid

    pos_err = torch.linalg.vector_norm(
        torch.where(pos_req[:, None], tcp_pos - win["target_position"][:, 0], 0.0),
        dim=-1,
    )
    ident = torch.zeros_like(tcp_quat)
    ident[:, 3] = 1.0
    q1 = torch.where(ori_req[:, None], tcp_quat, ident)
    q2 = torch.where(ori_req[:, None], win["target_quaternion"][:, 0], ident)
    aligned = q2 * torch.where((q1 * q2).sum(dim=-1, keepdim=True) >= 0, 1.0, -1.0)
    ori_err = 4.0 * torch.atan2(
        torch.linalg.vector_norm(q1 - aligned, dim=-1),
        torch.linalg.vector_norm(q1 + aligned, dim=-1),
    )
    jnt_err = (
        torch.where(jnt_req[:, None], q - win["target_joint_position"][:, 0], 0.0)
        .abs()
        .amax(dim=-1)
    )
    speed_ok = (~stop_req) | (v.abs().amax(dim=-1) <= cfg.stop_velocity_tolerance_rad_s)
    return (
        valid
        & (pos_err <= cfg.position_tolerance_m)
        & (ori_err <= cfg.orientation_tolerance_rad)
        & (jnt_err <= cfg.joint_tolerance_rad)
        & speed_ok
    )


def _upsample_positions(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    lengths: torch.Tensor,
    arrivals: torch.Tensor,
    completions: torch.Tensor,
    control_dt_s: float,
    sample_dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ratio = control_dt_s / sample_dt
    substeps = int(round(ratio))
    if substeps < 1 or abs(ratio - substeps) > 1e-6:
        raise ValueError(
            f"control_dt_s ({control_dt_s}) must be an integer multiple of sample_dt ({sample_dt})"
        )
    if substeps == 1 or positions.shape[1] <= 1:
        return positions, lengths, arrivals, completions
    batch, num_knots, dof = positions.shape
    q64 = positions.to(torch.float64)
    v64 = velocities.to(torch.float64)
    steps = num_knots - 1
    out_count = steps * substeps + 1

    q0, v0, v1 = q64[:, :-1, None, :], v64[:, :-1, None, :], v64[:, 1:, None, :]
    accel = (v1 - v0) / control_dt_s
    tau = (
        torch.arange(substeps, device=q64.device, dtype=torch.float64)[
            None, None, :, None
        ]
        * sample_dt
    )
    out_q = torch.empty((batch, out_count, dof), device=q64.device, dtype=torch.float64)
    out_q[:, :-1] = (q0 + v0 * tau + 0.5 * accel * (tau * tau)).reshape(
        batch, steps * substeps, dof
    )
    out_q[:, -1] = q64[:, -1]

    new_lengths = torch.where(lengths > 0, (lengths - 1) * substeps + 1, lengths)
    valid_mask = (
        torch.arange(out_count, device=q64.device)[None, :] < new_lengths[:, None]
    )
    terminal_q = out_q.gather(
        1, (new_lengths - 1).clamp_min(0)[:, None, None].expand(batch, 1, dof)
    )
    out_q = torch.where(valid_mask[..., None], out_q, terminal_q).to(positions.dtype)
    return (
        out_q,
        new_lengths,
        torch.where(arrivals >= 0, arrivals * substeps, arrivals),
        torch.where(completions >= 0, completions * substeps, completions),
    )


class MotionRuntime:
    """Mutable progress for one fixed sequence, including grouped arrivals.

    Use :meth:`NeuralMotionGenerator.session` to share an existing graph.
    Constructing a runtime from a bundle instead gives it ownership of the
    graph. PT2 input gradients follow the model and the caller's grad mode.
    """

    def __init__(
        self,
        bundle: ModelBundle | NeuralMotionGenerator,
        *,
        format: str | None = None,
        device: str | torch.device | None = None,
        task_config: TaskConfig | None = None,
        enable_grad: bool | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        if isinstance(bundle, NeuralMotionGenerator):
            if any(arg is not None for arg in (format, device, enable_grad, stream)):
                raise ValueError(
                    "Configure the device, format and gradients on the shared model"
                )
            self.model = bundle
            self._owns_model = False
        else:
            self.model = NeuralMotionGenerator(
                bundle,
                format=format,
                device="cpu" if device is None else device,
                task_config=task_config,
                enable_grad=False if enable_grad is None else enable_grad,
                stream=stream,
            )
            self._owns_model = True
        self.bundle = self.model.bundle
        self.task_config = task_config or self.model.task_config
        if self.bundle.window_capacity > self.task_config.goal_capacity:
            raise ValueError("model window_capacity exceeds task goal_capacity")
        self.executor = self.model.executor
        self.enable_grad = self.model.enable_grad
        self._closed = False
        self._has_stepped = False

    @classmethod
    def from_bundle(
        cls,
        bundle: ModelBundle | str | Path,
        *,
        format: str | None = None,
        device: str | torch.device = "cpu",
        task_config: TaskConfig | None = None,
        enable_grad: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> MotionRuntime:
        """Load a verified bundle, selecting PT2 when input gradients are requested."""
        resolved = (
            bundle if isinstance(bundle, ModelBundle) else ModelBundle.load(bundle)
        )
        return cls(
            resolved,
            format=format,
            device=device,
            task_config=task_config,
            enable_grad=enable_grad,
            stream=stream,
        )

    def __enter__(self) -> MotionRuntime:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def alive(self) -> torch.Tensor:
        return self.termination_reason == 0

    def _goal_window(self, width: int) -> dict[str, torch.Tensor]:
        idx = self.active_goal_index[:, None] + torch.arange(
            width, device=self.active_goal_index.device
        )
        valid = (self.active_goal_index[:, None] >= 0) & (
            idx < self._goal_count[:, None]
        )
        safe = idx.clamp(0, self._goal_pos.shape[1] - 1)
        safe3 = safe[..., None]
        return {
            "target_position": torch.gather(self._goal_pos, 1, safe3.expand(-1, -1, 3)),
            "target_quaternion": torch.gather(
                self._goal_quat, 1, safe3.expand(-1, -1, 4)
            ),
            "target_joint_position": torch.gather(
                self._goal_q, 1, safe3.expand(-1, -1, self.bundle.num_joints)
            ),
            "valid": valid,
            "position_required": torch.gather(self._goal_mask[..., 0], 1, safe) & valid,
            "orientation_required": torch.gather(self._goal_mask[..., 1], 1, safe)
            & valid,
            "joint_required": torch.gather(self._goal_mask[..., 2], 1, safe) & valid,
            "stop_required": valid,
        }

    @_runtime_grad
    def reset(
        self,
        joint_position: torch.Tensor,
        tcp_position: torch.Tensor,
        tcp_quaternion: torch.Tensor,
        goal_position: torch.Tensor,
        goal_quaternion: torch.Tensor,
        goal_joint_position: torch.Tensor,
        goal_mask: torch.Tensor,
        goal_count: torch.Tensor,
        *,
        joint_velocity: torch.Tensor | None = None,
        groups: Sequence[Sequence[int]] | None = None,
    ) -> None:
        """Start a new request with physical inputs and reset recurrent state."""
        if self._closed:
            raise RuntimeError("Motion runtime is closed")
        batch, cap = int(goal_count.shape[0]), int(goal_position.shape[1])
        lo_b, hi_b = self.bundle.batch_size_range
        if not lo_b <= batch <= hi_b:
            raise ValueError("request batch is outside the model's supported range")
        if cap > self.task_config.goal_capacity:
            raise ValueError("request storage exceeds task goal_capacity")

        extra = max(0, self.bundle.window_capacity - cap)
        if extra:
            pad_quat = goal_quaternion.new_zeros((batch, extra, 4))
            pad_quat[..., 3] = 1.0
            goal_position = torch.cat(
                (goal_position, goal_position.new_zeros((batch, extra, 3))), 1
            )
            goal_quaternion = torch.cat((goal_quaternion, pad_quat), 1)
            goal_joint_position = torch.cat(
                (
                    goal_joint_position,
                    goal_joint_position.new_zeros(
                        (batch, extra, self.bundle.num_joints)
                    ),
                ),
                1,
            )
            goal_mask = torch.cat(
                (goal_mask, goal_mask.new_zeros((batch, extra, 3))), 1
            )

        dev = goal_position.device
        self._goal_pos = goal_position
        self._goal_quat = goal_quaternion
        self._goal_q = goal_joint_position
        self._goal_mask = goal_mask
        self._goal_count = goal_count.clone()

        if groups is not None:
            if any(not group for group in groups) or sorted(
                row for group in groups for row in group
            ) != list(range(batch)):
                raise ValueError(
                    "Waypoint groups must partition the batch into nonempty groups"
                )
            width = max(len(g) for g in groups)
            members, valid, row_to_group = [], [], [0] * batch
            for gid, g in enumerate(groups):
                rows = list(g)
                members.append(rows + [rows[0]] * (width - len(rows)))
                valid.append([True] * len(rows) + [False] * (width - len(rows)))
                for r in rows:
                    row_to_group[r] = gid
            self._group_members: torch.Tensor | None = torch.tensor(
                members, dtype=torch.int64, device=dev
            )
            self._group_valid: torch.Tensor | None = torch.tensor(
                valid, dtype=torch.bool, device=dev
            )
            self._row_to_group: torch.Tensor | None = torch.tensor(
                row_to_group, dtype=torch.int64, device=dev
            )
        else:
            self._group_members = self._group_valid = self._row_to_group = None

        self.active_goal_index = torch.zeros(batch, dtype=torch.int64, device=dev)
        self.reached_count = torch.zeros(batch, dtype=torch.int64, device=dev)
        self.steps = torch.zeros(batch, dtype=torch.int64, device=dev)
        self.deadline = (
            goal_count * self.task_config.steps_per_goal
            + self.task_config.terminal_settle_steps
        )
        self.termination_reason = torch.zeros(batch, dtype=torch.int64, device=dev)
        self.waiting = torch.zeros(batch, dtype=torch.bool, device=dev)
        self._history = self.model.init_state(joint_position, joint_velocity)
        self._q = joint_position.clone()
        self._v = self._history.joint_velocity
        self._tcp_pos = tcp_position.clone()
        self._tcp_quat = tcp_quaternion.clone()
        self._has_stepped = False

    @_runtime_grad
    def step(
        self,
        joint_position: torch.Tensor,
        tcp_position: torch.Tensor,
        tcp_quaternion: torch.Tensor,
        joint_velocity: torch.Tensor | None = None,
        *,
        hold_only: bool = False,
    ) -> StepResult:
        """Update progress from an observation, then issue the next joint targets."""
        if self._closed:
            raise RuntimeError("Motion runtime is closed")
        alive = self.alive
        alive_col = alive[:, None]
        obs_vel = (
            self._history.joint_velocity if joint_velocity is None else joint_velocity
        )
        self._q = torch.where(alive_col, joint_position, self._q)
        self._tcp_pos = torch.where(alive_col, tcp_position, self._tcp_pos)
        self._tcp_quat = torch.where(alive_col, tcp_quaternion, self._tcp_quat)
        self._v = torch.where(alive_col, obs_vel, torch.zeros_like(self._v))

        goal_index_before = self.active_goal_index
        arrived = torch.zeros_like(self.steps, dtype=torch.bool)
        advanced = arrived
        if self._has_stepped:
            reached_now = _goal_reached(
                self._q,
                self._v,
                self._tcp_pos,
                self._tcp_quat,
                self._goal_window(1),
                self.task_config,
            )
            arrived = alive & ~self.waiting & reached_now
            latched = self.waiting | arrived
            if (
                self._group_members is not None
                and self._group_valid is not None
                and self._row_to_group is not None
            ):
                all_done = (latched[self._group_members] | ~self._group_valid).all(
                    dim=-1
                )[self._row_to_group]
                advanced = alive & all_done
            else:
                advanced = alive & arrived
            self.reached_count = self.reached_count + advanced.to(torch.int64)
            self.steps = self.steps + alive.to(torch.int64)
            success = alive & (self.reached_count == self._goal_count)
            timeout = alive & ~success & (self.steps >= self.deadline)
            if (
                self._group_members is not None
                and self._group_valid is not None
                and self._row_to_group is not None
            ):
                any_to = (timeout[self._group_members] & self._group_valid).any(dim=-1)[
                    self._row_to_group
                ]
                timeout = any_to & alive & ~success
            ended = success | timeout
            self.termination_reason = torch.where(
                timeout, 2, torch.where(success, 1, self.termination_reason)
            )
            self.active_goal_index = torch.where(
                ended, -1, self.active_goal_index + advanced.to(torch.int64)
            )
            self.waiting = latched & ~advanced & ~ended

        self._has_stepped = True
        command, self._history = self.model._command(
            self._q,
            self._v,
            self._tcp_pos,
            self._tcp_quat,
            self._history.previous_action,
            self._goal_window(self.bundle.window_capacity),
            alive=self.alive,
            waiting=self.waiting,
            steps=self.steps,
            deadline=self.deadline,
            hold_only=hold_only,
        )
        return StepResult(
            joint_target=command.joint_target,
            joint_velocity_target=command.joint_velocity_target,
            arrived=arrived,
            reached=advanced,
            goal_index_before=goal_index_before,
            alive=self.alive,
        )

    @_runtime_grad
    def rollout(
        self,
        initial_q: torch.Tensor,
        goal_position: torch.Tensor,
        goal_quaternion: torch.Tensor,
        goal_joint_position: torch.Tensor,
        goal_mask: torch.Tensor,
        goal_count: torch.Tensor,
        forward_kinematics: Callable[[torch.Tensor], torch.Tensor],
        *,
        sample_dt: float,
        groups: Sequence[Sequence[int]] | None = None,
    ) -> NeuralPlanOutput:
        """Roll out a packed request on the policy clock, before trajectory retiming."""
        q0 = initial_q.clone()
        pose0 = forward_kinematics(q0)
        self.reset(
            q0,
            pose0[:, :3, 3],
            quat_from_matrix(pose0[:, :3, :3]),
            goal_position,
            goal_quaternion,
            goal_joint_position,
            goal_mask,
            goal_count,
            groups=groups,
        )
        horizon = int(self.deadline.max().item())
        batch, capacity = goal_position.shape[:2]
        goal_indices = torch.arange(capacity, device=q0.device)[None, :]
        arrivals = torch.full(
            (batch, capacity), -1, dtype=torch.int64, device=q0.device
        )
        completions = arrivals.clone()
        # Stack once for autograd. Repeated slice writes into a full trajectory
        # otherwise copy its entire gradient once per tick during backward.
        samples = [self._q]
        upsample = sample_dt < self.bundle.control_dt_s - 1e-9
        speeds = [self._v] if upsample else []

        cmd = self.step(self._q, self._tcp_pos, self._tcp_quat, self._v)
        forward_calls = 1
        for idx in range(1, horizon + 1):
            pose = forward_kinematics(cmd.joint_target)
            all_done_next = idx == horizon
            cmd = self.step(
                cmd.joint_target,
                pose[:, :3, 3],
                quat_from_matrix(pose[:, :3, :3]),
                cmd.joint_velocity_target,
                hold_only=all_done_next,
            )
            if not all_done_next:
                forward_calls += 1
            samples.append(self._q)
            if upsample:
                speeds.append(self._v)
            match = goal_indices == cmd.goal_index_before[:, None]
            arrivals = torch.where(match & cmd.arrived[:, None], idx, arrivals)
            completions = torch.where(match & cmd.reached[:, None], idx, completions)
            if not bool(cmd.alive.any()) and idx < horizon:
                samples.extend([self._q] * (horizon - idx))
                if upsample:
                    speeds.extend([torch.zeros_like(self._v)] * (horizon - idx))
                break

        positions = torch.stack(samples, dim=1)
        lengths = self.steps + 1
        if upsample:
            velocities = torch.stack(speeds, dim=1)
            positions, lengths, arrivals, completions = _upsample_positions(
                positions,
                velocities,
                lengths,
                arrivals,
                completions,
                self.bundle.control_dt_s,
                sample_dt,
            )
        return NeuralPlanOutput(
            positions=positions,
            lengths=lengths,
            arrival_indices=arrivals,
            completion_indices=completions,
            success=self.termination_reason == 1,
            steps=self.steps,
            forward_calls=forward_calls,
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._owns_model:
                self.model.close()
