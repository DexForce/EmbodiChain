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

"""Shared NMG graph, explicit tracking state and scene-independent planner API."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Concatenate, ParamSpec, Protocol, TypeVar

import torch
from torch import nn

from embodichain.neural_planning import (
    NeuralPlanOutput,
    NeuralPlanRequest,
    NeuralSceneBinding,
    NeuralTrajectoryOptions,
)
from ._bundle import ModelBundle
from ._kinodynamics import _integrate_joints

if TYPE_CHECKING:
    from ._runtime import MotionRuntime


@dataclass(frozen=True)
class TaskConfig:
    """Waypoint tolerances and step budget for second-order closed-loop rollouts."""

    goal_capacity: int = 12
    steps_per_goal: int = 75
    terminal_settle_steps: int = 0
    position_tolerance_m: float = 0.01
    orientation_tolerance_rad: float = 0.1
    joint_tolerance_rad: float = 0.01
    stop_velocity_tolerance_rad_s: float = 0.05


@dataclass(frozen=True)
class NMGState:
    """Per-stream velocity and previous normalized action, both shaped (B, J).

    These tensors retain their PT2 graph when input gradients are enabled.
    Branch a trajectory by passing the same state to multiple calls.
    """

    joint_velocity: torch.Tensor
    previous_action: torch.Tensor


@dataclass(frozen=True)
class NMGCommand:
    """Position (rad), velocity (rad/s) and normalized action for one tick."""

    joint_target: torch.Tensor
    joint_velocity_target: torch.Tensor
    normalized_action: torch.Tensor


class _GradOwner(Protocol):
    enable_grad: bool


_T = TypeVar("_T", bound=_GradOwner)
_P = ParamSpec("_P")
_R = TypeVar("_R")


def _runtime_grad(
    method: Callable[Concatenate[_T, _P], _R],
) -> Callable[Concatenate[_T, _P], _R]:
    """Never turn autograd back on inside a caller's no_grad context."""

    @wraps(method)
    def call(self: _T, /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        with torch.set_grad_enabled(self.enable_grad and torch.is_grad_enabled()):
            return method(self, *args, **kwargs)

    return call


def _runtime_format(format: str | None, enable_grad: bool) -> str | None:
    if type(enable_grad) is not bool:
        raise TypeError("enable_grad must be a bool")
    if enable_grad:
        if format not in (None, "pt2"):
            raise ValueError("NMG input gradients require format='pt2'")
        return "pt2"
    return format


def _tracking_window(
    target: Mapping[str, torch.Tensor | bool],
    q: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Normalize one named target per row, without reading device values."""
    batch, joints = q.shape
    window: dict[str, torch.Tensor] = {}
    fields = (
        ("target_position", "position_required", 3),
        ("target_quaternion", "orientation_required", 4),
        ("target_joint_position", "joint_required", joints),
    )

    def mask(name: str, default: bool) -> torch.Tensor:
        value = target.get(name, default)
        if isinstance(value, bool):
            return torch.full((batch, 1), value, dtype=torch.bool, device=q.device)
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.bool
            or value.shape not in ((batch,), (batch, 1))
        ):
            raise ValueError(f"{name} must be a bool or a boolean (B,) or (B,1) tensor")
        return value.reshape(batch, 1)

    if not any(name in target for name, _, _ in fields):
        raise ValueError("Provide a position, quaternion or joint target")
    for name, required, width in fields:
        if name in target:
            value = target[name]
            if not isinstance(value, torch.Tensor) or value.shape not in (
                (batch, width),
                (batch, 1, width),
            ):
                raise ValueError(f"{name} must have shape (B,{width}) or (B,1,{width})")
            window[name] = value.reshape(batch, 1, width)
        else:
            if target.get(required, False) is not False:
                raise ValueError(f"{required} requires {name}")
            window[name] = q.new_zeros((batch, 1, width))
            if name == "target_quaternion":
                window[name][..., 3] = 1
        window[required] = mask(required, name in target)
    window["valid"] = mask("valid", True)
    window["stop_required"] = mask("stop_required", False)
    unknown = target.keys() - window.keys()
    if unknown:
        raise ValueError(f"Unknown NMG target fields: {sorted(unknown)}")
    return window


class NeuralMotionGenerator(nn.Module):
    """One verified, frozen NMG policy for tracking and waypoint planning.

    Construct on the desired device. Every stream owns its own :class:`NMGState`.
    Sequence calls allocate independent progress and group state. Only the policy
    and its physical constants are shared. Close the owner after all calls finish.

    Args:
        bundle: Verified physical-input model bundle.
        format: ONNX or PT2. Gradients require PT2.
        device: Execution device, fixed when the graph is loaded.
        task_config: Waypoint tolerances and budgets for fixed sequences.
        enable_grad: Allow PT2 input gradients in the caller's gradient context.
        stream: Optional CUDA stream fixed for this executor.
        scene_bindings: Optional planner bindings keyed by control part.
        trajectory: Planner timing options. The default requests retiming.
    """

    def __init__(
        self,
        bundle: ModelBundle,
        *,
        format: str | None = None,
        device: str | torch.device = "cpu",
        task_config: TaskConfig | None = None,
        enable_grad: bool = False,
        stream: torch.cuda.Stream | None = None,
        scene_bindings: Mapping[str, NeuralSceneBinding] | None = None,
        trajectory: NeuralTrajectoryOptions | None = None,
    ) -> None:
        super().__init__()
        self.bundle = bundle
        self.task_config = task_config or TaskConfig()
        if bundle.window_capacity > self.task_config.goal_capacity:
            raise ValueError("model window_capacity exceeds task goal_capacity")
        self.model_spec = bundle.to_model_spec(
            goal_capacity=self.task_config.goal_capacity
        )
        self.scene_bindings: Mapping[str, NeuralSceneBinding] = dict(
            scene_bindings or {}
        )
        self.trajectory_options = trajectory or NeuralTrajectoryOptions(
            dt=bundle.control_dt_s, constraints={}
        )
        self.enable_grad = enable_grad
        self.executor = bundle.load_executor(
            _runtime_format(format, enable_grad), device=device, stream=stream
        )
        self._closed = False
        # Reuse the model-order limits across streams and waypoint requests.
        device = self.executor.capabilities.device
        self._lower = torch.tensor(bundle.lower, device=device, dtype=torch.float32)
        self._upper = torch.tensor(bundle.upper, device=device, dtype=torch.float32)
        self._speed = torch.tensor(
            bundle.velocity_limit_rad_s, device=device, dtype=torch.float32
        )
        self._accel = torch.tensor(
            bundle.acceleration_limit_rad_s2, device=device, dtype=torch.float32
        )
        self.eval()

    @classmethod
    def from_pretrained(
        cls,
        name: str,
        *,
        format: str | None = None,
        device: str | torch.device = "cpu",
        enable_grad: bool = False,
        task_config: TaskConfig | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> NeuralMotionGenerator:
        """Open the matching pinned Franka or PiPER export, selecting PT2 for gradients."""
        selected = _runtime_format(format, enable_grad) or "onnx"
        bundle = ModelBundle.from_pretrained(
            name,
            format=selected,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        return cls(
            bundle,
            format=selected,
            device=device,
            enable_grad=enable_grad,
            task_config=task_config,
        )

    @classmethod
    def from_bundle(
        cls,
        bundle: ModelBundle | str | Path,
        *,
        format: str | None = None,
        device: str | torch.device = "cpu",
        enable_grad: bool = False,
        task_config: TaskConfig | None = None,
    ) -> NeuralMotionGenerator:
        """Open an already verified bundle or load a local manifest or directory."""
        resolved = (
            bundle if isinstance(bundle, ModelBundle) else ModelBundle.load(bundle)
        )
        return cls(
            resolved,
            format=format,
            device=device,
            enable_grad=enable_grad,
            task_config=task_config,
        )

    def __enter__(self) -> NeuralMotionGenerator:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the shared graph after all sessions have finished."""
        if not self._closed:
            self._closed = True
            self.executor.close()

    @_runtime_grad
    def forward(self, inputs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Evaluate the full named graph signature and return normalized actions."""
        return self.executor(inputs)["normalized_action"]

    def _check_joints(self, q: torch.Tensor) -> None:
        if q.ndim != 2 or q.shape[1] != self.bundle.num_joints:
            raise ValueError(
                "joint_position must have shape (B, J) in bundle joint order"
            )
        lo, hi = self.bundle.batch_size_range
        if not lo <= len(q) <= hi:
            raise ValueError("request batch is outside the model's supported range")
        if q.dtype != torch.float32 or q.device != self._lower.device:
            raise ValueError("joint_position must be float32 on the model device")

    @_runtime_grad
    def init_state(
        self, joint_position: torch.Tensor, joint_velocity: torch.Tensor | None = None
    ) -> NMGState:
        """Initialize one independent batch of command history, at rest by default."""
        if self._closed:
            raise RuntimeError("Motion generator is closed")
        self._check_joints(joint_position)
        if joint_velocity is not None and (
            joint_velocity.shape != joint_position.shape
            or joint_velocity.device != joint_position.device
            or joint_velocity.dtype != joint_position.dtype
        ):
            raise ValueError("joint_velocity must match joint_position")
        v = (
            torch.zeros_like(joint_position)
            if joint_velocity is None
            else joint_velocity.clone()
        )
        return NMGState(v, torch.zeros_like(joint_position))

    @_runtime_grad
    def step(
        self,
        observation: Mapping[str, torch.Tensor],
        target: Mapping[str, torch.Tensor | bool],
        state: NMGState | None = None,
    ) -> tuple[NMGCommand, NMGState]:
        """Track one new target at the bundle control interval without a deadline.

        Args:
            observation: ``joint_position``, ``tcp_position`` and ``tcp_quaternion``
                (xyzw) in model coordinates. Optional ``joint_velocity`` overrides
                the velocity in the supplied history.
            target: Supply ``target_position``, ``target_quaternion`` or
                ``target_joint_position`` as (B, D) or (B, 1, D). Required masks
                default to the supplied modalities. Set ``stop_required`` to
                request settling. Rows with ``valid=False`` brake toward rest.
            state: History returned by the previous tick, or None to start.

        Returns:
            A command and the next history. Arrival never ends this stream.
        """
        if self.bundle.window_capacity != 1:
            raise ValueError("Dynamic tracking requires a single-slot NMG graph")
        q = observation["joint_position"]
        if state is None:
            state = self.init_state(q)
        else:
            self._check_joints(q)
        window = _tracking_window(target, q)
        return self._command(
            q,
            observation.get("joint_velocity", state.joint_velocity),
            observation["tcp_position"],
            observation["tcp_quaternion"],
            state.previous_action,
            window,
            alive=torch.ones_like(window["valid"][:, 0]),
            waiting=~window["valid"][:, 0],
        )

    def _command(
        self,
        q: torch.Tensor,
        velocity: torch.Tensor,
        tcp_position: torch.Tensor,
        tcp_quaternion: torch.Tensor,
        previous_action: torch.Tensor,
        window: dict[str, torch.Tensor],
        *,
        alive: torch.Tensor,
        waiting: torch.Tensor,
        steps: torch.Tensor | None = None,
        deadline: torch.Tensor | None = None,
        hold_only: bool = False,
    ) -> tuple[NMGCommand, NMGState]:
        """Run a single graph and integration path for streams and sequences."""
        if self._closed:
            raise RuntimeError("Motion generator is closed")
        speed = self._speed.expand_as(q)
        accel = self._accel.expand_as(q)
        raw = (
            torch.zeros_like(q)
            if hold_only
            else self(
                {
                    "joint_position": q,
                    "joint_velocity": velocity,
                    "tcp_position": tcp_position,
                    "tcp_quaternion": tcp_quaternion,
                    "previous_action": previous_action,
                    "velocity_limit": speed,
                    "acceleration_limit": accel,
                    **window,
                }
            )
        )
        action = torch.where((alive & ~waiting)[:, None], raw, 0.0).clamp(-1.0, 1.0)
        next_q, next_v = _integrate_joints(
            q,
            velocity,
            action,
            alive=alive,
            waiting=waiting,
            steps=steps,
            deadline=deadline,
            v_limit=speed,
            a_limit=accel,
            lower=self._lower,
            upper=self._upper,
            dt=self.bundle.control_dt_s,
        )
        return NMGCommand(next_q, next_v, action), NMGState(
            next_v.clone(), action.clone()
        )

    def session(self, *, task_config: TaskConfig | None = None) -> MotionRuntime:
        """Borrow this model for an independently resettable waypoint sequence."""
        from ._runtime import MotionRuntime

        return MotionRuntime(self, task_config=task_config)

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
        sample_dt: float | None = None,
        groups: Sequence[Sequence[int]] | None = None,
    ) -> NeuralPlanOutput:
        """Roll out ordered goals with automatic advancement and optional barriers.

        Joint tensors use model order. The FK callback returns (B, 4, 4)
        policy-frame TCP poses. Pack up to K targets per row with a (B, K, 3)
        mask for position, orientation and joints. Goal counts have shape (B,).
        Groups partition the batch into sets that advance together. Group
        members must have equal counts. The scene planner owns retiming.
        """
        with self.session() as runtime:
            return runtime.rollout(
                initial_q,
                goal_position,
                goal_quaternion,
                goal_joint_position,
                goal_mask,
                goal_count,
                forward_kinematics,
                sample_dt=self.bundle.control_dt_s if sample_dt is None else sample_dt,
                groups=groups,
            )

    def plan(self, request: NeuralPlanRequest) -> NeuralPlanOutput:
        """Implement the neural planner provider protocol on this loaded model."""
        return self.rollout(
            request.initial_q,
            request.goal_position,
            request.goal_quaternion,
            request.goal_joint_position,
            request.goal_mask,
            request.goal_count,
            request.forward_kinematics,
            sample_dt=self.trajectory_options.dt,
            groups=request.groups,
        )
