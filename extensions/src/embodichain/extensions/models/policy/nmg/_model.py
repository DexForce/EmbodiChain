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
from dataclasses import dataclass, replace
from functools import wraps
from pathlib import Path
from typing import Concatenate, ParamSpec, TypeVar

import torch
from torch import nn

from embodichain.learning.inference.neural_planning import (
    NeuralPlanOutput,
    NeuralPlanRequest,
    NeuralSceneBinding,
    NeuralTrajectoryOptions,
)
from embodichain.utils.math import quat_from_matrix
from ._bundle import ModelBundle
from ._kinodynamics import _integrate_joints, _sample_command, _substep_count
from ._waypoints import (
    _goal_reached,
    _goal_window,
    _group_indices,
    _interval_positions,
    _pack_waypoints,
    _tracking_window,
    _upsample_positions,
)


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
    pass_through_position_tolerance_m: float | None = None
    pass_through_orientation_tolerance_rad: float | None = None
    pass_through_joint_tolerance_rad: float | None = None


@dataclass(frozen=True)
class NMGState:
    """Per-stream velocity and previous normalized action, both shaped (B, J).

    These tensors retain their PT2 graph when input gradients are enabled.
    Branch a trajectory by passing the same state to multiple calls.
    """

    joint_velocity: torch.Tensor
    previous_action: torch.Tensor
    previous_joint_target: torch.Tensor | None = None
    """Last sampled command endpoint, used only to join consecutive drive intervals."""


@dataclass(frozen=True)
class NMGCommand:
    """Position (rad), velocity (rad/s) and normalized action for one tick.

    Optional position and velocity samples have shape (B, S, J). They omit
    the starting point and include the tick's final target at index S - 1.
    """

    joint_target: torch.Tensor
    joint_velocity_target: torch.Tensor
    normalized_action: torch.Tensor
    joint_position_samples: torch.Tensor | None = None
    joint_velocity_samples: torch.Tensor | None = None


_P = ParamSpec("_P")
_R = TypeVar("_R")
_Limit = float | Sequence[float] | torch.Tensor


def _joint_limit(
    value: _Limit | None, default: torch.Tensor, q: torch.Tensor, name: str
) -> torch.Tensor:
    """Resolve one call's limits without modifying shared bundle defaults."""
    if value is None:
        return default.expand_as(q)
    limit = torch.as_tensor(value)
    if limit.dtype == torch.bool or limit.is_complex():
        raise ValueError(f"{name} must contain real joint limits")
    if limit.shape not in ((), q.shape[1:], q.shape):
        raise ValueError(f"{name} must be a scalar or have shape (J,) or (B,J)")
    limit = limit.to(dtype=q.dtype)
    if not bool((torch.isfinite(limit) & (limit > 0)).all()):
        raise ValueError(f"{name} must contain finite positive values")
    return limit.to(device=q.device).expand_as(q)


def _model_grad(
    method: Callable[Concatenate[NeuralMotionGenerator, _P], _R],
) -> Callable[Concatenate[NeuralMotionGenerator, _P], _R]:
    """Never turn autograd back on inside a caller's no_grad context."""

    @wraps(method)
    def call(self: NeuralMotionGenerator, /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        with torch.set_grad_enabled(self.enable_grad and torch.is_grad_enabled()):
            return method(self, *args, **kwargs)

    return call


def _select_format(
    format: str | None, enable_grad: bool, compile: bool = False
) -> str | None:
    if type(enable_grad) is not bool:
        raise TypeError("enable_grad must be a bool")
    if type(compile) is not bool:
        raise TypeError("compile must be a bool")
    if enable_grad and format not in (None, "pt2"):
        raise ValueError("NMG input gradients require format='pt2'")
    if compile and format not in (None, "pt2"):
        raise ValueError("torch.compile requires format='pt2'")
    if enable_grad or compile:
        return "pt2"
    return format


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
        compile: bool = False,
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
            _select_format(format, enable_grad, compile),
            device=device,
            stream=stream,
            compile=compile,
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
        compile: bool = False,
        task_config: TaskConfig | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
    ) -> NeuralMotionGenerator:
        """Open the matching pinned Franka or PiPER export, selecting PT2 for gradients or compile."""
        selected = _select_format(format, enable_grad, compile) or "onnx"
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
            compile=compile,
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
        compile: bool = False,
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
            compile=compile,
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

    @_model_grad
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

    @_model_grad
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

    @_model_grad
    def step(
        self,
        observation: Mapping[str, torch.Tensor],
        target: Mapping[str, torch.Tensor | bool],
        state: NMGState | None = None,
        *,
        velocity_limit: _Limit | None = None,
        acceleration_limit: _Limit | None = None,
        sample_dt: float | None = None,
    ) -> tuple[NMGCommand, NMGState]:
        """Track a target window at the bundle control interval without a deadline.

        Args:
            observation: ``joint_position``, ``tcp_position`` and ``tcp_quaternion``
                (xyzw) in model coordinates. Optional ``joint_velocity`` overrides
                the velocity used for policy feedback and integration. Consecutive
                sampled commands still ramp from the last velocity target.
            target: Supply ``target_position``, ``target_quaternion`` or
                ``target_joint_position`` as (B, D) or (B, C, D) with C up to
                the bundle window capacity. Masks default to the supplied slots
                of each modality. Row flags broadcast over those slots. Pass
                (B, C) masks for individual waypoints. Set ``stop_required`` to
                request settling. Rows with ``valid=False`` brake toward rest.
            state: History returned by the previous tick, or None to start.
            velocity_limit: Positive rad/s limit for this tick, as a scalar,
                (J,) or (B,J) in model order. Defaults to the bundle values.
            acceleration_limit: Positive rad/s² limit with the same shape
                choices. Both limits feed the policy and the integrator.
                If already overspeed, the integrator brakes toward the limit.
            sample_dt: Optional drive period in seconds. It must divide the
                model interval exactly. Apply each pair of command samples
                for one drive period before supplying the next observation.
                Pass the returned state to join intervals at the last target.

        Returns:
            A command and the next history. Arrival never ends this stream.
        """
        dt = self.bundle.control_dt_s
        count = None if sample_dt is None else _substep_count(dt, sample_dt)
        q = observation["joint_position"]
        if state is None:
            state = self.init_state(q)
        else:
            self._check_joints(q)
        window = _tracking_window(target, q, self.bundle.window_capacity)
        velocity = observation.get("joint_velocity", state.joint_velocity)
        prior = state.previous_joint_target if count is not None else None
        command, history = self._command(
            q,
            velocity,
            observation["tcp_position"],
            observation["tcp_quaternion"],
            state.previous_action,
            window,
            speed=_joint_limit(velocity_limit, self._speed, q, "velocity_limit"),
            accel=_joint_limit(
                acceleration_limit, self._accel, q, "acceleration_limit"
            ),
            alive=torch.ones_like(window["valid"][:, 0]),
            waiting=~window["valid"][:, 0],
            # Only explicit feedback can differ from the ramp's starting velocity.
            drive_velocity=(
                state.joint_velocity
                if prior is not None and "joint_velocity" in observation
                else None
            ),
        )
        if count is None:
            return command, history
        # Keep the actuator reference continuous even when the measured
        # position used for inference lags the preceding drive target.
        positions, velocities = _sample_command(
            q if prior is None else prior,
            velocity if prior is None else state.joint_velocity,
            command.joint_target,
            command.joint_velocity_target,
            self._lower,
            self._upper,
            dt,
            count,
        )
        return (
            replace(
                command,
                joint_position_samples=positions,
                joint_velocity_samples=velocities,
            ),
            replace(history, previous_joint_target=command.joint_target.clone()),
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
        speed: torch.Tensor,
        accel: torch.Tensor,
        alive: torch.Tensor,
        waiting: torch.Tensor,
        drive_velocity: torch.Tensor | None = None,
        steps: torch.Tensor | None = None,
        deadline: torch.Tensor | None = None,
    ) -> tuple[NMGCommand, NMGState]:
        """Run a single graph and integration path for streams and sequences."""
        if self._closed:
            raise RuntimeError("Motion generator is closed")
        raw = self(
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
            drive_velocity=drive_velocity,
            lower=self._lower,
            upper=self._upper,
            dt=self.bundle.control_dt_s,
        )
        return NMGCommand(next_q, next_v, action), NMGState(
            next_v.clone(), action.clone()
        )

    @_model_grad
    def rollout(
        self,
        initial_q: torch.Tensor,
        goal_position: torch.Tensor | None = None,
        goal_quaternion: torch.Tensor | None = None,
        goal_joint_position: torch.Tensor | None = None,
        goal_mask: torch.Tensor | None = None,
        goal_count: torch.Tensor | None = None,
        forward_kinematics: Callable[[torch.Tensor], torch.Tensor] | None = None,
        *,
        targets: Sequence[Mapping[str, torch.Tensor | bool]] | None = None,
        sample_dt: float | None = None,
        groups: Sequence[Sequence[int]] | None = None,
        velocity_limit: _Limit | None = None,
        acceleration_limit: _Limit | None = None,
        goal_stop_required: torch.Tensor | None = None,
    ) -> NeuralPlanOutput:
        """Follow ordered stops with progress local to this call.

        Pass ``targets`` as a list of named position, quaternion or joint targets
        in model coordinates. Each item represents one stop per row. The planner
        can instead pass packed goal tensors with a (B, K, 3) mask for position,
        orientation and joints, plus a (B,) vector of goal counts.

        The FK callback maps model-order joints to (B, 4, 4) policy-frame TCP
        poses. Groups partition rows into sets that wait for each other at
        every stop. Each group shares a goal count and a deadline. Output
        includes the initial sample. The scene planner owns retiming.

        With a finer ``sample_dt``, passage through a non-stop waypoint
        (``goal_stop_required=False``) is checked on the returned sampling grid.
        Stops still require settling at a control tick. Arrival and completion
        indices refer to samples, while step counts refer to control ticks.

        Optional velocity_limit and acceleration_limit use the same units and
        shapes as :meth:`step` and apply throughout this rollout.
        """
        if forward_kinematics is None:
            raise ValueError("rollout requires forward_kinematics")
        q = initial_q.clone()
        state = self.init_state(q)
        speed = _joint_limit(velocity_limit, self._speed, q, "velocity_limit")
        accel = _joint_limit(acceleration_limit, self._accel, q, "acceleration_limit")
        cfg = self.task_config
        if targets is not None:
            if any(
                arg is not None
                for arg in (
                    goal_position,
                    goal_quaternion,
                    goal_joint_position,
                    goal_mask,
                    goal_count,
                )
            ):
                raise ValueError("Provide either targets or packed goal tensors")
            if len(targets) > cfg.goal_capacity:
                raise ValueError("request storage exceeds task goal_capacity")
            (
                goal_position,
                goal_quaternion,
                goal_joint_position,
                goal_mask,
                goal_count,
            ) = _pack_waypoints(targets, q)
        if (
            goal_position is None
            or goal_quaternion is None
            or goal_joint_position is None
            or goal_mask is None
            or goal_count is None
        ):
            raise ValueError("Provide targets or all five packed goal tensors")

        batch, joints = q.shape
        if goal_position.ndim != 3 or goal_position.shape[1] > cfg.goal_capacity:
            raise ValueError("Expected (B,K,3) goals within task goal_capacity")
        capacity = goal_position.shape[1]
        if (
            goal_position.shape != (batch, capacity, 3)
            or goal_quaternion.shape != (batch, capacity, 4)
            or goal_joint_position.shape != (batch, capacity, joints)
            or goal_mask.shape != (batch, capacity, 3)
            or goal_mask.dtype != torch.bool
            or goal_count.shape != (batch,)
            or goal_count.dtype != torch.long
            or (
                goal_stop_required is not None
                and (
                    goal_stop_required.shape != (batch, capacity)
                    or goal_stop_required.dtype != torch.bool
                    or goal_stop_required.device != q.device
                )
            )
        ):
            raise ValueError("Inconsistent packed NMG goal shapes, masks or counts")
        # Read counts once to validate the group layout and bound the loop.
        counts = goal_count.tolist()
        if min(counts) < 1 or max(counts) > capacity:
            raise ValueError("Each goal_count must be within the supplied goal storage")
        group_indices = _group_indices(groups, counts, q.device)
        deadline = goal_count * cfg.steps_per_goal + cfg.terminal_settle_steps
        horizon = max(counts) * cfg.steps_per_goal + cfg.terminal_settle_steps
        if cfg.steps_per_goal < 1 or cfg.terminal_settle_steps < 0:
            raise ValueError("Invalid NMG waypoint step budget")
        dt = self.bundle.control_dt_s
        sample_dt = dt if sample_dt is None else sample_dt
        if sample_dt <= 0:
            raise ValueError("sample_dt must be positive")
        substeps = _substep_count(dt, sample_dt) if sample_dt < dt - 1e-9 else 1
        upsample = substeps > 1

        offsets = torch.arange(self.bundle.window_capacity, device=q.device)
        slots = torch.arange(capacity, device=q.device)[None, :]
        # Only fly-through requests need intermediate checks. Resolve this
        # once, outside the policy loop, without reading a mask at each tick.
        interior_times = None
        fly_needs_fk = False
        if upsample and goal_stop_required is not None:
            fly = (slots < goal_count[:, None]) & ~goal_stop_required
            if bool(fly.any()):
                interior_times = (
                    torch.arange(1, substeps, dtype=torch.float64, device=q.device)[
                        :, None
                    ]
                    * sample_dt
                )
                fly_needs_fk = bool((fly & goal_mask[..., :2].any(-1)).any())
        arrivals = torch.full((batch, capacity), -1, dtype=torch.long, device=q.device)
        completions = arrivals.clone()
        index = torch.zeros_like(goal_count)
        steps = torch.zeros_like(goal_count)
        active = torch.ones(batch, dtype=torch.bool, device=q.device)
        waiting = torch.zeros_like(active)
        # Stack once to avoid copying trajectory gradients at every tick.
        samples = [q]
        speeds = [state.joint_velocity] if upsample else []
        pose = forward_kinematics(q)
        tcp_quat = quat_from_matrix(pose[:, :3, :3])

        def current_window() -> dict[str, torch.Tensor]:
            return _goal_window(
                index,
                offsets,
                goal_count,
                goal_position,
                goal_quaternion,
                goal_joint_position,
                goal_mask,
                goal_stop_required,
            )

        for tick in range(1, horizon + 1):
            window = current_window()
            command, state = self._command(
                q,
                state.joint_velocity,
                pose[:, :3, 3],
                tcp_quat,
                state.previous_action,
                window,
                speed=speed,
                accel=accel,
                alive=active,
                waiting=waiting,
                steps=steps,
                deadline=deadline,
            )
            q = command.joint_target
            probes = (q,)
            if interior_times is not None:
                interior = _interval_positions(
                    samples[-1], speeds[-1], state.joint_velocity, dt, interior_times
                )
                probes = (*interior.unbind(dim=1), q)
            samples.append(q)
            if upsample:
                speeds.append(state.joint_velocity)
            # Keep FK on the original scene rows. Advancing after each hit lets
            # a single policy tick cross several distinct waypoints in order.
            for offset, point in enumerate(probes, start=1):
                endpoint = offset == len(probes)
                if offset > 1:
                    window = current_window()
                if endpoint or fly_needs_fk:
                    pose = forward_kinematics(point)
                    tcp_quat = quat_from_matrix(pose[:, :3, :3])
                reached = _goal_reached(
                    point, state.joint_velocity, pose[:, :3, 3], tcp_quat, window, cfg
                )
                if not endpoint:
                    reached &= ~window["stop_required"][:, 0]
                # A waiting arm may drift. Require simultaneous group hits
                # while preserving each row's first visit.
                ready = active & reached
                if group_indices is None:
                    advance = ready
                else:
                    members, owner = group_indices
                    advance = ready[members].all(dim=1)[owner]
                match = slots == index[:, None]
                sample = tick * substeps - (len(probes) - offset)
                arrivals = torch.where(
                    match & ready[:, None] & (arrivals < 0), sample, arrivals
                )
                completions = torch.where(match & advance[:, None], sample, completions)
                index = index + advance
            steps = steps + active
            active = (index < goal_count) & (steps < deadline)
            waiting = ready & ~advance & active & window["stop_required"][:, 0]
            if tick < horizon and not bool(active.any()):
                break

        calls = len(samples) - 1
        if calls < horizon:
            samples.extend([q] * (horizon - calls))
            if upsample:
                speeds.extend([torch.zeros_like(q)] * (horizon - calls))
        positions = torch.stack(samples, dim=1)
        lengths = steps + 1
        if upsample:
            positions, lengths = _upsample_positions(
                positions, torch.stack(speeds, dim=1), lengths, dt, sample_dt
            )
        return NeuralPlanOutput(
            positions=positions,
            lengths=lengths,
            arrival_indices=arrivals,
            completion_indices=completions,
            success=index == goal_count,
            steps=steps,
            forward_calls=calls,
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
            velocity_limit=request.velocity_limit,
            acceleration_limit=request.acceleration_limit,
        )
