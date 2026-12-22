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

"""Unified robot policy controller facade backed by shared motion_policy adapters."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from scipy.spatial.transform import Rotation

if TYPE_CHECKING:
    import torch

    from embodichain.lab.gym.utils.control_timing import ControlTiming
    from embodichain.lab.sim.objects.robot import Robot
    from embodichain.lab.sim.sim_manager import SimulationManager
    from embodichain.policy_registry import PolicySpec

__all__ = [
    "JointOrderBridge",
    "MotionPolicyAdapterController",
    "PolicyAction",
    "PolicyObservation",
    "PolicyStepResult",
    "RobotPolicyController",
]


@dataclass(frozen=True)
class PolicyObservation:
    """Normalized robot and sensor observation consumed by a controller."""

    qpos: np.ndarray | None = None
    qvel: np.ndarray | None = None
    root_pose: np.ndarray | None = None
    root_velocity: np.ndarray | None = None
    joint_names: tuple[str, ...] = ()
    sensors: Mapping[str, Any] = field(default_factory=dict)
    raw_obs: Any | None = None
    command: Any | None = None
    step_index: int = 0
    sim_time: float = 0.0


@dataclass(frozen=True)
class PolicyAction:
    """Normalized robot joint action emitted by a controller."""

    joint_names: tuple[str, ...] = ()
    position: np.ndarray | None = None
    velocity: np.ndarray | None = None
    effort: np.ndarray | None = None
    raw_action: Any | None = None


@dataclass(frozen=True)
class PolicyStepResult:
    """One control-step outcome returned by :meth:`RobotPolicyController.step`."""

    action: PolicyAction | None
    terminated: bool = False
    termination_reason: str | None = None
    metrics: Mapping[str, float] = field(default_factory=dict)


@runtime_checkable
class RobotPolicyController(Protocol):
    """Application-facing facade to attach and run any policy on a Robot."""

    @property
    def policy_id(self) -> str:
        """Exact policy identifier."""

    @property
    def policy_spec(self) -> PolicySpec:
        """Metadata specification of this policy."""

    @property
    def control_timing(self) -> ControlTiming:
        """Resolved physics/control cadence."""

    def bind(
        self,
        robot: Robot,
        *,
        sim: SimulationManager | None = None,
        env: Any | None = None,
    ) -> None:
        """Bind to a live Robot and validate joint order and cadence."""

    def reset(self, *, command: Any | None = None) -> None:
        """Reset internal policy state and optional initial command."""

    def set_command(self, command: Any) -> None:
        """Update the active interactive command."""

    def act(self, obs: PolicyObservation | None = None) -> PolicyAction:
        """Compute one action from an explicit observation or bound Robot state."""

    def apply(self, action: PolicyAction) -> None:
        """Apply one action to the bound Robot or Environment."""

    def step(self, obs: PolicyObservation | None = None) -> PolicyStepResult:
        """Compute and apply one control step and report termination/metrics."""

    def metrics(self) -> dict[str, float]:
        """Return latest policy metrics."""

    def close(self) -> None:
        """Release model weights and temporary resources."""


class JointOrderBridge:
    """Map between policy-ordered joint names and simulator robot joint indices."""

    def __init__(
        self,
        robot_joint_names: Sequence[str],
        policy_joint_names: Sequence[str],
    ) -> None:
        robot_names = tuple(robot_joint_names)
        policy_names = tuple(policy_joint_names)
        if len(set(robot_names)) != len(robot_names):
            raise ValueError("Robot joint names must be unique.")
        if len(set(policy_names)) != len(policy_names):
            raise ValueError("Policy joint names must be unique.")
        name_to_idx = {name: idx for idx, name in enumerate(robot_names)}
        missing = [name for name in policy_names if name not in name_to_idx]
        if missing:
            raise ValueError(
                f"Robot is missing required policy joints: {missing}. "
                f"Robot joints: {list(robot_names)}."
            )
        self.robot_joint_names = robot_names
        self.policy_joint_names = policy_names
        self.policy_to_robot = np.asarray(
            [name_to_idx[name] for name in policy_names], dtype=np.intp
        )
        self.robot_joint_ids = tuple(int(i) for i in self.policy_to_robot)

    def to_policy(self, robot_values: np.ndarray) -> np.ndarray:
        """Extract policy-ordered values from a robot-ordered joint vector."""
        arr = np.asarray(robot_values, dtype=np.float32)
        return arr[..., self.policy_to_robot]

    def to_robot(
        self, policy_values: np.ndarray, *, base: np.ndarray | None = None
    ) -> np.ndarray:
        """Scatter policy-ordered values into a robot-ordered joint vector."""
        arr = np.asarray(policy_values, dtype=np.float32)
        if base is None:
            out = np.zeros(len(self.robot_joint_names), dtype=np.float32)
        else:
            out = np.asarray(base, dtype=np.float32).copy()
        out[..., self.policy_to_robot] = arr
        return out


def _pose_7d_to_matrix(pose_7d: np.ndarray) -> np.ndarray:
    """Convert ``(x, y, z, qx, qy, qz, qw)`` pose to a 4x4 world matrix."""
    arr = np.asarray(pose_7d, dtype=np.float64).reshape(-1)
    if arr.shape != (7,):
        raise ValueError(f"Expected 7D pose (xyz + xyzw), got shape {arr.shape}.")
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = Rotation.from_quat(arr[3:7]).as_matrix().astype(np.float32)
    mat[:3, 3] = arr[:3].astype(np.float32)
    return mat


def _read_robot_state_for_frame(
    robot: Any, env_index: int = 0
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read joint positions/velocities and world root pose/velocity from Robot."""
    joint_names = tuple(robot.joint_names)
    qpos_t = robot.get_qpos()
    qvel_t = robot.get_qvel()
    qpos = (
        qpos_t[env_index].detach().cpu().numpy().astype(np.float32)
        if hasattr(qpos_t, "detach")
        else np.asarray(qpos_t, dtype=np.float32).reshape(-1)
    )
    qvel = (
        qvel_t[env_index].detach().cpu().numpy().astype(np.float32)
        if hasattr(qvel_t, "detach")
        else np.asarray(qvel_t, dtype=np.float32).reshape(-1)
    )
    body_data = getattr(robot, "body_data", None)
    if body_data is not None and hasattr(body_data, "root_pose"):
        rp = body_data.root_pose
        root_pose_7 = (
            rp[env_index].detach().cpu().numpy()
            if hasattr(rp, "detach")
            else np.asarray(rp)
        )
        root_pose = (
            root_pose_7.astype(np.float32)
            if root_pose_7.shape == (4, 4)
            else _pose_7d_to_matrix(root_pose_7)
        )
        lin = body_data.root_lin_vel
        ang = body_data.root_ang_vel
        lin_np = (
            lin[env_index].detach().cpu().numpy().astype(np.float32)
            if hasattr(lin, "detach")
            else np.asarray(lin, dtype=np.float32).reshape(3)
        )
        ang_np = (
            ang[env_index].detach().cpu().numpy().astype(np.float32)
            if hasattr(ang, "detach")
            else np.asarray(ang, dtype=np.float32).reshape(3)
        )
        root_vel = np.concatenate((lin_np, ang_np), dtype=np.float32)
    else:
        root_pose = np.eye(4, dtype=np.float32)
        root_vel = np.zeros(6, dtype=np.float32)
    return joint_names, qpos, qvel, root_pose, root_vel


def _resolve_dexsim_scene(sim: Any | None) -> Any | None:
    """Resolve the finalized DexSim ``Scene`` from a ``SimulationManager``."""
    if sim is None:
        return None
    direct = getattr(sim, "scene", None)
    if direct is not None:
        return direct
    spawn_scene = getattr(sim, "_spawn_scene", None)
    builder = getattr(spawn_scene, "builder", None)
    return getattr(builder, "result", None)


class MotionPolicyAdapterController:
    """Thin EmbodiChain Robot facade wrapping any ``dexsim.kit.motion_policy`` adapter.

    This bridges the shared ControlHub / MotionPolicyEvaluator adapter contract
    directly onto an EmbodiChain :class:`Robot` inside a user's
    :class:`SimulationManager` loop without duplicating observation or action math.
    """

    def __init__(
        self,
        *,
        policy_spec: PolicySpec,
        control_timing: ControlTiming,
        adapter: Any,
        command_key: str = "command",
        default_command: Sequence[float] | None = None,
    ) -> None:
        self._policy_spec = policy_spec
        self._control_timing = control_timing
        self._adapter = adapter
        self._command_key = command_key
        initial_cmd = (
            default_command
            if default_command is not None
            else policy_spec.interface.default_command
        )
        self._command: np.ndarray | None = (
            np.asarray(initial_cmd, dtype=np.float32)
            if initial_cmd is not None
            else None
        )
        self._controls: dict[str, Any] = (
            {command_key: self._command.copy()} if self._command is not None else {}
        )
        self._robot: Any | None = None
        self._sim: Any | None = None
        self._env: Any | None = None
        self._step_index = 0
        self._last_termination: str | None = None
        self._closed = False

    @property
    def policy_id(self) -> str:
        return self._policy_spec.policy_id

    @property
    def policy_spec(self) -> PolicySpec:
        return self._policy_spec

    @property
    def control_timing(self) -> ControlTiming:
        return self._control_timing

    @property
    def adapter(self) -> Any:
        """Return the underlying ``dexsim.kit.motion_policy`` adapter."""
        return self._adapter

    def bind(
        self,
        robot: Robot,
        *,
        sim: SimulationManager | None = None,
        env: Any | None = None,
    ) -> None:
        """Validate live robot joints, timing, and scene invariants via adapter hooks."""
        from dexsim.kit.motion_policy import PolicyContext, RobotDescription

        if sim is not None:
            sim_dt = getattr(getattr(sim, "cfg", None), "physics_dt", None)
            if sim_dt is not None and not math.isclose(
                float(sim_dt),
                self._control_timing.physics_dt,
                rel_tol=1e-4,
                abs_tol=1e-6,
            ):
                raise ValueError(
                    f"Simulation physics_dt={sim_dt} does not match policy "
                    f"{self.policy_id!r} physics_dt={self._control_timing.physics_dt}."
                )
        joint_names = tuple(robot.joint_names)
        link_names = tuple(getattr(robot, "link_names", ()))
        root_name = link_names[0] if link_names else getattr(robot, "uid", "robot")
        robot_desc = RobotDescription(
            joint_names=joint_names,
            link_names=link_names,
            root_name=root_name,
            path=getattr(robot, "uid", "robot"),
        )
        context = PolicyContext(
            robot=robot_desc,
            physics_dt=self._control_timing.physics_dt,
            sim_steps_per_control=self._control_timing.sim_steps_per_control,
            policy_dt=self._control_timing.step_dt,
        )
        self._adapter.setup(context)
        adapter_bind = getattr(self._adapter, "bind", None)
        if callable(adapter_bind):
            adapter_bind(_resolve_dexsim_scene(sim))
        self._robot = robot
        self._sim = sim
        self._env = env
        self._step_index = 0
        self._last_termination = None

    def set_command(self, command: Any) -> None:
        """Update the active command passed through ``EvaluationFrame.controls``."""
        if isinstance(command, Mapping):
            self._controls = dict(command)
            if self._command_key in self._controls:
                self._command = np.asarray(
                    self._controls[self._command_key], dtype=np.float32
                )
        else:
            arr = np.asarray(command, dtype=np.float32)
            bounds = self._policy_spec.interface.command_bounds
            if bounds is not None and arr.shape == (len(bounds[0]),):
                arr = np.clip(
                    arr,
                    np.asarray(bounds[0], dtype=np.float32),
                    np.asarray(bounds[1], dtype=np.float32),
                )
            self._command = arr
            self._controls[self._command_key] = arr.copy()

    def _make_frame(self, obs: PolicyObservation | None = None) -> Any:
        from dexsim.kit.motion_policy import EvaluationFrame, RobotState

        if obs is not None and obs.qpos is not None:
            joint_names = obs.joint_names or (
                tuple(self._robot.joint_names) if self._robot is not None else ()
            )
            qpos = np.asarray(obs.qpos, dtype=np.float32)
            qvel = (
                np.asarray(obs.qvel, dtype=np.float32)
                if obs.qvel is not None
                else np.zeros_like(qpos)
            )
            root_pose = (
                np.asarray(obs.root_pose, dtype=np.float32)
                if obs.root_pose is not None
                else np.eye(4, dtype=np.float32)
            )
            if root_pose.shape == (7,):
                root_pose = _pose_7d_to_matrix(root_pose)
            root_vel = (
                np.asarray(obs.root_velocity, dtype=np.float32)
                if obs.root_velocity is not None
                else np.zeros(6, dtype=np.float32)
            )
        else:
            if self._robot is None:
                raise RuntimeError(
                    f"Controller for {self.policy_id!r} must be bound to a Robot before use."
                )
            joint_names, qpos, qvel, root_pose, root_vel = _read_robot_state_for_frame(
                self._robot
            )
        robot_state = RobotState(
            joint_names=joint_names,
            qpos=qpos,
            qvel=qvel,
            target_qpos=qpos,
            target_qvel=qvel,
            joint_effort=np.zeros_like(qpos),
            root_name="base",
            root_pose=root_pose,
            root_velocity=root_vel,
            link_names=(),
            link_poses=np.zeros((0, 4, 4), dtype=np.float32),
            link_velocities=np.zeros((0, 6), dtype=np.float32),
        )
        controls = dict(self._controls)
        if obs is not None and obs.command is not None:
            controls[self._command_key] = obs.command
        sim_step = self._step_index * self._control_timing.sim_steps_per_control
        return EvaluationFrame(
            control_step=self._step_index,
            policy_time=self._step_index * self._control_timing.step_dt,
            simulation_step=sim_step,
            simulation_time=sim_step * self._control_timing.physics_dt,
            robot_state=robot_state,
            observation=obs.raw_obs if obs is not None else None,
            task_state={},
            controls=controls,
        )

    def reset(self, *, command: Any | None = None) -> None:
        """Reset adapter history and optional initial command."""
        if command is not None:
            self.set_command(command)
        self._step_index = 0
        self._last_termination = None
        frame = self._make_frame()
        self._adapter.reset(frame)

    def _infer_output(
        self, obs: PolicyObservation | None = None
    ) -> tuple[PolicyAction, str | None]:
        frame = self._make_frame(obs)
        output = self._adapter.infer(frame)
        self._step_index += 1
        self._last_termination = output.termination_reason
        cmd = output.action
        if cmd is None:
            return PolicyAction(raw_action=None), output.termination_reason
        if hasattr(cmd, "joint_names"):
            return (
                PolicyAction(
                    joint_names=tuple(cmd.joint_names),
                    position=(
                        None
                        if cmd.position is None
                        else np.asarray(cmd.position, dtype=np.float32)
                    ),
                    velocity=(
                        None
                        if cmd.velocity is None
                        else np.asarray(cmd.velocity, dtype=np.float32)
                    ),
                    effort=(
                        None
                        if cmd.effort is None
                        else np.asarray(cmd.effort, dtype=np.float32)
                    ),
                    raw_action=cmd,
                ),
                output.termination_reason,
            )
        return (
            PolicyAction(
                joint_names=(
                    tuple(self._robot.joint_names) if self._robot is not None else ()
                ),
                position=np.asarray(cmd, dtype=np.float32),
                raw_action=cmd,
            ),
            output.termination_reason,
        )

    def act(self, obs: PolicyObservation | None = None) -> PolicyAction:
        """Compute one action from the underlying adapter."""
        action, _ = self._infer_output(obs)
        return action

    def apply(self, action: PolicyAction) -> None:
        """Write joint targets from ``action`` onto the bound EmbodiChain Robot."""
        if self._robot is None:
            raise RuntimeError(
                f"Controller for {self.policy_id!r} must be bound to a Robot before apply()."
            )
        if (
            action.position is None
            and action.velocity is None
            and action.effort is None
        ):
            return
        import torch

        device = getattr(self._robot, "device", torch.device("cpu"))
        joint_ids: list[int] | None = None
        if action.joint_names:
            bridge = JointOrderBridge(self._robot.joint_names, action.joint_names)
            joint_ids = list(bridge.robot_joint_ids)
        if action.position is not None:
            tensor = torch.as_tensor(
                action.position, dtype=torch.float32, device=device
            ).unsqueeze(0)
            self._robot.set_qpos(tensor, joint_ids=joint_ids, target=True)
        if action.velocity is not None and hasattr(self._robot, "set_qvel"):
            tensor = torch.as_tensor(
                action.velocity, dtype=torch.float32, device=device
            ).unsqueeze(0)
            self._robot.set_qvel(tensor, joint_ids=joint_ids, target=True)
        if action.effort is not None and hasattr(self._robot, "set_qf"):
            tensor = torch.as_tensor(
                action.effort, dtype=torch.float32, device=device
            ).unsqueeze(0)
            self._robot.set_qf(tensor, joint_ids=joint_ids)

    def step(self, obs: PolicyObservation | None = None) -> PolicyStepResult:
        """Run one full infer + apply step and return structured result."""
        action, termination_reason = self._infer_output(obs)
        if (
            action.position is not None
            or action.velocity is not None
            or action.effort is not None
        ):
            self.apply(action)
        return PolicyStepResult(
            action=action,
            terminated=termination_reason is not None,
            termination_reason=termination_reason,
            metrics=self.metrics(),
        )

    def metrics(self) -> dict[str, float]:
        """Return latest adapter metrics."""
        if hasattr(self._adapter, "metrics"):
            return {k: float(v) for k, v in self._adapter.metrics().items()}
        return {}

    def close(self) -> None:
        """Close the underlying adapter once."""
        if self._closed:
            return
        self._closed = True
        if hasattr(self._adapter, "close"):
            self._adapter.close()
