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

"""EmbodiChain runtime adapter for backend-independent velocity tasks."""

from __future__ import annotations

import math
from dataclasses import MISSING, fields
from typing import Any, Callable, Sequence

import gymnasium as gym
import numpy as np
import torch

from embodichain.lab.gym.envs import EmbodiedEnv, EmbodiedEnvCfg
from embodichain.learning.rl.policy_evaluation.camera import PolicyViewerCameraCfg
from embodichain.lab.sim.types import EnvObs
from embodichain.utils.math import quat_apply, quat_apply_inverse

from .contracts._math import constant

__all__ = ["EmbodiChainVelocityEnv"]


def _site_velocity_b(
    link_pose: torch.Tensor,
    link_velocity: torch.Tensor,
    local_offset: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one link-attached site's linear and angular velocity."""
    world_offset = quat_apply(link_pose[:, 3:7], local_offset)
    linear_velocity_w = link_velocity[:, :3] + torch.cross(
        link_velocity[:, 3:], world_offset, dim=-1
    )
    return (
        quat_apply_inverse(link_pose[:, 3:7], linear_velocity_w),
        quat_apply_inverse(link_pose[:, 3:7], link_velocity[:, 3:]),
    )


def _select_single_command_axis(
    command: torch.Tensor,
    env_ids: torch.Tensor,
    axis: torch.Tensor,
) -> None:
    """Keep one planar command axis for each selected environment."""
    selected = command[env_ids]
    axis_mask = torch.nn.functional.one_hot(axis, num_classes=3).to(selected.dtype)
    command[env_ids] = selected * axis_mask


class EmbodiChainVelocityEnv(EmbodiedEnv):
    """Connect one pure Torch velocity task to EmbodiChain and DexSim state."""

    policy_viewer_camera_cfg: PolicyViewerCameraCfg | None = None
    velocity_task_config: Any = None
    state_type: type[Any]
    build_observations_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    compute_rewards_fn: Callable[..., Any]
    compute_termination_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    corrupt_actor_fn: Callable[..., torch.Tensor] | None = None
    foot_link_names: tuple[str, ...] = ()
    foot_offsets: tuple[tuple[float, float, float], ...] = ()
    illegal_contact_link_names: tuple[str, ...] = ()
    orientation_link_name: str | None = None
    imu_offset: tuple[float, float, float] | None = None
    explicit_pd_effort_control = False
    _default_action_clip: float | None = 1.0

    def __init__(self, cfg: EmbodiedEnvCfg | None = None, **kwargs) -> None:
        rewards = (
            self.velocity_task_config.data.get("rewards", {})
            if self.velocity_task_config is not None
            else {}
        )
        self._state_fields = frozenset(
            field.name
            for field in fields(self.state_type)
            if not (
                field.name == "self_collision_count"
                and field.default is None
                and "self_collisions" not in rewards
            )
        )
        cfg = EmbodiedEnvCfg() if cfg is None else cfg
        if cfg.robot is not MISSING and self.velocity_task_config is not None:
            term_cfg = (
                cfg.actions.get("joint_position")
                if isinstance(cfg.actions, dict)
                else getattr(cfg.actions, "joint_position", None)
            )
            if term_cfg is not None:
                mapping = {
                    "joint_names": self.velocity_task_config.joint_names,
                    "preserve_order": True,
                    "offset": self.velocity_task_config.default_joint_position,
                    "scale": self.velocity_task_config.action_scale,
                    "clip": self._default_action_clip,
                }
                for name, value in mapping.items():
                    term_cfg.params.setdefault(name, value)
            if self.explicit_pd_effort_control:
                cfg.robot.joint_drive_props.target_mode = "none"
                cfg.robot.joint_drive_props.stiffness = 0.0
                cfg.robot.joint_drive_props.damping = 0.0
        super().__init__(cfg, **kwargs)

    def get_policy_viewer_target_pose(self) -> np.ndarray:
        """Return the first robot's world root pose for native Viewer tracking.

        Returns:
            A copied seven-element array containing XYZ position and XYZW
            orientation. The native policy Viewer requires a single environment.
        """
        return self.robot.body_data.root_pose[0].detach().cpu().numpy().copy()

    def _init_sim_state(self, **kwargs) -> None:
        config = self.velocity_task_config
        if config is None:
            raise RuntimeError("A velocity task configuration is required.")
        missing_joints = [
            name for name in config.joint_names if name not in self.robot.joint_names
        ]
        missing_links = [
            name
            for name in (*self.foot_link_names, *self.illegal_contact_link_names)
            if name not in self.robot.link_names
        ]
        if missing_joints or missing_links:
            raise RuntimeError(
                f"Asset mapping failed; missing joints={missing_joints}, "
                f"missing links={missing_links}."
            )
        if not math.isclose(self.physics_dt, config.physics_dt, abs_tol=1.0e-9):
            raise RuntimeError(
                f"Task physics_dt={config.physics_dt} differs from "
                f"environment physics_dt={self.physics_dt}."
            )
        if not math.isclose(self.step_dt, config.control_dt, abs_tol=1.0e-9):
            raise RuntimeError(
                f"Task control_dt={config.control_dt} differs from "
                f"environment control_dt={self.step_dt}."
            )

        super()._init_sim_state(**kwargs)
        self.add_detached_uids_for_reset([self.robot.uid])
        self._initialize_policy_joint_ids()
        self.foot_link_ids = torch.tensor(
            [self.robot.link_names.index(name) for name in self.foot_link_names],
            dtype=torch.long,
            device=self.device,
        )
        orientation_name = self.orientation_link_name or self.robot.link_names[0]
        self.orientation_link_id = self.robot.link_names.index(orientation_name)
        self._imu_offset = (
            None
            if self.imu_offset is None
            else torch.tensor(
                self.imu_offset,
                dtype=torch.float32,
                device=self.device,
            ).expand(self.num_envs, -1)
        )
        self._foot_offsets = torch.tensor(
            self.foot_offsets,
            dtype=torch.float32,
            device=self.device,
        )
        self._initialize_contact_histories()
        self._locomotion_generator = self.get_generator("locomotion.commands_and_noise")
        action_shape = (self.num_envs, config.action_dim)
        foot_shape = (self.num_envs, len(self.foot_link_names))
        self.command = torch.zeros((self.num_envs, 3), device=self.device)
        self.reward_command = torch.zeros_like(self.command)
        self._heading_target = torch.zeros(self.num_envs, device=self.device)
        self._gait_frequency = torch.zeros(self.num_envs, device=self.device)
        self._gait_process = torch.zeros(self.num_envs, device=self.device)
        self._heading_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._standing_env = torch.zeros_like(self._heading_env)
        self._forward_env = torch.zeros_like(self._heading_env)
        self._command_steps_remaining = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._command_steps_until_check = 0
        self._bind_locomotion_action_state()
        bias = config.data.get("events", {}).get("encoder_bias")
        if bias is not None:
            minimum, maximum = bias["params"]["bias_range"]
            self.encoder_bias.uniform_(
                float(minimum),
                float(maximum),
                generator=self.get_generator("locomotion.encoder_bias"),
            )
        self._episode_step = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._previous_joint_velocity = torch.zeros(action_shape, device=self.device)
        self._joint_acceleration = torch.zeros_like(self._previous_joint_velocity)
        self._previous_root_velocity_w = torch.zeros(
            (self.num_envs, 6), device=self.device
        )
        self._root_acceleration_w = torch.zeros_like(self._previous_root_velocity_w)
        self._filtered_base_lin_vel_b = torch.zeros(
            (self.num_envs, 3), device=self.device
        )
        self._filtered_base_ang_vel_b = torch.zeros_like(self._filtered_base_lin_vel_b)
        self._foot_peak_height = torch.zeros(foot_shape, device=self.device)
        self._foot_swing_height_cost = torch.zeros(
            self.num_envs, len(self.foot_link_names), device=self.device
        )
        self._global_control_step = 0
        self._state_cache: Any | None = None
        self._reward_cache: Any | None = None
        self._last_termination = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        env_ids = torch.arange(self.num_envs, device=self.device)
        self._resample_commands(env_ids)
        self._update_heading_commands()
        self.reward_command.copy_(self.command)
        self.single_action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(config.action_dim,),
            dtype=np.float32,
        )

    def _initialize_contact_histories(self) -> None:
        """Register the generic task's substep force and contact-time histories."""
        config = self.velocity_task_config
        sensor = self.get_sensor("locomotion_contacts")
        self._foot_contacts = sensor.create_history(
            "feet",
            sensor.get_actor_ids(self.robot.uid, self.foot_link_names),
            counterpart_ids=sensor.get_actor_ids("default_plane"),
            # These flat scenes have only one static contact surface. The query
            # can omit static counterpart identities, represented by -1.
            include_unknown_counterpart=True,
        )
        self._illegal_contacts = sensor.create_history(
            "illegal",
            sensor.get_actor_ids(self.robot.uid, self.illegal_contact_link_names),
        )
        if "self_collision_count" in self._state_fields:
            robot_ids = sensor.get_actor_ids(self.robot.uid, self.robot.link_names)
            self._self_contacts = sensor.create_history(
                "self",
                robot_ids,
                counterpart_ids=robot_ids,
                force_threshold=float(
                    config.data.get("rewards", {})
                    .get("self_collisions", {})
                    .get("params", {})
                    .get("force_threshold", 0.0)
                ),
            )

    def _bind_locomotion_action_state(self) -> None:
        """Bind task state to the default-position action term buffers.

        Older custom deployments identify this compatible term by the stable
        ``joint_position`` name without declaring a contract. Keep that
        name-based path when its state interface is present, then fall back to
        the versioned contract for migrated configurations.
        """
        contract_id = "joint_position.default_offset@1"
        required_state = ("raw_actions", "previous_raw_actions", "position_bias")

        action_term = None
        get_term = getattr(self.action_manager, "get_term", None)
        if callable(get_term):
            try:
                named_term = get_term("joint_position")
            except KeyError:
                named_term = None
            if named_term is not None:
                resolved_contract = getattr(named_term, "contract_id", None)
                resolve_contract = getattr(named_term, "resolved_contract_id", None)
                if callable(resolve_contract):
                    resolved_contract = resolve_contract()
                if resolved_contract in {None, contract_id} and all(
                    hasattr(named_term, attribute) for attribute in required_state
                ):
                    action_term = named_term

        if action_term is None:
            action_term = self.action_manager.get_term_by_contract(contract_id)
        missing_state = [
            attribute
            for attribute in required_state
            if not hasattr(action_term, attribute)
        ]
        if missing_state:
            raise TypeError(
                f"Locomotion action term must expose {required_state}; "
                f"missing {missing_state}."
            )
        self._locomotion_action_term = action_term
        self.locomotion_action = action_term.raw_actions
        self.last_locomotion_action = action_term.previous_raw_actions
        self.encoder_bias = action_term.position_bias

    def velocity_command_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return configured planar and yaw command bounds in SI units."""
        ranges = self.velocity_task_config.data["commands"]["twist"]["ranges"]
        values = np.asarray(
            [ranges["lin_vel_x"], ranges["lin_vel_y"], ranges["ang_vel_z"]],
            dtype=np.float32,
        )
        return values[:, 0], values[:, 1]

    def set_velocity_command(
        self, command: Sequence[float], *, gait_frequency: float | None = None
    ) -> None:
        """Hold one velocity command until reset or the next explicit command.

        Zero velocity defaults to static standing. For a phase-conditioned task,
        an explicit positive ``gait_frequency`` requests stepping in place.
        Moving commands preserve each active gait frequency; stopped rows resume
        at the midpoint of the configured range without resetting gait phase.

        Args:
            command: Target ``(vx, vy, yaw_rate)`` in m/s and rad/s.
            gait_frequency: Optional gait frequency in Hz. Positive values must
                lie in the task's gait range. Zero requires a zero velocity.

        Raises:
            ValueError: The command or gait frequency is invalid for this task.
        """
        values = np.asarray(tuple(command), dtype=np.float32)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("Velocity command must contain finite vx, vy, yaw_rate.")
        stopped = bool(np.linalg.norm(values) < 1.0e-5)
        frequency_range = self.velocity_task_config.data["commands"]["twist"].get(
            "gait_frequency_range"
        )
        frequency = None
        if gait_frequency is not None:
            frequency = float(gait_frequency)
            if frequency_range is None:
                raise ValueError("This task does not accept a gait frequency.")
            if not math.isfinite(frequency) or frequency < 0.0:
                raise ValueError("Gait frequency must be finite and nonnegative.")
            if frequency == 0.0 and not stopped:
                raise ValueError("A moving command requires a positive gait frequency.")
            if frequency > 0.0 and not (
                frequency_range[0] <= frequency <= frequency_range[1]
            ):
                raise ValueError("Gait frequency is outside the configured range.")

        self.command.copy_(torch.as_tensor(values, device=self.device).unsqueeze(0))
        self.reward_command.copy_(self.command)
        self._command_steps_remaining.fill_(torch.iinfo(torch.long).max)
        self._command_steps_until_check = torch.iinfo(torch.long).max
        self._heading_env.fill_(False)
        self._forward_env.fill_(False)
        static_standing = stopped and (frequency is None or frequency == 0.0)
        self._standing_env.fill_(static_standing)
        if frequency_range is not None:
            if static_standing:
                self._gait_frequency.zero_()
                self._gait_process.zero_()
            elif frequency is not None:
                self._gait_frequency.fill_(frequency)
            else:
                midpoint = 0.5 * (frequency_range[0] + frequency_range[1])
                self._gait_frequency.copy_(
                    torch.where(
                        self._gait_frequency > 0.0,
                        self._gait_frequency,
                        midpoint,
                    )
                )
        self._invalidate_task_cache()

    def _active_command_ranges(self) -> torch.Tensor:
        command = self.velocity_task_config.data["commands"]["twist"]
        ranges = command["ranges"]
        active = (
            tuple(ranges["lin_vel_x"]),
            tuple(ranges["lin_vel_y"]),
            tuple(ranges["ang_vel_z"]),
        )
        curriculum = self.velocity_task_config.data.get("curriculum", {})
        stages = (
            curriculum.get("command_vel", {})
            .get("params", {})
            .get("velocity_stages", ())
        )
        for stage in sorted(stages, key=lambda item: int(item["step"])):
            if self._global_control_step < int(stage["step"]):
                break
            active = tuple(
                tuple(stage.get(name, ranges[name]))
                for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z")
            )
        key = (active, self.device)
        cached = getattr(self, "_command_ranges_cache", None)
        if cached is None or cached[0] != key:
            cached = (
                key,
                torch.tensor(active, dtype=torch.float32, device=self.device),
            )
            self._command_ranges_cache = cached
        return cached[1]

    def _active_single_axis_fraction(self) -> float:
        command = self.velocity_task_config.data["commands"]["twist"]
        fraction = float(command.get("rel_single_axis_envs", 0.0))
        curriculum = self.velocity_task_config.data.get("curriculum", {})
        stages = (
            curriculum.get("single_axis", {})
            .get("params", {})
            .get("fraction_stages", ())
        )
        for stage in sorted(stages, key=lambda item: int(item["step"])):
            if self._global_control_step < int(stage["step"]):
                break
            fraction = float(stage["fraction"])
        return fraction

    def _resample_commands(self, env_ids: torch.Tensor) -> None:
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        count = int(env_ids.numel())
        if count == 0:
            return
        ranges = self._active_command_ranges()
        random = torch.rand(
            (count, 3), device=self.device, generator=self._locomotion_generator
        )
        self.command[env_ids] = ranges[:, 0] + random * (ranges[:, 1] - ranges[:, 0])
        command = self.velocity_task_config.data["commands"]["twist"]
        single_axis_fraction = self._active_single_axis_fraction()
        if single_axis_fraction > 0.0:
            single_axis_mask = (
                torch.rand(
                    count, device=self.device, generator=self._locomotion_generator
                )
                <= single_axis_fraction
            )
            single_axis_ids = env_ids[single_axis_mask]
            if single_axis_ids.numel() > 0:
                single_axis = torch.randint(
                    0,
                    3,
                    (single_axis_ids.numel(),),
                    device=self.device,
                    generator=self._locomotion_generator,
                )
                _select_single_command_axis(self.command, single_axis_ids, single_axis)
        minimum, maximum = command["resampling_time_range"]
        seconds = torch.empty(count, device=self.device).uniform_(
            float(minimum),
            float(maximum),
            generator=self._locomotion_generator,
        )
        self._command_steps_remaining[env_ids] = (
            torch.ceil(seconds / self.step_dt).to(torch.long).clamp_min(1)
        )
        # Partial reset may shorten the earliest deadline. The one-step slack
        # keeps the host bound conservative under float32 interval rounding.
        self._command_steps_until_check = min(
            self._command_steps_until_check,
            max(1, math.floor(float(minimum) / self.step_dt) - 1),
        )
        heading_range = command["ranges"].get("heading")
        if bool(command.get("heading_command")) and heading_range is not None:
            self._heading_target[env_ids] = torch.empty(
                count, device=self.device
            ).uniform_(
                float(heading_range[0]),
                float(heading_range[1]),
                generator=self._locomotion_generator,
            )
            self._heading_env[env_ids] = torch.rand(
                count, device=self.device, generator=self._locomotion_generator
            ) <= float(command.get("rel_heading_envs", 0.0))
        else:
            self._heading_env.index_fill_(0, env_ids, False)
        self._standing_env[env_ids] = torch.rand(
            count, device=self.device, generator=self._locomotion_generator
        ) <= float(command.get("rel_standing_envs", 0.0))
        gait_frequency_range = command.get("gait_frequency_range")
        if gait_frequency_range is None:
            self._gait_frequency.index_fill_(0, env_ids, 0.0)
        else:
            frequency = torch.empty(count, device=self.device).uniform_(
                float(gait_frequency_range[0]),
                float(gait_frequency_range[1]),
                generator=self._locomotion_generator,
            )
            frequency.masked_fill_(self._standing_env[env_ids], 0.0)
            self._gait_frequency[env_ids] = frequency
        forward_fraction = float(command.get("rel_forward_envs", 0.0))
        if forward_fraction > 0.0:
            self._forward_env[env_ids] = (
                torch.rand(
                    count, device=self.device, generator=self._locomotion_generator
                )
                <= forward_fraction
            )
            forward = self._forward_env[env_ids]
            selected_command = self.command[env_ids]
            selected_command[:, 0].copy_(
                torch.where(
                    forward,
                    selected_command[:, 0].abs().clamp_min(0.3),
                    selected_command[:, 0],
                )
            )
            selected_command[:, 1:].masked_fill_(forward.unsqueeze(-1), 0.0)
            self.command[env_ids] = selected_command
        else:
            self._forward_env.index_fill_(0, env_ids, False)

    def _advance_command_timer(self) -> None:
        """Advance GPU timers without selecting rows before any can be due."""
        self._command_steps_remaining.sub_(1)
        self._command_steps_until_check -= 1
        if self._command_steps_until_check > 0:
            return
        resample_ids = (
            (self._command_steps_remaining <= 0).nonzero(as_tuple=False).squeeze(-1)
        )
        self._resample_commands(resample_ids)
        self._command_steps_until_check = int(
            self._command_steps_remaining.min().item()
        )

    def _update_heading_commands(self) -> None:
        command = self.velocity_task_config.data["commands"]["twist"]
        pose = getattr(self, "_step_root_pose", None)
        if pose is None:
            pose = self.robot.body_data.root_pose
        ranges = self._active_command_ranges()
        gain = float(command.get("heading_control_stiffness", 0.0))
        if (
            self.command.is_cuda
            and not torch.is_grad_enabled()
            and not self.command.requires_grad
            and isinstance(ranges, torch.Tensor)
            and self.command.dtype
            == pose.dtype
            == self._heading_target.dtype
            == ranges.dtype
            and self.command.dtype == torch.float32
            and ranges.device == self.command.device
        ):
            update_fn = getattr(EmbodiChainVelocityEnv, "_warp_heading_fn", None)
            if update_fn is None:
                from embodichain.compute.trajectory._warp.heading import (
                    update_heading_commands as update_fn,
                )

                EmbodiChainVelocityEnv._warp_heading_fn = update_fn
            update_fn(
                self.command,
                pose,
                self._heading_target,
                self._heading_env,
                self._standing_env,
                ranges,
                gain,
            )
            return
        x, y, z, w = pose[:, 3:7].unbind(dim=-1)
        heading = torch.atan2(
            2.0 * (w * z + x * y),
            1.0 - 2.0 * (y.square() + z.square()),
        )
        error = self._heading_target - heading
        error = torch.atan2(torch.sin(error), torch.cos(error))
        yaw_range = ranges[2]
        yaw = (gain * error).clamp(min=yaw_range[0], max=yaw_range[1])
        self.command[:, 2].copy_(
            torch.where(self._heading_env, yaw, self.command[:, 2])
        )
        self.command.masked_fill_(self._standing_env.unsqueeze(-1), 0.0)

    def _update_sim_state(self, **kwargs) -> dict[str, torch.Tensor] | None:
        super()._update_sim_state(**kwargs)
        state = None
        if {
            "joint_acc",
            "root_acceleration_w",
            "reward_base_lin_vel_b",
            "reward_base_ang_vel_b",
        } & self._state_fields:
            state = self.robot.body_data.fetch_state()
        if "joint_acc" in self._state_fields:
            velocity = state["qvel"][:, self.policy_joint_ids]
            self._joint_acceleration.copy_(
                (velocity - self._previous_joint_velocity) / self.step_dt
            )
            self._previous_joint_velocity.copy_(velocity)
        if "root_acceleration_w" in self._state_fields:
            root_velocity_w = torch.cat(
                (state["root_lin_vel"], state["root_ang_vel"]),
                dim=-1,
            )
            self._root_acceleration_w.copy_(
                (root_velocity_w - self._previous_root_velocity_w) / self.step_dt
            )
            self._previous_root_velocity_w.copy_(root_velocity_w)
        if {"reward_base_lin_vel_b", "reward_base_ang_vel_b"} & self._state_fields:
            root_quaternion = state["root_pose"][:, 3:7]
            base_lin_vel_b = quat_apply_inverse(root_quaternion, state["root_lin_vel"])
            base_ang_vel_b = quat_apply_inverse(root_quaternion, state["root_ang_vel"])
            filter_weight = float(
                self.velocity_task_config.data.get("velocity_filter_weight", 1.0)
            )
            self._filtered_base_lin_vel_b.lerp_(base_lin_vel_b, filter_weight)
            self._filtered_base_ang_vel_b.lerp_(base_ang_vel_b, filter_weight)
        if "foot_swing_height_cost" in self._state_fields:
            self._update_foot_swing_height()
        self._episode_step += 1
        self._global_control_step += 1
        self._gait_process.add_(self.step_dt * self._gait_frequency).remainder_(1.0)
        self.reward_command.copy_(self.command)
        self._advance_command_timer()
        self._step_root_pose = state["root_pose"] if state is not None else None
        try:
            self._update_heading_commands()
        finally:
            self._step_root_pose = None
        self._invalidate_task_cache()
        self._step_robot_state = state
        return state

    def _initialize_episode(
        self,
        env_ids: Sequence[int] | None = None,
        **kwargs,
    ) -> None:
        super()._initialize_episode(env_ids=env_ids, **kwargs)
        ids = (
            torch.arange(self.num_envs, device=self.device)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        )
        count = int(ids.numel())
        if count == 0:
            return
        data = self.velocity_task_config.data
        root = data["robot"]
        pose_range = data["events"]["reset_base"]["params"]["pose_range"]
        pose = torch.zeros((count, 7), dtype=torch.float32, device=self.device)
        pose[:, 0].uniform_(
            *map(float, pose_range["x"]), generator=self._locomotion_generator
        )
        pose[:, 1].uniform_(
            *map(float, pose_range["y"]), generator=self._locomotion_generator
        )
        root_height = float(
            root["root_height"] if "root_height" in root else root["root_position"][2]
        )
        pose[:, 2].uniform_(
            root_height + float(pose_range["z"][0]),
            root_height + float(pose_range["z"][1]),
            generator=self._locomotion_generator,
        )
        yaw = torch.empty(count, device=self.device).uniform_(
            *map(float, pose_range["yaw"]), generator=self._locomotion_generator
        )
        pose[:, 6] = torch.cos(0.5 * yaw)
        pose[:, 5] = torch.sin(0.5 * yaw)
        joint_position = constant(
            self.velocity_task_config.default_joint_position, pose
        ).expand(count, -1)
        self._write_episode_initial_state(ids, pose, joint_position)
        self._episode_step.index_fill_(0, ids, 0)
        self._previous_joint_velocity.index_fill_(0, ids, 0.0)
        self._joint_acceleration.index_fill_(0, ids, 0.0)
        self._previous_root_velocity_w.index_fill_(0, ids, 0.0)
        self._root_acceleration_w.index_fill_(0, ids, 0.0)
        self._filtered_base_lin_vel_b.index_fill_(0, ids, 0.0)
        self._filtered_base_ang_vel_b.index_fill_(0, ids, 0.0)
        self._foot_peak_height.index_fill_(0, ids, 0.0)
        self._foot_swing_height_cost.index_fill_(0, ids, 0.0)
        self._resample_commands(ids)
        self._update_heading_commands()
        self.reward_command[ids] = self.command[ids]
        self._invalidate_task_cache()

    def _initialize_policy_joint_ids(self) -> None:
        indices = tuple(
            self.robot.joint_names.index(name)
            for name in self.velocity_task_config.joint_names
        )
        # Keep the mapping versioned even if the caller creates the env in inference mode.
        with torch.inference_mode(False):
            self.policy_joint_ids = torch.tensor(
                indices, dtype=torch.long, device=self.device
            )
        self._policy_joint_ids_tensor = self.policy_joint_ids
        self._policy_joint_ids_version = self.policy_joint_ids._version
        self._policy_joint_ids_host = indices

    def _policy_joint_ids_for_write(self) -> tuple[int, ...] | torch.Tensor:
        """Reuse the host indices while the policy joint mapping is unchanged."""
        ids = self.policy_joint_ids
        if (
            ids is getattr(self, "_policy_joint_ids_tensor", None)
            and ids._version == self._policy_joint_ids_version
        ):
            return self._policy_joint_ids_host
        return ids

    def _write_episode_initial_state(
        self,
        env_ids: torch.Tensor,
        root_pose: torch.Tensor,
        joint_position: torch.Tensor,
    ) -> None:
        """Write the sampled default root and joint state."""
        self.robot.set_state(
            env_ids=env_ids,
            joint_ids=self._policy_joint_ids_for_write(),
            root_pose=root_pose,
            qpos=joint_position,
            target_qpos=joint_position,
            clear_dynamics=True,
        )

    def _invalidate_task_cache(self) -> None:
        self._state_cache = None
        self._reward_cache = None
        self._step_robot_state = None

    def _orbital_angular_momentum(
        self,
        link_position: torch.Tensor,
        link_linear_velocity: torch.Tensor,
    ) -> torch.Tensor:
        masses = self.robot.default_link_masses.to(self.device)
        total_mass = masses.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
        center = (link_position * masses.unsqueeze(-1)).sum(dim=1) / total_mass
        center_velocity = (link_linear_velocity * masses.unsqueeze(-1)).sum(
            dim=1
        ) / total_mass
        relative_position = link_position - center.unsqueeze(1)
        linear_momentum = masses.unsqueeze(-1) * (
            link_linear_velocity - center_velocity.unsqueeze(1)
        )
        return torch.cross(relative_position, linear_momentum, dim=-1).sum(dim=1)

    def _update_foot_swing_height(self) -> None:
        """Advance task-specific swing-height state once per control step."""
        pose = self.robot.body_data.body_link_pose[:, self.foot_link_ids]
        offset = self._foot_offsets.unsqueeze(0).expand(self.num_envs, -1, -1)
        foot_position = pose[:, :, :3] + quat_apply(pose[:, :, 3:7], offset)
        foot_contact = self._foot_contacts.found
        first_foot_contact = self._foot_contacts.first_contact.to(foot_position.dtype)
        self._foot_peak_height.copy_(
            torch.where(
                ~foot_contact,
                torch.maximum(self._foot_peak_height, foot_position[:, :, 2]),
                self._foot_peak_height,
            )
        )
        target_height = float(
            self.velocity_task_config.data.get("rewards", {})
            .get("foot_swing_height", {})
            .get("params", {})
            .get("target_height", 1.0)
        )
        self._foot_swing_height_cost.copy_(
            torch.square(self._foot_peak_height / target_height - 1.0)
            * first_foot_contact
        )
        self._foot_peak_height.copy_(
            torch.where(
                first_foot_contact.bool(),
                torch.zeros_like(self._foot_peak_height),
                self._foot_peak_height,
            )
        )

    def _gravity_vector(self, reference: torch.Tensor) -> torch.Tensor:
        gravity_w = getattr(self, "_cached_gravity_w", None)
        if (
            gravity_w is None
            or gravity_w.shape != reference.shape
            or gravity_w.device != reference.device
            or gravity_w.dtype != reference.dtype
        ):
            with torch.inference_mode(False):
                gravity_w = torch.zeros_like(reference)
                gravity_w[:, 2] = -1.0
            self._cached_gravity_w = gravity_w
        return gravity_w

    def _soft_joint_limits(self) -> tuple[torch.Tensor, torch.Tensor]:
        all_limits = self.robot.body_data.qpos_limits
        key = (
            id(all_limits),
            all_limits._version,
            self.policy_joint_ids._version,
        )
        cached = getattr(self, "_cached_soft_joint_limits", None)
        if cached is None or cached[0] != key:
            limits = all_limits[0, self.policy_joint_ids]
            limit_factor = float(
                self.velocity_task_config.data["robot"].get(
                    "soft_joint_position_limit_factor", 1.0
                )
            )
            midpoint = limits.mean(dim=-1)
            half_range = 0.5 * (limits[:, 1] - limits[:, 0]) * limit_factor
            with torch.inference_mode(False):
                lower = (midpoint - half_range).unsqueeze(0).clone()
                upper = (midpoint + half_range).unsqueeze(0).clone()
            cached = (key, lower, upper)
            self._cached_soft_joint_limits = cached
        return cached[1], cached[2]

    def _common_state(self) -> dict[str, torch.Tensor]:
        state = getattr(self, "_step_robot_state", None)
        if state is None:
            state = self.robot.body_data.fetch_state()
        else:
            self._step_robot_state = None
        root_pose = state["root_pose"]
        root_quaternion = root_pose[:, 3:7]
        root_lin_vel_w = state["root_lin_vel"]
        root_ang_vel_w = state["root_ang_vel"]
        gravity_w = self._gravity_vector(root_lin_vel_w)
        link_state = {}
        if (
            self._imu_offset is not None
            or {
                "foot_pos_w",
                "foot_quat_w",
                "foot_height",
                "foot_vel_w",
                "reward_body_ang_vel_w",
                "orientation_projected_gravity_b",
                "angular_momentum_w",
            }
            & self._state_fields
        ):
            link_pose = self.robot.body_data.body_link_pose
            link_velocity = self.robot.body_data.body_link_vel
            selected_pose = link_pose[:, self.foot_link_ids]
            selected_velocity = link_velocity[:, self.foot_link_ids]
            local_offset = self._foot_offsets.unsqueeze(0).expand(self.num_envs, -1, -1)
            world_offset = quat_apply(selected_pose[:, :, 3:7], local_offset)
            foot_position = selected_pose[:, :, :3] + world_offset
            foot_velocity = selected_velocity[:, :, :3] + torch.cross(
                selected_velocity[:, :, 3:], world_offset, dim=-1
            )
            orientation_pose = link_pose[:, self.orientation_link_id]
            orientation_velocity = link_velocity[:, self.orientation_link_id]
            link_state = {
                "foot_pos_w": foot_position,
                "foot_quat_w": selected_pose[:, :, 3:7],
                "foot_height": foot_position[:, :, 2],
                "foot_vel_w": foot_velocity,
                "reward_body_ang_vel_w": orientation_velocity[:, 3:],
                "orientation_projected_gravity_b": quat_apply_inverse(
                    orientation_pose[:, 3:7], gravity_w
                ),
            }
        foot_contact = self._foot_contacts.found
        foot_force = self._foot_contacts.peak_force
        illegal_force_by_body = self._illegal_contacts.peak_force.norm(dim=-1)
        first_foot_contact = self._foot_contacts.first_contact.to(foot_force.dtype)
        soft_joint_lower, soft_joint_upper = self._soft_joint_limits()
        base_lin_vel_b = quat_apply_inverse(root_quaternion, root_lin_vel_w)
        base_ang_vel_b = quat_apply_inverse(root_quaternion, root_ang_vel_w)
        if self._imu_offset is not None:
            base_lin_vel_b, base_ang_vel_b = _site_velocity_b(
                orientation_pose,
                orientation_velocity,
                self._imu_offset,
            )
        common = {
            "base_lin_vel_b": base_lin_vel_b,
            "base_ang_vel_b": base_ang_vel_b,
            "reward_base_lin_vel_b": self._filtered_base_lin_vel_b,
            "reward_base_ang_vel_b": self._filtered_base_ang_vel_b,
            "projected_gravity_b": quat_apply_inverse(root_quaternion, gravity_w),
            "command": self.command,
            "reward_command": self.reward_command,
            "gait_frequency": self._gait_frequency,
            "gait_process": self._gait_process,
            "joint_pos": state["qpos"][:, self.policy_joint_ids],
            "joint_vel": state["qvel"][:, self.policy_joint_ids],
            "joint_acc": self._joint_acceleration,
            "action": self.locomotion_action,
            "last_action": self.last_locomotion_action,
            "episode_step": self._episode_step,
            "root_height": root_pose[:, 2],
            "root_acceleration_w": self._root_acceleration_w,
            "base_quat_w": root_quaternion,
            "foot_contact": foot_contact,
            "foot_force_w": foot_force,
            "foot_air_time": self._foot_contacts.current_air_time,
            "last_foot_air_time": self._foot_contacts.last_air_time,
            "first_foot_contact": first_foot_contact,
            "soft_joint_lower": soft_joint_lower,
            "soft_joint_upper": soft_joint_upper,
            "illegal_contact_force": (
                illegal_force_by_body.amax(dim=-1)
                if illegal_force_by_body.shape[-1]
                else torch.zeros(self.num_envs, device=self.device)
            ),
            "illegal_contact_force_by_body": illegal_force_by_body,
            "encoder_bias": self.encoder_bias,
            "foot_swing_height_cost": self._foot_swing_height_cost,
        }
        common.update(link_state)

        if "joint_torque" in self._state_fields:
            common["joint_torque"] = self.robot.get_qf()[:, self.policy_joint_ids]
        if "angular_momentum_w" in self._state_fields:
            common["angular_momentum_w"] = self._orbital_angular_momentum(
                link_pose[:, :, :3], link_velocity[:, :, :3]
            )
        if "self_collision_count" in self._state_fields:
            common["self_collision_count"] = self._self_contacts.contact_count
        return common

    def _make_task_state(self, common: dict[str, torch.Tensor]) -> Any:
        values: dict[str, Any] = {}
        for field in fields(self.state_type):
            if field.name in common:
                values[field.name] = common[field.name]
            elif field.default is not MISSING:
                values[field.name] = field.default
            else:
                raise KeyError(f"Task state field {field.name!r} has no adapter value.")
        return self.state_type(**values)

    def get_velocity_locomotion_state(self) -> Any:
        """Return the current physical state in the task's tensor schema."""
        if self._state_cache is None:
            self._state_cache = self._make_task_state(self._common_state())
        return self._state_cache

    def _extend_obs(self, obs: EnvObs, **kwargs) -> EnvObs:
        # Actor and critic functors consume the same task snapshot. Build the
        # clean pair once within this manager pass, then discard it so resets,
        # later observations and direct callers cannot reuse an old result.
        previous = getattr(self, "_observation_pair_cache", None)
        self._observation_pair_cache = []
        try:
            return super()._extend_obs(obs, **kwargs)
        finally:
            self._observation_pair_cache = previous

    def build_velocity_locomotion_observations(
        self,
        *,
        enable_corruption: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build independent actor and critic tensors, with fresh requested noise.

        Observation-manager terms share one clean pair per pass. Calls outside
        that pass build a new pair from the current task state.
        """
        cache = getattr(self, "_observation_pair_cache", None)
        if cache is None or not cache:
            pair = self.build_observations_fn(
                self.velocity_task_config, self.get_velocity_locomotion_state()
            )
            if cache is not None:
                cache.append(pair)
        else:
            pair = cache[0]
        actor, critic = pair
        corrupt = enable_corruption and self.corrupt_actor_fn is not None
        if cache is not None:
            actor, critic = actor.clone(), critic.clone()
        elif corrupt:
            actor = actor.clone()
        if corrupt:
            actor = self.corrupt_actor_fn(actor, self._locomotion_generator)
        return actor, critic

    def get_velocity_locomotion_reward(self, info: dict[str, Any]) -> Any:
        """Return raw, weighted, and total task rewards for this transition."""
        if self._reward_cache is None:
            terminated = torch.as_tensor(
                info["fail"], dtype=torch.bool, device=self.device
            )
            self._reward_cache = self.compute_rewards_fn(
                self.velocity_task_config,
                self.get_velocity_locomotion_state(),
                terminated,
            )
        return self._reward_cache

    def get_velocity_locomotion_reward_terms(
        self, info: dict[str, Any]
    ) -> dict[str, torch.Tensor]:
        """Return raw task reward terms for diagnostics."""
        return self.get_velocity_locomotion_reward(info).raw_terms

    def compute_task_state(
        self, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Compute task failures and compact velocity diagnostics."""
        del kwargs
        state = self.get_velocity_locomotion_state()
        terminated, _ = self.compute_termination_fn(self.velocity_task_config, state)
        self._last_termination.copy_(terminated)
        success = torch.zeros_like(terminated)
        tracked_command = getattr(state, "reward_command", None)
        if tracked_command is None:
            tracked_command = state.command
        tracked_lin_vel_b = getattr(state, "reward_base_lin_vel_b", None)
        if tracked_lin_vel_b is None:
            tracked_lin_vel_b = state.base_lin_vel_b
        tracked_ang_vel_b = getattr(state, "reward_base_ang_vel_b", None)
        if tracked_ang_vel_b is None:
            tracked_ang_vel_b = state.base_ang_vel_b
        metrics = {
            "linear_velocity_error": torch.linalg.vector_norm(
                tracked_command[:, :2] - tracked_lin_vel_b[:, :2], dim=-1
            ),
            "yaw_rate_error": torch.abs(
                tracked_command[:, 2] - tracked_ang_vel_b[:, 2]
            ),
            "root_height": state.root_height.clone(),
        }
        if hasattr(state, "illegal_contact_force"):
            metrics["maximum_illegal_contact_force"] = (
                state.illegal_contact_force.clone()
            )
        return success, terminated, metrics
