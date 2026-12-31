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

"""Reference tracking through the Gym simulation lifecycle."""

from __future__ import annotations

import math
from contextvars import ContextVar
from copy import deepcopy
from pathlib import Path
from typing import Any, NamedTuple

import torch
from tensordict import TensorDict

from embodichain.compute.kinematics.tree import TreeKinematics
from embodichain.data import get_data_path
from embodichain.data_pipeline.datasets.motion import MotionLibrary, MotionStartSampler
from embodichain.lab.gym.envs import EmbodiedEnv, EmbodiedEnvCfg
from embodichain.lab.gym.utils.registration import register_env
from embodichain.utils.cuda_graph import CUDAGraphCallable
from embodichain.utils.math import matrix_from_quat, quat_from_matrix
from ._curriculum import MotionCurriculum
from ._deployment import resolve_options
from ._scene import configure_scene
from ._start_state import LegSeparator, _capture_rows, start_positions
from ._task import MotionTrackingTask

__all__ = ["MotionTrackingEnv", "MeasuredStep"]


# Scope the smaller payload to a single measured call, including any auto-reset.
# Ordinary Gym calls and recorders retain their complete observations and info.
_measured_env: ContextVar[MotionTrackingEnv | None] = ContextVar(
    "motion_tracking_measurement", default=None
)


class MeasuredStep(NamedTuple):
    """One owned transition before automatic reset, in model coordinates."""

    state: torch.Tensor
    control: torch.Tensor
    successor: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    extras: dict[str, torch.Tensor]
    policy_action: torch.Tensor


class _ActorCache(NamedTuple):
    """Private actor input for one measured state, plus any pending reset rows."""

    task: MotionTrackingTask
    heading_preview: bool
    value: torch.Tensor
    changed: torch.Tensor | None = None


@register_env(
    "MotionTrackingRL-v1",
    max_episode_steps=500,
    supports_rl=True,
    supports_handwritten_demo=False,
    resource_export={"func": f"{__package__}.evaluation.protocol:export_evaluation"},
)
class MotionTrackingEnv(EmbodiedEnv):
    """Track reference motion using a robot profile and a Newton solver."""

    _reset_graph: CUDAGraphCallable | None = None
    _actor_cache: _ActorCache | None = None
    _transition_graph: CUDAGraphCallable | None = None
    curriculum: MotionCurriculum | None = None

    def __init__(self, cfg: EmbodiedEnvCfg, **kwargs: Any) -> None:
        cfg = deepcopy(cfg)
        options = cfg.extensions["motion_tracking"]
        self.profile, self.motion_cfg = resolve_options(options)
        self.profile_key = options["profile"]
        self.names = self.profile.joint_names
        source = Path(cfg.robot.fpath).expanduser()
        asset = self.profile.collision_asset(source)
        cfg.robot.fpath = str(asset)
        self.urdf = asset.read_text()
        configure_scene(cfg, self.profile, self.motion_cfg)
        super().__init__(cfg, **kwargs)

    def generator_states(self) -> dict[str, torch.Tensor]:
        """Capture initialized component streams without creating lazy generators.

        Returns:
            Torch RNG states keyed by the names accepted by :meth:`get_generator`.
        """
        return {
            name: generator.get_state()
            for name, generator in getattr(self, "_component_generators", {}).items()
        }

    def _setup_scene(self, **kwargs: Any) -> None:
        from embodichain.lab.sim.physics._mujoco_validity import _MuJoCoValidity

        super()._setup_scene(**kwargs)
        self._diagnostics = _MuJoCoValidity()
        self.sim.add_runtime_control(self._diagnostics)

    def _advance_physics(self) -> None:
        # A control interval can span multiple scene steps and solver substeps.
        self._diagnostics.invalid.zero_()
        super()._advance_physics()

    def _init_tracking(self) -> None:
        """Bind the ordered dataset, kinematics and observation layout once per scene."""
        options = self.motion_cfg
        self.path = Path(get_data_path(options.motion_path))
        self.motion = MotionLibrary.from_npz(
            self.path,
            self.names,
            quaternion_order=options.quaternion_order,
            device=self.device,
            clips=options.clips,
            compact=options.compact_motion,
        )
        if not math.isclose(self.motion.dt, self.step_dt, abs_tol=1e-9):
            raise ValueError(
                "Motion frequency differs from environment control frequency"
            )
        self.kin = TreeKinematics(
            self.urdf, self.names, device=self.device, use_warp=True
        )
        limits = self.kin.position_limits
        mid = limits.mean(-1)
        half = (limits[:, 1] - limits[:, 0]) * 0.45
        self.rest = torch.tensor(
            self.profile.rest, device=self.device, dtype=torch.float32
        )
        self.scale = torch.tensor(
            self.profile.scale, device=self.device, dtype=torch.float32
        )
        if options.reset_noise:
            self._pose_noise = self.rest.new_tensor([0.05, 0.05, 0.01, 0.1, 0.1, 0.2])
            self._velocity_noise = self.rest.new_tensor(
                [0.5, 0.5, 0.2, 0.52, 0.52, 0.78]
            )
        self._separator = None
        if options.start_gap:
            self._separator = LegSeparator(self.kin, self.profile, options.start_gap)
        kd_over_kp = None
        if options.task.velocity_feedforward:
            drives = self.profile.drives
            if any(drives["stiffness"][k] <= 0 for k in self.names):
                raise ValueError("Velocity feedforward requires positive stiffness")
            kd_over_kp = self.rest.new_tensor(
                [drives["damping"][k] / drives["stiffness"][k] for k in self.names]
            )
        self.task = MotionTrackingTask(
            self.kin,
            self.rest,
            self.scale,
            torch.stack((mid - half, mid + half), -1),
            self.rest.new_tensor(
                self.profile.reference_weights(options.full_reference_residual)
            ),
            self.profile.tracked_links,
            options.task,
            reference_displacement=options.reference_displacement,
            reference_orientation_history=options.reference_orientation_history,
            xy_feedback=options.xy_feedback,
            kd_over_kp=kd_over_kp,
        )

    def reference_action(self, frame: torch.Tensor) -> torch.Tensor:
        """Convert the next reference to residual or absolute policy coordinates."""
        task = self.task
        target = self.motion.future(frame, task.future_offsets.new_ones(1))["q"][:, 0]
        return (
            (target - task.resting_position)
            / task.action_scale
            * (1 - task.reference_weight)
        )

    def measured_step(
        self, start: dict[str, Any], action: torch.Tensor
    ) -> MeasuredStep:
        """Capture the successor before Gym resets completed rows."""
        from ._world import measure_step

        return measure_step(self, start, action)

    @property
    def solver_steps(self) -> int:
        """Newton solver integrations in one control period."""
        return self.cfg.sim_steps_per_control * self.sim_cfg.physics_cfg.num_substeps

    @property
    def context_dim(self) -> int:
        """Physical randomization context visible to the world model."""
        return self.task.dof + 4

    @property
    def policy_dimensions(self) -> dict[str, int]:
        """Infer layer widths from the actual task, including privileged channels."""
        task = self.task
        return dict(
            history_dim=task.observation_dim * task.cfg.history_steps,
            goal_dim=task.goal_dim,
            body_dim=task.body_dim,
            critic_dim=self.single_observation_space["critic"].shape[-1],
            action_dim=task.dof,
        )

    def _init_sim_state(self, **kwargs: Any) -> None:
        c = self.motion_cfg
        if not math.isclose(self.step_dt, c.task.control_dt, abs_tol=1e-9):
            raise ValueError(
                "Motion task control interval differs from simulation timing"
            )
        self._init_tracking()
        self.start_sampler = MotionStartSampler(self.motion, c.sampler)
        if c.curriculum.kind != "none":
            if c.fixed_clip_assignment or not c.random_start:
                raise ValueError(
                    "Physical training curricula require random reset eligibility"
                )
            self.curriculum = MotionCurriculum(
                self.start_sampler,
                c.curriculum,
                self.num_envs,
                self.get_generator("motion_curriculum"),
                profile=self.profile_key,
                history_shape=(c.task.history_steps, self.task.observation_dim),
                kinematics=self.kin,
                clearance=self.profile.clearance,
            )
        if c.fixed_clip_assignment and (
            self.num_envs != self.motion.num_clips
            or c.random_start
            or c.adaptive_sampling
        ):
            raise ValueError(
                "Fixed clip assignment requires one environment per clip and "
                "disables random starts and adaptive sampling."
            )
        self._task_features = self.task.critic_features
        self._task_analytics = self._compute_transition
        if c.compile_mode is not None:
            # Partial resets have variable row counts. Fuse their features without
            # capturing a separate CUDA graph for every reset size.
            self._task_features = torch.compile(
                self.task.critic_features,
                fullgraph=True,
                dynamic=True,
                options={"triton.cudagraphs": False},
            )
            self._task_analytics = torch.compile(
                self._task_analytics, mode=c.compile_mode, fullgraph=True
            )
        self._episode_start = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._episode_steps = torch.zeros_like(self._episode_start)
        self._episode_discounted_return = torch.zeros(self.num_envs, device=self.device)
        self.motion_frame = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self._history = torch.zeros(
            self.num_envs,
            c.task.history_steps,
            self.task.observation_dim,
            device=self.device,
        )
        self._goal = torch.zeros(self.num_envs, self.task.goal_dim, device=self.device)
        self._critic_goal = torch.zeros(
            self.num_envs, self.task.critic_goal_dim, device=self.device
        )
        self._features = torch.zeros(
            self.num_envs, self.task.critic_feature_dim, device=self.device
        )
        self._reward = torch.zeros(self.num_envs, device=self.device)
        self._failed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._continuation = torch.ones(self.num_envs, device=self.device)
        self._reward_terms = {}
        self._com_offset = torch.zeros(self.num_envs, 3, device=self.device)
        self._joint_order = [self.robot.joint_names.index(n) for n in self.names]
        self.policy_joint_ids = torch.tensor(
            self._joint_order,
            device=self.device,
        )
        self._root_com = self.robot.get_com_pose([self.profile.root])[:, 0, :3].clone()
        self._default_torso_com = self.robot.get_com_pose([self.profile.torso]).clone()
        super()._init_sim_state(**kwargs)
        self.position_action = self.action_manager.get_term("joint_position")
        self.add_detached_uids_for_reset([self.robot.uid, "floor"])
        # The per-world plane supplies independently configurable ground friction.
        for handle in self.sim.spawn_result.handles.values():
            if handle.get_name() == "default_plane":
                handle.enable_collision(False)
        # COM properties can only be written in batch after scene preparation.
        self._context_initialized = False
        self.sim.prepare()
        floor = self.sim.get_rigid_object("floor")
        self._friction = floor.get_friction().reshape(self.num_envs, 1).clone()
        self.nominal_friction = self._friction[0, 0].clone()
        rows = torch.arange(self.num_envs, device=self.device)
        if c.masked_reset and self.device.type == "cuda":
            # Record only deterministic reset math before the learning streams
            # go live. Gym writes and random draws stay outside capture.
            if self._separator is not None:
                self._separator.capture()
            state = self.read_state()
            self._capture_reset_graph(rows[:256], state)
            self._capture_transition_graph(state)
        self._refresh(rows, reset_history=True)

    @torch.no_grad()
    def _capture_transition_graph(self, state: dict[str, torch.Tensor]) -> None:
        """Capture fixed-size task arithmetic before other CUDA streams start."""
        self._transition_graph = CUDAGraphCallable(
            self._transition_math,
            device=self.device,
            warmup_steps=1,
            use_capture_guards=False,
            isolated_workspace=True,
        )
        for _ in range(self._transition_graph.warmup_steps + 1):
            self._transition_graph(
                state,
                self.motion_frame,
                self.position_action.history_actions,
                self.position_action.previous_history_actions,
                self.position_action.position_bias,
                self._diagnostics.invalid,
            )

    @torch.no_grad()
    def _capture_reset_graph(
        self, slots: torch.Tensor, state: dict[str, torch.Tensor]
    ) -> None:
        self._reset_slots = slots
        self._reset_task = self.task
        self._reset_heading = self.task.cfg.reference_heading_preview
        self._actor_graphs = (
            _capture_rows(self.task.actor_input, self._history, self._goal)
            if self.task.cfg.actor_body_errors
            else {}
        )
        self._reset_graph = CUDAGraphCallable(
            self._reset_views,
            device=self.device,
            warmup_steps=1,
            use_capture_guards=False,
            isolated_workspace=True,
        )
        for _ in range(self._reset_graph.warmup_steps + 1):
            self._reset_rows(slots, state)

    def _padded_reset_rows(self, ids: torch.Tensor) -> torch.Tensor | None:
        if (
            self._reset_graph is not None
            and self.task is self._reset_task
            and self.task.cfg.reference_heading_preview == self._reset_heading
            and 0 < len(ids) <= len(self._reset_slots)
        ):
            return ids[self._reset_slots.clamp_max(len(ids) - 1)]
        return None

    def read_state(self) -> dict[str, torch.Tensor]:
        """Return owned root-origin world state in the motion joint order."""
        data = self.robot.body_data.fetch_state()
        pose = data["root_pose"]
        rotation = matrix_from_quat(pose[:, 3:7])
        angular = data["root_ang_vel"]
        offset = (rotation @ self._root_com.unsqueeze(-1)).squeeze(-1)
        return {
            "pos": pose[:, :3].clone(),
            "rot": rotation,
            "quat": pose[:, 3:7].clone(),
            "q": data["qpos"].index_select(1, self.policy_joint_ids),
            "v": data["root_lin_vel"] - torch.cross(angular, offset, dim=-1),
            "w": angular.clone(),
            "qd": data["qvel"].index_select(1, self.policy_joint_ids),
        }

    def capture_transition_start(self) -> dict[str, Any]:
        """Capture owned pre-action state, reference progress and physical context.

        Pass this snapshot to ``measured_step`` to record the physical successor
        before automatic reset, even on a terminal transition.
        """
        return {
            "state": self.read_state(),
            "frame": self.motion_frame.clone(),
            "context": torch.cat(
                (self._friction, self.position_action.position_bias, self._com_offset),
                -1,
            ),
            "previous_action": self.position_action.history_actions.clone(),
        }

    def write_state(
        self, env_ids: torch.Tensor, state: dict[str, torch.Tensor]
    ) -> None:
        """Reset selected physical rows from world root-origin state."""

        if env_ids.numel() == 0:
            return
        rotation = state["rot"]
        angular = state["w"]
        offset = (rotation @ self._root_com[env_ids].unsqueeze(-1)).squeeze(-1)
        velocity = state["v"] + torch.cross(angular, offset, dim=-1)
        self.robot.set_state(
            env_ids=env_ids,
            joint_ids=self._joint_order,
            root_pose=torch.cat((state["pos"], quat_from_matrix(rotation)), -1),
            qpos=state["q"],
            target_qpos=state["q"],
            qvel=state["qd"],
            root_velocity=torch.cat((velocity, angular), -1),
            clear_dynamics=True,
        )

    @torch.no_grad()
    def reset_exam_roles(self, updates: int) -> torch.Tensor:
        """Reset only training rows switching roles and return their replay cuts."""
        if self.curriculum is None:
            return self.motion_frame[:0]
        ids = self.curriculum.changed_exam_rows(updates)
        if len(ids):
            self.reset(options={"reset_ids": ids})
        return ids

    def _initialize_episode(
        self, env_ids: torch.Tensor | None = None, **kwargs: Any
    ) -> None:
        super()._initialize_episode(env_ids, **kwargs)
        ids = self.episode_context._ids(env_ids)
        frames = kwargs.get("motion_frames")
        course = self.curriculum
        if course is not None:
            if frames is None:
                frames = course.sample(ids)
            else:
                course.exclude(ids)
        if frames is None and self.motion_cfg.fixed_clip_assignment:
            frames = self.motion.starts[ids]
        if (
            frames is None
            and self.motion_cfg.adaptive_sampling
            and self.motion_cfg.random_start
        ):
            frames = self.start_sampler.sample(
                len(ids), self.get_generator("motion_reset")
            )
        if frames is None:
            generator = self.get_generator("motion_reset")
            clips = torch.randint(
                self.motion.num_clips,
                (len(ids),),
                device=self.device,
                generator=generator,
            )
            frames = self.motion.starts[clips].clone()
            if self.motion_cfg.random_start:
                frames += (
                    torch.rand(len(ids), device=self.device, generator=generator)
                    * (self.motion.lengths[clips] - 1)
                ).long()
        frames = torch.as_tensor(frames, device=self.device, dtype=torch.long)
        if frames.shape != ids.shape or (
            (course is None or "motion_frames" in kwargs)
            and bool(((frames < 0) | (frames >= self.motion.num_frames)).any())
        ):
            raise ValueError("motion_frames must provide one valid frame per reset row")
        if "motion_frames" in kwargs and bool(
            (self.motion.remaining(frames) == 0).any()
        ):
            raise ValueError("Explicit reset frames must have a successor")
        self.motion_frame[ids] = frames
        self._episode_start[ids] = frames
        self._episode_steps[ids] = 0
        self._episode_discounted_return[ids] = 0
        state = self._reset_state(
            ids, frames, None if "motion_frames" in kwargs else course
        )
        carry = course.restore_rows(ids) if course is not None else None
        if carry is not None:
            local, measured, action, context, history = carry
            for key, value in measured.items():
                state[key][local] = value
            self.position_action.history_actions[ids[local]] = action
            if self.motion_cfg.domain_randomization:
                self._apply_context(ids[local], context)
        self.write_state(ids, state)
        self._refresh(ids, reset_history=True)
        if carry is not None:
            self._history[ids[local]] = history
        if kwargs.get("reference_history", False):
            # Warm-start an evaluation window without borrowing another clip's frames.
            lo = self.motion.starts[self.motion.clip_ids(frames)]
            offsets = torch.arange(
                1 - self.task.cfg.history_steps, 1, device=self.device
            )
            reference = self.motion.frame(
                (frames[:, None] + offsets).maximum(lo[:, None])
            )
            zeros = torch.zeros_like(reference["q"])
            self._history[ids] = self.task.observation(
                reference, zeros, zeros, reference
            )
        self._reward[ids] = 0
        self._failed[ids] = False
        self._continuation[ids] = 1

    def _reset_state(
        self, ids: torch.Tensor, frames: torch.Tensor, course: MotionCurriculum | None
    ) -> dict[str, torch.Tensor]:
        """Perturb a reset pose and initialize any required PD history."""
        state = self.motion.frame(frames)
        exam_course = course is not None and course.cfg.kind == "exam"
        if self.motion_cfg.reset_noise:
            from embodichain.utils.math import (
                axis_angle_to_rotation_matrix,
                matrix_from_euler,
            )

            generator = self.get_generator("motion_reset_noise")
            draw = (
                lambda width: torch.rand(
                    (len(ids), width), device=self.device, generator=generator
                )
                * 2
                - 1
            )
            pose = draw(6) * self._pose_noise
            velocity = draw(6) * self._velocity_noise
            clean = course.clean_mask if course is not None else None
            if clean is not None:
                clean = clean[ids, None]
                pose.masked_fill_(clean, 0)
                velocity.masked_fill_(clean, 0)
            state["pos"] = state["pos"] + pose[:, :3]
            rotation = (
                axis_angle_to_rotation_matrix(pose[:, 3:])
                if exam_course
                else matrix_from_euler(pose[:, 3:].flip(-1), "ZYX")
            )
            state["rot"] = rotation @ state["rot"]
            perturbed = state["q"] + draw(self.task.dof) * 0.1
            if not exam_course:
                perturbed = perturbed.clamp(*self.task.soft_limits.unbind(1))
            state["q"] = (
                torch.where(clean, state["q"], perturbed)
                if clean is not None
                else perturbed
            )
            state["v"] = state["v"] + velocity[:, :3]
            state["w"] = state["w"] + velocity[:, 3:]
        if course is not None:
            course.perturb(ids, state)
        if self._separator is not None or exam_course:
            first = frames == self.motion.starts[self.motion.clip_ids(frames)]
            state["q"] = start_positions(
                state["q"], self.kin.position_limits, self._separator, first
            )
            if (
                exam_course
                and course.cfg.reset_previous_setpoint
                and course.updates >= course.cfg.exam_start
            ):
                # Mid-clip practice starts with the PD command holding the
                # actual perturbed joints. Clip heads have no previous action.
                self.position_action.history_actions[ids] = torch.where(
                    first[:, None], 0.0, (state["q"] - self.rest) / self.scale
                )
        return state

    def _apply_context(self, ids: torch.Tensor, context: torch.Tensor) -> None:
        """Restore measured context, keeping fixed per-world properties."""
        self.position_action.position_bias[ids] = context[:, 1:-3]
        if not self.motion_cfg.randomize_friction_once:
            self._friction[ids] = context[:, :1]
            self.sim.get_rigid_object("floor").set_friction(
                context[:, 0].contiguous(), env_ids=ids
            )
        if not self.motion_cfg.randomize_com_once:
            self._com_offset[ids] = context[:, -3:]
            com = self._default_torso_com[ids].clone()
            com[:, :, :3] += self._com_offset[ids, None]
            self.robot.set_com_pose(com, link_names=[self.profile.torso], env_ids=ids)
            if self.profile.torso == self.profile.root:
                self._root_com[ids] = com[:, 0, :3]
        if not (
            self.motion_cfg.randomize_friction_once
            and self.motion_cfg.randomize_com_once
        ):
            self.sim.prepare()

    def _reset_views(
        self,
        state: dict[str, torch.Tensor],
        frame: torch.Tensor,
        action: torch.Tensor,
        bias: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        reference = self.motion.frame(frame)
        obs = self.task.observation(state, action, bias, reference)
        goal, critic = self.task.goals(
            state, reference, self.motion.future(frame, self.task.future_offsets)
        )
        return obs, goal, critic, self._task_features(state, reference)

    def _reset_rows(
        self, ids: torch.Tensor, state: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, ...]:
        # Pad reads with a valid row. Trim before noise, curriculum or history
        # writes so padding cannot change random streams or touch other worlds.
        padded = self._padded_reset_rows(ids)
        rows = ids if padded is None else padded
        compute = self._reset_views if padded is None else self._reset_graph
        views = compute(
            {key: value[rows] for key, value in state.items()},
            self.motion_frame[rows],
            self.position_action.history_actions[rows],
            self.position_action.position_bias[rows],
        )
        return tuple(value[: len(ids)] for value in views)

    def _refresh(
        self,
        ids: torch.Tensor | None,
        *,
        reset_history: bool,
        state: dict[str, torch.Tensor] | None = None,
        analytics: dict[str, Any] | None = None,
    ) -> None:
        rows = slice(None) if ids is None else ids
        if analytics is None:
            assert ids is not None
            obs, goal, critic, features = self._reset_rows(
                ids, self.read_state() if state is None else state
            )
        else:
            obs = analytics["observation"][rows]
            goal = analytics["goal"][rows]
            critic = analytics["critic_goal"][rows]
            features = analytics["features"][rows]
        if self.motion_cfg.observation_noise:
            clean = obs
            obs = (
                obs
                + (
                    torch.rand(
                        obs.shape,
                        device=self.device,
                        generator=self.get_generator("motion_observation"),
                    )
                    * 2
                    - 1
                )
                * self.task.noise_scale
            )
            mask = self.curriculum.clean_mask if self.curriculum is not None else None
            if mask is not None:
                obs = torch.where(mask[rows, None], clean, obs)
        if reset_history:
            self._history[rows] = obs.unsqueeze(1)
        else:
            self._history[rows] = torch.cat(
                (self._history[rows, 1:], obs.unsqueeze(1)), 1
            )
        self._goal[rows] = goal
        self._critic_goal[rows] = critic
        self._features[rows] = features
        # Delay FK until carry and reference-history overrides are installed.
        # A second partial write before the next read invalidates the whole batch.
        if ids is None or len(ids) == len(self._history):
            self._actor_cache = None
        elif self._actor_cache is not None:
            self._actor_cache = (
                self._actor_cache._replace(changed=ids.clone())
                if self._actor_cache.changed is None
                else None
            )

    def _compute_transition(self, *args: Any) -> dict[str, Any]:
        """Keep optional observation hooks and differentiable calls eager."""
        graph = self._transition_graph
        if (
            graph is not None
            and not torch.is_grad_enabled()
            and self.task is self._reset_task
            and self.task.cfg.reference_heading_preview == self._reset_heading
            and self.task.observe_links is None
        ):
            return graph(*args)
        return self._transition_math(*args)

    def _transition_math(
        self,
        state: dict[str, torch.Tensor],
        frame: torch.Tensor,
        action: torch.Tensor,
        previous_action: torch.Tensor,
        bias: torch.Tensor,
        invalid: torch.Tensor,
    ) -> dict[str, Any]:
        """Exclude solver failures and nonfinite states before task arithmetic."""
        reference = self.motion.frame(frame)
        future = self.motion.future(frame, self.task.future_offsets)
        valid = torch.stack(
            [torch.isfinite(value).flatten(1).all(1) for value in state.values()]
        ).all(0) & (invalid == 0)
        # Invalid rows use finite reference values for task arithmetic and are
        # excluded from dynamics supervision by the returned validity mask.
        state = {
            key: torch.where(
                valid.reshape((-1,) + (1,) * (value.ndim - 1)), value, reference[key]
            )
            for key, value in state.items()
        }
        result = self.task.analytics(
            state, reference, future, action, previous_action, bias
        )
        result["state"], result["valid"] = state, valid
        result["reference"] = reference
        result["failed"] = result["failed"] | ~valid
        result["reward"] = torch.where(valid, result["reward"], 0)
        result["reward_terms"] = {
            name: torch.where(valid, value, 0)
            for name, value in result["reward_terms"].items()
        }
        result["continuation"] = torch.where(valid, result["continuation"], 0)
        return result

    def _update_sim_state(self, **kwargs: Any) -> None:
        super()._update_sim_state(**kwargs)
        self.motion_frame = torch.minimum(
            self.motion_frame + 1,
            self.motion.ends[self.motion.clip_ids(self.motion_frame)] - 1,
        )
        state = self.read_state()
        analytics = self._task_analytics(
            state,
            self.motion_frame,
            self.position_action.history_actions,
            self.position_action.previous_history_actions,
            self.position_action.position_bias,
            self._diagnostics.invalid,
        )
        reference = analytics["reference"]
        self._tracking_errors = analytics["tracking_errors"]
        self._reference_pos = reference["pos"]
        if self.curriculum is not None:
            self._margin = self.task.failure_margin(analytics["state"], reference)
        self._transition_valid = analytics["valid"]
        self._transition_state = analytics["state"]
        # Reset invokes another compiled function. Keep mutable episode fields
        # in owned buffers rather than retaining CUDA graph output storage.
        self._reward.copy_(analytics["reward"])
        self._reward_terms = analytics["reward_terms"]
        self._episode_discounted_return += (
            self.motion_cfg.gamma**self._episode_steps * self._reward
        )
        self._episode_steps += 1
        self._failed.copy_(analytics["failed"])
        self._continuation.copy_(analytics["continuation"])
        self._refresh(
            None,
            reset_history=False,
            analytics=analytics,
        )

    def policy_observation(self) -> torch.Tensor:
        """Share measured FK between Gym and collection without aliasing their outputs."""
        task = self.task
        if not task.cfg.actor_body_errors:
            self._actor_cache = None
            return task.actor_input(self._history, self._goal)
        cached = self._actor_cache
        heading = task.cfg.reference_heading_preview
        ids = None
        if (
            cached is not None
            and cached.task is task
            and cached.heading_preview == heading
        ):
            ids = cached.changed
            if ids is None:
                return cached.value.clone()
        history, goal = self._history, self._goal
        if ids is not None:
            history, goal = history[ids], goal[ids]
        graph = None
        graphs = getattr(self, "_actor_graphs", None)
        if (
            graphs
            and not torch.is_grad_enabled()
            and task is self._reset_task
            and heading == self._reset_heading
        ):
            graph = graphs.get(len(history))
        value = (graph or task.actor_input)(history, goal)
        if ids is not None:
            value = cached.value.index_copy(0, ids, value)
        elif graph is not None:
            # A sparse graph may reuse the shared pool before index_copy.
            value = value.clone()
        self._actor_cache = _ActorCache(task, heading, value)
        return value.clone()

    def _replay_only(self) -> bool:
        return (
            _measured_env.get() is self
            and self.rollout_buffer is None
            and self.observation_manager is None
            and self.reward_manager is None
            and self.dataset_manager is None
            and self.task.observe_links is None
        )

    def get_obs(self, **kwargs: Any) -> TensorDict:
        if self._replay_only():
            # Keep both FK boundaries. Reset rows use a different matrix
            # batch size, so waiting until after reset can change the actor.
            return TensorDict(
                {"policy": self.policy_observation()},
                batch_size=[self.num_envs],
                device=self.device,
            )
        remaining = (
            self.motion.remaining(self.motion_frame)
            .float()
            .clamp(max=100)
            .unsqueeze(-1)
            / 100.0
        )
        parameters = torch.cat(
            (self._friction, self.position_action.position_bias, self._com_offset), -1
        )
        return TensorDict(
            {
                "policy": self.policy_observation(),
                "critic": torch.cat(
                    (self._features, self._critic_goal, parameters, remaining), -1
                ),
            },
            batch_size=[self.num_envs],
            device=self.device,
        )

    def compute_task_state(
        self, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Expose tracking failure through the simulator RL termination contract."""
        return (
            torch.zeros_like(self._failed),
            self._failed.clone(),
            {"tracking_reward": self._reward.clone()},
        )

    def check_truncated(self, obs: TensorDict, info: dict[str, Any]) -> torch.Tensor:
        ended = self.motion.remaining(self.motion_frame) == 0
        if self.curriculum is not None:
            ended |= self.curriculum.timeout(self.motion_frame, self._episode_steps)
        return ended

    def get_reward(
        self, obs: TensorDict, action: torch.Tensor, info: dict[str, Any]
    ) -> torch.Tensor:
        return self._reward.clone()

    def _hook_after_sim_step(
        self,
        obs: TensorDict,
        action: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        info: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        kwargs["truncateds"].logical_and_(~kwargs["terminateds"])
        adaptive_ends = dones if self.motion_cfg.adaptive_sampling else None
        if self.curriculum is not None:
            adaptive_ends = self.curriculum.observe(
                self.motion_frame,
                kwargs["terminateds"],
                kwargs["truncateds"],
                self._transition_valid,
                self._margin,
                state=self._transition_state,
                action=self.position_action.history_actions,
                context=torch.cat(
                    (
                        self._friction,
                        self.position_action.position_bias,
                        self._com_offset,
                    ),
                    -1,
                ),
                history=self._history,
            )
        if adaptive_ends is not None:
            ids = torch.nonzero(adaptive_ends, as_tuple=False).flatten()
            if len(ids):
                horizon = self.motion.remaining(self._episode_start[ids]).clamp_max(
                    self.max_episode_steps
                )
                maximum = (
                    self.task.max_step_reward
                    * (1 - self.motion_cfg.gamma**horizon)
                    / (1 - self.motion_cfg.gamma)
                )
                ratio = self._episode_discounted_return[ids] / maximum
                self.start_sampler.update(self._episode_start[ids], ratio)
                if self.motion_cfg.sampler.failure_fraction:
                    # The curriculum bins transitions by the departing frame.
                    frame = self.motion_frame[ids]
                    if self.curriculum is not None:
                        frame = frame - 1
                    self.start_sampler.record_ends(frame, kwargs["terminateds"][ids])
                info["completed_normalized_return"] = ratio.clone()
        transition = info["transition"] = {
            "state": {k: v.clone() for k, v in self._transition_state.items()},
            "usable": self._transition_valid.clone(),
            "action": self.position_action.raw_actions.clone(),
            "setpoint_action": self.position_action.setpoint_actions.clone(),
        }
        if not self._replay_only():
            info["final_observation"] = obs.clone()
            info["_final_observation"] = dones.clone()
            transition.update(
                tracking_errors={
                    k: v.clone() for k, v in self._tracking_errors.items()
                },
                reference_pos=self._reference_pos.clone(),
                frame=self.motion_frame.clone(),
                history=self._history.clone(),
                goal=self._goal.clone(),
                target_qpos=self.position_action.processed_actions.clone(),
                continuation=self._continuation.clone(),
            )
            info["reward_terms"] = {k: v.clone() for k, v in self._reward_terms.items()}
        super()._hook_after_sim_step(obs, action, rewards, dones, info, **kwargs)
