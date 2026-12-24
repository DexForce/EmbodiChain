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

"""Configuration-owned motion task. Scene and packed physics share the tracking contract."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from typing import Any, NamedTuple

import gymnasium as gym
import numpy as np
import torch
from tensordict import TensorDict

from embodichain.compute.kinematics.tree import TreeKinematics
from embodichain.data import get_data_path
from embodichain.data_pipeline.datasets.motion import MotionLibrary
from embodichain.data_pipeline.datasets.motion_sampling import MotionStartSampler
from embodichain.extensions.models.dynamics.rwm.robot_state import pack_robot_state
from embodichain.lab.gym.envs import EmbodiedEnv, EmbodiedEnvCfg
from embodichain.lab.gym.utils.registration import register_env
from embodichain.utils.math import matrix_from_quat, quat_from_matrix
from ._deployment import StateLayout, resolve_options
from ._packed import PackedState, _pack, _state, prepare_packed
from ._scene import configure_scene
from ._task import MotionTrackingTask

__all__ = ["MotionTrackingEnv"]


class _MeasuredStep(NamedTuple):
    """One owned transition before automatic reset, in model coordinates."""

    state: torch.Tensor
    control: torch.Tensor
    successor: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    extras: dict[str, torch.Tensor]
    policy_action: torch.Tensor


@register_env(
    "MotionTrackingRL-v1",
    max_episode_steps=500,
    supports_rl=True,
    supports_handwritten_demo=False,
)
class MotionTrackingEnv(EmbodiedEnv):
    """Track reference motion with one Gym lifecycle and a deployment-selected state layout."""

    def __init__(self, cfg: EmbodiedEnvCfg, **kwargs: Any) -> None:
        cfg = deepcopy(cfg)
        options = cfg.extensions["motion_tracking"]
        self.profile, self.motion_cfg = resolve_options(options)
        self.profile_key = options["profile"]
        self.names = self.profile.joint_names
        self.packed: PackedState | None = None
        self.layout = StateLayout(self.motion_cfg.state_layout)
        with ExitStack() as resources:
            if self.layout is StateLayout.PACKED:
                self.urdf = resources.enter_context(prepare_packed(cfg, self.profile))
            else:
                self.urdf = Path(cfg.robot.fpath).expanduser().read_text()
                configure_scene(cfg, self.profile, self.motion_cfg, self.urdf)
            super().__init__(cfg, **kwargs)

    def _setup_robot(self, **kwargs: Any) -> Any:
        if self.layout is StateLayout.SCENE:
            return super()._setup_robot(**kwargs)
        self.active_joint_ids = list(range(len(self.names)))
        self.single_action_space = gym.spaces.Box(
            -np.inf, np.inf, (len(self.names),), dtype=np.float32
        )
        return self.robot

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
        )
        if not math.isclose(self.motion.dt, self.step_dt, abs_tol=1e-9):
            raise ValueError(
                "Motion frequency differs from environment control frequency"
            )
        self.kin = TreeKinematics(self.urdf, self.names, device=self.device)
        limits = self.kin.position_limits
        mid = limits.mean(-1)
        half = (limits[:, 1] - limits[:, 0]) * 0.45
        self.rest = torch.tensor(
            self.profile.rest, device=self.device, dtype=torch.float32
        )
        self.scale = torch.tensor(
            self.profile.scale, device=self.device, dtype=torch.float32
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
        )

    def _reference_action(self, frame: torch.Tensor) -> torch.Tensor:
        """Convert the next reference to residual or absolute policy coordinates."""
        task = self.task
        target = self.motion.future(frame, task.future_offsets.new_ones(1))["q"][:, 0]
        return (
            (target - task.resting_position)
            / task.action_scale
            * (1 - task.reference_weight)
        )

    def _measured_step(
        self, start: dict[str, Any], action: torch.Tensor
    ) -> _MeasuredStep:
        """Capture the successor before either physical path resets completed rows."""
        _, reward, terminated, truncated, info = self.step(action)
        state = pack_robot_state(start["state"])
        extras = dict(frame=start["frame"], previous_action=start["previous_action"])
        if self.packed is not None:
            control = self.packed.model_control(start["frame"], action)
            successor = _state(info["successor"])
            extras["bias"] = start["bias"]
        else:
            after = info["transition"]
            successor, action, control = (
                after["state"],
                after["action"],
                after["setpoint_action"],
            )
            extras["usable"] = after["usable"] & torch.isfinite(state).all(-1)
        return _MeasuredStep(
            state,
            control,
            pack_robot_state(successor),
            reward,
            terminated,
            truncated,
            extras,
            action,
        )

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[TensorDict, dict]:
        """Reset all worlds or a subset at explicit reference frames."""
        if self.packed is None:
            return super().reset(seed=seed, options=options)
        options = options or {}
        if options.keys() - {"reset_ids", "motion_frames"}:
            raise ValueError("Only reset_ids and motion_frames are supported")
        ids = torch.as_tensor(
            options.get("reset_ids", self.packed.ids),
            device=self.device,
            dtype=torch.long,
        )
        if (
            ids.ndim != 1
            or ids.numel() == 0
            or ids.unique().numel() != ids.numel()
            or ((ids < 0) | (ids >= self.num_envs)).any()
        ):
            raise ValueError("reset_ids must be nonempty, unique valid rows")
        if seed is not None:
            if len(ids) != self.num_envs:
                raise ValueError("Seeded resets must cover all rows")
            self._set_seed(seed)
        self.packed.reset_rows(
            ids, self.get_generator("motion"), options.get("motion_frames")
        )
        return self.packed.obs, {}

    def step(
        self, action: torch.Tensor, **kwargs: Any
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """Advance one control interval with the configured physical state."""
        if self.packed is None:
            return super().step(action, **kwargs)
        if kwargs:
            raise ValueError("Packed state does not support recording options")
        if self._closed:
            raise RuntimeError("Motion tracking scene is closed")
        return self.packed.transition(action, self.max_episode_steps)

    def _shutdown_steps(self, *, initializing: bool) -> Iterator[Callable[[], None]]:
        self.packed = None
        yield from super()._shutdown_steps(initializing=initializing)

    @property
    def solver_steps(self) -> int:
        """Newton solver integrations in one control period."""
        return self.cfg.sim_steps_per_control * self.sim_cfg.physics_cfg.num_substeps

    @property
    def context_dim(self) -> int:
        """Physical randomization context visible to the world model."""
        return 0 if self.layout is StateLayout.PACKED else self.task.dof + 4

    @property
    def policy_dimensions(self) -> dict[str, int]:
        """Infer layer widths from the actual task, including privileged channels."""
        task = self.task
        return dict(
            history_dim=task.observation_dim * task.cfg.history_steps,
            goal_dim=task.goal_dim,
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
        if self.layout is StateLayout.PACKED:
            self.packed = PackedState(self)
            self.reset(seed=self.cfg.seed)
            return
        if c.fixed_clip_assignment and (
            self.num_envs != self.motion.num_clips
            or c.random_start
            or c.adaptive_sampling
        ):
            raise ValueError(
                "Fixed clip assignment requires one environment per clip and "
                "disables random starts and adaptive sampling."
            )
        self._task_features = self.task.features
        self._task_analytics = self._compute_transition
        if c.compile_mode is not None:
            # Partial resets have variable row counts. Fuse their features without
            # capturing a separate CUDA graph for every reset size.
            self._task_features = torch.compile(
                self.task.features,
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
        self._critic_goal = torch.zeros_like(self._goal)
        self._features = torch.zeros(
            self.num_envs, self.task.feature_dim, device=self.device
        )
        self._reward = torch.zeros(self.num_envs, device=self.device)
        self._failed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._continuation = torch.ones(self.num_envs, device=self.device)
        self._reward_terms = {}
        self._friction = torch.ones(self.num_envs, 1, device=self.device)
        self._com_offset = torch.zeros(self.num_envs, 3, device=self.device)
        self.policy_joint_ids = torch.tensor(
            [self.robot.joint_names.index(n) for n in self.names],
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
        self._torso_com_initialized = False
        self.sim.prepare()
        self._refresh(
            torch.arange(self.num_envs, device=self.device), reset_history=True
        )

    def read_state(self) -> dict[str, torch.Tensor]:
        """Return owned root-origin world state in the motion joint order."""
        if self.packed is not None:
            x = self.packed.x.clone()
            return dict(**_state(x), quat=x[:, 3:7].roll(-1, 1))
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

        Pass this snapshot to ``_measured_step`` to record the physical successor
        before automatic reset, even on a terminal transition.
        """
        if self.packed is not None:
            return self.packed.capture_transition_start()
        return {
            "state": self.read_state(),
            "frame": self.motion_frame.clone(),
            "context": torch.cat(
                (self._friction, self.position_action.position_bias, self._com_offset),
                -1,
            ),
            "previous_action": self.position_action.raw_actions.clone(),
        }

    def write_state(
        self, env_ids: torch.Tensor, state: dict[str, torch.Tensor]
    ) -> None:
        """Reset selected physical rows from world root-origin state."""

        if env_ids.numel() == 0:
            return
        rotation = state["rot"]
        if self.packed is not None:
            self.packed.set_rows(
                env_ids, _pack(dict(state, quat=quat_from_matrix(rotation)))
            )
            return
        angular = state["w"]
        offset = (rotation @ self._root_com[env_ids].unsqueeze(-1)).squeeze(-1)
        velocity = state["v"] + torch.cross(angular, offset, dim=-1)
        self.robot.set_state(
            env_ids=env_ids,
            joint_ids=self.policy_joint_ids.tolist(),
            root_pose=torch.cat((state["pos"], quat_from_matrix(rotation)), -1),
            qpos=state["q"],
            target_qpos=state["q"],
            qvel=state["qd"],
            root_velocity=torch.cat((velocity, angular), -1),
            clear_dynamics=True,
        )

    def _initialize_episode(
        self, env_ids: torch.Tensor | None = None, **kwargs: Any
    ) -> None:
        super()._initialize_episode(env_ids, **kwargs)
        ids = self.episode_context._ids(env_ids)
        frames = kwargs.get("motion_frames")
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
        if frames.shape != ids.shape or bool(
            ((frames < 0) | (frames >= self.motion.num_frames)).any()
        ):
            raise ValueError("motion_frames must provide one valid frame per reset row")
        self.motion_frame[ids] = frames
        self._episode_start[ids] = frames
        self._episode_steps[ids] = 0
        self._episode_discounted_return[ids] = 0
        state = self.motion.frame(frames)
        if self.motion_cfg.reset_noise:
            from embodichain.utils.math import matrix_from_euler

            generator = self.get_generator("motion_reset_noise")
            draw = (
                lambda width: torch.rand(
                    (len(ids), width), device=self.device, generator=generator
                )
                * 2
                - 1
            )
            pose = draw(6) * state["pos"].new_tensor([0.05, 0.05, 0.01, 0.1, 0.1, 0.2])
            velocity = draw(6) * state["pos"].new_tensor(
                [0.5, 0.5, 0.2, 0.52, 0.52, 0.78]
            )
            state["pos"] = state["pos"] + pose[:, :3]
            state["rot"] = matrix_from_euler(pose[:, 3:].flip(-1), "ZYX") @ state["rot"]
            state["q"] = (state["q"] + draw(self.task.dof) * 0.1).clamp(
                self.task.soft_limits[:, 0], self.task.soft_limits[:, 1]
            )
            state["v"] = state["v"] + velocity[:, :3]
            state["w"] = state["w"] + velocity[:, 3:]
        self.write_state(ids, state)
        self._refresh(ids, reset_history=True)
        self._reward[ids] = 0
        self._failed[ids] = False
        self._continuation[ids] = 1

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
            state = {
                k: v[rows]
                for k, v in (self.read_state() if state is None else state).items()
            }
            reference = self.motion.frame(self.motion_frame[rows])
        obs = (
            self.task.observation(
                state,
                self.position_action.raw_actions[rows],
                self.position_action.position_bias[rows],
                reference,
            )
            if analytics is None
            else analytics["observation"][rows]
        )
        if self.motion_cfg.observation_noise:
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
        if reset_history:
            self._history[rows] = obs.unsqueeze(1)
        else:
            self._history[rows] = torch.cat(
                (self._history[rows, 1:], obs.unsqueeze(1)), 1
            )
        if analytics is None:
            frame = self.motion_frame[rows]
            self._goal[rows], self._critic_goal[rows] = self.task.goals(
                state,
                reference,
                self.motion.future(frame, self.task.future_offsets),
            )
        else:
            self._goal[rows] = analytics["goal"][rows]
            self._critic_goal[rows] = analytics["critic_goal"][rows]
        self._features[rows] = (
            self._task_features(state)
            if analytics is None
            else analytics["features"][rows]
        )

    def _compute_transition(
        self,
        state: dict[str, torch.Tensor],
        reference: dict[str, torch.Tensor],
        future: dict[str, torch.Tensor],
        action: torch.Tensor,
        previous_action: torch.Tensor,
        bias: torch.Tensor,
    ) -> dict[str, Any]:
        """Evaluate finite state rows and task outputs in one compiled function."""
        valid = torch.stack(
            [torch.isfinite(value).flatten(1).all(1) for value in state.values()]
        ).all(0)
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
        reference = self.motion.frame(self.motion_frame)
        analytics = self._task_analytics(
            state,
            reference,
            self.motion.future(self.motion_frame, self.task.future_offsets),
            self.position_action.raw_actions,
            self.position_action.previous_raw_actions,
            self.position_action.position_bias,
        )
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

    def get_obs(self, **kwargs: Any) -> TensorDict:
        if self.packed is not None:
            return self.packed.obs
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
                "policy": torch.cat((self._history.flatten(1), self._goal), -1),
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
        return self.motion.remaining(self.motion_frame) == 0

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
        if self.motion_cfg.adaptive_sampling:
            ids = torch.nonzero(dones, as_tuple=False).flatten()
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
                info["completed_normalized_return"] = ratio.clone()
        info["final_observation"] = obs.clone()
        info["_final_observation"] = dones.clone()
        info["transition"] = {
            "state": {k: v.clone() for k, v in self._transition_state.items()},
            "usable": self._transition_valid.clone(),
            "frame": self.motion_frame.clone(),
            "history": self._history.clone(),
            "goal": self._goal.clone(),
            "action": self.position_action.raw_actions.clone(),
            "setpoint_action": self.position_action.setpoint_actions.clone(),
            "target_qpos": self.position_action.processed_actions.clone(),
            "continuation": self._continuation.clone(),
        }
        info["reward_terms"] = {k: v.clone() for k, v in self._reward_terms.items()}
        super()._hook_after_sim_step(obs, action, rewards, dones, info, **kwargs)
