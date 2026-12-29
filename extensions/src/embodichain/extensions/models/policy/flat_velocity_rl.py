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

"""Standalone DexSim / ControlHub session adapter for official flat-velocity RL bundles.

Reconstructs the trained actor (with its saved observation normalizer) directly
from an EmbodiChain RL bundle (``checkpoint.pt`` + ``configs/train.yaml`` +
``configs/env.yaml``) and evaluates the exact pure-Torch velocity observation
and default-offset action contract without constructing an ``EmbodiedEnv``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dexsim.kit.motion_policy import (
    AdapterRequest,
    EvaluationFrame,
    JointMap,
    PolicyContext,
    PolicyOutput,
    require_finite,
)

from embodichain.extensions.tasks.locomotion.velocity.contracts._config import (
    load_task_data,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts._math import (
    phase_signal,
)
from embodichain.learning.rl.policies import build_policy, resolve_policy_obs_groups
from embodichain.utils.utility import load_config
from tensordict import TensorDict

__all__ = ["ENV_ID_TO_TASK_KEY", "FlatVelocityRLSessionAdapter"]

#: Map flat-velocity Gym environments to their training contracts. The MicroDuck
#: ONNX scenes in Playground have separate policy IDs and reset configurations.
ENV_ID_TO_TASK_KEY: dict[str, str] = {
    "UnitreeG1FlatRL-v1": "g1_flat",
    "UnitreeGo1FlatRL-v1": "go1_flat",
    "UnitreeGo2FlatRL-v1": "go2_flat",
    "UnitreeH1_2FlatRL-v1": "h1_2_flat",
    "ANYmalCFlatRL-v1": "anymal_c_flat",
    "MicroDuckFlatRL-v1": "microduck_flat",
}

_TASK_LOADERS: dict[str, str] = {
    "g1_flat": "embodichain.extensions.tasks.locomotion.velocity.contracts.g1.config:load_config",
    "go1_flat": "embodichain.extensions.tasks.locomotion.velocity.contracts.go1.config:load_config",
    "go2_flat": "embodichain.extensions.tasks.locomotion.velocity.contracts.go2.config:load_config",
    "h1_2_flat": "embodichain.extensions.tasks.locomotion.velocity.contracts.h1_2.config:load_config",
    "anymal_c_flat": "embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.config:load_config",
    "microduck_flat": "embodichain.extensions.tasks.locomotion.velocity.contracts.microduck.config:load_config",
}


def _load_velocity_contract_config(task_key: str) -> Any:
    from importlib import import_module

    if task_key not in _TASK_LOADERS:
        raise ValueError(
            f"Unsupported flat-velocity task_key {task_key!r}; "
            f"supported: {tuple(sorted(_TASK_LOADERS))}."
        )
    mod_name, _, fn_name = _TASK_LOADERS[task_key].partition(":")
    return getattr(import_module(mod_name), fn_name)()


def _resolve_task_key(
    config: Mapping[str, Any], env_cfg_dict: Mapping[str, Any] | None
) -> str:
    explicit = config.get("task_key")
    if isinstance(explicit, str) and explicit in _TASK_LOADERS:
        return explicit
    env_id = config.get("env_id")
    if env_id is None and isinstance(env_cfg_dict, Mapping):
        env_id = env_cfg_dict.get("id")
    if isinstance(env_id, str) and env_id in ENV_ID_TO_TASK_KEY:
        return ENV_ID_TO_TASK_KEY[env_id]
    raise ValueError(
        f"Could not determine flat-velocity task_key from config={dict(config)!r} "
        f"or env_id={env_id!r}."
    )


def _command_bounds_from_task_data(
    task_data: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    commands = task_data.get("commands", {}) if isinstance(task_data, Mapping) else {}
    command_cfg = (
        commands.get("twist") or commands.get("base_velocity") or {}
        if isinstance(commands, Mapping)
        else {}
    )
    ranges = command_cfg.get("ranges", {}) if isinstance(command_cfg, Mapping) else {}
    vx = ranges.get("lin_vel_x", (-1.0, 1.0))
    vy = ranges.get("lin_vel_y", (-0.5, 0.5))
    yaw = ranges.get("ang_vel_z", (-1.0, 1.0))
    return (
        np.asarray((float(vx[0]), float(vy[0]), float(yaw[0])), dtype=np.float32),
        np.asarray((float(vx[1]), float(vy[1]), float(yaw[1])), dtype=np.float32),
    )


def _action_clip_from_env_cfg(env_cfg_dict: Mapping[str, Any] | None) -> float | None:
    if not isinstance(env_cfg_dict, Mapping):
        return None
    actions = env_cfg_dict.get("env", {}).get("actions", {})
    if not isinstance(actions, Mapping):
        return None
    jp = actions.get("joint_position")
    if not isinstance(jp, Mapping):
        return None
    params = jp.get("params", {})
    if not isinstance(params, Mapping) or "clip" not in params:
        # Match the Gym loader for published snapshots of the removed term.
        return None if jp.get("func") == "DefaultJointPositionTerm" else 1.0
    clip = params["clip"]
    return None if clip is None else float(clip)


class FlatVelocityRLSessionAdapter:
    """Run an official EmbodiChain flat-velocity RL checkpoint in DexSim ControlHub.

    Required ``AdapterRequest`` inputs:
    - ``models["checkpoint"]``: Path to saved EmbodiChain ``checkpoint.pt``.
    - ``resources["train_config"]``: Path to ``configs/train.yaml``.
    - ``resources["env_config"]`` (optional): Path to ``configs/env.yaml``.
    - ``config["task_key"]`` or ``config["env_id"]`` (optional if ``env_config`` declares ``id``).
    - ``config["device"]`` (optional, default ``"cpu"``).
    """

    command_enabled = True
    command_step = (0.1, 0.05, 0.1)

    def __init__(self, request: AdapterRequest) -> None:
        cfg = dict(request.config)
        self.device = torch.device(str(cfg.get("device", "cpu")))
        self.checkpoint_path = Path(request.models["checkpoint"]).expanduser().resolve()
        self.train_config_path = (
            Path(request.resources["train_config"]).expanduser().resolve()
        )
        env_res = request.resources.get("env_config")
        self.env_config_path = (
            None if env_res is None else Path(env_res).expanduser().resolve()
        )
        self._env_cfg_dict = (
            load_config(self.env_config_path)
            if self.env_config_path is not None and self.env_config_path.is_file()
            else None
        )
        self.task_key = _resolve_task_key(cfg, self._env_cfg_dict)
        self.contract = _load_velocity_contract_config(self.task_key)
        self.task_data = load_task_data(self.task_key)
        self.joint_names = tuple(self.contract.joint_names)
        self.default_position = np.asarray(
            self.contract.default_joint_position, dtype=np.float32
        )
        self.action_scale = np.asarray(self.contract.action_scale, dtype=np.float32)
        self.action_clip = _action_clip_from_env_cfg(self._env_cfg_dict)
        self.phase_period: float | None = getattr(self.contract, "phase_period", None)
        self.command_low, self.command_high = _command_bounds_from_task_data(
            self.task_data
        )
        self.command_limits = tuple(float(v) for v in self.command_high)
        default_cmd = cfg.get("default_command", (0.0, 0.0, 0.0))
        self.default_command = np.asarray(default_cmd, dtype=np.float32).reshape(3)
        self.max_tilt_rad = math.radians(float(cfg.get("max_tilt_deg", 70.0)))

        self.previous_action = np.zeros(len(self.joint_names), dtype=np.float32)
        self.episode_step = 0
        self.joints: JointMap | None = None
        self.policy: torch.nn.Module | None = None
        self._last_metrics: dict[str, float] = {}

    def _build_and_load_policy(self) -> torch.nn.Module:
        train_cfg = load_config(self.train_config_path)
        policy_block = dict(train_cfg["policy"])
        actor_dim = int(self.contract.actor_observation_dim)
        critic_dim = int(self.contract.critic_observation_dim)
        action_dim = int(self.contract.action_dim)
        actor_groups, critic_groups = resolve_policy_obs_groups(policy_block)
        uses_separate_critic = actor_groups != critic_groups or critic_dim != actor_dim
        policy = build_policy(
            policy_block,
            actor_dim,
            action_dim,
            self.device,
            critic_obs_space=critic_dim if uses_separate_critic else None,
        )
        payload = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=True
        )
        if not isinstance(payload, Mapping) or not isinstance(
            payload.get("policy"), Mapping
        ):
            raise TypeError(
                f"Checkpoint {self.checkpoint_path} must contain a 'policy' state dict."
            )
        policy.load_state_dict(payload["policy"], strict=True)
        policy.to(self.device).eval()
        return policy

    def setup(self, context: PolicyContext) -> None:
        """Bind runtime joint order, validate cadence, and load the trained actor."""
        if context.robot is None:
            raise ValueError(
                "FlatVelocityRLSessionAdapter requires a bound robot in PolicyContext."
            )
        if not math.isclose(
            float(context.policy_dt),
            float(self.contract.control_dt),
            rel_tol=1e-3,
            abs_tol=1e-5,
        ):
            raise ValueError(
                f"{self.task_key} requires control_dt={self.contract.control_dt} s, "
                f"got policy_dt={context.policy_dt} s."
            )
        self.joints = JointMap.from_joint_names(
            context.robot.joint_names, self.joint_names
        )
        self.policy = self._build_and_load_policy()

    def reset(self, frame: EvaluationFrame) -> None:
        """Reset action history and gait phase step counter."""
        del frame
        self.previous_action.fill(0.0)
        self.episode_step = 0
        self._last_metrics = {}

    def build_actor_observation(self, frame: EvaluationFrame) -> np.ndarray:
        """Construct the contract-exact actor observation from ``EvaluationFrame``."""
        if self.joints is None:
            raise RuntimeError("Call setup() before build_actor_observation().")
        state = frame.robot_state
        if state is None:
            raise ValueError("FlatVelocityRLSessionAdapter requires frame.robot_state.")
        pose = np.asarray(state.root_pose, dtype=np.float32)
        velocity = np.asarray(state.root_velocity, dtype=np.float32)
        rotation = pose[:3, :3]
        base_lin_vel_b = rotation.T @ velocity[:3]
        base_ang_vel_b = rotation.T @ velocity[3:]
        projected_gravity_b = rotation.T @ np.asarray(
            (0.0, 0.0, -1.0), dtype=np.float32
        )
        raw_cmd = frame.controls.get("command")
        command = (
            self.default_command.copy()
            if raw_cmd is None
            else np.asarray(raw_cmd, dtype=np.float32).reshape(3)
        )
        command = np.clip(command, self.command_low, self.command_high)
        qpos = self.joints.to_model(state.qpos)
        qvel = self.joints.to_model(state.qvel)
        rel_qpos = qpos - self.default_position

        if self.task_key == "anymal_c_flat":
            obs = np.concatenate(
                (
                    base_lin_vel_b,
                    base_ang_vel_b,
                    projected_gravity_b,
                    command,
                    rel_qpos,
                    qvel,
                    self.previous_action,
                ),
                dtype=np.float32,
            )
        elif self.task_key == "go1_flat":
            obs = np.concatenate(
                (
                    base_lin_vel_b,
                    base_ang_vel_b,
                    projected_gravity_b,
                    rel_qpos,
                    qvel,
                    self.previous_action,
                    command,
                ),
                dtype=np.float32,
            )
        else:
            step_t = torch.tensor([self.episode_step], dtype=torch.float32)
            cmd_t = torch.from_numpy(command).unsqueeze(0)
            phase = (
                phase_signal(
                    step_t,
                    float(self.contract.control_dt),
                    float(self.phase_period),
                    cmd_t,
                    zero_when_standing=True,
                )[0]
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            obs = np.concatenate(
                (
                    base_ang_vel_b,
                    projected_gravity_b,
                    command,
                    phase,
                    rel_qpos,
                    qvel,
                    self.previous_action,
                ),
                dtype=np.float32,
            )

        expected = int(self.contract.actor_observation_dim)
        if obs.shape != (expected,):
            raise RuntimeError(
                f"{self.task_key} actor observation has shape {obs.shape}, expected ({expected},)."
            )
        return obs

    @torch.inference_mode()
    def infer(self, frame: EvaluationFrame) -> PolicyOutput:
        """Infer deterministic action and emit default-offset joint position targets."""
        if self.policy is None or self.joints is None:
            raise RuntimeError("Call setup() before infer().")
        obs = self.build_actor_observation(frame)
        obs_tensor = torch.from_numpy(obs).to(self.device).unsqueeze(0)
        td_fields: dict[str, torch.Tensor] = {"obs": obs_tensor}
        if getattr(self.policy, "uses_separate_critic_obs", False):
            td_fields["critic_obs"] = torch.zeros(
                (1, int(self.contract.critic_observation_dim)),
                dtype=obs_tensor.dtype,
                device=self.device,
            )
        policy_input = TensorDict(td_fields, batch_size=[1], device=self.device)
        raw_action = self.policy.get_action(policy_input, deterministic=True)["action"]
        action = require_finite(
            f"{self.task_key} action",
            raw_action[0].detach().cpu().numpy().astype(np.float32),
        )
        if self.action_clip is not None:
            action = np.clip(action, -self.action_clip, self.action_clip)
        self.previous_action = action.copy()
        self.episode_step += 1

        pose = np.asarray(frame.robot_state.root_pose, dtype=np.float64)
        velocity = np.asarray(frame.robot_state.root_velocity, dtype=np.float64)
        body_lin = pose[:3, :3].T @ velocity[:3]
        tilt = math.acos(float(np.clip(pose[2, 2], -1.0, 1.0)))
        self._last_metrics = {
            "root_height_m": float(pose[2, 3]),
            "tilt_deg": float(math.degrees(tilt)),
            "vx_mps": float(body_lin[0]),
            "vy_mps": float(body_lin[1]),
        }
        termination = (
            f"bad_orientation: {tilt:.3f} rad" if tilt > self.max_tilt_rad else None
        )
        targets = self.default_position + action * self.action_scale
        return PolicyOutput(
            action=self.joints.command(position=targets.astype(np.float32)),
            termination_reason=termination,
        )

    def plan(self, controls: Mapping[str, Any]) -> dict[str, Any]:
        return {"planned": False, "error": "dry_run not supported"}

    def metrics(self) -> dict[str, float]:
        """Return latest root height, tilt, and body velocity metrics."""
        return dict(self._last_metrics)

    def close(self) -> None:
        """Release the loaded PyTorch policy."""
        self.policy = None
