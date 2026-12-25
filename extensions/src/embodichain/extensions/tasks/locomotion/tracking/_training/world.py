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

"""Physical collection and dynamics shared by online learning and frozen evaluation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
    TransitionReplay,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import build_env

if TYPE_CHECKING:
    from ..motion_tracking import MotionTrackingEnv, _MeasuredStep

__all__: list[str] = []


def build_measured_env(gym: dict, flow: dict) -> MotionTrackingEnv:
    """Apply the physical deployment and initialize the run's random stream."""
    torch.manual_seed(flow["seed"])
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = flow.get("tf32", False)
    torch.backends.cudnn.allow_tf32 = flow.get("tf32", False)
    gym["env"]["extensions"]["motion_tracking"].setdefault(
        "compile_mode", flow["execution"]["compile_mode"]
    )
    cfg = config_to_cfg(gym)
    cfg.episode_context_in_info = flow.get("episode_context_in_info", False)
    cfg.init_rollout_buffer = False
    return build_env(gym["id"], base_env_cfg=cfg)


def model_error_weights(
    joint_weights: tuple[float, ...], device: torch.device
) -> tuple[float, ...] | None:
    """Normalize joint penalties for position and velocity after the root channels."""
    if not joint_weights:
        return None
    w = torch.tensor(joint_weights, device=device).clamp(0.25, 4)
    w = w / w.mean()
    return tuple(torch.cat((w.new_ones(12), w, w)).cpu().tolist())


def build_model(env: MotionTrackingEnv, cfg: dict) -> KinematicWorldModel:
    """Keep the kinematic baseline and compact dynamics on the same state layout."""
    model_type, config_type = KinematicWorldModel, KinematicWorldModelCfg
    options = {}
    if cfg["kind"] == "structured":
        from embodichain.extensions.models.dynamics.rwm._structured import (
            StructuredCfg,
            StructuredModel,
        )

        model_type, config_type = StructuredModel, StructuredCfg
        options.update(hidden_norm=cfg["hidden_norm"], substeps=env.solver_steps)
    options["step_dt"] = env.step_dt
    return model_type(
        env.urdf,
        config_type(
            **options,
            joint_names=env.names,
            resting_position=tuple(env.rest.tolist()),
            action_dim=env.task.dof,
            context_dim=env.context_dim,
            hidden_dims=tuple(cfg["hidden_dims"]),
            normalization_epsilon=cfg["normalization_epsilon"],
            amp_bfloat16=cfg["amp_bfloat16"],
        ),
    ).to(env.device)


def build_replay(
    env: MotionTrackingEnv,
    model: KinematicWorldModel,
    *,
    capacity: int,
    seed: int,
    record_actions: bool = False,
) -> TransitionReplay:
    """Allocate measured rows, with optional actions for reward diagnostics."""
    extras = dict(
        frame=(None, torch.int64),
        previous_action=(env.task.dof, torch.float32),
        usable=(None, torch.bool),
    )
    if record_actions:
        extras["policy_action"] = (env.task.dof, torch.float32)
    return TransitionReplay(
        capacity,
        env.num_envs,
        model.state_dim,
        model.cfg.action_dim,
        context_dim=env.context_dim,
        device=env.device,
        seed=seed + 1,
        extra_fields=extras,
    )


def exploration_generator(device: torch.device, seed: int) -> torch.Generator:
    """Keep paired exploration independent of sampling and network construction."""
    return torch.Generator(device=device).manual_seed(seed + 4)


def measure(
    env: MotionTrackingEnv,
    replay: TransitionReplay,
    before: dict,
    action: torch.Tensor,
    flow: dict,
    generator: torch.Generator | None,
) -> _MeasuredStep:
    """Apply the same exploration and record pre-reset successors in both paths."""
    noise = (
        torch.randn(
            action.shape, device=action.device, dtype=action.dtype, generator=generator
        )
        * flow["action_noise"]
    )
    noise[: round(env.num_envs * flow["deterministic_fraction"])] = 0
    step = env._measured_step(before, action + noise)
    if "policy_action" in replay.extra_fields:
        step.extras["policy_action"] = step.policy_action
    replay.append(
        step.state,
        step.control,
        step.successor,
        context=before.get("context"),
        terminated=step.terminated,
        truncated=step.truncated,
        extras=step.extras,
    )
    return step
