# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Physical collection and dynamics shared by online learning and frozen evaluation."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch

from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
    build_transition_model,
    TransitionReplay,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import build_env

if TYPE_CHECKING:
    from .motion_tracking import MotionTrackingEnv, MeasuredStep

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


def build_model(env: MotionTrackingEnv, cfg: dict) -> KinematicWorldModel:
    """Keep the kinematic baseline and compact dynamics on the same state layout."""
    settings = KinematicWorldModelCfg(
        joint_names=env.names,
        resting_position=tuple(env.rest.tolist()),
        action_dim=env.task.dof,
        context_dim=env.context_dim,
        step_dt=env.step_dt,
        hidden_dims=tuple(cfg["hidden_dims"]),
        normalization_epsilon=cfg["normalization_epsilon"],
        amp_bfloat16=cfg["amp_bfloat16"],
        semi_implicit=cfg.get("semi_implicit"),
        body_loss=cfg.get("body_loss", 0.0),
        body_links=env.profile.tracked_links if cfg.get("body_loss") else (),
    )
    drives = ()
    if cfg.get("contact_features"):
        from xml.etree import ElementTree

        limits = env.profile.drives.get("max_effort")
        if not limits:
            # Some deployments keep torque bounds on the URDF joint only.
            limits = {
                joint.attrib["name"]: float(limit.attrib["effort"])
                for joint in ElementTree.fromstring(env.urdf).findall("joint")
                if (limit := joint.find("limit")) is not None
                and "effort" in limit.attrib
            }
        drives = tuple(
            (
                scale,
                env.profile.drives["stiffness"][name],
                env.profile.drives["damping"][name],
                limits[name],
            )
            for name, scale in zip(env.names, env.profile.scale, strict=True)
        )
    return build_transition_model(
        env.urdf,
        settings,
        device=env.device,
        kind=cfg["kind"],
        hidden_norm=cfg.get("hidden_norm"),
        substeps=env.solver_steps,
        body_frame=cfg.get("body_frame", False),
        drive_features=drives,
    )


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


def measure_step(
    env: MotionTrackingEnv, start: dict, action: torch.Tensor
) -> MeasuredStep:
    """Adapt named Gym states to RWM coordinates after one physical action."""
    from embodichain.extensions.models.dynamics.rwm.robot_state import pack_robot_state
    from .motion_tracking import MeasuredStep, _measured_env

    token = _measured_env.set(env)
    try:
        _, reward, terminated, truncated, info = env.step(action)
    finally:
        _measured_env.reset(token)
    state = pack_robot_state(start["state"])
    extras = dict(frame=start["frame"], previous_action=start["previous_action"])
    after = info["transition"]
    extras["usable"] = after["usable"] & torch.isfinite(state).all(-1)
    successor = after["state"]
    action = after["action"]
    control = after["setpoint_action"]
    return MeasuredStep(
        state,
        control,
        pack_robot_state(successor),
        reward,
        terminated,
        truncated,
        extras,
        control if env.task.cfg.setpoint_history else action,
    )


def measure(
    env: MotionTrackingEnv,
    replay: TransitionReplay,
    before: dict,
    action: torch.Tensor,
    flow: dict,
    generator: torch.Generator | None,
    *,
    before_publish: Callable[[], None] | None = None,
) -> MeasuredStep:
    """Record one pre-reset successor after readers of the old ring finish."""
    step = sample_transition(env, before, action, flow, generator)
    if before_publish is not None:
        before_publish()
    publish(replay, before, step)
    return step


def sample_transition(
    env: MotionTrackingEnv,
    before: dict,
    action: torch.Tensor,
    flow: dict,
    generator: torch.Generator | None,
) -> MeasuredStep:
    """Apply the same exploration during online training and prediction scoring."""
    noise = (
        torch.randn(
            action.shape, device=action.device, dtype=action.dtype, generator=generator
        )
        * flow["action_noise"]
    )
    noise[: round(env.num_envs * flow["deterministic_fraction"])] = 0
    clean = env.curriculum.clean_mask if env.curriculum is not None else None
    if clean is not None:
        noise.masked_fill_(clean[:, None], 0)
    return measure_step(env, before, action + noise)


def publish(replay: TransitionReplay, before: dict, step: MeasuredStep) -> None:
    """Commit the measured controls, context and terminal masks as a single row."""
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
