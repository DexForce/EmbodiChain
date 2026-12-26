# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""ANYmal-C flat-ground analytic contact benchmark and PPO throughput harness."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import newton
import numpy as np
import torch
import warp as wp
import yaml

import embodichain.extensions.tasks
from embodichain.extensions.solvers.physics.newton_neural.provider import (
    _physics_fingerprint,
)
from embodichain.extensions.tasks.locomotion.velocity.anymal_c_flat import (
    ANYmalCFlatEnv,
)
from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
    register_env,
)
from embodichain.learning.rl.runtime import build_gym_policy_runtime
from embodichain.utils.device_utils import current_warp_stream
from embodichain.utils.math import quat_apply_inverse

from ._artifacts import runtime_info, write_report

_TASK_DIR = (
    Path(embodichain.extensions.tasks.__file__).parent
    / "configs/tasks/locomotion/velocity/anymal_c_flat"
)
_FRAME_DT = 0.02


@wp.kernel
def _analytic_plane_contacts(
    body_q: wp.array(dtype=wp.transform),
    body_indices: wp.array(dtype=wp.int32),
    local_pos: wp.array(dtype=wp.vec3),
    local_axis: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=wp.float32),
    half_height: wp.array(dtype=wp.float32),
    threshold: wp.array(dtype=wp.float32),
    plane_normal: wp.vec3,
    plane_offset: float,
    num_links: int,
    hits: wp.array(dtype=wp.bool),
):
    """Test sphere/cylinder lowest-point distance against one static plane."""
    tid = wp.tid()
    link = tid % num_links
    body = body_indices[tid]
    xform = body_q[body]
    center = wp.transform_point(xform, local_pos[link])
    dist = wp.dot(center, plane_normal) - plane_offset
    h = half_height[link]
    r = radius[link]
    if h > 0.0:
        axis_w = wp.quat_rotate(wp.transform_get_rotation(xform), local_axis[link])
        proj = wp.abs(wp.dot(axis_w, plane_normal))
        sin_a = wp.sqrt(wp.max(0.0, 1.0 - proj * proj))
        support = h * proj + r * sin_a
    else:
        support = r
    hits[tid] = (dist - support) <= threshold[link]


class _AnalyticPlaneGroundContact:
    """Exact analytic sphere/cylinder vs static plane contact directly from body_q."""

    def __init__(
        self,
        sim: Any,
        foot_links: tuple[str, ...],
        illegal_links: tuple[str, ...],
    ) -> None:
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        self._device = sim.device
        self._backend = get_newton_backend(sim.get_world())
        if self._backend is None or self._backend.model is None:
            raise ValueError(
                "Analytic ground contact queries require a prepared Newton scene"
            )
        self._model = model = self._backend.model
        links = foot_links + illegal_links
        columns = {name: col for col, name in enumerate(links)}
        num_links = len(links)
        body_ids = np.full((sim.num_envs, num_links), -1, dtype=np.int32)
        for body, (label, world) in enumerate(
            zip(model.body_label, model.body_world.numpy(), strict=True)
        ):
            col = columns.get(label.rsplit("/", 1)[-1])
            if col is not None and 0 <= world < sim.num_envs:
                body_ids[world, col] = body
        if (body_ids < 0).any():
            raise ValueError(
                "Every tracked ANYmal-C link must exist in every Newton arena"
            )

        shape_body = model.shape_body.numpy()
        shape_type = model.shape_type.numpy()
        shape_scale = model.shape_scale.numpy()
        shape_xform = model.shape_transform.numpy()
        shape_margin = model.shape_margin.numpy()
        shape_gap = model.shape_gap.numpy()
        shape_world = model.shape_world.numpy()

        plane_ids = np.flatnonzero(
            (shape_body < 0) & (shape_type == int(newton.GeoType.PLANE))
        )
        if len(plane_ids) != 1:
            raise ValueError(
                f"Expected exactly one static ground plane, found {len(plane_ids)}"
            )
        p_id = int(plane_ids[0])
        p_xform = shape_xform[p_id]
        p_q = wp.quat(*(float(v) for v in p_xform[3:7]))
        n_vec = wp.quat_rotate(p_q, wp.vec3(0.0, 0.0, 1.0))
        p_pos = wp.vec3(*(float(v) for v in p_xform[:3]))
        self._plane_normal = n_vec
        self._plane_offset = float(wp.dot(n_vec, p_pos))
        plane_gap = float(shape_gap[p_id]) + float(shape_margin[p_id])

        local_pos = np.zeros((num_links, 3), dtype=np.float32)
        local_axis = np.zeros((num_links, 3), dtype=np.float32)
        radii = np.zeros(num_links, dtype=np.float32)
        half_heights = np.zeros(num_links, dtype=np.float32)
        thresholds = np.zeros(num_links, dtype=np.float32)

        world0_bodies = {int(body_ids[0, col]): col for col in range(num_links)}
        seen: set[int] = set()
        for s in range(model.shape_count):
            if shape_world[s] != 0:
                continue
            b = int(shape_body[s])
            if b not in world0_bodies:
                continue
            col = world0_bodies[b]
            if col in seen:
                raise ValueError(
                    f"Analytic plane contact expects one collider per link; duplicate on col {col}"
                )
            seen.add(col)
            st = int(shape_type[s])
            xf = shape_xform[s]
            local_pos[col] = xf[:3]
            q = wp.quat(*(float(v) for v in xf[3:7]))
            ax = wp.quat_rotate(q, wp.vec3(0.0, 0.0, 1.0))
            local_axis[col] = [ax[0], ax[1], ax[2]]
            if st == int(newton.GeoType.SPHERE):
                radii[col] = float(shape_scale[s][0])
                half_heights[col] = 0.0
            elif st in (int(newton.GeoType.CYLINDER), int(newton.GeoType.CAPSULE)):
                radii[col] = float(shape_scale[s][0])
                half_heights[col] = float(shape_scale[s][1])
            else:
                raise ValueError(
                    f"Unsupported collider type {newton.GeoType(st).name} for analytic plane query"
                )
            thresholds[col] = plane_gap + float(shape_gap[s]) + float(shape_margin[s])
        if len(seen) != num_links:
            raise ValueError(
                f"Expected analytic colliders for {num_links} links, matched {len(seen)}"
            )

        self._num_links = num_links
        self._body_indices = wp.array(
            body_ids.reshape(-1), dtype=wp.int32, device=model.device
        )
        self._local_pos = wp.array(local_pos, dtype=wp.vec3, device=model.device)
        self._local_axis = wp.array(local_axis, dtype=wp.vec3, device=model.device)
        self._radius = wp.array(radii, dtype=wp.float32, device=model.device)
        self._half_height = wp.array(
            half_heights, dtype=wp.float32, device=model.device
        )
        self._threshold = wp.array(thresholds, dtype=wp.float32, device=model.device)
        self._hits = torch.zeros(
            (sim.num_envs, num_links), dtype=torch.bool, device=self._device
        )
        self._hits_wp = wp.from_torch(self._hits.reshape(-1))

        feet = (sim.num_envs, len(foot_links))
        self.touching = torch.zeros(feet, dtype=torch.bool, device=self._device)
        self.first_contact = torch.zeros_like(self.touching)
        self.air_time = torch.zeros(feet, device=self._device)
        self.last_air_time = torch.zeros_like(self.air_time)
        self.illegal = torch.zeros(
            (sim.num_envs, len(illegal_links)), dtype=torch.bool, device=self._device
        )

    def sample(self, dt: float) -> None:
        if self._backend.model is not self._model:
            raise RuntimeError(
                "Recreate the ANYmal-C benchmark environment after a topology change"
            )
        stream = current_warp_stream(self._device)
        wp.launch(
            _analytic_plane_contacts,
            dim=self._hits.numel(),
            inputs=[
                self._backend.state_0.body_q,
                self._body_indices,
                self._local_pos,
                self._local_axis,
                self._radius,
                self._half_height,
                self._threshold,
                self._plane_normal,
                self._plane_offset,
                self._num_links,
                self._hits_wp,
            ],
            device=self._model.device,
            stream=stream,
        )
        foot_count = self.touching.shape[1]
        feet = self._hits[:, :foot_count]
        self.first_contact.copy_(feet & ~self.touching)
        self.air_time.add_(dt)
        self.last_air_time.copy_(
            torch.where(self.first_contact, self.air_time, self.last_air_time)
        )
        self.air_time.masked_fill_(feet, 0.0)
        self.touching.copy_(feet)
        self.illegal.copy_(self._hits[:, foot_count:])

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        rows = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._device, dtype=torch.long)
        )
        self.touching[rows] = False
        self.first_contact[rows] = False
        self.air_time[rows] = 0.0
        self.last_air_time[rows] = 0.0
        self.illegal[rows] = False


@register_env(
    "ANYmalCFlatNeuralBench-v1",
    max_episode_steps=ANYmalCFlatEnv.velocity_task_config.max_episode_steps,
    override=True,
    supports_rl=True,
)
class _ANYmalCFlatNeuralBenchEnv(ANYmalCFlatEnv):
    """Example-owned ANYmal-C flat benchmark using exact analytic plane contacts.

    Isolated from ``embodichain.extensions.tasks`` so experimental neural
    benchmarking does not alter the official ``ANYmalCFlatRL-v1`` task or MDP.
    """

    velocity_task_config = replace(
        ANYmalCFlatEnv.velocity_task_config,
        physics_dt=ANYmalCFlatEnv.velocity_task_config.control_dt,
    )

    def _initialize_contact_histories(self) -> None:
        self._ground_contacts = _AnalyticPlaneGroundContact(
            self.sim, self.foot_link_names, self.illegal_contact_link_names
        )
        self._illegal_force = torch.zeros(
            (self.num_envs, len(self.illegal_contact_link_names)), device=self.device
        )

    def _initialize_episode(
        self, env_ids: Sequence[int] | None = None, **kwargs: Any
    ) -> None:
        super()._initialize_episode(env_ids=env_ids, **kwargs)
        self._ground_contacts.reset(env_ids)

    def _update_sim_state(self, **kwargs: Any) -> dict[str, torch.Tensor] | None:
        with self._profiler.section("ground_contact_query"):
            self._ground_contacts.sample(self.step_dt)
        return super()._update_sim_state(**kwargs)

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
        # Map binary contact onto a force magnitude well above the 1 N threshold.
        self._illegal_force.copy_(
            self._ground_contacts.illegal.to(torch.float32) * 10.0
        )
        return {
            "base_lin_vel_b": quat_apply_inverse(root_quaternion, root_lin_vel_w),
            "base_ang_vel_b": quat_apply_inverse(root_quaternion, root_ang_vel_w),
            "projected_gravity_b": quat_apply_inverse(root_quaternion, gravity_w),
            "command": self.command,
            "joint_pos": state["qpos"][:, self.policy_joint_ids],
            "joint_vel": state["qvel"][:, self.policy_joint_ids],
            "joint_acc": self._joint_acceleration,
            # Match EmbodiChainVelocityEnv._common_state(); note that standalone
            # SolverNeRD does not compute actuator torques, so joint_qf remains
            # zero unless populated by the solver.
            "joint_torque": self.robot.get_qf()[:, self.policy_joint_ids],
            "action": self.locomotion_action,
            "last_action": self.last_locomotion_action,
            "episode_step": self._episode_step,
            "root_height": root_pose[:, 2],
            "foot_air_time": self._ground_contacts.air_time,
            "last_foot_air_time": self._ground_contacts.last_air_time,
            "first_foot_contact": self._ground_contacts.first_contact.to(torch.float32),
            "illegal_contact_force_by_body": self._illegal_force,
        }

    def close(self) -> None:
        if hasattr(self, "_ground_contacts"):
            del self._ground_contacts
        super().close()


def _quat_from_rpy(
    roll: float, pitch: float, yaw: float
) -> tuple[float, float, float, float]:
    """Return an XYZW unit quaternion for intrinsic ZYX Euler angles."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def _check_analytic_collision_parity(
    env: Any, backend: Any, steps: int = 32
) -> dict[str, Any]:
    """Compare _AnalyticPlaneGroundContact against newton.CollisionPipeline.

    Evaluates both detectors on identical pre-reset states across:
    1. Controlled touching and separated poses covering every foot, thigh, and
       the base link so terminal/illegal impacts always include positive and
       negative samples.
    2. Dynamic rollout steps with ``ignore_terminations=True`` so terminal base
       impacts are compared directly before any auto-reset.
    """
    model = backend.model
    links = env.foot_link_names + env.illegal_contact_link_names
    columns = {name: col for col, name in enumerate(links)}
    body_rows = np.full(model.body_count, -1, dtype=np.int32)
    for body, (label, world) in enumerate(
        zip(model.body_label, model.body_world.numpy(), strict=True)
    ):
        col = columns.get(label.rsplit("/", 1)[-1])
        if col is not None and 0 <= world < env.num_envs:
            body_rows[body] = world * len(links) + col
    shape_body = model.shape_body.numpy()
    ground = (shape_body < 0) & (model.shape_type.numpy() == int(newton.GeoType.PLANE))
    shape_rows = np.where(shape_body >= 0, body_rows[shape_body], -1).astype(np.int32)
    pairs = model.shape_contact_pairs.numpy()
    first, second = pairs.T
    keep = (ground[first] & (shape_rows[second] >= 0)) | (
        ground[second] & (shape_rows[first] >= 0)
    )
    pairs = pairs[keep]
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="explicit",
        shape_pairs_filtered=wp.array(pairs, dtype=wp.vec2i, device=model.device),
        reduce_contacts=False,
    )
    contacts = pipeline.contacts()
    analytic = _AnalyticPlaneGroundContact(
        env.sim, env.foot_link_names, env.illegal_contact_link_names
    )

    num_links = len(links)
    num_feet = len(env.foot_link_names)
    samples = np.zeros(num_links, dtype=np.int64)
    positives = np.zeros(num_links, dtype=np.int64)
    pred_positives = np.zeros(num_links, dtype=np.int64)
    false_positives = np.zeros(num_links, dtype=np.int64)
    false_negatives = np.zeros(num_links, dtype=np.int64)

    def _compare_current_state() -> None:
        pipeline.collide(backend.state_0, contacts)
        analytic.sample(_FRAME_DT)
        count = int(contacts.rigid_contact_count.numpy()[0])
        s0 = contacts.rigid_contact_shape0.numpy()[:count]
        s1 = contacts.rigid_contact_shape1.numpy()[:count]
        ref = np.zeros((env.num_envs, num_links), dtype=bool)
        for a, b in zip(s0, s1, strict=True):
            row = shape_rows[b] if ground[a] else shape_rows[a]
            if row >= 0:
                ref[row // num_links, row % num_links] = True
        pred = np.concatenate(
            (analytic.touching.cpu().numpy(), analytic.illegal.cpu().numpy()), axis=1
        )
        samples[:] += env.num_envs
        positives[:] += ref.sum(axis=0)
        pred_positives[:] += pred.sum(axis=0)
        false_positives[:] += (pred & ~ref).sum(axis=0)
        false_negatives[:] += (~pred & ref).sum(axis=0)

    # 1. Controlled separated and touching poses covering feet, base, and all four thighs.
    default_q = torch.tensor(
        env.velocity_task_config.default_joint_position,
        device=env.device,
        dtype=torch.float32,
    ).expand(env.num_envs, -1)
    zero_qvel = torch.zeros_like(default_q)
    zero_rvel = torch.zeros((env.num_envs, 6), device=env.device, dtype=torch.float32)
    controlled_poses = (
        (1.20, 0.0, 0.0, 0.0),  # airborne: all links separated
        (0.58, 0.0, 0.0, 0.0),  # nominal standing: feet on ground, illegal separated
        (0.085, 0.0, 0.0, 0.0),  # near-threshold separated base (r=0.075, thr=0.003)
        (0.07, 0.0, 0.0, 0.0),  # flat upright base touching + feet touching
        (0.07, math.pi, 0.0, 0.0),  # inverted base touching
        (0.20, 0.0, 0.55, 0.0),  # pitched nose-down: tilted base cylinder end touching
        (0.20, 0.0, -0.55, 0.0),  # pitched tail-down: tilted base cylinder end touching
        (0.24, 0.95, 0.25, 0.0),  # rolled +X: right thighs touching
        (0.24, -0.95, 0.25, 0.0),  # rolled -X: left thighs touching
        (0.24, 0.95, -0.25, 0.0),  # rolled +X pitched back: rear-right thigh touching
        (0.24, -0.95, -0.25, 0.0),  # rolled -X pitched back: rear-left thigh touching
    )
    for z_pos, roll, pitch, yaw in controlled_poses:
        pose = torch.zeros((env.num_envs, 7), device=env.device, dtype=torch.float32)
        pose[:, 2] = z_pos
        qx, qy, qz, qw = _quat_from_rpy(roll, pitch, yaw)
        pose[:, 3], pose[:, 4], pose[:, 5], pose[:, 6] = qx, qy, qz, qw
        env.robot.set_state(
            joint_ids=env._policy_joint_ids_for_write(),
            root_pose=pose,
            qpos=default_q,
            target_qpos=default_q,
            qvel=zero_qvel,
            root_velocity=zero_rvel,
            clear_dynamics=True,
        )
        _compare_current_state()

    # 2. Pre-reset dynamic rollout (ignore_terminations prevents BaseEnv auto-reset
    #    from hiding terminal base/thigh impacts before contact comparison).
    env.reset()
    prev_ignore = env.cfg.ignore_terminations
    env.cfg.ignore_terminations = True
    try:
        for _ in range(steps):
            env.step(torch.randn((env.num_envs, 12), device=env.device) * 0.8)
            _compare_current_state()
    finally:
        env.cfg.ignore_terminations = prev_ignore

    per_link = {}
    for col, name in enumerate(links):
        n = int(samples[col])
        fp = int(false_positives[col])
        fn = int(false_negatives[col])
        per_link[name] = {
            "samples": n,
            "positives": int(positives[col]),
            "predicted_positives": int(pred_positives[col]),
            "false_positives": fp,
            "false_negatives": fn,
            "agreement": (n - fp - fn) / max(n, 1),
        }
    foot_n = int(samples[:num_feet].sum())
    foot_err = int((false_positives[:num_feet] + false_negatives[:num_feet]).sum())
    illegal_n = int(samples[num_feet:].sum())
    illegal_err = int((false_positives[num_feet:] + false_negatives[num_feet:]).sum())
    return {
        "controlled_poses": len(controlled_poses),
        "dynamic_frames": steps,
        "frames": len(controlled_poses) + steps,
        "worlds": env.num_envs,
        "foot_contact_agreement": (foot_n - foot_err) / max(foot_n, 1),
        "illegal_contact_agreement": (illegal_n - illegal_err) / max(illegal_n, 1),
        "per_link": per_link,
    }


def setup_anymal_benchmark(
    output: Path,
    *,
    device: str = "cuda:0",
    seed: int = 42,
    contact_mode: str = "probes",
    precision: str = "fp16",
    outer_cuda_graph: bool = True,
    compile_model: bool = True,
    record_episode_outcomes: bool = False,
    train_updates: int = 0,
) -> dict[str, Any]:
    """Create a normalized ANYmal-C checkpoint and matched PPO benchmark configs."""
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend
    from newton_neural.contacts import ContactInputProbes, ContactInputSet
    from newton_neural.data import TrajectoryBatch
    from newton_neural.models import FlashNeRD
    from newton_neural.systems import SystemArticulation
    from newton_neural.training import LossOneStep, create_optimizer

    if contact_mode not in ("probes", "set"):
        raise ValueError(
            f"contact_mode must be 'probes' or 'set', got {contact_mode!r}"
        )

    output.mkdir(parents=True, exist_ok=True)
    discover_task_packages()
    execute_init_hooks()

    torch_device = torch.device(device)
    ppo_cfg = yaml.safe_load((_TASK_DIR / "agents/ppo.newton.yaml").read_text())
    ppo_cfg["trainer"]["gym_config"] = str((_TASK_DIR / "env.newton.yaml").resolve())
    checkpoint_path = output / f"anymal_c_{contact_mode}.pt"
    setup_envs = 64 if train_updates > 0 else 16
    win_len = 17
    setup_frames = 160 if train_updates > 0 else 48

    rt = build_gym_policy_runtime(
        ppo_cfg,
        device=torch_device,
        num_envs=setup_envs,
        headless=True,
        renderer="no-render",
        gpu_id=torch_device.index or 0,
        seed=seed,
    )
    try:
        env = rt.env.unwrapped
        backend = get_newton_backend(env.sim.get_world())
        model = backend.model
        system = SystemArticulation.from_model(model, control=("joint_target_q",))
        binding = system.bind(model)
        if contact_mode == "probes":
            contact_input = ContactInputProbes.from_model(
                model, system, bodies="*_FOOT"
            )
        else:
            contact_input = ContactInputSet.from_system(system)
        nerd = FlashNeRD(system, contact_input=contact_input, frame_dt=_FRAME_DT).to(
            torch_device
        )
        nerd.metadata = {
            "robot": "anymal_c",
            "contact_mode": contact_mode,
            "embodichain_physics_sha256": _physics_fingerprint(model, binding),
            "train_updates": train_updates,
            "note": (
                "Lightweight trained checkpoint for reset-matched Phase 2 throughput validation."
                if train_updates > 0
                else "Normalized architecture checkpoint for Phase 2 throughput validation."
            ),
        }

        pipeline = (
            newton.CollisionPipeline(
                model, broad_phase="explicit", reduce_contacts=False
            )
            if contact_input.reads_contacts
            else None
        )
        contacts = pipeline.contacts() if pipeline is not None else None
        sensor = contact_input.sensor(model, binding)
        frames: dict[str, list[torch.Tensor]] = {}
        done_steps: list[torch.Tensor] = []
        rt.env.reset(seed=seed)
        generator = torch.Generator(device=torch_device).manual_seed(seed)
        action_scale = 0.35 if train_updates > 0 else 0.25
        for _ in range(setup_frames):
            state = backend.state_0
            if pipeline is not None:
                pipeline.collide(state, contacts)
            # Clone zero-copy Warp/Torch state and contact views BEFORE stepping
            # so rt.env.step(act) cannot overwrite pre-step values in place.
            pre_state = {
                key: value.clone() for key, value in binding.read_state(state).items()
            }
            contact_frames = {
                key: value.clone()
                for key, value in sensor.update(state, contacts).items()
            }
            act = (
                torch.randn((setup_envs, 12), generator=generator, device=torch_device)
                * action_scale
            )
            _, _, terminated, truncated, _ = rt.env.step(act)
            # Capture the control applied during this step (valid on all
            # non-reset transitions filtered below).
            applied_control = {
                key: value.clone()
                for key, value in binding.read_control(backend.control).items()
            }
            frame_data = pre_state | applied_control | contact_frames
            for key, value in frame_data.items():
                frames.setdefault(key, []).append(value)
            done_steps.append(
                (
                    torch.as_tensor(terminated, device=torch_device, dtype=torch.bool)
                    | torch.as_tensor(truncated, device=torch_device, dtype=torch.bool)
                ).reshape(setup_envs)
            )

        stacked = {key: torch.stack(vals, dim=1) for key, vals in frames.items()}
        done_mask = torch.stack(done_steps, dim=1)  # [setup_envs, setup_frames]
        # Extract contiguous single-episode windows with zero internal resets so
        # every transition (t -> t+1) uses its exact applied command and never
        # fits an auto-reset jump.
        win_indices: list[tuple[int, int, bool]] = []
        done_cpu = done_mask.cpu().numpy()
        for world in range(setup_envs):
            for t0 in range(setup_frames - win_len + 1):
                if not done_cpu[world, t0 : t0 + win_len - 1].any():
                    is_ep_start = t0 == 0 or bool(done_cpu[world, t0 - 1])
                    win_indices.append((world, t0, is_ep_start))
        if not win_indices:
            raise RuntimeError(
                f"No reset-free {win_len}-frame windows collected during ANYmal-C setup"
            )
        win_worlds = torch.tensor(
            [w for w, _, _ in win_indices], device=torch_device, dtype=torch.long
        )
        win_starts = torch.tensor(
            [t for _, t, _ in win_indices], device=torch_device, dtype=torch.long
        )
        win_offsets = torch.arange(win_len, device=torch_device, dtype=torch.long)
        t_grid = win_starts[:, None] + win_offsets[None, :]
        w_grid = win_worlds[:, None].expand_as(t_grid)
        window_frames = {key: val[w_grid, t_grid] for key, val in stacked.items()}
        window_starts = torch.tensor(
            [s for _, _, s in win_indices], device=torch_device, dtype=torch.bool
        )
        nerd.fit_normalization(
            [TrajectoryBatch(window_frames, window_starts, _FRAME_DT)]
        )
        if train_updates > 0:
            nerd.train()
            loss_fn = LossOneStep(noise=0.05)
            optimizer = create_optimizer(nerd, lr=2e-3)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, train_updates
            )
            num_windows = len(win_indices)
            mini_batch = min(64, num_windows)
            for _ in range(train_updates):
                idx = torch.randint(
                    0,
                    num_windows,
                    (mini_batch,),
                    generator=generator,
                    device=torch_device,
                )
                sub = TrajectoryBatch(
                    {key: val[idx] for key, val in window_frames.items()},
                    window_starts[idx],
                    _FRAME_DT,
                )
                optimizer.zero_grad()
                loss = loss_fn(nerd, sub)
                loss.backward()
                optimizer.step()
                schedule.step()
            nerd.eval()
        nerd.save(checkpoint_path)

        parity = _check_analytic_collision_parity(env, backend, steps=32)
        del sensor, pipeline, contacts, backend, model
    finally:
        rt.close()

    # Write matched official DexUni and Newton Neural PPO configs.
    dexuni_env = yaml.safe_load((_TASK_DIR / "env.newton.yaml").read_text())
    dexuni_env["env"]["episode_context_in_info"] = False
    dexuni_env["env"]["record_episode_outcomes"] = record_episode_outcomes
    dexuni_env_path = output / "env.dexuni.yaml"
    dexuni_env_path.write_text(yaml.safe_dump(dexuni_env, sort_keys=False))

    dexuni_ppo = yaml.safe_load((_TASK_DIR / "agents/ppo.newton.yaml").read_text())
    dexuni_ppo["trainer"].update(
        gym_config=str(dexuni_env_path.resolve()),
        seed=seed,
        renderer="no-render",
        exp_name="anymal_c_flat_bench_dexuni",
    )
    dexuni_ppo_path = output / "ppo.dexuni.yaml"
    dexuni_ppo_path.write_text(yaml.safe_dump(dexuni_ppo, sort_keys=False))

    neural_env = yaml.safe_load((_TASK_DIR / "env.newton.yaml").read_text())
    neural_env.update(id="ANYmalCFlatNeuralBench-v1", sensor=[])
    neural_env["env"].update(
        sim_steps_per_control=1,
        episode_context_in_info=False,
        record_episode_outcomes=record_episode_outcomes,
    )
    neural_env["physics_config"].update(
        physics_dt=_FRAME_DT,
        num_substeps=1,
        use_cuda_graph=outer_cuda_graph,
        collision_cfg=(
            {"reduce_contacts": False, "broad_phase": "explicit"}
            if contact_mode == "set"
            else None
        ),
        solver_cfg={
            "solver_type": "newton_neural",
            "options": {
                "checkpoint": str(checkpoint_path.resolve()),
                "precision": precision,
                "compile": compile_model,
                "use_cuda_graph": not outer_cuda_graph,
            },
        },
    )
    neural_env_path = output / "env.newton_neural.yaml"
    neural_env_path.write_text(yaml.safe_dump(neural_env, sort_keys=False))

    neural_ppo = yaml.safe_load((_TASK_DIR / "agents/ppo.newton.yaml").read_text())
    neural_ppo["trainer"].update(
        gym_config=str(neural_env_path.resolve()),
        seed=seed,
        renderer="no-render",
        exp_name=f"anymal_c_flat_bench_newton_neural_{contact_mode}_{precision}",
    )
    neural_ppo_path = output / "ppo.newton_neural.yaml"
    neural_ppo_path.write_text(yaml.safe_dump(neural_ppo, sort_keys=False))

    report = {
        "checkpoint": str(checkpoint_path.resolve()),
        "contact_mode": contact_mode,
        "precision": precision,
        "outer_cuda_graph": outer_cuda_graph,
        "compile": compile_model,
        "record_episode_outcomes": record_episode_outcomes,
        "dexuni_ppo": str(dexuni_ppo_path.resolve()),
        "neural_ppo": str(neural_ppo_path.resolve()),
        "analytic_contact_parity": parity,
        "runtime": runtime_info(torch_device),
    }
    write_report(output / "setup.json", report)
    return report


def _median_or_none(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def _examples_parent() -> Path:
    """Return the parent directory of ``examples/`` (works in checkouts and wheels)."""
    return Path(__file__).resolve().parents[3]


def _find_repo_root() -> Path | None:
    """Locate an EmbodiChain source checkout with ``scripts/benchmark/rl/locomotion_ppo.py``."""
    candidates = [_examples_parent(), Path.cwd(), *Path.cwd().parents[:3]]
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / "scripts/benchmark/rl/locomotion_ppo.py").is_file():
            return resolved
    return None


def _trial_subprocess_spec(
    *,
    backend: str,
    cfg_path: str,
    run_dir: Path,
    envs: int,
    steps: int,
    warmup: int,
    updates: int,
    run_seed: int,
    profile: bool,
    repo_root: Path | None,
) -> tuple[list[str], Path | None, dict[str, str]]:
    """Build the child command, working directory, and PYTHONPATH for one trial."""
    sub_env = os.environ.copy()
    path_entries: list[str] = []
    if repo_root is not None:
        path_entries.append(str(repo_root))
    examples_parent = str(_examples_parent())
    if examples_parent not in path_entries:
        path_entries.append(examples_parent)
    existing_py = sub_env.get("PYTHONPATH", "")
    if existing_py:
        path_entries.append(existing_py)
    sub_env["PYTHONPATH"] = os.pathsep.join(path_entries)

    if repo_root is not None:
        cmd = [
            sys.executable,
            "-m",
            "scripts.benchmark.rl.locomotion_ppo",
            "--backend",
            backend,
            "--config",
            cfg_path,
            "--envs",
            str(envs),
            "--steps",
            str(steps),
            "--warmup",
            str(warmup),
            "--updates",
            str(updates),
            "--seed",
            str(run_seed),
            "--output",
            str(run_dir.resolve()),
        ]
        if backend == "newton_neural":
            cmd += ["--import-module", "examples.learning.newton_neural._anymal_bench"]
        if profile:
            cmd.append("--profile")
        return cmd, repo_root, sub_env

    # Installed wheel fallback: run the self-contained trial worker in this module
    # using only installed public EmbodiChain APIs (no scripts/ checkout needed).
    cmd = [
        sys.executable,
        "-m",
        "examples.learning.newton_neural._anymal_bench",
        "--backend",
        backend,
        "--config",
        cfg_path,
        "--envs",
        str(envs),
        "--steps",
        str(steps),
        "--warmup",
        str(warmup),
        "--updates",
        str(updates),
        "--seed",
        str(run_seed),
        "--output",
        str(run_dir.resolve()),
    ]
    if profile:
        cmd.append("--profile")
    return cmd, None, sub_env


_INITIAL_PID_NS_INODE = 0xEFFFFFFC


def _host_nvidia_smi_pid() -> int | None:
    """Resolve worker PID only when procfs exposes NVIDIA's host PID namespace."""
    try:
        if Path("/proc/self/ns/pid").stat().st_ino == _INITIAL_PID_NS_INODE:
            return os.getpid()
        if Path("/proc/1/ns/pid").stat().st_ino != _INITIAL_PID_NS_INODE:
            return None
        return int(Path("/proc/self").readlink().name)
    except (OSError, ValueError):
        return None


def _parse_process_gpu_mib(output: str, pid: int | None, gpu_uuid: str) -> float | None:
    """Extract exact GPU/PID process memory in MiB from nvidia-smi CSV output."""
    if pid is None:
        return None
    target_uuid = gpu_uuid.lower().removeprefix("gpu-")
    values: list[float] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        process_pid, memory, uuid = parts
        if uuid.lower().removeprefix("gpu-") != target_uuid:
            continue
        try:
            if int(process_pid) == pid:
                value = float(memory)
                if 0.0 <= value < float("inf"):
                    values.append(value)
        except ValueError:
            continue
    return max(values) if values else None


def _sample_process_gpu_mib(gpu_uuid: str, pid: int | None = None) -> float | None:
    """Sample process-wide CUDA VRAM (including DexSim/Newton/Warp) via nvidia-smi."""
    resolved_pid = _host_nvidia_smi_pid() if pid is None else pid
    if resolved_pid is None:
        return None
    try:
        query = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory,gpu_uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return _parse_process_gpu_mib(query.stdout, resolved_pid, gpu_uuid)


def _run_standalone_trial(argv: Sequence[str] | None = None) -> None:
    """Execute one isolated PPO benchmark trial using only installed SDK APIs."""
    from embodichain.lab.gym.utils.profiler import EnvProfiler, EnvProfilerCfg
    from embodichain.learning.rl.algo import build_algo
    from embodichain.learning.rl.utils.trainer import Trainer

    parser = argparse.ArgumentParser(description="Standalone ANYmal-C PPO trial runner")
    parser.add_argument("--backend", choices=("newton", "newton_neural"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ANYmal-C PPO throughput trials")
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    discover_task_packages()
    execute_init_hooks()

    cfg = yaml.safe_load(args.config.read_text())
    cfg["trainer"].update(
        num_envs=args.envs,
        buffer_size=args.steps,
        seed=args.seed,
    )
    mini_batches = int(cfg["algorithm"]["cfg"]["num_mini_batches"])
    if args.envs * args.steps < mini_batches or (args.envs * args.steps) % mini_batches:
        raise ValueError("Rollout size must be divisible by num_mini_batches")
    cfg["algorithm"]["cfg"]["batch_size"] = args.envs * args.steps // mini_batches

    gpu_uuid = str(torch.cuda.get_device_properties(device).uuid)
    gpu_pid = _host_nvidia_smi_pid()
    gpu_samples: list[float | None] = []

    def _record_vram_sample() -> None:
        torch.cuda.synchronize(device)
        gpu_samples.append(_sample_process_gpu_mib(gpu_uuid, pid=gpu_pid))

    runtime = build_gym_policy_runtime(
        cfg,
        device=device,
        num_envs=args.envs,
        headless=True,
        renderer=cfg["trainer"].get("renderer", "no-render"),
        gpu_id=0,
        seed=args.seed,
    )
    updates_log: list[dict[str, Any]] = []
    torch_peak_mib: float | None = None
    try:
        algorithm = build_algo(
            "ppo", cfg["algorithm"]["cfg"], runtime.policy, runtime.device
        )
        trainer = Trainer(
            policy=runtime.policy,
            env=runtime.env,
            algorithm=algorithm,
            buffer_size=args.steps,
            writer=None,
            eval_freq=0,
            save_freq=0,
            checkpoint_dir=str(args.output),
            exp_name=cfg["trainer"].get("exp_name", "anymal-ppo-trial"),
            use_wandb=False,
        )
        trainer.algorithm.bind_schedule(total_updates=args.warmup + args.updates)
        _record_vram_sample()
        torch.cuda.reset_peak_memory_stats(device)
        for index in range(args.warmup + args.updates):
            warming = index < args.warmup
            if index == args.warmup:
                _record_vram_sample()
                if args.profile:
                    env = runtime.env.unwrapped
                    env._profiler = env.sim.profiler = EnvProfiler(
                        EnvProfilerCfg(
                            sync_cuda=True,
                            warmup_steps=0,
                            output_path=str(args.output / "profile.json"),
                        ),
                        device,
                    )
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            trainer._collect_rollout()
            torch.cuda.synchronize(device)
            rollout_s = time.perf_counter() - t0
            batch = trainer.buffer.get(flatten=False)
            t1 = time.perf_counter()
            losses = trainer.algorithm.update(batch)
            torch.cuda.synchronize(device)
            update_s = time.perf_counter() - t1
            trainer.num_updates += 1
            if not all(math.isfinite(float(v)) for v in losses.values()):
                raise RuntimeError("Nonfinite PPO loss")
            entry: dict[str, Any] = {
                "warmup": warming,
                "rollout": {"wall_s": rollout_s},
                "ppo_update": {"wall_s": update_s},
            }
            if "done" in batch.keys():
                done = batch["done"][:, : args.steps]
                done_rows, done_frames = torch.stack(
                    (done.sum(), done.any(dim=0).sum())
                ).tolist()
                entry["done_rows"] = done_rows
                entry["done_frames"] = done_frames
            updates_log.append(entry)
            if not warming:
                _record_vram_sample()
        torch_peak_mib = torch.cuda.max_memory_allocated(device) / float(2**20)
    finally:
        runtime.close()

    measured = [u for u in updates_log if not u["warmup"]]
    rollout_total = sum(u["rollout"]["wall_s"] for u in measured)
    update_total = sum(u["ppo_update"]["wall_s"] for u in measured)
    transitions = args.envs * args.steps * len(measured)
    process_vram_peak_mib = (
        max(gpu_samples) if gpu_samples and None not in gpu_samples else None
    )
    result = {
        "backend": args.backend,
        "status": "passed",
        "num_envs": args.envs,
        "steps": args.steps,
        "warmup": args.warmup,
        "measured_updates": args.updates,
        "updates": updates_log,
        "summary": {
            "rollout_sps": transitions / rollout_total,
            "ppo_sps": transitions / (rollout_total + update_total),
            "rollout_ms": rollout_total * 1000.0 / len(measured),
            "update_ms": update_total * 1000.0 / len(measured),
            "gpu_process_sampled_peak_mib": process_vram_peak_mib,
            "torch_peak_allocated_mib": torch_peak_mib,
        },
    }
    write_report(args.output / "result.json", result)


def run_alternating_benchmark(
    output: Path,
    *,
    envs: int = 4096,
    steps: int = 24,
    warmup: int = 3,
    updates: int = 50,
    repeats: int = 3,
    seed: int = 42,
    contact_mode: str = "probes",
    precision: str = "fp16",
    outer_cuda_graph: bool = True,
    record_episode_outcomes: bool = False,
    with_profile: bool = True,
    train_updates: int = 0,
) -> dict[str, Any]:
    """Run alternating DexUni vs Newton Neural PPO throughput benchmarks."""
    repo_root = _find_repo_root()
    planned_paths = [
        output / "benchmark_summary.json",
        *(
            output / f"rep{rep}_{backend}"
            for rep in range(repeats)
            for backend in ("newton", "newton_neural")
        ),
        *(
            (output / "profile_newton", output / "profile_newton_neural")
            if with_profile
            else ()
        ),
    ]
    existing = [str(p) for p in planned_paths if p.exists()]
    if existing:
        raise FileExistsError(
            f"Benchmark output directory already contains prior results: {existing[0]}. "
            "Use a fresh --output directory."
        )
    setup = setup_anymal_benchmark(
        output / "setup",
        seed=seed,
        contact_mode=contact_mode,
        precision=precision,
        outer_cuda_graph=outer_cuda_graph,
        record_episode_outcomes=record_episode_outcomes,
        train_updates=train_updates,
    )
    dex_runs: list[dict[str, Any]] = []
    neu_runs: list[dict[str, Any]] = []

    def invoke(backend: str, cfg_path: str, run_dir: Path, run_seed: int, prof: bool):
        cmd, cwd, sub_env = _trial_subprocess_spec(
            backend=backend,
            cfg_path=cfg_path,
            run_dir=run_dir,
            envs=envs,
            steps=steps,
            warmup=warmup,
            updates=15 if prof else updates,
            run_seed=run_seed,
            profile=prof,
            repo_root=repo_root,
        )
        subprocess.run(cmd, check=True, cwd=cwd, env=sub_env)
        return json.loads((run_dir / "result.json").read_text())

    for rep in range(repeats):
        run_seed = seed + rep
        order = (
            (("newton", setup["dexuni_ppo"]), ("newton_neural", setup["neural_ppo"]))
            if rep % 2 == 0
            else (
                ("newton_neural", setup["neural_ppo"]),
                ("newton", setup["dexuni_ppo"]),
            )
        )
        for backend, cfg_path in order:
            run_dir = output / f"rep{rep}_{backend}"
            res = invoke(backend, cfg_path, run_dir, run_seed, prof=False)
            summary = res["summary"]
            measured = [u for u in res["updates"] if not u["warmup"]]
            entry = {
                "repeat": rep,
                "seed": run_seed,
                "rollout_sps": summary["rollout_sps"],
                "ppo_sps": summary["ppo_sps"],
                "rollout_ms": summary["rollout_ms"],
                "update_ms": summary["update_ms"],
                "vram_peak_mib": summary["gpu_process_sampled_peak_mib"],
                "mean_done_frames": statistics.mean(u["done_frames"] for u in measured),
                "mean_done_rows": statistics.mean(u["done_rows"] for u in measured),
            }
            if backend == "newton":
                dex_runs.append(entry)
            else:
                neu_runs.append(entry)

    profiles: dict[str, dict[str, float]] = {}
    if with_profile:
        for backend, cfg_path in (
            ("newton", setup["dexuni_ppo"]),
            ("newton_neural", setup["neural_ppo"]),
        ):
            prof_dir = output / f"profile_{backend}"
            invoke(backend, cfg_path, prof_dir, seed, prof=True)
            sec = json.loads((prof_dir / "profile.json").read_text())["sections"]
            profiles[backend] = {
                key: round(sec[key]["mean_ms"], 4)
                for key in (
                    "step",
                    "step.sim_update",
                    "step.sim_update.physics_steps.world_update",
                    "step.sim_update.physics_steps.after_substep",
                    "step.update_sim_state",
                    "step.update_sim_state.ground_contact_query",
                    "step.get_obs",
                    "step.reward",
                    "step.auto_reset",
                    "step.auto_reset.initialize_episode",
                    "step.auto_reset.get_obs",
                )
                if key in sec
            }

    dex_ppo_med = statistics.median(r["ppo_sps"] for r in dex_runs)
    neu_ppo_med = statistics.median(r["ppo_sps"] for r in neu_runs)
    dex_roll_med = statistics.median(r["rollout_sps"] for r in dex_runs)
    neu_roll_med = statistics.median(r["rollout_sps"] for r in neu_runs)
    paired_speedups = [
        n["ppo_sps"] / d["ppo_sps"] for d, n in zip(dex_runs, neu_runs, strict=True)
    ]
    report = {
        "protocol": {
            "envs": envs,
            "steps": steps,
            "warmup": warmup,
            "updates": updates,
            "repeats": repeats,
            "contact_mode": contact_mode,
            "precision": precision,
            "outer_cuda_graph": outer_cuda_graph,
            "record_episode_outcomes": record_episode_outcomes,
        },
        "analytic_contact_parity": setup["analytic_contact_parity"],
        "dexuni": {
            "median_ppo_sps": round(dex_ppo_med, 1),
            "median_rollout_sps": round(dex_roll_med, 1),
            "median_rollout_ms": round(
                statistics.median(r["rollout_ms"] for r in dex_runs), 2
            ),
            "median_vram_peak_mib": _median_or_none(
                [r["vram_peak_mib"] for r in dex_runs]
            ),
            "runs": dex_runs,
        },
        "newton_neural": {
            "median_ppo_sps": round(neu_ppo_med, 1),
            "median_rollout_sps": round(neu_roll_med, 1),
            "median_rollout_ms": round(
                statistics.median(r["rollout_ms"] for r in neu_runs), 2
            ),
            "median_vram_peak_mib": _median_or_none(
                [r["vram_peak_mib"] for r in neu_runs]
            ),
            "runs": neu_runs,
        },
        "speedup": {
            "median_ppo_speedup": round(statistics.median(paired_speedups), 4),
            "ratio_of_medians_ppo": round(neu_ppo_med / dex_ppo_med, 4),
            "ratio_of_medians_rollout": round(neu_roll_med / dex_roll_med, 4),
            "paired_ppo_speedups": [round(s, 4) for s in paired_speedups],
        },
        "profiles_ms": profiles,
        "runtime": setup["runtime"],
    }
    write_report(output / "benchmark_summary.json", report)
    print(json.dumps(report["speedup"], indent=2))
    return report


if __name__ == "__main__":
    _run_standalone_trial()
