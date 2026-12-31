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
"""Transfer only pose terms defined on the existing Isaac Lab state.

The simulator owns dynamics, actions, observations, reset logic, original task
metrics and curriculum. No contact or controller outputs are fabricated.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

__all__ = ["install_reward"]


def _axis_delta(q: Tensor) -> Tensor:
    """Object local Z minus target Z, using xyzw."""
    x, y, z, w = q.unbind(1)
    return 2 * torch.stack((x * z + w * y, y * z - w * x, -x * x - y * y), 1)


def _center(base: Tensor, q: Tensor, gaussian: bool) -> Tensor:
    # Translate from part base to the 68 mm reference in assembly_contact.py.
    distance = (base + 0.068 * _axis_delta(q))[:, :2].norm(dim=1)
    tilt = 2 * q[:, :2].norm(dim=1)
    if gaussian:
        return 1.5 * torch.exp(
            -0.5 * ((distance / 0.00065).square() + (tilt / 0.045).square())
        )
    return 1.5 * torch.exp(-1150 * distance - 24 * tilt)


def _keypoints(
    base: Tensor, delta: Tensor, half: float, terms: tuple[tuple[float, float], ...]
) -> Tensor:
    outer = half * delta
    pts = torch.stack((-outer, -outer / 3, outer / 3, outer), 1)
    d = (base[:, None] + pts).norm(dim=-1).mean(dim=1)

    def kernel(a: float, b: float) -> Tensor:
        t = torch.exp(-a * d)
        return t / (1 + b * t + t.square())

    return sum(kernel(a, b) for a, b in terms)


def _peg(base: Tensor, q: Tensor) -> Tensor:
    """Factory PegInsert. The base is the bottom of the 50 mm shaft."""
    delta = _axis_delta(q)
    radial = base[:, :2].norm(dim=1)
    near = radial < 0.0025
    z = base[:, 2]
    score = _keypoints(base, delta, 0.075, ((5, 4), (50, 2), (100, 0)))
    score = score + (near & (z < 0.0225)) + (near & (z < 0.001))
    tip = base[:, :2] * 1000
    center = tip + 25 * delta[:, :2]
    depth = 25 - z * 1000
    r = tip.square().sum(1) / 0.257**2
    align = 1 / (1 + r + center.square().sum(1) / 0.6**2)
    score = score + 0.03 / (1 + r) + 0.55 * torch.sigmoid((depth + 0.5) / 1.5) * align
    score = (
        score
        + 0.35 * torch.sigmoid((depth + 1.5) / 0.6)
        + 0.45 * torch.sigmoid((depth - 24.08) / 0.12)
    )

    # Retain measured alignment and stroke. The local pad-wall pair IDs,
    # filtered target, and grip calibration are absent on the Lab side.
    def distance(v: Tensor, width: float) -> Tensor:
        return (v.square().sum(1) + width**2).sqrt() - width

    t = ((depth + 0.5) / 2).clamp(0, 1)
    score = score - t.square() * (3 - 2 * t) * 0.45 * (
        distance(center, 0.10) + distance(tip, 0.057)
    )
    tilt = (center - tip).square().sum(1)
    deficit = 0.2 * torch.nn.functional.softplus((24.1 - depth) / 0.2)
    return (
        score
        + 0.65 * torch.sigmoid((depth + 1.2) / 0.6)
        + 0.90 * (1 - deficit / 26.1)
        - 0.12 * tilt / (0.08**2 + tilt)
    )


def _forge_peg(base: Tensor, q: Tensor, old: Tensor, fingers: Tensor) -> Tensor:
    midpoint = base + 0.025 * _axis_delta(q)
    xy = torch.exp(-2000 * midpoint[:, :2].norm(dim=1))
    hold = torch.exp(-800 * (fingers - 0.003993).abs().sum(1))
    tilt = q[:, :2].norm(dim=1)
    depth = 25 - 1000 * midpoint[:, 2]
    progress = (old[:, 2] - midpoint[:, 2]) * 1000
    return (
        2 * xy
        + 1.5 * hold
        + 1.5 * torch.exp(-80 * tilt)
        + 5 * (depth / 25).clamp(-0.15, 1) * xy
        + 6 * torch.exp(-(depth - 25).abs()) * hold * xy
        + 2 * progress.clamp(-1, 1) * xy
    )


def _nut(
    base: Tensor,
    q: Tensor,
    yaw: Tensor,
    pitch: float,
    step: Tensor,
    previous: Tensor,
    forge: bool,
) -> Tensor:
    """NutThread original frame, omitting unobserved spindle and command terms."""
    delta = _axis_delta(q)
    radial = base[:, :2].norm(dim=1)
    upper = 0.375 * pitch - base[:, 2]
    valid = (radial < 0.0025) & (upper > 0) & (yaw < 0)
    carrier = base + 0.068 * delta
    # The pitch-based target is half a pitch below the local one-turn origin.
    lower = carrier[:, 2] - 0.5 * pitch + 0.00035
    lateral = (carrier[:, :2] / 0.00065).square().sum(1)
    if not forge:
        kp = _keypoints(base, delta, 0.025, ((100, 2), (500, 2), (1500, 0)))
        score = kp + ((radial < 0.0025) & (base[:, 2] < 0.5 * pitch)) + valid
        score = score + 0.03 * _center(base, q, True)
        return (
            score
            - 0.35 * torch.log1p((-lower / 0.0001).relu().square())
            - 0.25 * torch.log1p(lateral + (radial / 0.00065).square())
        )
    # Coordinated FORGE C0. The local 450/600-step extension does not run
    # after Lab's timeout. Evaluate the terms on the actual step only.
    gate = (
        torch.sigmoid(upper / 25e-6)
        * torch.sigmoid((0.0025 - radial) / 0.00015)
        * torch.sigmoid(-yaw.sin() / 0.06)
        * torch.sigmoid(lower / 25e-6)
    )
    phase = ((step - 320) / 130).clamp(0, 1)
    depth = torch.log1p(((lower - upper) / 0.0012).square())
    value = (
        -0.12 * depth
        - 0.05 * torch.log1p(lateral)
        + 0.2 * phase.square() * (3 - 2 * phase) * gate
    )
    change = value - torch.where(step <= 1, 0.0, previous)
    previous.copy_(value)
    return 64 * (
        change
        + ((step >= 443) & (step <= 450)) * 0.65 * gate / 8
        + (0.75 * (step == 449) + 0.25 * (step == 450)) * valid
    )


def _factory_pose(env: Any) -> tuple[Tensor, Tensor]:
    from isaaclab_tasks.contrib.factory import factory_utils as f

    cfg = env.cfg_task
    held = env.scene["held_asset"].data
    fixed = env.scene["fixed_asset"].data
    args = (cfg.name, cfg.fixed_asset_cfg, env.num_envs, env.device)
    pos, rot = f.get_held_base_pose(
        held.root_pos_w.torch - env.scene.env_origins, held.root_quat_w.torch, *args
    )
    target, quat = f.get_target_held_base_pose(
        fixed.root_pos_w.torch - env.scene.env_origins, fixed.root_quat_w.torch, *args
    )
    from isaaclab.utils.math import subtract_frame_transforms

    return subtract_frame_transforms(target, quat, pos, rot)


def _manager_pose(env: Any, task: str) -> tuple[Tensor, Tensor]:
    from isaaclab.utils.math import subtract_frame_transforms, combine_frame_transforms

    if task == "nist":
        ctx = env.termination_manager.get_term_cfg("progress_context").func
        hp, hq = ctx.held_asset_offset.apply(ctx.held_asset)
        fp, fq = ctx.profile.assembled_offset.apply(ctx.fixed_asset)
        return subtract_frame_transforms(fp, fq, hp, hq)
    # Respect the active gear selected by the unmodified deployment.
    kinds = ("gear_small", "gear_medium", "gear_large")
    bodies = [env.scene["factory_" + k].data for k in kinds]
    index = env._gear_type_manager.get_all_gear_type_indices()
    rows = torch.arange(env.num_envs, device=env.device)
    hp = torch.stack([b.root_link_pos_w.torch for b in bodies], 1)[rows, index]
    hq = torch.stack([b.root_link_quat_w.torch for b in bodies], 1)[rows, index]
    fixed = env.scene["factory_gear_base"].data
    offsets = hp.new_tensor([env.cfg.gear_offsets[k] for k in kinds])[index]
    # The assembled gear and base USDs share their root origin. Reference
    # the same shaft point in each frame, including any gear tilt.
    target, tq = combine_frame_transforms(
        fixed.root_link_pos_w.torch, fixed.root_link_quat_w.torch, offsets
    )
    current, cq = combine_frame_transforms(hp, hq, offsets)
    return subtract_frame_transforms(target, tq, current, cq)


def install_reward(env: Any, task: str) -> None:
    """Preserve native diagnostics and change only the returned training signal."""
    from isaaclab.utils.math import subtract_frame_transforms, euler_xyz_from_quat

    if task in ("nist", "ur10e_140", "ur10e_85", "rizon4s"):
        manager = env.reward_manager
        original = manager.compute

        def pose_reward(dt: float) -> Tensor:
            original(dt=dt)
            pos, quat = _manager_pose(env, task)
            return _center(pos, quat, task == "nist")

        manager.compute = pose_reward
        return
    native = env._get_rewards
    previous = torch.zeros(env.num_envs, device=env.device)
    old = torch.empty((env.num_envs, 3), device=env.device)
    if task == "forge_pin":
        pre = env._pre_physics_step
        ids = [
            env.scene["robot"].joint_names.index("panda_finger_joint" + str(i))
            for i in (1, 2)
        ]

        def before(action: Tensor) -> None:
            pos, rot = _factory_pose(env)
            old.copy_(pos + 0.025 * _axis_delta(rot))
            pre(action)

        env._pre_physics_step = before

    def adapted() -> Tensor:
        native()
        if task in ("automate", "disassemble"):
            pos, q = subtract_frame_transforms(
                env.fixed_pos, env.fixed_quat, env.held_pos, env.held_quat
            )
            if task == "disassemble":
                return _center(pos, q, True)
            # The source uses separately fitted SDF points and reference paths.
            # Only the four-keypoint success term is shared exactly.
            outer = 0.075 * _axis_delta(q)
            points = torch.stack((-outer, -outer / 3, outer / 3, outer), 1)
            error = (pos[:, None] + points).norm(dim=-1).mean(1)
            return (
                (pos[:, 2] > 0) & (pos[:, 2] < env.disassembly_dists) & (error < 0.015)
            ).float()
        pos, q = _factory_pose(env)
        if task in ("gear", "forge_gear"):
            return _center(pos, q, task == "forge_gear")
        if task == "pin":
            return _peg(pos, q)
        if task == "forge_pin":
            return _forge_peg(
                pos, q, old, env.scene["robot"].data.joint_pos.torch[:, ids]
            )
        if task in ("nut", "forge_nut"):
            yaw = euler_xyz_from_quat(env.fingertip_midpoint_quat)[2]
            return _nut(
                pos,
                q,
                yaw,
                env.cfg_task.fixed_asset_cfg.thread_pitch,
                env.episode_length_buf,
                previous,
                task == "forge_nut",
            )
        raise ValueError(task)

    env._get_rewards = adapted
