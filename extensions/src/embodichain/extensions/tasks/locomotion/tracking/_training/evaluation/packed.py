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

"""Evaluate packed actor snapshots in fresh physical scenes and record portable replays."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from embodichain.extensions.models.dynamics.rwm.robot_state import pack_robot_state
from ..._task import MotionTrackingTask
from ..._packed import _state
from ...motion_tracking import MotionTrackingEnv

from .metrics import clip_metrics
from .rollout import record_trajectory, rollout
from ..backends import packed as backend, verify_deployment
from .protocol import (
    TRIALS,
    challenge_windows,
    summarize_tracking,
    turn_scores,
    contact_protocol,
    contact_reference_task,
    contact_score,
)

__all__: list[str] = []


def _initial(e: MotionTrackingEnv, f: Tensor) -> tuple[Tensor, Tensor]:
    idx = (
        f[:, None] + torch.arange(1 - e.task.cfg.history_steps, 1, device=e.device)
    ).maximum(e.packed.lo[f, None])
    state = _state(e.packed.reference[idx])
    return e.packed.reference[f], e.task.observation(
        state, torch.zeros_like(state["q"]), torch.zeros_like(e.rest)
    )


def _roll(
    e: MotionTrackingEnv,
    actor: Any,
    starts: list[int],
    lengths: list[int],
    *,
    record: bool,
) -> tuple:
    """Freeze each row on its first failure. Never reset in the middle of a clip."""
    count = len(starts)
    pad = e.num_envs - count
    f = torch.tensor(starts + [starts[0]] * pad, device=e.device)
    end = f + torch.tensor(lengths + [1] * pad, device=e.device) - 1
    x, h = _initial(e, f)
    active = f < end
    valid = torch.ones_like(f)
    if record:
        xs = x.new_empty((max(lengths), count, x.shape[-1]))
        xs[0] = x[:count]
        actions = x.new_empty((max(lengths) - 1, count, *e.single_action_space.shape))
    bad = torch.zeros_like(active)
    failed = torch.zeros_like(active)

    def advance(step: int, a: Tensor, active: Tensor) -> Tensor:
        nonlocal x, h, f, bad, valid, failed
        nx, ok = e.packed.advance(x, f, a)
        ok = ok & nx.isfinite().all(1) & a.isfinite().all(1)
        bad |= active & ~ok
        nf = torch.minimum(f + 1, end)
        fail, _ = e.task.termination(_state(nx), _state(e.packed.reference[nf]))
        measured = active & ok
        failed |= measured & fail
        valid += measured
        x = torch.where(measured[:, None], nx, x)
        f = torch.where(measured, nf, f)
        proprio = e.task.observation(_state(x), a, torch.zeros_like(e.rest))
        h = torch.cat((h[:, 1:], proprio[:, None]), 1)
        if record:
            xs[step] = x[:count]
            actions[step - 1] = a[:count]
        return measured & ~fail & (f < end)

    rollout(
        actor,
        lambda: e.packed.observe(_state(x), f, h, actor_only=True),
        advance,
        active,
        max(lengths) - 1,
        check_every=64,
    )
    if bad.any():
        raise FloatingPointError("Non-finite packed rollout or contacts")
    return (
        valid[:count].tolist(),
        failed[:count].tolist(),
        xs if record else None,
        actions if record else None,
    )


def _hard_cases(
    e: MotionTrackingEnv, actor: Any, jobs: list[tuple[int, int]]
) -> list[int]:
    hits = []
    for i in range(0, len(jobs), e.num_envs):
        starts, lengths = map(list, zip(*jobs[i : i + e.num_envs]))
        _, failed, _, _ = _roll(e, actor, starts, lengths, record=False)
        hits.extend(not stopped for stopped in failed)
    return np.asarray(hits, dtype=int).reshape(-1, TRIALS).sum(1).tolist()


def _foot_spheres(model: Any, feet: tuple[str, ...]) -> list[np.ndarray]:
    """The slip calculation uses the lowest point of spherical collision pads."""
    import mujoco as mj

    pads = []
    for name in feet:
        ids = np.flatnonzero(model.geom_bodyid == model.body("arena_0_" + name).id)
        if not len(ids) or not (model.geom_type[ids] == mj.mjtGeom.mjGEOM_SPHERE).all():
            raise ValueError(
                f"Contact scoring requires spherical pads on foot {name!r}"
            )
        pads.append(ids)
    return pads


def _contact_metrics(e: MotionTrackingEnv, links: Any) -> tuple[Tensor, float]:
    profile = e.profile
    head = e.kin.link_names.index(profile.head)
    x_offset, z_offset, radius, extent = profile.head_geometry
    z = links.rotation[:, head, 2]
    gap = (
        links.position[:, head, 2]
        + z[:, 0] * x_offset
        + z[:, 2] * z_offset
        - radius
        - extent * z[:, 0].abs()
    )
    speed = []
    near = []
    for name, ids in zip(
        profile.feet, _foot_spheres(e.packed.model, profile.feet), strict=True
    ):
        j = e.kin.link_names.index(name)
        centers = e.rest.new_tensor(e.packed.model.geom_pos[ids])
        offset = centers @ links.rotation[1:, j].transpose(-1, -2)
        offset[:, :, 2] -= e.rest.new_tensor(e.packed.model.geom_size[ids, 0])
        velocity = links.linear_velocity[1:, j, None] + torch.cross(
            links.angular_velocity[1:, j, None].expand_as(offset), offset, dim=-1
        )
        speed.append(velocity[:, :, :2].norm(dim=-1))
        near.append(links.position[1:, j, None, 2] + offset[:, :, 2] <= 0.001)
    mask = torch.cat(near, 1)
    return gap, float((torch.cat(speed, 1) * mask).sum() / mask.sum().clamp_min(1))


def _metrics(
    e: MotionTrackingEnv,
    original: MotionTrackingTask | None,
    x: Tensor,
    ref: Tensor,
    a: Tensor,
    failed: bool,
) -> dict:
    gap, slip = (
        _contact_metrics(e, e.task.links(_state(x)))
        if original is not None
        else (None, None)
    )
    post, expected = _state(x[1:]), _state(ref[1 : len(x)])
    prev = torch.cat((torch.zeros_like(a[:1]), a[:-1]))
    official, _ = e.task.reward(post, expected, a, prev)
    task_return = float(official.sum() / ((len(ref) - 1) * e.task.max_step_reward))
    score = (
        contact_score(original, post, expected, a, prev, gap, len(ref) - 1)
        if original is not None
        else task_return
    )
    actual, target = x.cpu().numpy(), ref.cpu().numpy()
    errors = e.task.tracking_errors(post, expected)
    stats = clip_metrics(
        {key: val.sum() for key, val in errors.items()},
        actual[:, :3] - target[: len(x), :3],
        e.step_dt,
        len(ref) - 1,
        failed,
    )
    return dict(
        **stats,
        first_failure_frame=len(x) - 1 if failed else None,
        joint_rmse_rad=float((post["q"] - expected["q"]).square().mean().sqrt()),
        normalized_return=score,
        task_return=task_return,
        slip_mps=slip,
        head_contact_frames=int((gap < 0).sum()) if gap is not None else None,
        min_head_gap_m=float(gap.min()) if gap is not None else None,
        turns=turn_scores(actual, target),
    )


@torch.no_grad()
def evaluate(
    e: MotionTrackingEnv,
    actor: Any,
    *,
    cap: int | None = None,
    record: Path | None = None,
) -> dict:
    """Score all selected clips from their first frame with unchanged denominators."""
    if cap is not None and cap < 2:
        raise ValueError("A frame cap needs at least two frames")
    protocol = contact_protocol(e.cfg.extensions)
    original = contact_reference_task(e) if protocol else None
    anchors = protocol.starts(e.motion) if protocol and cap is None else []
    starts = e.motion.starts.tolist()
    lengths = e.motion.lengths.tolist()
    if record:
        dims = (max(min(n, cap or n) for n in lengths), len(starts))
        actual = np.zeros((*dims, 18 + 2 * e.task.dof), np.float32)
        target = np.zeros_like(actual)
        active = np.zeros(dims, bool)
    rows = []
    train, amp = actor.training, actor.cfg.amp_bfloat16
    actor.eval()
    actor.cfg.amp_bfloat16 = False
    try:
        for off in range(0, len(starts), e.num_envs):
            block = starts[off : off + e.num_envs]
            limits = [min(n, cap or n) for n in lengths[off : off + e.num_envs]]
            valid, failed, xs, acts = _roll(e, actor, block, limits, record=True)
            for j, n in enumerate(valid):
                i = off + j
                ref = e.packed.reference[block[j] : block[j] + lengths[i]]
                x = xs[:n, j]
                row = _metrics(e, original, x, ref, acts[: n - 1, j], failed[j])
                rows.append(dict(clip=e.motion.names[i], **row))
                if record:
                    actual[:n, i] = pack_robot_state(_state(x)).cpu().numpy()
                    target[:n, i] = pack_robot_state(_state(ref[:n])).cpu().numpy()
                    active[:n, i] = True
        hits = (
            _hard_cases(e, actor, challenge_windows(starts, anchors)) if anchors else []
        )
    finally:
        actor.cfg.amp_bfloat16 = amp
        actor.train(train)
    if record:
        record_trajectory(record, e, actual, target, active)
    return dict(
        protocol=protocol.to_dict() if protocol else {"protocol": "task"},
        metrics=summarize_tracking(rows, hits, full=cap is None, protocol=protocol),
        clips=rows,
        anchor_passes=hits,
        anchors=[
            dict(clip=e.motion.names[i], frame=f, passes=n, trials=TRIALS)
            for (i, f), n in zip(anchors, hits, strict=True)
        ],
        cap=cap,
        identity=backend.identity(e),
    )


def evaluate_checkpoint(
    *,
    state: dict,
    trajectories: Path | None,
    max_steps: int | None,
    seed: int,
    mode: str,
    num_envs: int | None,
    quaternion_order: str | None,
) -> dict:
    """Verify the saved calibration before rolling out an independent actor."""

    from .rollout import load_policy

    if quaternion_order not in (None, "xyzw") or mode != "quality":
        raise ValueError("Packed evaluation expects XYZW references and quality mode")
    gym = state["gym_config"]
    gym["num_envs"] = 64 if num_envs is None else num_envs
    env = backend.make_env(gym, seed, evaluation=True)
    try:
        verify_deployment(state, backend.identity(env))
        report = evaluate(
            env,
            load_policy(env, state["policy"]).actor,
            cap=max_steps + 1 if max_steps is not None else None,
            record=trajectories,
        )
    finally:
        env.close()
    report["full_horizon"] = max_steps is None
    return report
