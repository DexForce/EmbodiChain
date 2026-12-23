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
from embodichain.extensions.robots._motion import signed_turn_windows
from ..._task import MotionTrackingTask
from ..._packed import (
    PackedTrackingEnv,
    _state,
)

from .drift import root_drift
from .rollout import record_trajectory, rollout, summary
from ..backends import packed as backend
from .protocol import (
    ContactProtocol,
    contact_protocol,
    contact_reference_task,
    contact_score,
)

__all__: list[str] = []


def _initial(e: PackedTrackingEnv, f: Tensor) -> tuple[Tensor, Tensor]:
    idx = (
        f[:, None] + torch.arange(1 - e.task.cfg.history_steps, 1, device=e.device)
    ).maximum(e.lo[f, None])
    state = _state(e.reference[idx])
    return e.reference[f], e.task.observation(
        state, torch.zeros_like(state["q"]), torch.zeros_like(e.rest)
    )


def _roll(
    e: PackedTrackingEnv,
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

    def advance(step: int, a: Tensor, active: Tensor) -> Tensor:
        nonlocal x, h, f, bad, valid
        nx, ok = e.advance(x, f, a)
        ok = ok & nx.isfinite().all(1) & a.isfinite().all(1)
        bad |= active & ~ok
        nf = torch.minimum(f + 1, end)
        fail, _ = e.task.termination(_state(nx), _state(e.reference[nf]))
        good = active & ok & ~fail
        valid += good
        x = torch.where(good[:, None], nx, x)
        f = torch.where(good, nf, f)
        proprio = e.task.observation(_state(x), a, torch.zeros_like(e.rest))
        h = torch.cat((h[:, 1:], proprio[:, None]), 1)
        if record:
            xs[step] = x[:count]
            actions[step - 1] = a[:count]
        return good & (f < end)

    rollout(
        actor,
        lambda: e.observe(_state(x), f, h, actor_only=True),
        advance,
        active,
        max(lengths) - 1,
        check_every=64,
    )
    if bad.any():
        raise FloatingPointError("Non-finite packed rollout or contacts")
    return valid[:count].tolist(), xs if record else None, actions if record else None


def _hard_cases(
    e: PackedTrackingEnv, actor: Any, anchors: list[tuple[int, int]]
) -> list[int]:
    jobs = [
        (s + f + d, 101 - d)
        for i, f in anchors
        for s in [int(e.motion.starts[i])]
        for d in (-95, -90, -85, -60, -55, -50, -35, -30, -25)
    ]
    hits = []
    for i in range(0, len(jobs), e.num_envs):
        starts, lengths = map(list, zip(*jobs[i : i + e.num_envs]))
        valid, _, _ = _roll(e, actor, starts, lengths, record=False)
        hits.extend(n == k for n, k in zip(valid, lengths, strict=True))
    return np.asarray(hits, dtype=int).reshape(-1, 9).sum(1).tolist()


def _contact_metrics(e: PackedTrackingEnv, links: Any) -> tuple[Tensor, float]:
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
    for name in profile.feet:
        j = e.kin.link_names.index(name)
        ids = np.flatnonzero(e.model.geom_bodyid == e.model.body("arena_0_" + name).id)
        centers = e.rest.new_tensor(e.model.geom_pos[ids])
        offset = centers @ links.rotation[1:, j].transpose(-1, -2)
        offset[:, :, 2] -= e.rest.new_tensor(e.model.geom_size[ids, 0])
        velocity = links.linear_velocity[1:, j, None] + torch.cross(
            links.angular_velocity[1:, j, None].expand_as(offset), offset, dim=-1
        )
        speed.append(velocity[:, :, :2].norm(dim=-1))
        near.append(links.position[1:, j, None, 2] + offset[:, :, 2] <= 0.001)
    mask = torch.cat(near, 1)
    return gap, float((torch.cat(speed, 1) * mask).sum() / mask.sum().clamp_min(1))


def _turn_scores(actual: np.ndarray, reference: np.ndarray) -> list[dict]:
    from scipy.spatial.transform import Rotation

    yaw = np.unwrap(Rotation.from_quat(actual[:, [4, 5, 6, 3]]).as_euler("ZYX")[:, 0])
    out = []
    for start, end, goal in signed_turn_windows(reference):
        value = float(np.degrees(yaw[end] - yaw[start])) if end < len(yaw) else None
        out.append(
            dict(
                first=start,
                last=end,
                expected=goal,
                actual=value,
                passed=value is not None and abs(value - goal) < 90,
            )
        )
    return out


def _metrics(
    e: PackedTrackingEnv,
    original: MotionTrackingTask | None,
    x: Tensor,
    ref: Tensor,
    a: Tensor,
) -> dict:
    s, r = _state(x), _state(ref[: len(x)])
    gap, slip = (
        _contact_metrics(e, e.task.links(s)) if original is not None else (None, None)
    )
    rot = e.task._angle_squared(s["rot"].transpose(-1, -2) @ r["rot"])
    score = task_return = 0.0
    if len(x) > 1:
        post, expected = _state(x[1:]), _state(ref[1 : len(x)])
        prev = torch.cat((torch.zeros_like(a[:1]), a[:-1]))
        official, _ = e.task.reward(post, expected, a, prev)
        task_return = float(official.sum() / ((len(ref) - 1) * e.task.max_step_reward))
        if original is not None:
            score = contact_score(original, post, expected, a, prev, gap, len(ref) - 1)
    actual, expected = x.cpu().numpy(), ref.cpu().numpy()
    return dict(
        reference_steps=len(ref) - 1,
        alive_frames=len(x),
        complete=len(x) == len(ref),
        first_failure_frame=None if len(x) == len(ref) else len(x),
        coverage=len(x) / len(ref),
        root_rmse_m=float((s["pos"] - r["pos"]).square().sum(-1).mean().sqrt()),
        joint_rmse_rad=float((s["q"] - r["q"]).square().mean().sqrt()),
        rot_rmse_deg=float(rot.mean().sqrt().rad2deg()),
        normalized_return=score if gap is not None else task_return,
        task_return=task_return,
        slip_mps=slip,
        head_contact_frames=int((gap < 0).sum()) if gap is not None else None,
        min_head_gap_m=float(gap.min()) if gap is not None else None,
        turns=_turn_scores(actual, expected),
        **root_drift(actual[:, :3] - expected[: len(x), :3], e.step_dt),
    )


def _summary(
    rows: list[dict], hits: list[int], *, full: bool, protocol: ContactProtocol | None
) -> dict:
    events = [ev for r in rows for ev in r["turns"]]
    contacts = protocol is not None
    avg = lambda k: float(np.mean([r[k] for r in rows]))
    s = dict(
        **summary(
            rows,
            complete=[r["complete"] for r in rows],
            roots=[r["root_rmse_m"] for r in rows],
            coverage=[r["coverage"] for r in rows],
            invalid=0,
        ),
        worst_clip=min(rows, key=lambda r: (r["coverage"], -r["root_rmse_m"]))["clip"],
        turns=len(events),
        reached=sum(t["actual"] is not None for t in events),
        passed=sum(t["passed"] for t in events),
        solved=sum(n >= 8 for n in hits),
        anchors=len(hits),
        head=sum(r["head_contact_frames"] for r in rows) if contacts else None,
        root=avg("root_rmse_m"),
        worst_root=max(r["root_rmse_m"] for r in rows),
        joint=avg("joint_rmse_rad"),
        rotation=avg("rot_rmse_deg"),
        slip=avg("slip_mps") if contacts else None,
        task_return=avg("task_return"),
    )
    if protocol is not None:
        s["qualified"] = full and protocol.qualified(s)
    return s


@torch.no_grad()
def evaluate(
    e: PackedTrackingEnv,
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
            valid, xs, acts = _roll(e, actor, block, limits, record=True)
            for j, n in enumerate(valid):
                i = off + j
                ref = e.reference[block[j] : block[j] + lengths[i]]
                x = xs[:n, j]
                row = _metrics(e, original, x, ref, acts[: n - 1, j])
                if cap is not None and n == cap and cap < len(ref):
                    row["first_failure_frame"] = None
                rows.append(dict(clip=e.motion.names[i], **row))
                if record:
                    actual[:n, i] = pack_robot_state(_state(x)).cpu().numpy()
                    target[:n, i] = pack_robot_state(_state(ref[:n])).cpu().numpy()
                    active[:n, i] = True
        hits = _hard_cases(e, actor, anchors) if anchors else []
    finally:
        actor.cfg.amp_bfloat16 = amp
        actor.train(train)
    if record:
        record_trajectory(record, e, actual, target, active, first_frame=0)
    return dict(
        protocol=protocol.to_dict() if protocol else {"protocol": "task"},
        metrics=_summary(rows, hits, full=cap is None, protocol=protocol),
        clips=rows,
        anchor_passes=hits,
        anchors=[
            dict(clip=e.motion.names[i], frame=f, passes=n, trials=9)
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
        current = backend.identity(env)
        if "reference_policy" in state:
            if state["physics"] != current["physics"]:
                raise ValueError("Registered policy and deployment physics differ")
        elif any(
            state["identity"][k] != value
            for k, value in current.items()
            if k != "motion"
        ):
            raise ValueError("Checkpoint and deployment physics or controls differ")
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
