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

"""Evaluate H1 actor snapshots in fresh physical scenes and record portable replays."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from embodichain.extensions.models.dynamics.rwm.robot_state import pack_robot_state
from embodichain.extensions.robots._motion import signed_turn_windows
from embodichain.extensions.tasks.locomotion.tracking._task import (
    MotionTrackingCfg,
    MotionTrackingTask,
)
from .._packed import (
    PackedTrackingEnv,
    _state,
)

from .drift import root_drift, summarize_drift
from .evaluation import rollout, summary
from .packed_runtime import anchors, identity, load_policy, make_env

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


def _hard_cases(e: PackedTrackingEnv, actor: Any) -> list[int]:
    jobs = [
        (s + f + d, 101 - d)
        for i, f in anchors(e)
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
    original: MotionTrackingTask,
    x: Tensor,
    ref: Tensor,
    a: Tensor,
) -> dict:
    s, r = _state(x), _state(ref[: len(x)])
    gap, slip = _contact_metrics(e, e.task.links(s)) if e.profile.head else (None, None)
    rot = e.task._angle_squared(s["rot"].transpose(-1, -2) @ r["rot"])
    score = task_return = 0.0
    if len(x) > 1:
        post, expected = _state(x[1:]), _state(ref[1 : len(x)])
        prev = torch.cat((torch.zeros_like(a[:1]), a[:-1]))
        official, _ = e.task.reward(post, expected, a, prev)
        task_return = float(official.sum() / ((len(ref) - 1) * e.task.max_step_reward))
        if gap is not None:
            base, _ = original.reward(post, expected, a, prev)
            av = (post["w"] - expected["w"]).square().sum(-1)
            je = (post["q"] - expected["q"]).square().mean(-1)
            total = base + e.step_dt * (
                0.65 * torch.exp(-av / 6)
                + 0.35 * torch.exp(-je / 0.06)
                - 2 * torch.relu((0.04 - gap[1:]) / 0.04).square()
                - 0.001 * a.square().mean(-1)
            )
            score = float(
                total.sum() / ((len(ref) - 1) * (original.max_step_reward + e.step_dt))
            )
    actual, expected = x.cpu().numpy(), ref.cpu().numpy()
    return dict(
        frames=len(ref),
        alive_frames=len(x),
        complete=len(x) == len(ref),
        first_failure_frame=None if len(x) == len(ref) else len(x),
        coverage=len(x) / len(ref),
        root_rmse_m=float((s["pos"] - r["pos"]).square().sum(-1).mean().sqrt()),
        joint_rmse_rad=float((s["q"] - r["q"]).square().mean().sqrt()),
        rot_rmse_deg=float(rot.mean().sqrt().rad2deg()),
        normalized_return=score if gap is not None else task_return,
        g1_style_return=task_return,
        slip_mps=slip,
        head_contact_frames=int((gap < 0).sum()) if gap is not None else None,
        min_head_gap_m=float(gap.min()) if gap is not None else None,
        turns=_turn_scores(actual, expected),
        **root_drift(actual[:, :3] - expected[: len(x), :3], e.step_dt),
    )


def _summary(rows: list[dict], hits: list[int], *, full: bool) -> dict:
    events = [ev for r in rows for ev in r["turns"]]
    contacts = rows[0]["head_contact_frames"] is not None
    avg = lambda k: float(np.mean([r[k] for r in rows]))
    s = dict(
        **summary(
            rows,
            complete=[r["complete"] for r in rows],
            roots=[r["root_rmse_m"] for r in rows],
            coverage=[r["coverage"] for r in rows],
            invalid=0,
        ),
        worst_clip=min(rows, key=lambda r: (r["coverage"], -r["root_rmse_m"]))["name"],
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
        g1_style_return=avg("g1_style_return"),
    )
    if not contacts:
        return s
    s["qualified"] = bool(
        full
        and s["complete"] == s["clips"] == 40
        and s["turns"] == s["passed"] == 95
        and s["head"] == 0
        and s["reward"] >= 0.75
        and s["joint"] <= 0.15
        and s["root"] <= 0.2
        and s["worst_root"] <= 0.5
        and s["rotation"] <= 10
        and s["slip"] <= 0.12
    )
    return s


@torch.no_grad()
def evaluate(
    e: PackedTrackingEnv,
    net: Any,
    *,
    cap: int | None = None,
    record: Path | None = None,
) -> dict:
    """Score all selected clips from their first frame with unchanged denominators."""
    if cap is not None and cap < 2:
        raise ValueError("A frame cap needs at least two frames")
    train, amp = net.training, net.actor.cfg.amp_bfloat16
    net.eval()
    net.actor.cfg.amp_bfloat16 = False
    original = MotionTrackingTask(
        e.kin,
        e.rest,
        e.scale,
        e.kin.position_limits,
        torch.ones_like(e.rest),
        e.profile.tracked_links,
        MotionTrackingCfg(reward_weights=(1.0, 1.0, 1.0, 1.0, 0.5, 0.65, -0.002, -1.5)),
    )
    starts = e.motion.starts.tolist()
    lengths = e.motion.lengths.tolist()
    if record:
        dims = (max(min(n, cap or n) for n in lengths), len(starts))
        actual = np.zeros((*dims, 18 + 2 * e.task.dof), np.float32)
        target = np.zeros_like(actual)
        active = np.zeros(dims, bool)
    rows = []
    try:
        for off in range(0, len(starts), e.num_envs):
            block = starts[off : off + e.num_envs]
            limits = [min(n, cap or n) for n in lengths[off : off + e.num_envs]]
            valid, xs, acts = _roll(e, net.actor, block, limits, record=True)
            for j, n in enumerate(valid):
                i = off + j
                ref = e.reference[block[j] : block[j] + lengths[i]]
                x = xs[:n, j]
                row = _metrics(e, original, x, ref, acts[: n - 1, j])
                if cap is not None and n == cap and cap < len(ref):
                    row["first_failure_frame"] = None
                rows.append(dict(name=e.motion.names[i], **row))
                if record:
                    actual[:n, i] = pack_robot_state(_state(x)).cpu().numpy()
                    target[:n, i] = pack_robot_state(_state(ref[:n])).cpu().numpy()
                    active[:n, i] = True
        hits = _hard_cases(e, net.actor) if cap is None else []
    finally:
        net.actor.cfg.amp_bfloat16 = amp
        net.train(train)
    if record:
        np.savez_compressed(
            record,
            state=actual,
            reference=target,
            active=active,
            dt=e.step_dt,
            names=e.motion.names,
            joint_names=e.names,
            tracked_link_names=e.profile.tracked_links,
            robot=e.profile.robot,
        )
    return dict(
        metrics=_summary(rows, hits, full=cap is None and bool(e.profile.head)),
        clips=rows,
        anchor_passes=hits,
        cap=cap,
        identity=identity(e),
    )


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run repetitions in separate Python processes and retain individual scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--clips", nargs="+")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--cap", type=int)
    parser.add_argument("--trajectories", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or args.num_envs < 1:
        parser.error("Expected positive --runs and --num-envs")
    if args.cap is not None and args.cap < 2:
        parser.error("An evaluation cap requires at least two frames")
    out = args.output
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Use a new or empty evaluation directory")
    out.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if args.runs > 1:
        runs = []
        clips_by_run = []
        reference_id = None
        for i in range(args.runs):
            folder = out / f"run-{i+1}"
            cmd = [
                sys.executable,
                "-m",
                __package__ + ".packed_evaluation",
                str(args.checkpoint),
                "--runs",
                "1",
                "--num-envs",
                str(args.num_envs),
                "--output",
                str(folder),
            ]
            if args.clips:
                cmd.extend(["--clips", *args.clips])
            if args.motion:
                cmd.extend(["--motion", str(args.motion)])
            if args.cap:
                cmd.extend(["--cap", str(args.cap)])
            if args.trajectories and i == 0:
                cmd.append("--trajectories")
            subprocess.run(cmd, check=True)
            report = json.loads((folder / "evaluation.json").read_text())
            if report["checkpoint_sha256"] != sha:
                raise RuntimeError("Checkpoint changed across runs")
            if reference_id is not None and report["identity"] != reference_id:
                raise RuntimeError(
                    "Motion library or H1 configuration changed across runs"
                )
            reference_id = report["identity"]
            runs.append(report["metrics"])
            clips_by_run.append(report["clips"])
        result = dict(
            checkpoint_sha256=sha,
            identity=reference_id,
            cap=args.cap,
            runs=runs,
            minimum_complete=min(r["complete"] for r in runs),
            stable_complete_under_50cm=sum(
                all(c["complete"] and c["root_rmse_m"] <= 0.5 for c in group)
                for group in zip(*clips_by_run, strict=True)
            ),
            pooled_drift=summarize_drift([c for clips in clips_by_run for c in clips]),
            means={
                k: float(np.mean([r[k] for r in runs]))
                for k, v in runs[0].items()
                if type(v) in (int, float) and all(r[k] is not None for r in runs)
            },
            qualified=all(r["qualified"] for r in runs),
        )
        (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        print(result)
        return
    e = make_env(args.num_envs, motion=args.motion, clips=args.clips, evaluation=True)
    try:
        policy = load_policy(e, args.checkpoint)
        report = evaluate(
            e,
            policy,
            cap=args.cap,
            record=out / "trajectory.npz" if args.trajectories else None,
        )
        report["checkpoint_sha256"] = sha
        (out / "evaluation.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
        _csv(
            out / "clips.csv",
            [{k: v for k, v in r.items() if k != "turns"} for r in report["clips"]],
        )
        _csv(
            out / "turns.csv",
            [dict(clip=r["name"], **ev) for r in report["clips"] for ev in r["turns"]],
        )
        if report["anchor_passes"]:
            _csv(
                out / "anchors.csv",
                [
                    dict(clip=e.motion.names[i], frame=f, passes=n, trials=9)
                    for (i, f), n in zip(
                        anchors(e), report["anchor_passes"], strict=True
                    )
                ],
            )
        print(report["metrics"], flush=True)
    finally:
        e.close()


if __name__ == "__main__":
    main()
