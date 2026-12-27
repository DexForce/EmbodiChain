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

"""Explicit contact scoring and dataset acceptance for motion evaluation."""

from __future__ import annotations

from dataclasses import MISSING
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from embodichain.utils import configclass
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config
from ..._task import MotionTrackingCfg, MotionTrackingTask
from .metrics import summary

__all__: list[str] = []


# Nine trials cover different amounts of approach to the same challenge.
_APPROACH = (95, 90, 85, 60, 55, 50, 35, 30, 25)
_FOLLOW = 100
TRIALS = len(_APPROACH)


@configclass
class ContactProtocol:
    """Opt-in contact score and full-library qualification, independent of robot identity."""

    protocol: str = MISSING
    clips: int = MISSING
    turns: int = MISSING
    min_contact_return: float = MISSING
    max_joint_rad: float = MISSING
    max_root_m: float = MISSING
    max_worst_root_m: float = MISSING
    max_rotation_deg: float = MISSING
    max_slip_mps: float = MISSING
    anchors: str | dict | None = None

    def anchor_bank(self) -> dict:
        """Validate all clip-local windows before they become global tensor indices."""
        if self.anchors is None:
            return {}
        bank = (
            json.loads(resolve_config_path(self.anchors).read_text())
            if isinstance(self.anchors, str)
            else self.anchors
        )
        if not isinstance(bank, dict):
            raise ValueError("Expected a mapping of clip names to challenge frames")
        for key, entry in bank.items():
            if (
                not isinstance(entry, dict)
                or type(entry.get("length")) is not int
                or entry["length"] < 1
                or not isinstance(entry.get("frames"), list)
            ):
                raise ValueError(f"Invalid anchor entry for {key}")
            for frame in entry["frames"]:
                if (
                    type(frame) is not int
                    or not max(_APPROACH) <= frame < entry["length"] - _FOLLOW
                ):
                    raise ValueError(
                        f"Challenge window outside clip {key} at frame {frame}"
                    )
        return bank

    def starts(self, motion: Any) -> list[tuple[int, int]]:
        """Select challenge frames only for exact matches of clip name and length."""
        bank = self.anchor_bank()
        return [
            (i, f)
            for i, (key, n) in enumerate(
                zip(motion.names, motion.lengths.tolist(), strict=True)
            )
            if key in bank and n == bank[key]["length"]
            for f in bank[key]["frames"]
        ]

    def qualified(self, s: dict) -> bool:
        """Require the specified dataset coverage and every contact and error limit."""
        return bool(
            s["complete"] == s["clips"] == self.clips
            and s["turns"] == s["passed"] == self.turns
            and s["head"] == 0
            and s["contact_return"] >= self.min_contact_return
            and s["joint"] <= self.max_joint_rad
            and s["root"] <= self.max_root_m
            and s["worst_root"] <= self.max_worst_root_m
            and s["rotation"] <= self.max_rotation_deg
            and s["slip"] <= self.max_slip_mps
        )


def contact_protocol(extensions: dict) -> ContactProtocol | None:
    """Ordinary task reward is independent of available contact geometry."""
    block = extensions.get("motion_evaluation", {"protocol": "task"})
    if block == {"protocol": "task"}:
        return None
    if not isinstance(block, dict) or block.get("protocol") != "contact":
        raise ValueError("Expected task scoring or a contact protocol")
    if "anchors" in block and not isinstance(block["anchors"], (str, dict)):
        raise ValueError("Expected an anchor path or resolved challenge frames")
    cfg = ContactProtocol(**block)
    cfg.validate()
    if (
        type(cfg.clips) is not int
        or cfg.clips < 1
        or type(cfg.turns) is not int
        or cfg.turns < 0
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0
            for v in (
                cfg.min_contact_return,
                cfg.max_joint_rad,
                cfg.max_root_m,
                cfg.max_worst_root_m,
                cfg.max_rotation_deg,
                cfg.max_slip_mps,
            )
        )
    ):
        raise ValueError("Invalid motion evaluation thresholds")
    return cfg


def export_evaluation(env: Any, gym: dict, config_dir: Path) -> dict:
    """Freeze native Gym scoring resources beside the policy at snapshot time."""
    resolve_evaluation(gym["env"]["extensions"], env.cfg.__env_owner_dir__)
    return gym


def resolve_evaluation(extensions: dict, owner: Path) -> None:
    """Resolve owner-relative assets and validate them before allocating a scene."""
    source = extensions.get("motion_evaluation")
    if source is None:
        return
    if isinstance(source, str):
        path = resolve_config_path(source, base_dir=owner).absolute()
        extensions["motion_evaluation"] = load_config(path)
        owner = path.parent
    protocol = contact_protocol(extensions)
    if protocol is None or protocol.anchors is None:
        return
    if isinstance(protocol.anchors, str):
        protocol.anchors = str(
            resolve_config_path(protocol.anchors, base_dir=owner).absolute()
        )
    # Store the actual windows in the deployment and resume identity. A path
    # alone can silently change the comparison set between evaluations.
    extensions["motion_evaluation"]["anchors"] = protocol.anchor_bank()


def contact_reference_task(e: Any) -> MotionTrackingTask:
    """Use a fixed reference reward for comparisons across training recipes."""
    if not e.profile.head or not e.profile.feet or len(e.profile.head_geometry) != 4:
        raise ValueError("Contact scoring requires head geometry and feet")
    return MotionTrackingTask(
        e.kin,
        e.rest,
        e.scale,
        e.kin.position_limits,
        torch.ones_like(e.rest),
        e.profile.tracked_links,
        MotionTrackingCfg(reward_weights=(1.0, 1.0, 1.0, 1.0, 0.5, 0.65, -0.002, -1.5)),
    )


def _contact_metrics(e: Any, links: Any) -> tuple[torch.Tensor, float]:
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
    if not profile.foot_pad_centers:
        raise ValueError("Contact scoring requires spherical foot pads")
    centers = e.rest.new_tensor(profile.foot_pad_centers)
    for name in profile.feet:
        j = e.kin.link_names.index(name)
        offset = centers @ links.rotation[1:, j].transpose(-1, -2)
        offset[:, :, 2] -= profile.foot_pad_radius
        velocity = links.linear_velocity[1:, j, None] + torch.cross(
            links.angular_velocity[1:, j, None].expand_as(offset), offset, dim=-1
        )
        speed.append(velocity[:, :, :2].norm(dim=-1))
        near.append(links.position[1:, j, None, 2] + offset[:, :, 2] <= 0.001)
    mask = torch.cat(near, 1)
    return gap, float((torch.cat(speed, 1) * mask).sum() / mask.sum().clamp_min(1))


def contact_scores(
    env: Any,
    original: MotionTrackingTask,
    state: dict,
    reference: dict,
    actions: torch.Tensor,
) -> dict:
    """Add contact and turn measures to the same physical episode as task scoring."""
    from embodichain.utils.math import quat_from_matrix

    gap, slip = _contact_metrics(env, env.task.links(state))
    n = len(actions)
    post = {k: v[1:] for k, v in state.items()}
    expected = {k: v[1 : n + 1] for k, v in reference.items()}
    prev = torch.cat((torch.zeros_like(actions[:1]), actions[:-1]))

    def poses(s: dict) -> np.ndarray:
        q = quat_from_matrix(s["rot"]).roll(1, -1)
        return torch.cat((s["pos"], q), -1).cpu().numpy()

    return dict(
        joint_rmse_rad=float((post["q"] - expected["q"]).square().mean().sqrt()),
        contact_return=contact_score(
            original, post, expected, actions, prev, gap, len(reference["pos"]) - 1
        ),
        slip_mps=slip,
        head_contact_frames=int((gap < 0).sum()),
        min_head_gap_m=float(gap.min()),
        turns=turn_scores(poses(state), poses(reference)),
    )


def contact_score(
    original: MotionTrackingTask,
    post: dict,
    expected: dict,
    a: torch.Tensor,
    prev: torch.Tensor,
    gap: torch.Tensor,
    steps: int,
) -> float:
    """Normalize by all reference steps, including the unfinished suffix."""
    base, _ = original.reward(post, expected, a, prev)
    av = (post["w"] - expected["w"]).square().sum(-1)
    je = (post["q"] - expected["q"]).square().mean(-1)
    total = base + original.cfg.control_dt * (
        0.65 * torch.exp(-av / 6)
        + 0.35 * torch.exp(-je / 0.06)
        - 2 * torch.relu((0.04 - gap[1:]) / 0.04).square()
        - 0.001 * a.square().mean(-1)
    )
    return float(
        total.sum() / (steps * (original.max_step_reward + original.cfg.control_dt))
    )


def challenge_windows(
    starts: list[int], anchors: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Return global start and inclusive length for each validated trial."""
    return [
        (starts[i] + frame - lead, lead + 1 + _FOLLOW)
        for i, frame in anchors
        for lead in _APPROACH
    ]


def signed_turn_windows(x: np.ndarray) -> list[tuple[int, int, float]]:
    """Find upright turns of more than 270 degrees in 2.2 second windows.

    Args:
        x: One 50 Hz clip of MuJoCo states or poses. Columns 3 through 6
            contain the torso quaternion in WXYZ order.

    Returns:
        Non-overlapping (first frame, last frame, signed yaw in degrees)
        tuples in time order. Frame indices are local to the clip.
    """
    from scipy.spatial.transform import Rotation

    width = round(2.2 * 50)
    if len(x) <= width:
        return []
    rot = Rotation.from_quat(x[:, [4, 5, 6, 3]]).as_matrix()
    yaw = np.degrees(np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0])))
    diff = yaw[width:] - yaw[:-width]
    upright = np.convolve(rot[:, 2, 2] > 0.45, np.ones(width + 1), "valid") == width + 1
    ids = np.flatnonzero((abs(diff) > 270) & upright)
    events = []
    for i in ids[np.argsort(-abs(diff[ids]))]:
        if all(abs(i - lo) > width for lo, _, _ in events):
            events.append((int(i), int(i + width), float(diff[i])))
    return sorted(events)


def turn_scores(actual: np.ndarray, reference: np.ndarray) -> list[dict]:
    """Measure completed signed turns against the unwrapped reference yaw."""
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


def summarize_tracking(
    rows: list[dict], hits: list[int], *, full: bool, protocol: ContactProtocol | None
) -> dict:
    """Apply challenge pass rules and the optional full-library gate."""
    metrics = summary(
        rows,
        invalid=sum("invalid_transition" in r.get("end_reasons", ()) for r in rows),
    )
    if protocol is None:
        return metrics
    events = [ev for r in rows for ev in r["turns"]]
    avg = lambda k: float(np.mean([r[k] for r in rows]))
    s = dict(
        **metrics,
        worst_clip=min(
            rows, key=lambda r: (r["coverage"], -r["tracking_rmse"]["root_pos"])
        )["clip"],
        turns=len(events),
        reached=sum(t["actual"] is not None for t in events),
        passed=sum(t["passed"] for t in events),
        solved=sum(n >= 8 for n in hits),
        anchors=len(hits),
        head=sum(r["head_contact_frames"] for r in rows),
        root=float(np.mean([r["tracking_rmse"]["root_pos"] for r in rows])),
        worst_root=max(r["tracking_rmse"]["root_pos"] for r in rows),
        joint=avg("joint_rmse_rad"),
        rotation=math.degrees(
            float(np.mean([r["tracking_rmse"]["root_ori"] for r in rows]))
        ),
        slip=avg("slip_mps"),
        contact_return=avg("contact_return"),
    )
    s["qualified"] = full and protocol.qualified(s)
    return s


def checkpoint_rank(metrics: dict) -> tuple:
    """Rank all deployments by completion, coverage and ordinary task reward."""
    return metrics["complete"], metrics["coverage"], metrics["reward"]
