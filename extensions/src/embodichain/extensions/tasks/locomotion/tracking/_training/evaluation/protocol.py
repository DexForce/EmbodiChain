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

"""Explicit contact scoring and dataset acceptance for packed motion evaluation."""

from __future__ import annotations

from dataclasses import MISSING
import json
import math
from typing import Any

import torch

from embodichain.utils import configclass
from embodichain.utils.config_paths import resolve_config_path
from ..._task import MotionTrackingCfg, MotionTrackingTask

__all__: list[str] = []


@configclass
class ContactProtocol:
    """Opt-in contact score and full-library qualification, independent of robot identity."""

    protocol: str = MISSING
    clips: int = MISSING
    turns: int = MISSING
    min_reward: float = MISSING
    max_joint_rad: float = MISSING
    max_root_m: float = MISSING
    max_worst_root_m: float = MISSING
    max_rotation_deg: float = MISSING
    max_slip_mps: float = MISSING
    anchors: str | None = None

    def starts(self, motion: Any) -> list[tuple[int, int]]:
        """Select challenge frames only for exact matches of clip name and length."""
        if not self.anchors:
            return []
        bank = json.loads(resolve_config_path(self.anchors).read_text())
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
            and s["reward"] >= self.min_reward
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
    if (
        not isinstance(block, dict)
        or block.get("protocol") != "contact"
        or extensions["motion_tracking"]["state_layout"] != "packed"
    ):
        raise ValueError("Expected task scoring or a packed contact protocol")
    if "anchors" in block and not isinstance(block["anchors"], str):
        raise ValueError("Expected an anchor file path")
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
                cfg.min_reward,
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
