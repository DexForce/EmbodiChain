# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Owned actor starts. Only measured transitions can enter dynamics replay."""

from __future__ import annotations

import random
from typing import Any

import torch

from ...motion_model import MotionModelStart
from .deployment import DeploymentStream

__all__: list[str] = []


class ActorStarts:
    """Mix measured practice and exam starts with an independent deployment stream."""

    def __init__(
        self,
        env: Any,
        cfg: dict,
        seed: int,
        *,
        horizon: int,
    ) -> None:
        self.cfg = cfg
        self.horizon = horizon
        self.rounding = random.Random(seed + 42)
        self.course = env.curriculum if cfg["exam_share"] else None
        self.deployment = (
            DeploymentStream(env, cfg, seed) if cfg["deployment_share"] else None
        )

    def replay_weights(self, updates: int) -> torch.Tensor | None:
        """Allocate the measured draw between the current exam and practice worlds."""
        if self.course is None or updates < self.cfg["exam_start"]:
            return None
        mask = self.course.exam_mask
        n = mask.sum()
        p = self.cfg["exam_share"]
        weights = torch.where(
            mask, p / n.clamp_min(1), (1 - p) / (len(mask) - n).clamp_min(1)
        )
        return torch.where(
            (n == 0) | (n == len(mask)), torch.ones_like(weights), weights
        )

    def mix(self, start: MotionModelStart, updates: int) -> MotionModelStart:
        if self.deployment is not None and updates >= self.cfg["deployment_start"]:
            # Stochastic rounding keeps small deployment quotas unbiased.
            n = len(start.frame)
            count = int(self.rounding.random() + n * self.cfg["deployment_share"])
            self.deployment.replace(start, n - count, self.horizon)
        return start

    def state_dict(self) -> dict:
        if self.deployment is None:
            return {}
        return dict(
            rounding=self.rounding.getstate(), deployment=self.deployment.state_dict()
        )

    def validate_state_dict(self, state: dict) -> None:
        if ("deployment" in state) != (self.deployment is not None):
            raise ValueError("Incompatible deployment stream")
        if self.deployment is not None:
            random.Random(0).setstate(state["rounding"])
            self.deployment.validate_state_dict(state["deployment"])

    def load_state_dict(self, state: dict) -> None:
        self.validate_state_dict(state)
        if self.deployment is not None:
            self.rounding.setstate(state["rounding"])
            self.deployment.load_state_dict(state["deployment"])
