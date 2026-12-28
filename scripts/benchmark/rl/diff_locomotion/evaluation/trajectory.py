# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Optional command and velocity traces for paired endpoint replays."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..envs.robots import LocoTaskSpec

__all__ = ["Trajectory", "tracking_outcomes"]


class Trajectory:
    """Record one batch of scenes, including the step of first termination."""

    def __init__(self) -> None:
        self.frames: list[torch.Tensor] = []
        self.initial: torch.Tensor
        self.action: torch.Tensor

    def begin(self, obs: torch.Tensor, action: torch.Tensor) -> None:
        """Keep the initial input and action before advancing the simulator.

        Args:
            obs: Observation before normalization.
            action: Executed first action.
        """
        self.initial = obs.detach().clone()
        self.action = action.detach().clone()

    def append(
        self,
        info: dict[str, Any],
        alive: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> None:
        """Store one control step before dropping finished scenes.

        Args:
            info: Post-step metrics with the command used for the reward.
            alive: Active rows at the start of the step.
            terminated: Rows that failed on this step.
            truncated: Rows that reached the time limit.
        """
        flags = torch.stack(
            (info["step_dist"], alive, terminated, truncated, info["timer_reset"]),
            dim=1,
        )
        self.frames.append(torch.cat((info["command_and_response"], flags), dim=1))

    def save(
        self, path: Path, spec: LocoTaskSpec, metrics: dict[str, float]
    ) -> dict[str, int]:
        """Check the recorded episodes and write a new, compressed NumPy file.

        Args:
            path: Fresh archive destination.
            spec: Source of tracking thresholds and episode length.
            metrics: Online evaluation to verify before exporting.

        Returns:
            Mutually exclusive failure and success counts.
        """
        trace = torch.stack(self.frames).permute(2, 1, 0).contiguous().cpu().numpy()
        counts = tracking_outcomes(trace, spec)
        total = trace.shape[1]
        survived = total - counts["unfinished"]
        passed = sum(n for k, n in counts.items() if k.startswith("strict"))
        for key, n in (
            ("survival_rate", survived),
            ("success", passed),
            ("strict_success", counts["strict"]),
        ):
            if round(metrics["eval_" + key] * total) != n:
                raise ValueError(f"Replayed {key} differs from the online evaluation.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as handle:
            np.savez_compressed(
                handle,
                initial=self.initial.cpu().numpy(),
                action=self.action.cpu().numpy(),
                trace=trace,
            )
        return counts


def tracking_outcomes(trace: np.ndarray, spec: LocoTaskSpec) -> dict[str, int]:
    """Recompute the eight endpoint outcomes from command and velocity channels.

    Args:
        trace: Channels by scene by control step. See the replay guide.
        spec: Task-specific primary and strict thresholds.

    Returns:
        Counts over all scenes. A strict miss first has to pass the primary test.
    """
    if (
        trace.ndim != 3
        or trace.shape[0] != 11
        or not 0 < trace.shape[2] <= spec.max_episode_steps
    ):
        raise ValueError("Expected eleven channels and a valid episode length.")
    alive, term, trunc = trace[7:10].astype(bool)
    if not alive[:, 0].all() or not np.array_equal(
        alive[:, 1:], (alive & ~(term | trunc))[:, :-1]
    ):
        raise ValueError("Invalid active-scene sequence.")
    steps = alive.sum(1)
    complete = (steps == spec.max_episode_steps) & ~(alive & term).any(1)
    dx, dy, dw = trace[:3] - trace[3:6]

    def average(error: np.ndarray) -> np.ndarray:
        # Match the online evaluator's masked, sequential FP32 accumulation.
        valid = np.where(alive & np.isfinite(error), error, 0)
        return np.cumsum(valid, axis=1, dtype=np.float32)[:, -1] / steps.astype(
            np.float32
        )

    xy = average(np.sqrt(dx**2 + dy**2 + 1.0e-12))
    yaw = average(np.abs(dw))
    result = {"unfinished": int((~complete).sum())}
    accepted = complete
    for name, x, w in (
        ("primary", spec.vel_xy_success_th, spec.vel_yaw_success_th),
        ("strict", spec.strict_xy_success_th, spec.strict_yaw_success_th),
    ):
        linear, turn = xy >= x, yaw >= w
        result[name + "_xy"] = int((accepted & linear & ~turn).sum())
        result[name + "_yaw"] = int((accepted & turn & ~linear).sum())
        result[name + "_both"] = int((accepted & linear & turn).sum())
        accepted = accepted & ~(linear | turn)
    result["strict"] = int(accepted.sum())
    return result
