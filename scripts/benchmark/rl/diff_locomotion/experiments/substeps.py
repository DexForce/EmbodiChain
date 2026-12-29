# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Capture contiguous, detached physics inputs for independent forward replay."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

__all__ = ["SubstepTrace", "SPEED_LIMIT"]

SPEED_LIMIT = 1.0e4


class SubstepTrace:
    """Keep one graph window and write at most two scenes per training run.

    Args:
        env: Floating-base task with one velocity per actuated joint.
        horizon: Number of controls in the captured rollout.
        folder: Dedicated diagnostic run directory.
    """

    def __init__(self, env: Any, horizon: int, folder: Path) -> None:
        if env.nv != 6 + env.num_joints or env.nq != 7 + env.num_joints:
            raise ValueError("Expected a free base and one coordinate per joint.")
        self.folder = folder
        self.task = env.task_id
        self.dt = env.dt
        self.joints = np.asarray(env.joint_names)
        self.start = env.nq + 6
        self.found = False
        self.states = torch.empty(
            horizon,
            env.control_substeps + 1,
            env.num_envs,
            env.nq + env.nv,
            device=env.device,
            dtype=torch.float32,
        )
        self.actions = torch.empty(
            horizon,
            env.num_envs,
            env.num_joints,
            device=env.device,
            dtype=torch.float32,
        )

    def buffers(self, t: int) -> tuple[Tensor, Tensor]:
        """Select the graph destinations for a control step.

        Args:
            t: Zero-based control step in the captured window.

        Returns:
            Preallocated states and applied actions for that step.
        """
        return self.states[t], self.actions[t]

    @torch.no_grad()
    def record(self, update: int) -> None:
        """Select the first excessive joint speed in time order after graph replay.

        Args:
            update: One-based training window. The first window also supplies
                a control segment, even if no event occurs.
        """
        if self.found:
            return
        v = self.states[:, 1:, :, self.start :]
        peak = v.abs().amax(dim=-1)
        bad = (~torch.isfinite(peak)) | (peak > SPEED_LIMIT)
        if bad.any():
            index = int(bad.flatten().int().argmax())
            self._save("extreme", update, index)
            self.found = True
        elif update == 1:
            self._save("first", update, int(peak.flatten().argmax()))

    def _save(self, label: str, update: int, index: int) -> None:
        end, scene = divmod(index, self.states.shape[2])
        states = self.states[:, :, scene].cpu().numpy()
        act = self.actions[:, scene].cpu().numpy()
        inputs = states[:, :-1].reshape(-1, states.shape[-1])[: end + 1]
        outputs = states[:, 1:].reshape(-1, states.shape[-1])[: end + 1]
        # A reset or an external push interrupts open-loop replay.
        gaps = np.flatnonzero((inputs[1:] != outputs[:-1]).any(axis=1))
        begin = int(gaps[-1] + 1) if len(gaps) else 0
        targets = np.repeat(act, states.shape[1] - 1, axis=0)
        with (self.folder / (label + ".npz")).open("xb") as handle:
            np.savez_compressed(
                handle,
                task=self.task,
                dt=self.dt,
                joints=self.joints,
                update=update,
                scene=scene,
                start=begin,
                end=end,
                state=inputs[begin:],
                recorded=outputs[begin:],
                action=targets[begin : end + 1],
            )
