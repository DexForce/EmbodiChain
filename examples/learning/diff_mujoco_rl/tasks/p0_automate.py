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

"""AutoMate on local CAD dynamics. Separate the upstream pose test from safe completion."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from ..core.fk import quat_wxyz_to_mat
from .assembly_contact import PartBatch, distance_normal
from .cad_assembly import CADAssembly, _bounded_command
from .lift_models import ASSETS

__all__ = ["P0AutoMate", "automate_pose_test"]


def automate_pose_test(
    relative: torch.Tensor,
    quat: torch.Tensor,
    offset: torch.Tensor,
    travel: torch.Tensor,
    *,
    removal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the v3.0.0 insertion test or the demonstration export height filter.

    The fixed frame is axis-aligned. The carrier is offset from the plug
    origin, so simply reading carrier height or tilting about its origin
    would give incorrect keypoints. Quaternions are in MuJoCo WXYZ order.
    The assembly episode metric is an OR over time. For disassembly, compare
    the final height only. The upstream script exports demonstrations.
    """
    rot = quat_wxyz_to_mat(quat)
    root = relative + (offset - (rot @ offset))
    dz = rot[..., 2]
    axis = torch.cat((dz[:, :2], dz[:, 2:] - 1), dim=1)
    # Four keypoints at [-75, -25, 25, 75] mm on each local Z axis.
    error = (
        sum((root + z * axis).norm(dim=-1) for z in (-0.075, -0.025, 0.025, 0.075))
        * 0.25
    )
    height = root[:, 2]
    valid = (
        height >= travel
        if removal
        else ((height > 0) & (height < travel) & (error < 0.015))
    )
    return valid & torch.isfinite(error), height, error


def _fit_contact(parts: PartBatch, pack: Path) -> None:
    """Append geometry-only witnesses and repair inconsistent grid signs once."""
    with np.load(pack, allow_pickle=False) as data:
        pts, fix = data["points"], data["flips"]
        if (
            data["names"].tolist() != parts.names
            or pts.shape != (len(parts.names), 24, 3)
            or not np.isfinite(pts).all()
            or fix.dtype.kind != "i"
            or fix.ndim != 1
            or np.any(fix < 0)
            or np.any(fix >= parts.field.numel())
            or np.any(np.diff(fix) <= 0)
        ):
            raise ValueError("Invalid P0 AutoMate contact supplement")
        digest = hashlib.sha256()
        for name in parts.names:
            digest.update((ASSETS / "contact" / f"{name}.npz").read_bytes())
        if digest.hexdigest() != str(data["sha256"]):
            raise ValueError(
                "Regenerate the P0 AutoMate supplement for these contact packs"
            )
    index = torch.as_tensor(fix, device=parts.field.device, dtype=torch.long)
    field = parts.field.view(-1)
    field[index] = -field[index]
    extra = parts.points.new_tensor(pts)[parts.index]
    parts.points = torch.cat((parts.points, extra), dim=1)
    parts.local = parts.points - parts.offset


def _stroke(
    command: torch.Tensor, action: torch.Tensor, travel: torch.Tensor, removal: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reserve time for servo lag and the eight-frame hold on long strokes."""
    # Budget 112 of the 150 commands for full-speed transit, retaining the
    # original signed drive and braking law. Only the long parts need extra speed.
    scale = ((travel + 0.0023) / (0.00046 * 112)).clamp_min(1.0)
    end = travel + 0.002 if removal else 0.0
    # Insertion starts at the rim. The faster long-stroke drive can jam
    # the plug there before the gripper settles. Blend from a lower speed
    # through the first 8 mm, without prescribing motion or aligning the part.
    if not removal:
        u = ((travel - command[:, 0]) / 0.008).clamp(0.0, 1.0)
        ramp = u.square() * (3.0 - 2.0 * u)
        scale = 1.0 + (scale - 1.0) * (1.55 * ramp - 0.55)
    gain = 1.0 + (scale - 1.0) * torch.tanh(650 * (command[:, 0] - end)).square()
    scaled = torch.cat(
        (action[:, :2], action[:, 2:3] * gain[:, None], action[:, 3:]), 1
    )
    return _bounded_command(command, scaled, travel, False, removal)


class P0AutoMate(CADAssembly):
    """Use identical 150-step CAD dynamics, controller and scoring for both learners.

    The arm, pregrasp, removal reward and timing use the local CAD benchmark.
    Assembly uses the goal plug mesh, fingertip trajectory and insertion event
    as in Isaac Lab. The existing penetration and grip checks stay independent.
    Supply the CPU-generated supplement via P0_AUTOMATE_ASSET or contact_pack.
    """

    def __init__(
        self,
        task: str,
        num_envs: int,
        seed: int = 11,
        device: str = "cuda:0",
        *,
        curriculum_steps: int = 0,
        contact_pack: str | Path | None = None,
        variant: str = "revised",
    ) -> None:
        if task not in ("automate", "disassemble") or variant not in ("revised", "p0"):
            raise ValueError("P0AutoMate requires automate or disassemble in P0 mode")
        pack = Path(
            contact_pack
            or os.environ.get(
                "P0_AUTOMATE_ASSET", ASSETS / "contact" / "automate_p0.npz"
            )
        )
        if not pack.is_file():
            raise FileNotFoundError(
                f"Run prepare_p0_automate.py first or set P0_AUTOMATE_ASSET. Missing {pack}"
            )
        super().__init__(
            task,
            num_envs,
            seed=seed,
            device=device,
            curriculum_steps=curriculum_steps,
            variant="revised",
        )
        _fit_contact(self.parts, pack)
        if not self.removal:
            from .p0_automate_score import AutoMateScore

            self.score = AutoMateScore(pack, self.parts.names, self.parts.index)
            self.fingers = tuple(int(j) for j in self.mj_model.jnt_bodyid[7:9])
            self.history = self._phys_state.new_zeros((num_envs, 10, 3))
            self.refresh_history = torch.ones_like(self.held, dtype=torch.bool)

    def _reset_task_buffers(self, reset_mask: torch.Tensor | None) -> None:
        super()._reset_task_buffers(reset_mask)
        if not self.removal:
            self.refresh_history = (
                torch.ones_like(self.held, dtype=torch.bool)
                if reset_mask is None
                else reset_mask.clone()
            )

    def _extra_checkpoint_tensors(self) -> tuple:
        old = super()._extra_checkpoint_tensors()
        return old if self.removal else (*old, self.history, self.refresh_history)

    def _restore_extra_checkpoint_tensors(self, extra: tuple) -> None:
        if not self.removal:
            self.history, self.refresh_history = extra[-2:]
            extra = extra[:-2]
        super()._restore_extra_checkpoint_tensors(extra)

    def _midpoint(self, xpos: torch.Tensor, xmat: torch.Tensor) -> torch.Tensor:
        left, right = self.fingers
        return (
            0.5
            * (
                xpos[:, left]
                + xpos[:, right]
                + 0.0445 * (xmat[:, left, :, 2] + xmat[:, right, :, 2])
            )
            - self.goal
        )

    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        z, yaw = _stroke(self.command, action, self.parts.travel, self.removal)
        return self._joint_targets(action, z, yaw)

    def _endpoint_depth(self, pose: torch.Tensor) -> torch.Tensor:
        p = self.parts
        rot = quat_wxyz_to_mat(pose[:, 3:])
        cloud = (
            (pose[:, :3] - self.goal)[:, None, :]
            + p.offset
            + p.local @ rot.transpose(1, 2)
        )
        d, _ = distance_normal(p.field, p.index, cloud, p.low, p.spacing, p.corners)
        return (-d).relu().amax(1)

    def _compute_reward_and_done(
        self,
        prev_state: torch.Tensor,
        next_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        con_out: torch.Tensor,
        step_count: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        # Wrench evaluations see the beginning of each solver step. Include
        # the final endpoint too, without applying another force or reward.
        with torch.no_grad():
            p = self.parts
            pose = next_state[:, self.j : self.nq]
            rel = pose[:, :3] - self.goal
            quat = pose[:, 3:]
            valid, height, error = automate_pose_test(
                rel, quat, p.offset, p.travel, removal=self.removal
            )
            self.peak = torch.maximum(self.peak, self._endpoint_depth(pose))
        reward, terminated, truncated, info = super()._compute_reward_and_done(
            prev_state, next_state, xpos, xmat, action, prev_action, con_out, step_count
        )
        info.update(
            isaac_valid=valid, isaac_z_mm=height * 1000, isaac_error_mm=error * 1000
        )
        if not self.removal:
            # The demonstration trace and the live TCP share the assembled
            # fingertip midpoint as origin. The reset path runs before the
            # fresh simulated state is installed, so initialize on first use.
            with torch.no_grad():
                if bool(self.refresh_history.any()):
                    prev = self._midpoint(*self.fk.forward(prev_state[:, : self.nq]))
                    self.history = torch.where(
                        self.refresh_history[:, None, None],
                        prev[:, None, :],
                        self.history,
                    )
                    self.refresh_history = torch.zeros_like(self.refresh_history)
            tip = self._midpoint(xpos, xmat)
            rotation = quat_wxyz_to_mat(next_state[:, self.j + 3 : self.nq])
            root = (
                next_state[:, self.j : self.j + 3]
                - self.goal
                + (p.offset - rotation @ p.offset)
            )
            sdf = self.score.surface(root, rotation)
            imitation = self.score.imitation(self.history, tip)
            self.history = torch.cat((self.history[:, 1:], tip.detach()[:, None]), 1)
            reward = sdf + imitation + valid.float()
            info.update(isaac_sdf=sdf.detach(), isaac_imitation=imitation.detach())
        return reward, terminated, truncated, info
