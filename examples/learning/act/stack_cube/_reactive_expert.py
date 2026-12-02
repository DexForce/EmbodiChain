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
"""Experimental reactive cube-stack expert; privileged geometry is for labels only."""

from __future__ import annotations
from typing import Any
import math
import numpy as np
import torch
from scipy.spatial.transform import Rotation

__all__ = ["ReactiveStackExpert"]


class ReactiveStackExpert:
    """Use a fixed wrist orientation and actual held-object geometry for feedback."""

    def __init__(
        self, env: Any | None = None, *, wrist_yaw: float = math.pi / 2
    ) -> None:
        self.env = env.unwrapped if env is not None else None
        self.edge = 0.0468
        self.position_step = 0.024
        self.rotation_step = 0.12
        self.position_scale = 0.5
        self.rotation_scale = 0.5
        c, s = math.cos(wrist_yaw), math.sin(wrist_yaw)
        self.wrist_rotation = np.array(
            [[c, s, 0], [s, -c, 0], [0, 0, -1]], dtype=np.float64
        )
        if self.env is not None:
            self.blue = self.env.sim.get_rigid_object("blue")
            self.red = self.env.sim.get_rigid_object("red")
            self.arm = self.env.action_manager.get_term("arm")
            m = self.arm.descriptor.metadata
            assert self.arm.descriptor.contract == "eef_pose.relative_substep_dls@1"
            self.position_scale = m["translation_scale"]
            self.rotation_scale = m["rotation_scale"]
            self.fingers = self.env.robot.get_joint_ids("hand")

    @staticmethod
    def _bounded(value: np.ndarray, limit: float) -> np.ndarray:
        return value * np.minimum(
            1.0,
            limit / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-12),
        )

    def compute(
        self, blue: np.ndarray, red: np.ndarray, tcp: np.ndarray, fingers: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Return finite raw requests, phase labels, validity and measured diagnostics.

        The controller does not use a demonstration clock or an unobserved stage.
        Wrist pose uses proprioception; object poses are available only to this expert.
        """
        n = len(red)
        half = self.edge / 2
        rb, rr, rt = blue[:, :3, :3], red[:, :3, :3], tcp[:, :3, :3]
        bp, rp, tp = blue[:, :3, 3], red[:, :3, 3], tcp[:, :3, 3]
        red_half_z = half * np.abs(rr[:, 2, :]).sum(1)
        blue_top = bp[:, 2] + half * np.abs(rb[:, 2, :]).sum(1)
        xy = np.linalg.norm(rp[:, :2] - bp[:, :2], axis=1)
        supported = (
            (xy < 0.012)
            & (np.abs(rp[:, 2] - red_half_z - blue_top) < 0.004)
            & (rp[:, 2] > bp[:, 2] + 0.03)
        )
        relative = np.einsum("nji,nj->ni", rt, rp - tp)
        closing_axis = rt[:, :, 1]
        cube_half_width = half * np.abs(np.einsum("nji,nj->ni", rr, closing_axis)).sum(
            1
        )
        gap = np.abs(fingers).mean(1)
        width_contact = (
            (np.abs(gap - cube_half_width) < 0.003)
            & (np.abs(fingers).min(1) > 0.012)
            & (np.abs(fingers).max(1) < 0.039)
        )
        near_grasp = np.abs(relative[:, 2]) < 0.014
        lifted = rp[:, 2] > half + 0.038
        held = (
            (np.linalg.norm(rp - tp, axis=1) < 0.055)
            & width_contact
            & (near_grasp | lifted)
        )
        available = (
            np.isfinite(np.concatenate([bp, rp, tp, fingers], axis=1)).all(1)
            & (rp[:, 2] > -0.02)
            & (bp[:, 2] > -0.02)
            & (rp[:, 0] > 0.2)
            & (rp[:, 0] < 0.8)
            & (np.abs(rp[:, 1]) < 0.4)
        )
        target = tp.copy()
        goal_r = np.repeat(self.wrist_rotation[None], n, axis=0)
        grip = np.ones(n)
        angular = np.linalg.norm(
            Rotation.from_matrix(goal_r @ np.swapaxes(rt, 1, 2)).as_rotvec(), axis=1
        )
        # Not holding: approach from above, then close at the measured cube center.
        alignment = np.linalg.norm(tp[:, :2] - rp[:, :2], axis=1)
        descend = (alignment < 0.008) & (angular < 0.12)
        target[:, :2] = rp[:, :2]
        target[:, 2] = rp[:, 2] + 0.08
        target[descend, 2] = rp[descend, 2]
        grasp_ready = descend & (np.abs(tp[:, 2] - rp[:, 2]) < 0.004)
        grip[grasp_ready] = -1
        empty_closed = (np.abs(fingers).max(1) < 0.01) & ~held
        grip[empty_closed] = 1
        # Holding: compensate the real grasp transform; cube yaw is unrestricted.
        object_goal_r = goal_r @ np.swapaxes(rt, 1, 2) @ rr
        target_red = rp.copy()
        contact_z = blue_top + half * np.abs(object_goal_r[:, 2, :]).sum(1) + 0.0015
        hover_z = contact_z + 0.05
        aligned = (xy < 0.009) | ((rp[:, 2] - contact_z < 0.03) & (xy < 0.015))
        high = rp[:, 2] > hover_z - 0.005
        align_move = held & ~aligned & high
        target_red[align_move, :2] = bp[align_move, :2]
        target_red[align_move, 2] = hover_z[align_move]
        lift = held & ~aligned & ~high
        target_red[lift, 2] = hover_z[lift]
        down = held & aligned
        target_red[down, :2] = bp[down, :2]
        target_red[down, 2] = contact_z[down]
        object_to_tcp = np.einsum("nji,nj->ni", rr, tp - rp)
        carrying_target = target_red + np.einsum(
            "nij,nj->ni", object_goal_r, object_to_tcp
        )
        target[held] = carrying_target[held]
        grip[held] = -1
        # Absorbing goal behavior is explicitly supervised through the horizon.
        target[supported] = tp[supported]
        grip[supported] = 1
        opening = supported & (np.abs(fingers).min(1) < 0.039)
        goal_r[opening] = rt[opening]
        retreat = supported & ~opening
        target[retreat, 2] = np.maximum(tp[retreat, 2], blue_top[retreat] + 0.15)
        position_limit = np.full((n, 1), self.position_step)
        position_limit[held & aligned & (rp[:, 2] - contact_z < 0.03)] = 0.012
        displacement = target - tp
        position = displacement * np.minimum(
            1.0,
            position_limit
            / np.maximum(np.linalg.norm(displacement, axis=1, keepdims=True), 1e-12),
        )
        rotation = self._bounded(
            Rotation.from_matrix(goal_r @ np.swapaxes(rt, 1, 2)).as_rotvec(),
            self.rotation_step,
        )
        action = np.concatenate(
            [
                position / self.position_scale,
                rotation / self.rotation_scale,
                grip[:, None],
            ],
            axis=1,
        ).astype(np.float32)
        action[~available] = 0
        action[~available, 6] = 1
        phase = np.where(supported, 2, np.where(held & lifted, 1, 0)).astype(np.int8)
        return (
            action,
            phase,
            available,
            {
                "supported": supported,
                "held": held,
                "xy_error": xy,
                "target_red": target_red,
                "contact_z": contact_z,
                "target_tcp": target,
                "gap": gap,
                "cube_half_width": cube_half_width,
            },
        )

    def query(
        self,
    ) -> tuple[torch.Tensor, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Read measured state and produce an expert request for the native manager."""
        q = self.env.robot.get_qpos()
        tcp = self.arm._compute_pose(q)
        matrices = [
            self.blue.get_local_pose(to_matrix=True),
            self.red.get_local_pose(to_matrix=True),
            tcp,
        ]
        packed = (
            torch.cat([m.flatten(1) for m in matrices] + [q[:, self.fingers]], dim=1)
            .detach()
            .cpu()
            .numpy()
        )
        action, phase, available, info = self.compute(
            packed[:, :16].reshape(-1, 4, 4),
            packed[:, 16:32].reshape(-1, 4, 4),
            packed[:, 32:48].reshape(-1, 4, 4),
            packed[:, 48:50],
        )
        return torch.as_tensor(action, device=self.env.device), phase, available, info
