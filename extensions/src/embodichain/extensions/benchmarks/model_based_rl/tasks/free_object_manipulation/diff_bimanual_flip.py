# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Differentiable dual-arm Piper bimanual parcel flip and transport task."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import (
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RobotCfg,
)
from embodichain.lab.sim.objects import Robot
from embodichain.utils.math import matrix_from_quat

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffBimanualFlipEnv"]

_BIMANUAL_URDF = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "free_object_manipulation"
    / "diff_bimanual_flip"
    / "bimanual_piper.urdf"
)


@register_env("DiffBimanualFlip-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffBimanualFlipEnv(DifferentiableEnv):
    """Dual 6-DOF Piper bimanual parcel flip and +y outfeed transport task."""

    _supports_replay = True

    ARM_SPACING_Y: float = 0.295
    SHOULDER_Z: float = 0.18
    UPPER_ARM_LEN: float = 0.29
    FOREARM_LEN: float = 0.27
    TOOL_LEN: float = 0.10

    PARCEL_NOMINAL_X: float = 0.34
    PARCEL_NOMINAL_Y: float = 0.0
    PARCEL_HX: float = 0.075
    PARCEL_HY: float = 0.10
    PARCEL_HZ: float = 0.0275
    OUTFEED_TARGET_Y: float = 0.20
    SUCCESS_UPRIGHT_R22: float = 0.75
    SUCCESS_OUTFEED_MIN_Y: float = 0.10

    PAD_BASE_OFFSET: float = 0.014
    PAD_HALF_X: float = 0.012
    PAD_HALF_Y: float = 0.045
    PAD_HALF_Z: float = 0.025

    READY_TOOL_PITCH: float = 2.95
    READY_JAW_OPEN: float = 0.004
    READY_JAW_BIAS: float = -2.8332133
    READY_YAW_TOEIN: float = 0.14

    JNT_LIMITS_LOW: tuple[float, ...] = (-2.6, 0.0, -2.95, -1.75, -1.22, -2.09)
    JNT_LIMITS_HIGH: tuple[float, ...] = (2.2, 3.14, 0.0, 1.75, 1.22, 2.09)
    ARM_ACTION_SCALE: tuple[float, ...] = (0.65, 0.55, 0.65, 0.60, 0.55, 0.70)

    def _setup_scene(self, **kwargs: Any) -> None:
        if self.cfg.sim_cfg.ground_plane_attrs is None:
            self.cfg.sim_cfg.ground_plane_attrs = RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(condim=3),
                material_props=NewtonRigidBodyMaterialCfg(
                    static_friction=0.45,
                    dynamic_friction=0.45,
                    solref=(0.02, 1.0),
                    solimp=(0.9, 0.9, 0.002, 0.5, 2.0),
                ),
            )
        super()._setup_scene(**kwargs)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffBimanualFlip-v1 requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError("DiffBimanualFlip-v1 owns its dual-arm Piper URDF.")
        robot_cfg.fpath = str(_BIMANUAL_URDF)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(14,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(55,), dtype=np.float32
        )
        return self.robot

    @classmethod
    def _parcel_y_band_bounds(
        cls,
        roll: torch.Tensor,
        py: torch.Tensor,
        pz: torch.Tensor,
        z_lo: torch.Tensor,
        z_hi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = torch.cos(roll)
        s = torch.sin(roll)
        signs = ((1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0))
        cy = [py + sy * cls.PARCEL_HY * c - sz * cls.PARCEL_HZ * s for sy, sz in signs]
        cz = [pz + sy * cls.PARCEL_HY * s + sz * cls.PARCEL_HZ * c for sy, sz in signs]

        big = torch.full_like(py, 1.0e6)
        y_min = big.clone()
        y_max = -big.clone()
        for i in range(4):
            ya, za = cy[i], cz[i]
            yb, zb = cy[(i + 1) % 4], cz[(i + 1) % 4]
            in_a = (za >= z_lo) & (za <= z_hi)
            y_min = torch.where(in_a, torch.minimum(y_min, ya), y_min)
            y_max = torch.where(in_a, torch.maximum(y_max, ya), y_max)
            dz = zb - za
            safe_dz = torch.where(dz.abs() > 1.0e-7, dz, torch.ones_like(dz))
            for z_cut in (z_lo, z_hi):
                cross = ((za - z_cut) * (zb - z_cut) <= 0.0) & (dz.abs() > 1.0e-7)
                t = ((z_cut - za) / safe_dz).clamp(0.0, 1.0)
                y_int = ya + t * (yb - ya)
                y_min = torch.where(cross, torch.minimum(y_min, y_int), y_min)
                y_max = torch.where(cross, torch.maximum(y_max, y_int), y_max)
        y_half = cls.PARCEL_HY * c.abs() + cls.PARCEL_HZ * s.abs()
        valid = y_min < 1.0e5
        y_min = torch.where(valid, y_min, py - y_half)
        y_max = torch.where(valid, y_max, py + y_half)
        return y_min, y_max

    @classmethod
    def _piper_ik_batch(
        cls,
        target_xyz: torch.Tensor,
        *,
        base_y: float,
        side_sign: float,
    ) -> torch.Tensor:
        dx = target_xyz[:, 0]
        dy = target_xyz[:, 1] - float(base_y)
        tz = target_xyz[:, 2]

        r_tip = torch.sqrt(dx * dx + dy * dy + 1.0e-12)
        j1 = torch.atan2(dy, dx)

        sin_t = math.sin(cls.READY_TOOL_PITCH)
        cos_t = math.cos(cls.READY_TOOL_PITCH)
        r_w = r_tip - cls.TOOL_LEN * sin_t
        z_w = tz - cls.TOOL_LEN * cos_t

        dr = r_w
        dz = z_w - cls.SHOULDER_Z
        d = torch.sqrt(dr * dr + dz * dz + 1.0e-12)
        l1, l2 = cls.UPPER_ARM_LEN, cls.FOREARM_LEN
        d_clamped = d.clamp(min=abs(l1 - l2) + 0.005, max=l1 + l2 - 0.005)

        cos_beta = (
            (l1 * l1 + l2 * l2 - d_clamped * d_clamped) / (2.0 * l1 * l2)
        ).clamp(-0.999, 0.999)
        beta = torch.acos(cos_beta)
        j3 = -(math.pi - beta)

        cos_gamma = (
            (l1 * l1 + d_clamped * d_clamped - l2 * l2) / (2.0 * l1 * d_clamped)
        ).clamp(-0.999, 0.999)
        gamma = torch.acos(cos_gamma)
        j2 = torch.atan2(dr, dz) - gamma

        j4 = torch.zeros_like(j1)
        j5 = cls.READY_TOOL_PITCH - (j2 - j3)
        j6 = j1 + side_sign * (0.5 * math.pi - cls.READY_YAW_TOEIN)

        q = torch.stack((j1, j2, j3, j4, j5, j6), dim=-1)
        low = torch.tensor(cls.JNT_LIMITS_LOW, dtype=q.dtype, device=q.device) + 0.03
        high = torch.tensor(cls.JNT_LIMITS_HIGH, dtype=q.dtype, device=q.device) - 0.03
        return q.clamp(min=low, max=high)

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        left_arm_names = tuple(f"left_j{i}" for i in range(1, 7))
        right_arm_names = tuple(f"right_j{i}" for i in range(1, 7))
        left_finger_names = ("left_fpos", "left_fneg")
        right_finger_names = ("right_fpos", "right_fneg")
        all_art_names = (
            left_arm_names + left_finger_names + right_arm_names + right_finger_names
        )

        self._parcel_qadr, self._parcel_dadr, self._parcel_body_local = (
            view.free_joint_addresses()
        )
        self._left_arm_qadr = view.joint_qpos_indices(left_arm_names)
        self._right_arm_qadr = view.joint_qpos_indices(right_arm_names)
        self._left_finger_qadr = view.joint_qpos_indices(left_finger_names)
        self._right_finger_qadr = view.joint_qpos_indices(right_finger_names)
        self._art_qadr = view.joint_qpos_indices(all_art_names)
        self._art_dadr = view.joint_dof_indices(all_art_names)
        self._arm12_dadr = view.joint_dof_indices(left_arm_names + right_arm_names)

        self._lfpos_local = view.body_local_index("left_finger_pos")
        self._lfneg_local = view.body_local_index("left_finger_neg")
        self._rfpos_local = view.body_local_index("right_finger_pos")
        self._rfneg_local = view.body_local_index("right_finger_neg")
        self._world_offsets = view.world_origins(0)

        left_ready_xyz = torch.tensor(
            [[self.PARCEL_NOMINAL_X, +0.215, 0.058]],
            dtype=torch.float32,
            device=self.device,
        )
        right_ready_xyz = torch.tensor(
            [[self.PARCEL_NOMINAL_X, -0.058, 0.066]],
            dtype=torch.float32,
            device=self.device,
        )
        self._left_ready_q = self._piper_ik_batch(
            left_ready_xyz, base_y=+self.ARM_SPACING_Y, side_sign=+1.0
        )[0]
        self._right_ready_q = self._piper_ik_batch(
            right_ready_xyz, base_y=-self.ARM_SPACING_Y, side_sign=-1.0
        )[0]
        self._arm_scale = torch.tensor(
            self.ARM_ACTION_SCALE, dtype=torch.float32, device=self.device
        )
        jaw_ref = torch.tensor(
            [self.READY_JAW_OPEN, -self.READY_JAW_OPEN],
            dtype=torch.float32,
            device=self.device,
        )
        self._art_qref = torch.cat(
            (self._left_ready_q, jaw_ref, self._right_ready_q, jaw_ref), dim=0
        )
        self._parcel_nominal_pos = torch.tensor(
            [self.PARCEL_NOMINAL_X, self.PARCEL_NOMINAL_Y, 0.03],
            dtype=torch.float32,
            device=self.device,
        )
        self._pad_y_half = (
            (self.PAD_BASE_OFFSET + self.READY_JAW_OPEN + self.PAD_HALF_X)
            * abs(math.cos(math.pi - self.READY_TOOL_PITCH))
            * abs(math.cos(self.READY_YAW_TOEIN))
            + self.PAD_HALF_Y * abs(math.sin(self.READY_YAW_TOEIN))
            + self.PAD_HALF_Z * abs(math.sin(math.pi - self.READY_TOOL_PITCH))
        )

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        count = self.num_envs
        dev = self.device

        def rand_u(lo: float, hi: float) -> torch.Tensor:
            return lo + (hi - lo) * torch.rand(
                (count,), dtype=torch.float32, device=dev, generator=rng
            )

        n0 = int(round(0.40 * count))
        n1 = int(round(0.35 * count))
        n2 = max(0, count - n0 - n1)
        modes = torch.cat(
            (
                torch.zeros(n0, dtype=torch.int64, device=dev),
                torch.ones(n1, dtype=torch.int64, device=dev),
                torch.full((n2,), 2, dtype=torch.int64, device=dev),
            ),
            dim=0,
        )[:count]
        modes = modes[torch.randperm(count, generator=rng, device=dev)]
        m0 = modes == 0
        m1 = modes == 1

        roll = torch.where(
            m0,
            math.pi + rand_u(-0.02, 0.02),
            torch.where(
                m1,
                math.pi * rand_u(0.65, 0.85),
                math.pi * rand_u(0.35, 0.60),
            ),
        )
        z_half = (
            self.PARCEL_HY * torch.sin(roll).abs()
            + self.PARCEL_HZ * torch.cos(roll).abs()
        )
        px = self.PARCEL_NOMINAL_X + rand_u(-0.015, 0.015)
        py = torch.where(m0 | m1, rand_u(-0.015, 0.015), rand_u(0.0, 0.04))
        pz = z_half + 0.0006

        half_r = 0.5 * roll
        qw = torch.cos(half_r)
        qx = torch.sin(half_r)
        qy = torch.zeros_like(qw)
        qz = torch.zeros_like(qw)

        lz = torch.where(
            m0,
            torch.full_like(pz, 0.052) + rand_u(-0.002, 0.004),
            torch.where(
                m1,
                (pz - 0.005).clamp(min=0.054, max=0.105),
                pz.clamp(min=0.058, max=0.115),
            ),
        )
        rz = torch.where(
            m0,
            torch.full_like(pz, 0.052) + rand_u(-0.002, 0.004),
            torch.where(
                m1,
                (pz - 0.005).clamp(min=0.054, max=0.105),
                pz.clamp(min=0.058, max=0.115),
            ),
        )

        pad_z_eff = self.PAD_HALF_Z * abs(math.cos(math.pi - self.READY_TOOL_PITCH)) + (
            self.PAD_BASE_OFFSET + self.READY_JAW_OPEN + self.PAD_HALF_X
        ) * abs(math.sin(math.pi - self.READY_TOOL_PITCH))
        _, y_max_l = self._parcel_y_band_bounds(
            roll, py, pz, lz - pad_z_eff, lz + pad_z_eff
        )
        y_min_r, _ = self._parcel_y_band_bounds(
            roll, py, pz, rz - pad_z_eff, rz + pad_z_eff
        )

        clear_l = torch.where(
            m0,
            rand_u(0.018, 0.032),
            torch.where(m1, rand_u(0.014, 0.022), rand_u(0.016, 0.026)),
        )
        clear_r = torch.where(
            m0,
            rand_u(0.018, 0.032),
            torch.where(m1, rand_u(0.0005, 0.0018), rand_u(0.0005, 0.0018)),
        )

        ly = y_max_l + self._pad_y_half + clear_l
        ry = y_min_r - self._pad_y_half - clear_r
        lx = px + rand_u(-0.006, 0.006)
        rx = px + rand_u(-0.006, 0.006)

        left_q = self._piper_ik_batch(
            torch.stack((lx, ly, lz), dim=-1),
            base_y=+self.ARM_SPACING_Y,
            side_sign=+1.0,
        )
        right_q = self._piper_ik_batch(
            torch.stack((rx, ry, rz), dim=-1),
            base_y=-self.ARM_SPACING_Y,
            side_sign=-1.0,
        )
        jaw = torch.full((count,), self.READY_JAW_OPEN, dtype=torch.float32, device=dev)

        st = self.dynamics_view.empty_mujoco_state()
        st[:, self._left_arm_qadr] = left_q
        st[:, self._left_finger_qadr[0]] = jaw
        st[:, self._left_finger_qadr[1]] = -jaw
        st[:, self._right_arm_qadr] = right_q
        st[:, self._right_finger_qadr[0]] = jaw
        st[:, self._right_finger_qadr[1]] = -jaw

        pq = self._parcel_qadr
        st[:, pq + 0] = px + self._world_offsets[:, 0]
        st[:, pq + 1] = py + self._world_offsets[:, 1]
        st[:, pq + 2] = pz + self._world_offsets[:, 2]
        st[:, pq + 3] = qw
        st[:, pq + 4] = qx
        st[:, pq + 5] = qy
        st[:, pq + 6] = qz
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        count = int(ids.numel())
        return {
            "prev_action": torch.zeros(
                (count, 14), dtype=torch.float32, device=self.device
            )
        }

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        a = action.clamp(-1.0, 1.0)
        left_q_t = (
            self._left_ready_q.unsqueeze(0) + self._arm_scale.unsqueeze(0) * a[:, 0:6]
        )
        right_q_t = (
            self._right_ready_q.unsqueeze(0) + self._arm_scale.unsqueeze(0) * a[:, 6:12]
        )
        left_jaw = 0.002 + 0.036 * torch.sigmoid(
            3.2 * a[:, 12:13] + self.READY_JAW_BIAS
        )
        right_jaw = 0.002 + 0.036 * torch.sigmoid(
            3.2 * a[:, 13:14] + self.READY_JAW_BIAS
        )
        canon = torch.cat(
            (left_q_t, left_jaw, -left_jaw, right_q_t, right_jaw, -right_jaw), dim=-1
        )
        return {"target": canon}

    def _scene_features(
        self, state: FunctionalSolverState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        view = self.dynamics_view
        parcel_pos, parcel_quat = view.body_poses(
            state, self._parcel_body_local, origin=self._world_offsets
        )
        parcel_mat = matrix_from_quat(parcel_quat)
        lfpos, _ = view.body_poses(state, self._lfpos_local, origin=self._world_offsets)
        lfneg, _ = view.body_poses(state, self._lfneg_local, origin=self._world_offsets)
        rfpos, _ = view.body_poses(state, self._rfpos_local, origin=self._world_offsets)
        rfneg, _ = view.body_poses(state, self._rfneg_local, origin=self._world_offsets)
        left_tip = 0.5 * (lfpos + lfneg)
        right_tip = 0.5 * (rfpos + rfneg)
        contacts = view.contacts(state)
        f_tot = contacts.normal_force.abs().sum(dim=-1)
        return parcel_pos, parcel_mat, left_tip, right_tip, f_tot

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        del task
        view = self.dynamics_view
        qpos = view.qpos(state)
        qvel = view.qvel(state)

        art_q = qpos[:, self._art_qadr] - self._art_qref.unsqueeze(0)
        art_qd = qvel[:, self._art_dadr] * 0.2

        parcel_pos, p_mat, left_tip, right_tip, f_tot = self._scene_features(state)
        parcel_rel_pos = parcel_pos - self._parcel_nominal_pos.unsqueeze(0)
        p_yaxis = p_mat[:, :, 1]
        p_zaxis = p_mat[:, :, 2]

        pd = self._parcel_dadr
        parcel_linvel = qvel[:, pd : pd + 3]
        parcel_angvel = qvel[:, pd + 3 : pd + 6] * 0.2
        l_rel = left_tip - parcel_pos
        r_rel = right_tip - parcel_pos
        outfeed_err = self.OUTFEED_TARGET_Y - parcel_pos[:, 1:2]
        f_feat = torch.tanh(0.05 * f_tot).unsqueeze(-1)

        return torch.cat(
            (
                art_q,
                art_qd,
                parcel_rel_pos,
                p_yaxis,
                p_zaxis,
                parcel_linvel,
                parcel_angvel,
                l_rel,
                r_rel,
                outfeed_err,
                f_feat,
            ),
            dim=-1,
        )

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: dict[str, torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, Any],
    ]:
        del previous
        a = action.clamp(-1.0, 1.0)
        qvel = self.dynamics_view.qvel(successor)

        parcel_pos, p_mat, left_tip, right_tip, f_tot = self._scene_features(successor)
        parcel_x = parcel_pos[:, 0]
        parcel_y = parcel_pos[:, 1]
        parcel_z = parcel_pos[:, 2]
        r22 = p_mat[:, 2, 2]

        r_flip = 3.0 * (r22 + 1.0) * 0.5 + 1.5 * torch.sigmoid((r22 - 0.5) / 0.2)
        w_up = torch.sigmoid((r22 - 0.2) / 0.3)
        r_push = (
            1.5 * w_up * torch.exp(-(((parcel_y - self.OUTFEED_TARGET_Y) / 0.18) ** 2))
        )
        r_center = (
            -1.0 * (parcel_x - self.PARCEL_NOMINAL_X) ** 2
            - 0.5 * (parcel_z - 0.06).clamp_min(0.0) ** 2
        )
        d_left_tip = torch.sqrt(((left_tip - parcel_pos) ** 2).sum(dim=-1) + 1.0e-6)
        d_right_tip = torch.sqrt(((right_tip - parcel_pos) ** 2).sum(dim=-1) + 1.0e-6)
        r_engage = -1.8 * (d_left_tip + d_right_tip)
        f_excess = F.softplus(f_tot - 25.0)
        # Pseudo-Huber force penalty: matches -0.005 * excess^2 near threshold
        # while staying linear at high transient contact spikes.
        r_force = -1.0 * (torch.sqrt(1.0 + (f_excess / 10.0) ** 2) - 1.0)
        arm_qvel = qvel[:, self._arm12_dadr]
        r_smooth = -0.02 * ((a - task["prev_action"]) ** 2).mean(dim=-1) - 0.002 * (
            arm_qvel**2
        ).mean(dim=-1)
        reward = r_flip + r_push + r_center + r_engage + r_force + r_smooth

        terminated = (
            ((parcel_x - self.PARCEL_NOMINAL_X).abs() > 0.45)
            | (parcel_y.abs() > 0.55)
            | (parcel_z > 0.50)
        )
        truncated = torch.zeros_like(terminated)

        flipped = (r22 > self.SUCCESS_UPRIGHT_R22) & (~terminated)
        outfed = parcel_y >= self.SUCCESS_OUTFEED_MIN_Y
        success = (flipped & outfed).detach()

        next_task = {"prev_action": a}
        info: dict[str, Any] = {
            "ldot": r22.detach(),
            "parcel_y": parcel_y.detach(),
            "flipped": flipped.float().detach(),
            "success": success,
        }
        return reward, terminated, truncated, next_task, info
