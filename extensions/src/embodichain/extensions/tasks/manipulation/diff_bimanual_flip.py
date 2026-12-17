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

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffBimanualFlipEnv"]

_BIMANUAL_URDF = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "tasks"
    / "manipulation"
    / "diff_bimanual_flip"
    / "bimanual_piper.urdf"
)


def _quat_xyzw_to_mat(q: torch.Tensor) -> torch.Tensor:
    qn = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1.0e-8)
    x, y, z, w = qn.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            torch.stack(
                (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1
            ),
            torch.stack(
                (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1
            ),
            torch.stack(
                (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1
            ),
        ),
        dim=-2,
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

    @staticmethod
    def _resolve_mj_id(mj_model: Any, obj_type: int, count: int, name: str) -> int:
        import mujoco

        exact = int(mujoco.mj_name2id(mj_model, obj_type, name))
        if exact >= 0:
            return exact
        matches = [
            idx
            for idx in range(count)
            if (full := mujoco.mj_id2name(mj_model, obj_type, idx) or "") == name
            or full.endswith(f"_{name}")
            or full.endswith(f"/{name}")
            or f"/{name}_" in full
        ]
        if len(matches) != 1:
            names = [mujoco.mj_id2name(mj_model, obj_type, i) for i in range(count)]
            raise KeyError(
                f"Expected unique match for {name!r}, found {matches} in {names}"
            )
        return matches[0]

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

    def _init_sim_state(self, **kwargs: Any) -> None:
        super()._init_sim_state(**kwargs)
        import mujoco

        service = self._executor.service
        assert service is not None
        adjoint = service.adjoint
        inner = adjoint._inner
        mj_model = adjoint._model
        self._nq = int(mj_model.nq)
        self._nv = int(mj_model.nv)
        self._bodies_per_world = int(inner.model.body_count) // self.num_envs
        body_to_nw = inner.mjc_body_to_newton.numpy()[0]

        left_arm_names = [f"left_j{i}" for i in range(1, 7)]
        right_arm_names = [f"right_j{i}" for i in range(1, 7)]
        left_finger_names = ["left_fpos", "left_fneg"]
        right_finger_names = ["right_fpos", "right_fneg"]
        all_art_names = (
            left_arm_names + left_finger_names + right_arm_names + right_finger_names
        )

        jnt_id = {
            nm: self._resolve_mj_id(
                mj_model, mujoco.mjtObj.mjOBJ_JOINT, int(mj_model.njnt), nm
            )
            for nm in all_art_names
        }
        free_jids = [
            j
            for j in range(int(mj_model.njnt))
            if int(mj_model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        if len(free_jids) != 1:
            raise RuntimeError(
                f"DiffBimanualFlip-v1 expected 1 freejoint (parcel), found {len(free_jids)}."
            )
        parcel_jid = free_jids[0]
        self._parcel_qadr = int(mj_model.jnt_qposadr[parcel_jid])
        self._parcel_dadr = int(mj_model.jnt_dofadr[parcel_jid])
        parcel_mj_bid = int(mj_model.jnt_bodyid[parcel_jid])
        self._parcel_body_local = (
            int(body_to_nw[parcel_mj_bid]) % self._bodies_per_world
        )

        self._left_arm_qadr = torch.tensor(
            [int(mj_model.jnt_qposadr[jnt_id[nm]]) for nm in left_arm_names],
            dtype=torch.long,
            device=self.device,
        )
        self._right_arm_qadr = torch.tensor(
            [int(mj_model.jnt_qposadr[jnt_id[nm]]) for nm in right_arm_names],
            dtype=torch.long,
            device=self.device,
        )
        self._left_finger_qadr = torch.tensor(
            [int(mj_model.jnt_qposadr[jnt_id[nm]]) for nm in left_finger_names],
            dtype=torch.long,
            device=self.device,
        )
        self._right_finger_qadr = torch.tensor(
            [int(mj_model.jnt_qposadr[jnt_id[nm]]) for nm in right_finger_names],
            dtype=torch.long,
            device=self.device,
        )
        self._art_qadr = torch.tensor(
            [int(mj_model.jnt_qposadr[jnt_id[nm]]) for nm in all_art_names],
            dtype=torch.long,
            device=self.device,
        )
        self._art_dadr = torch.tensor(
            [int(mj_model.jnt_dofadr[jnt_id[nm]]) for nm in all_art_names],
            dtype=torch.long,
            device=self.device,
        )
        self._arm12_dadr = torch.tensor(
            [
                int(mj_model.jnt_dofadr[jnt_id[nm]])
                for nm in (left_arm_names + right_arm_names)
            ],
            dtype=torch.long,
            device=self.device,
        )

        # Map position-drive actuator slots to canonical [L6, Lf2, R6, Rf2] columns.
        declared = self.cfg.differentiation.actuator_names
        model_act_names = service.param_spec.actuator_names
        jid_to_pos_slot: dict[int, int] = {}
        for slot_idx, act_name in enumerate(declared):
            a = model_act_names.index(act_name)
            if float(mj_model.actuator_biasprm[a, 1]) >= 0.0:
                continue
            jid = int(mj_model.actuator_trnid[a, 0])
            jid_to_pos_slot[jid] = slot_idx

        self._slot_to_canon: dict[int, int] = {}
        for canon_i, nm in enumerate(all_art_names):
            self._slot_to_canon[jid_to_pos_slot[jnt_id[nm]]] = canon_i

        # Finger pad body indices for differentiable fingertip midpoints.
        self._lfpos_local = (
            int(
                body_to_nw[
                    self._resolve_mj_id(
                        mj_model,
                        mujoco.mjtObj.mjOBJ_BODY,
                        int(mj_model.nbody),
                        "left_finger_pos",
                    )
                ]
            )
            % self._bodies_per_world
        )
        self._lfneg_local = (
            int(
                body_to_nw[
                    self._resolve_mj_id(
                        mj_model,
                        mujoco.mjtObj.mjOBJ_BODY,
                        int(mj_model.nbody),
                        "left_finger_neg",
                    )
                ]
            )
            % self._bodies_per_world
        )
        self._rfpos_local = (
            int(
                body_to_nw[
                    self._resolve_mj_id(
                        mj_model,
                        mujoco.mjtObj.mjOBJ_BODY,
                        int(mj_model.nbody),
                        "right_finger_pos",
                    )
                ]
            )
            % self._bodies_per_world
        )
        self._rfneg_local = (
            int(
                body_to_nw[
                    self._resolve_mj_id(
                        mj_model,
                        mujoco.mjtObj.mjOBJ_BODY,
                        int(mj_model.nbody),
                        "right_finger_neg",
                    )
                ]
            )
            % self._bodies_per_world
        )

        # Arena offsets in Newton world order from the fixed bimanual_base mocap root.
        self._world_offsets = torch.as_tensor(
            inner.mjw_data.mocap_pos.numpy()[:, 0],
            dtype=torch.float32,
            device=self.device,
        )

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

        with torch.no_grad():
            preview_rng = torch.Generator(device=self.device).manual_seed(0)
            custom_phys = self._initial_physical_state(
                self._all_env_ids, preview_rng, self._executor.initial
            )
            if custom_phys is not None:
                self._state = custom_phys
            self._task_state = self._initial_task_state(self._all_env_ids, preview_rng)
            self._obs = self._observe(self._state, self._task_state)

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        if not hasattr(self, "_art_qadr"):
            return None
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

        st = torch.zeros((count, self._nq + self._nv), dtype=torch.float32, device=dev)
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
        zeros = torch.zeros((a.shape[0],), dtype=a.dtype, device=a.device)
        n_slots = len(self.cfg.differentiation.actuator_names)
        cols = [
            canon[:, self._slot_to_canon[s]] if s in self._slot_to_canon else zeros
            for s in range(n_slots)
        ]
        return {"target": torch.stack(cols, dim=-1)}

    def _scene_features(
        self, state: FunctionalSolverState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from dexsim.engine.newton_physics import DifferentiableContactView

        body_q = state.physical["body_q"].reshape(
            self.num_envs, self._bodies_per_world, 7
        )
        parcel_q = body_q[:, self._parcel_body_local]
        parcel_pos = parcel_q[:, :3] - self._world_offsets
        parcel_mat = _quat_xyzw_to_mat(parcel_q[:, 3:7])
        left_tip = (
            0.5 * (body_q[:, self._lfpos_local, :3] + body_q[:, self._lfneg_local, :3])
            - self._world_offsets
        )
        right_tip = (
            0.5 * (body_q[:, self._rfpos_local, :3] + body_q[:, self._rfneg_local, :3])
            - self._world_offsets
        )
        contacts = DifferentiableContactView.from_state(state)
        f_tot = contacts.normal_force.abs().sum(dim=-1)
        return parcel_pos, parcel_mat, left_tip, right_tip, f_tot

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        del task
        if not hasattr(self, "_art_qadr"):
            return torch.zeros(
                (self.num_envs, 55), dtype=torch.float32, device=self.device
            )
        mj_state = state.history["mujoco_state"]
        qpos = mj_state[:, : self._nq]
        qvel = mj_state[:, self._nq :]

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
        mj_state = successor.history["mujoco_state"]
        qvel = mj_state[:, self._nq :]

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

        next_task = {"prev_action": a}
        info: dict[str, Any] = {
            "ldot": r22.detach(),
            "parcel_y": parcel_y.detach(),
            "success": (r22 > 0.75).detach(),
        }
        return reward, terminated, truncated, next_task, info
