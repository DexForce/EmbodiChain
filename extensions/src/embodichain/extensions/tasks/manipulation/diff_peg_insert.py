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

"""Differentiable 6-DOF square peg-in-hole precision insertion task."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.objects import Robot

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffPegInsertEnv"]

_PEG_WRIST_URDF = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "tasks"
    / "manipulation"
    / "diff_peg_insert"
    / "peg_wrist.urdf"
)


def _quat_xyzw_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Convert `(..., 4)` XYZW quaternions into `(..., 3, 3)` rotation matrices."""
    qn = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1.0e-8)
    x, y, z, w = qn.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def _soft_clamp(
    x: torch.Tensor, lo: float, hi: float, beta: float = 50.0
) -> torch.Tensor:
    """C-infinity soft clamp preserving smooth non-zero gradients near bounds."""
    x = lo + F.softplus(beta * (x - lo)) / beta
    x = hi - F.softplus(beta * (hi - x)) / beta
    return x


@register_env("DiffPegInsert-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffPegInsertEnv(DifferentiableEnv):
    """6-DOF compliant impedance wrist square peg-in-hole insertion (4 mm clearance).

    Inserts a 40 x 40 x 84 mm square peg into a static 48 x 48 x 60 mm square
    socket (4.0 mm total clearance per axis) with differentiable box-box
    contact forces and OmniReset stratified initialization.
    """

    _supports_replay = True

    HOLE_HALF_WIDTH: float = 0.024
    HOLE_BOTTOM_Z: float = 0.005
    HOLE_RIM_Z: float = 0.065
    PEG_HALF_XY: float = 0.020
    PEG_HALF_Z: float = 0.042

    XY_BOUNDS: tuple[float, float] = (-0.085, 0.085)
    Z_BOUNDS: tuple[float, float] = (0.040, 0.205)
    RP_BOUNDS: tuple[float, float] = (-0.55, 0.55)
    YAW_BOUNDS: tuple[float, float] = (-0.90, 0.90)

    DELTA_XY: float = 0.02
    DELTA_Z: float = 0.02
    DELTA_RPY: float = 0.15

    _JOINT_NAMES: tuple[str, ...] = (
        "slide_x",
        "slide_y",
        "slide_z",
        "hinge_roll",
        "hinge_pitch",
        "hinge_yaw",
    )

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffPegInsert-v1 requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError("DiffPegInsert-v1 owns its 6-DOF peg wrist URDF.")
        robot_cfg.fpath = str(_PEG_WRIST_URDF)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(28,), dtype=np.float32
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
        self._nu = int(mj_model.nu)
        self._bodies_per_world = int(inner.model.body_count) // self.num_envs

        jids = [
            self._resolve_mj_id(
                mj_model, mujoco.mjtObj.mjOBJ_JOINT, int(mj_model.njnt), nm
            )
            for nm in self._JOINT_NAMES
        ]
        (
            self._jnt_x,
            self._jnt_y,
            self._jnt_z,
            self._jnt_r,
            self._jnt_p,
            self._jnt_yw,
        ) = jids
        qadrs = [int(mj_model.jnt_qposadr[j]) for j in jids]
        dadrs = [int(mj_model.jnt_dofadr[j]) for j in jids]
        self._qx, self._qy, self._qz, self._qr, self._qp, self._qyw = qadrs
        self._dadr_vec = torch.tensor(dadrs, dtype=torch.long, device=self.device)

        declared = self.cfg.differentiation.actuator_names
        model_act_names = service.param_spec.actuator_names
        jid_to_pos_slot: dict[int, int] = {}
        jid_to_pos_act: dict[int, int] = {}
        for slot_idx, act_name in enumerate(declared):
            a = model_act_names.index(act_name)
            if float(mj_model.actuator_biasprm[a, 1]) >= 0.0:
                continue
            jid = int(mj_model.actuator_trnid[a, 0])
            jid_to_pos_slot[jid] = slot_idx
            jid_to_pos_act[jid] = a

        self._slot_x = jid_to_pos_slot[self._jnt_x]
        self._slot_y = jid_to_pos_slot[self._jnt_y]
        self._slot_z = jid_to_pos_slot[self._jnt_z]
        self._slot_r = jid_to_pos_slot[self._jnt_r]
        self._slot_p = jid_to_pos_slot[self._jnt_p]
        self._slot_yw = jid_to_pos_slot[self._jnt_yw]

        peg_mj_bid = self._resolve_mj_id(
            mj_model, mujoco.mjtObj.mjOBJ_BODY, int(mj_model.nbody), "ee_peg"
        )
        self._peg_body_local = (
            int(inner.mjc_body_to_newton.numpy()[0, peg_mj_bid])
            % self._bodies_per_world
        )
        # Per-world arena origins from the fixed wrist_mount mocap root.
        mpos = inner.mjw_data.mocap_pos.numpy()[:, 0]
        self._world_offsets = torch.as_tensor(
            mpos, dtype=torch.float32, device=self.device
        )

        # Exact gravity compensation offset along slide_z so action=0 hovers compliantly.
        z_bid = int(mj_model.jnt_bodyid[self._jnt_z])
        z_subtree_mass = 0.0
        for b in range(1, int(mj_model.nbody)):
            cur = b
            while cur > 0:
                if cur == z_bid:
                    z_subtree_mass += float(mj_model.body_mass[b])
                    break
                cur = int(mj_model.body_parentid[cur])
        kp_z = float(mj_model.actuator_gainprm[jid_to_pos_act[self._jnt_z], 0])
        g_z = abs(float(mj_model.opt.gravity[2]))
        self._z_grav_comp: float = (z_subtree_mass * g_z / kp_z) if kp_z > 0.0 else 0.0

        self._hole_bottom = torch.tensor(
            [0.0, 0.0, self.HOLE_BOTTOM_Z], dtype=torch.float32, device=self.device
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

    @classmethod
    def _peg_z_half_extent(
        cls, roll: torch.Tensor, pitch: torch.Tensor
    ) -> torch.Tensor:
        sp = torch.sin(pitch)
        cp = torch.cos(pitch)
        sr = torch.sin(roll)
        cr = torch.cos(roll)
        return (
            cls.PEG_HALF_XY * sp.abs()
            + cls.PEG_HALF_XY * (cp * sr).abs()
            + cls.PEG_HALF_Z * (cp * cr).abs()
        )

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        if not hasattr(self, "_qx"):
            return None
        del ids, base
        count = self.num_envs
        st = torch.zeros(
            (count, self._nq + self._nv), dtype=torch.float32, device=self.device
        )

        n_above = int(round(0.45 * count))
        n_rim = int(round(0.35 * count))
        n_part = count - n_above - n_rim

        def _u(n: int, lo: float, hi: float) -> torch.Tensor:
            return lo + (hi - lo) * torch.rand(
                (n,), dtype=torch.float32, device=self.device, generator=rng
            )

        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        zs: list[torch.Tensor] = []
        rs: list[torch.Tensor] = []
        ps: list[torch.Tensor] = []
        yws: list[torch.Tensor] = []

        if n_above > 0:
            x0 = _u(n_above, -0.028, 0.028)
            y0 = _u(n_above, -0.028, 0.028)
            r0 = _u(n_above, -0.18, 0.18)
            p0 = _u(n_above, -0.18, 0.18)
            yw0 = _u(n_above, -0.30, 0.30)
            z0 = _u(n_above, 0.068, 0.085) + self._peg_z_half_extent(r0, p0)
            xs.append(x0)
            ys.append(y0)
            zs.append(z0)
            rs.append(r0)
            ps.append(p0)
            yws.append(yw0)

        if n_rim > 0:
            axis_is_x = (
                torch.rand(
                    (n_rim,), dtype=torch.float32, device=self.device, generator=rng
                )
                < 0.5
            )
            sign_main = torch.where(
                torch.rand(
                    (n_rim,), dtype=torch.float32, device=self.device, generator=rng
                )
                < 0.5,
                1.0,
                -1.0,
            )
            sign_tilt = torch.where(
                torch.rand(
                    (n_rim,), dtype=torch.float32, device=self.device, generator=rng
                )
                < 0.5,
                1.0,
                -1.0,
            )
            off_main = sign_main * _u(n_rim, 0.010, 0.022)
            off_orth = _u(n_rim, -0.014, 0.014)
            x1 = torch.where(axis_is_x, off_main, off_orth)
            y1 = torch.where(axis_is_x, off_orth, off_main)
            tilt_main = sign_tilt * _u(n_rim, 0.10, 0.18)
            tilt_orth = _u(n_rim, -0.06, 0.06)
            r1 = torch.where(axis_is_x, tilt_orth, tilt_main)
            p1 = torch.where(axis_is_x, tilt_main, tilt_orth)
            yw1 = _u(n_rim, -0.18, 0.18)
            z1 = _u(n_rim, 0.0658, 0.0668) + self._peg_z_half_extent(r1, p1)
            xs.append(x1)
            ys.append(y1)
            zs.append(z1)
            rs.append(r1)
            ps.append(p1)
            yws.append(yw1)

        if n_part > 0:
            x2 = _u(n_part, -0.002, 0.002)
            y2 = _u(n_part, -0.002, 0.002)
            r2 = _u(n_part, -0.010, 0.010)
            p2 = _u(n_part, -0.010, 0.010)
            yw2 = _u(n_part, -0.04, 0.04)
            z2 = _u(n_part, 0.028, 0.048) + self.PEG_HALF_Z
            xs.append(x2)
            ys.append(y2)
            zs.append(z2)
            rs.append(r2)
            ps.append(p2)
            yws.append(yw2)

        perm = torch.randperm(count, generator=rng, device=self.device)
        st[:, self._qx] = torch.cat(xs, dim=0)[perm]
        st[:, self._qy] = torch.cat(ys, dim=0)[perm]
        st[:, self._qz] = torch.cat(zs, dim=0)[perm]
        st[:, self._qr] = torch.cat(rs, dim=0)[perm]
        st[:, self._qp] = torch.cat(ps, dim=0)[perm]
        st[:, self._qyw] = torch.cat(yws, dim=0)[perm]
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        count = int(ids.numel())
        return {
            "prev_action": torch.zeros(
                (count, 6), dtype=torch.float32, device=self.device
            )
        }

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        a = action.clamp(-1.0, 1.0)
        mj_state = state.history["mujoco_state"]
        u_x = _soft_clamp(
            mj_state[:, self._qx] + self.DELTA_XY * a[:, 0], *self.XY_BOUNDS, beta=120.0
        )
        u_y = _soft_clamp(
            mj_state[:, self._qy] + self.DELTA_XY * a[:, 1], *self.XY_BOUNDS, beta=120.0
        )
        u_z = _soft_clamp(
            mj_state[:, self._qz] + self.DELTA_Z * a[:, 2] + self._z_grav_comp,
            *self.Z_BOUNDS,
            beta=120.0,
        )
        u_r = _soft_clamp(
            mj_state[:, self._qr] + self.DELTA_RPY * a[:, 3], *self.RP_BOUNDS, beta=25.0
        )
        u_p = _soft_clamp(
            mj_state[:, self._qp] + self.DELTA_RPY * a[:, 4], *self.RP_BOUNDS, beta=25.0
        )
        u_yw = _soft_clamp(
            mj_state[:, self._qyw] + self.DELTA_RPY * a[:, 5],
            *self.YAW_BOUNDS,
            beta=25.0,
        )

        zeros = torch.zeros_like(u_x)
        n_slots = len(self.cfg.differentiation.actuator_names)
        cols = [zeros] * n_slots
        cols[self._slot_x] = u_x
        cols[self._slot_y] = u_y
        cols[self._slot_z] = u_z
        cols[self._slot_r] = u_r
        cols[self._slot_p] = u_p
        cols[self._slot_yw] = u_yw
        return {"target": torch.stack(cols, dim=-1)}

    def _peg_pose_and_contacts(
        self, state: FunctionalSolverState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from dexsim.engine.newton_physics import DifferentiableContactView

        body_q = state.physical["body_q"].reshape(
            self.num_envs, self._bodies_per_world, 7
        )
        peg_q = body_q[:, self._peg_body_local]
        peg_pos = peg_q[:, :3] - self._world_offsets
        peg_R = _quat_xyzw_to_mat(peg_q[:, 3:7])

        contacts = DifferentiableContactView.from_state(state)
        fn_tot = contacts.normal_force.abs().sum(dim=-1)
        f_net = contacts.force.sum(dim=1)
        return peg_pos, peg_R, fn_tot, f_net

    def _observe(
        self,
        state: FunctionalSolverState,
        task_state: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if not hasattr(self, "_bodies_per_world"):
            return torch.zeros(
                (self.num_envs, 28), dtype=torch.float32, device=self.device
            )
        mj_state = state.history["mujoco_state"]
        peg_pos, peg_R, fn_tot, f_net = self._peg_pose_and_contacts(state)
        rot_c0 = peg_R[:, :, 0]
        rot_c2 = peg_R[:, :, 2]
        tip_pos = peg_pos - self.PEG_HALF_Z * rot_c2
        tip_rel = tip_pos - self._hole_bottom.unsqueeze(0)
        qvel = mj_state[:, self._nq + self._dadr_vec]
        return torch.cat(
            (
                peg_pos,
                tip_rel,
                rot_c0,
                rot_c2,
                qvel,
                (fn_tot / 20.0).unsqueeze(-1),
                f_net / 20.0,
                task_state["prev_action"],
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
        peg_pos, peg_R, fn_tot, _ = self._peg_pose_and_contacts(successor)
        rot_c2 = peg_R[:, :, 2]
        tip_pos = peg_pos - self.PEG_HALF_Z * rot_c2
        tip_x = tip_pos[:, 0]
        tip_y = tip_pos[:, 1]
        tip_z = tip_pos[:, 2]
        r_00 = peg_R[:, 0, 0]
        r_22 = peg_R[:, 2, 2]

        d_xy = torch.sqrt(tip_x * tip_x + tip_y * tip_y + 1.0e-6)
        r_align = (
            2.0 * torch.exp(-((d_xy / 0.022) ** 2))
            - 18.0 * d_xy
            - 1.2 * (1.0 - r_22)
            - 0.8 * (1.0 - r_00)
        )
        w_aligned = (
            torch.exp(-((d_xy / 0.014) ** 2))
            * torch.sigmoid((r_22 - 0.92) / 0.03)
            * torch.sigmoid((r_00 - 0.95) / 0.025)
        )
        depth_prog = ((0.095 - tip_z) / 0.090).clamp(0.0, 1.0)
        r_insert = (
            4.0 * w_aligned * depth_prog
            + 2.5 * torch.exp(-(((tip_z - 0.007) / 0.015) ** 2)) * w_aligned
        )
        fn_excess = F.softplus(fn_tot - 12.0)
        # Pseudo-Huber jam penalty: matches -0.015 * excess^2 near the 12 N
        # threshold while growing linearly at high transient impact forces so
        # analytical gradients remain informative without exploding critic MSE.
        r_jam = -1.08 * (torch.sqrt(1.0 + (fn_excess / 6.0) ** 2) - 1.0)
        r_act = -0.03 * ((a - task["prev_action"]) ** 2).mean(dim=-1)
        reward = r_align + r_insert + r_jam + r_act

        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        success = ((tip_z < 0.020) & (d_xy < 0.006) & (r_22 > 0.96)).detach()
        next_task = {"prev_action": a}
        info: dict[str, Any] = {
            "tip_z": tip_z.detach(),
            "d_xy": d_xy.detach(),
            "fn_tot": fn_tot.detach(),
            "jam_rate": (fn_tot > 12.0).float().detach(),
            "success": success,
        }
        return reward, terminated, truncated, next_task, info
