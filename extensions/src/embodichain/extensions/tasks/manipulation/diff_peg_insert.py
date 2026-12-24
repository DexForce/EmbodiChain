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
from embodichain.utils.math import matrix_from_quat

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
    _Z_SUBTREE_BODIES: tuple[str, ...] = ("ee_z", "ee_yaw", "ee_pitch", "ee_peg")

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

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        self._qx, self._qy, self._qz, self._qr, self._qp, self._qyw = (
            view.joint_qpos_indices(self._JOINT_NAMES).tolist()
        )
        self._dadr_vec = view.joint_dof_indices(self._JOINT_NAMES)
        self._peg_body_local = view.body_local_index("ee_peg")
        self._world_offsets = view.world_origins(0)

        # Exact gravity compensation offset along slide_z so action=0 hovers compliantly.
        z_subtree_mass = sum(view.body_mass(b) for b in self._Z_SUBTREE_BODIES)
        kp_z = view.joint_position_stiffness("slide_z")
        g_z = abs(float(self.sim_cfg.physics_cfg.gravity[2]))
        self._z_grav_comp: float = (z_subtree_mass * g_z / kp_z) if kp_z > 0.0 else 0.0
        self._hole_bottom = torch.tensor(
            [0.0, 0.0, self.HOLE_BOTTOM_Z], dtype=torch.float32, device=self.device
        )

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
        del ids, base
        count = self.num_envs
        st = self.dynamics_view.empty_mujoco_state()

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
        qpos = self.dynamics_view.qpos(state)
        u_x = _soft_clamp(
            qpos[:, self._qx] + self.DELTA_XY * a[:, 0], *self.XY_BOUNDS, beta=120.0
        )
        u_y = _soft_clamp(
            qpos[:, self._qy] + self.DELTA_XY * a[:, 1], *self.XY_BOUNDS, beta=120.0
        )
        u_z = _soft_clamp(
            qpos[:, self._qz] + self.DELTA_Z * a[:, 2] + self._z_grav_comp,
            *self.Z_BOUNDS,
            beta=120.0,
        )
        u_r = _soft_clamp(
            qpos[:, self._qr] + self.DELTA_RPY * a[:, 3], *self.RP_BOUNDS, beta=25.0
        )
        u_p = _soft_clamp(
            qpos[:, self._qp] + self.DELTA_RPY * a[:, 4], *self.RP_BOUNDS, beta=25.0
        )
        u_yw = _soft_clamp(
            qpos[:, self._qyw] + self.DELTA_RPY * a[:, 5],
            *self.YAW_BOUNDS,
            beta=25.0,
        )
        return {"target": torch.stack((u_x, u_y, u_z, u_r, u_p, u_yw), dim=-1)}

    def _peg_pose_and_contacts(
        self, state: FunctionalSolverState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        view = self.dynamics_view
        peg_pos, peg_quat = view.body_poses(
            state, self._peg_body_local, origin=self._world_offsets
        )
        peg_R = matrix_from_quat(peg_quat)
        contacts = view.contacts(state)
        fn_tot = contacts.normal_force.abs().sum(dim=-1)
        f_net = contacts.force.sum(dim=1)
        return peg_pos, peg_R, fn_tot, f_net

    def _observe(
        self,
        state: FunctionalSolverState,
        task_state: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        peg_pos, peg_R, fn_tot, f_net = self._peg_pose_and_contacts(state)
        rot_c0 = peg_R[:, :, 0]
        rot_c2 = peg_R[:, :, 2]
        tip_pos = peg_pos - self.PEG_HALF_Z * rot_c2
        tip_rel = tip_pos - self._hole_bottom.unsqueeze(0)
        qvel = self.dynamics_view.qvel(state)[:, self._dadr_vec]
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
