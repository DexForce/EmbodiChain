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

"""Force-controlled non-prehensile box sliding on differentiable DexUni MuJoCo."""

from __future__ import annotations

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
)

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState
    from embodichain.lab.sim.objects import Robot

__all__ = ["ForceSlideEnv"]


def _resolve_mj_body_id(mj_model: Any, name: str) -> int:
    """Resolve a MuJoCo body index by exact name or path-prefixed suffix."""
    import mujoco

    obj_type = mujoco.mjtObj.mjOBJ_BODY
    exact = int(mujoco.mj_name2id(mj_model, obj_type, name))
    if exact >= 0:
        return exact
    matches: list[int] = []
    for idx in range(int(mj_model.nbody)):
        full = mujoco.mj_id2name(mj_model, obj_type, idx) or ""
        if (
            full == name
            or full.endswith(f"_{name}")
            or full.endswith(f"/{name}")
            or f"/{name}_" in full
        ):
            matches.append(idx)
    if len(matches) != 1:
        names = [
            mujoco.mj_id2name(mj_model, obj_type, i) for i in range(int(mj_model.nbody))
        ]
        raise KeyError(
            f"Expected unique MuJoCo body matching {name!r}, found {matches} in {names}"
        )
    return matches[0]


def _quat_wxyz_to_rotmat(quat_wxyz: torch.Tensor) -> torch.Tensor:
    """Differentiably convert batched WXYZ quaternions to 3x3 rotation matrices."""
    q = quat_wxyz / quat_wxyz.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), -1)
    row1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), -1)
    row2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), -1)
    return torch.stack((row0, row1, row2), dim=-2)


def _soft_clamp(
    x: torch.Tensor, lo: float, hi: float, beta: float = 30.0
) -> torch.Tensor:
    """C-infinity soft clamp preserving smooth non-zero boundary gradients."""
    x = lo + F.softplus(beta * (x - lo)) / beta
    x = hi - F.softplus(beta * (hi - x)) / beta
    return x


@register_env("ForceSlide-v1", supports_rl=True, supports_handwritten_demo=False)
class ForceSlideEnv(DifferentiableEnv):
    """Force-controlled non-prehensile box slide with constant normal force tracking.

    A 3-DOF Cartesian force-controlled spherical pusher presses onto the top
    face of a free dynamic box, regulates a constant 6.0 N normal contact force
    via analytic differentiable contact forces, and friction-drags the box to
    randomized 2D goal positions.
    """

    _supports_replay = True

    TARGET_NORMAL_FORCE: float = 6.0
    PUSHER_KP: tuple[float, float, float] = (180.0, 180.0, 120.0)
    PUSHER_KV: tuple[float, float, float] = (15.0, 15.0, 12.0)
    PUSHER_MAX_FORCE: float = 60.0
    PUSHER_ROT_DAMPING: float = 10.0

    X_BOUNDS: tuple[float, float] = (-0.15, 0.45)
    Y_BOUNDS: tuple[float, float] = (-0.30, 0.30)
    Z_MID: float = 0.180
    Z_SCALE: float = 0.045
    Z_BOUNDS: tuple[float, float] = (0.11, 0.24)
    XY_DELTA_SCALE: float = 0.055
    TARGET_X_RANGE: tuple[float, float] = (0.18, 0.34)
    TARGET_Y_RANGE: tuple[float, float] = (-0.14, 0.14)

    def _setup_scene(self, **kwargs: Any) -> None:
        # Configure a low-friction PTFE-like ground plane matching the box bottom
        # unless the deployment explicitly overrides ground_plane_attrs.
        if self.cfg.sim_cfg.ground_plane_attrs is None:
            self.cfg.sim_cfg.ground_plane_attrs = RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(condim=3),
                material_props=NewtonRigidBodyMaterialCfg(
                    static_friction=0.05,
                    dynamic_friction=0.05,
                    solref=(0.02, 1.0),
                    solimp=(0.9, 0.9, 0.002, 0.5, 2.0),
                ),
            )
        super()._setup_scene(**kwargs)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError("ForceSlide-v1 requires managed dynamics differentiation.")
        robot = self.cfg.robot
        if robot.source is not None or robot.urdf_cfg is not None or robot.fpath:
            raise ValueError("ForceSlide-v1 owns its Cartesian spherical pusher URDF.")
        robot.fpath = str(
            Path(__file__).parents[1]
            / "configs/tasks/manipulation/force_slide/pusher.urdf"
        )
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(3,), dtype=np.float32
        )
        return self.robot

    def _init_sim_state(self, **kwargs: Any) -> None:
        super()._init_sim_state(**kwargs)
        service = self._executor.service
        assert service is not None
        mj_model = service.adjoint._model
        self._nq = int(mj_model.nq)
        self._nv = int(mj_model.nv)
        self._n_mov_bodies = int(mj_model.nbody) - 1

        self._tip_mj_body = _resolve_mj_body_id(mj_model, "pusher_tip")
        self._box_mj_body = _resolve_mj_body_id(mj_model, "box")
        self._tip_wrench_slot = self._tip_mj_body - 1

        jnt_tip = int(mj_model.body_jntadr[self._tip_mj_body])
        jnt_box = int(mj_model.body_jntadr[self._box_mj_body])
        self._qtip = int(mj_model.jnt_qposadr[jnt_tip])
        self._qbox = int(mj_model.jnt_qposadr[jnt_box])
        self._dtip = int(mj_model.jnt_dofadr[jnt_tip])
        self._dbox = int(mj_model.jnt_dofadr[jnt_box])

        self._pusher_kp = torch.tensor(
            self.PUSHER_KP, dtype=torch.float32, device=self.device
        )
        self._pusher_kv = torch.tensor(
            self.PUSHER_KV, dtype=torch.float32, device=self.device
        )

        # Only normalize randomized target_rel dims (indices 20, 21) so near-constant
        # contact-plane dims (tip_z, box_z, box_up) do not amplify BPTT gradients.
        obs_norm_mask = torch.zeros(30, dtype=torch.bool, device=self.device)
        obs_norm_mask[20:22] = True
        self.observation_normalize_mask = obs_norm_mask

        # Refresh preview state/obs now that MuJoCo indices are resolved.
        with torch.no_grad():
            preview_rng = torch.Generator(device=self.device).manual_seed(0)
            custom_phys = self._initial_physical_state(
                self._all_env_ids, preview_rng, self._executor.initial
            )
            if custom_phys is not None:
                self._state = custom_phys
            self._task_state = self._initial_task_state(self._all_env_ids, preview_rng)
            self._obs = self._observe(self._state, self._task_state)

    @staticmethod
    def _extract_tip_normal_force(state: FunctionalSolverState) -> torch.Tensor:
        """Differentiable, permutation-invariant tip-on-box normal contact force."""
        from dexsim.engine.newton_physics import DifferentiableContactView

        contacts = DifferentiableContactView.from_state(state)
        return 0.5 * (contacts.normal_force - contacts.force[..., 2]).sum(dim=-1)

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        if not hasattr(self, "_qbox"):
            return None
        del ids, base
        st = torch.zeros(
            (self.num_envs, self._nq + self._nv),
            dtype=torch.float32,
            device=self.device,
        )
        noise = torch.rand(
            (self.num_envs, 4),
            dtype=torch.float32,
            device=self.device,
            generator=rng,
        )
        bx = (noise[:, 0] - 0.5) * 0.02
        by = (noise[:, 1] - 0.5) * 0.02
        st[:, self._qbox + 0] = bx
        st[:, self._qbox + 1] = by
        st[:, self._qbox + 2] = 0.06
        st[:, self._qbox + 3] = 1.0  # unit WXYZ quaternion

        st[:, self._qtip + 0] = bx - 0.005 + (noise[:, 2] - 0.5) * 0.015
        st[:, self._qtip + 1] = by + (noise[:, 3] - 0.5) * 0.015
        st[:, self._qtip + 2] = 0.157
        st[:, self._qtip + 3] = 1.0  # unit WXYZ quaternion
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        count = int(ids.numel())
        tx_lo, tx_hi = self.TARGET_X_RANGE
        ty_lo, ty_hi = self.TARGET_Y_RANGE
        u = torch.rand(
            (count, 2), dtype=torch.float32, device=self.device, generator=rng
        )
        target_xy = torch.stack(
            (tx_lo + (tx_hi - tx_lo) * u[:, 0], ty_lo + (ty_hi - ty_lo) * u[:, 1]),
            dim=-1,
        )
        prev_action = torch.zeros((count, 3), dtype=torch.float32, device=self.device)
        return {"target_xy": target_xy, "prev_action": prev_action}

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        a = action.clamp(-1.0, 1.0)
        mj_state = state.history["mujoco_state"]
        tip_pos = mj_state[:, self._qtip : self._qtip + 3]
        tip_vel = mj_state[:, self._nq + self._dtip : self._nq + self._dtip + 3]
        tip_omega = mj_state[:, self._nq + self._dtip + 3 : self._nq + self._dtip + 6]

        u_x = _soft_clamp(tip_pos[:, 0] + self.XY_DELTA_SCALE * a[:, 0], *self.X_BOUNDS)
        u_y = _soft_clamp(tip_pos[:, 1] + self.XY_DELTA_SCALE * a[:, 1], *self.Y_BOUNDS)
        # Compliant Z impedance around the box-top contact plane under natural
        # pusher gravity (0.85 kg -> 8.34 N downward; a_z=0 balances near 6 N).
        z_lo, z_hi = self.Z_BOUNDS
        u_z = (self.Z_MID + self.Z_SCALE * a[:, 2]).clamp(z_lo, z_hi)
        target_xyz = torch.stack((u_x, u_y, u_z), dim=-1)

        force = (
            self._pusher_kp * (target_xyz - tip_pos) - self._pusher_kv * tip_vel
        ).clamp(-self.PUSHER_MAX_FORCE, self.PUSHER_MAX_FORCE)
        torque = -self.PUSHER_ROT_DAMPING * tip_omega
        tip_wrench = torch.cat((force, torque), dim=-1)

        zeros = torch.zeros_like(tip_wrench)
        slots = [
            tip_wrench if slot == self._tip_wrench_slot else zeros
            for slot in range(self._n_mov_bodies)
        ]
        return {"wrench": torch.stack(slots, dim=1)}

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if not hasattr(self, "_qbox"):
            return torch.zeros(
                (self.num_envs, 30), dtype=torch.float32, device=self.device
            )
        mj_state = state.history["mujoco_state"]

        tip_xyz = mj_state[:, self._qtip : self._qtip + 3]
        tip_v = mj_state[:, self._nq + self._dtip : self._nq + self._dtip + 3]

        box_xyz = mj_state[:, self._qbox : self._qbox + 3]
        box_rot = _quat_wxyz_to_rotmat(mj_state[:, self._qbox + 3 : self._qbox + 7])
        box_up = box_rot[:, :, 2]
        box_x_xy = box_rot[:, :2, 0]
        box_x_norm = torch.sqrt((box_x_xy * box_x_xy).sum(dim=-1, keepdim=True) + 1e-8)
        yaw_cs = box_x_xy / box_x_norm

        box_vel = mj_state[:, self._nq + self._dbox : self._nq + self._dbox + 6]

        target_rel = task["target_xy"] - box_xyz[:, :2]
        tip_rel = tip_xyz - box_xyz

        fn_tip = self._extract_tip_normal_force(state)
        fn_scaled = (fn_tip / 10.0).unsqueeze(-1)
        fn_err_scaled = ((fn_tip - self.TARGET_NORMAL_FORCE) / 10.0).unsqueeze(-1)

        return torch.cat(
            (
                tip_xyz,
                tip_v,
                box_xyz,
                box_up,
                yaw_cs,
                box_vel,
                target_rel,
                tip_rel,
                fn_scaled,
                fn_err_scaled,
                task["prev_action"],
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
        box_xyz = mj_state[:, self._qbox : self._qbox + 3]
        tip_xyz = mj_state[:, self._qtip : self._qtip + 3]
        box_xy = box_xyz[:, :2]
        tip_xy = tip_xyz[:, :2]
        fn_tip = self._extract_tip_normal_force(successor)

        pos_sq = ((box_xy - task["target_xy"]) ** 2).sum(dim=-1)
        r_pos = 2.0 * torch.exp(-pos_sq / 0.03) - 2.0 * torch.sqrt(pos_sq + 1e-4)

        f_diff = fn_tip - self.TARGET_NORMAL_FORCE
        r_force = 2.0 * torch.exp(-((f_diff / 2.5) ** 2)) - 0.08 * (
            f_diff.clamp(-15.0, 15.0) ** 2
        )

        z_gap = F.softplus((tip_xyz[:, 2] - (box_xyz[:, 2] + 0.10)) * 40.0) / 40.0
        r_center = -1.5 * ((tip_xy - box_xy) ** 2).sum(dim=-1) - 15.0 * (z_gap**2)

        r_smooth = -0.03 * ((a - task["prev_action"]) ** 2).sum(dim=-1) - 0.05 * (
            F.softplus(fn_tip - 14.0) ** 2
        )

        reward = r_pos + r_force + r_center + r_smooth
        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        box_dist = torch.linalg.vector_norm(box_xy - task["target_xy"], dim=-1).detach()
        force_err = (fn_tip - self.TARGET_NORMAL_FORCE).abs().detach()
        success = ((box_dist < 0.05) & (force_err < 1.5) & (~terminated)).detach()

        next_task = {
            "target_xy": task["target_xy"],
            "prev_action": a,
        }
        info: dict[str, Any] = {
            "box_dist": box_dist,
            "force_err": force_err,
            "fn_tip": fn_tip.detach(),
            "success": success,
        }
        return reward, terminated, truncated, next_task, info
