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

"""Differentiable 16-DOF palm-up dexterous hand in-hand cube rotation task."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.objects import Robot

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffDexInHandCubeEnv"]

_DEX_HAND_URDF = (
    Path(__file__).resolve().parents[2]
    / "configs"
    / "tasks"
    / "manipulation"
    / "dexterous"
    / "diff_inhand_cube"
    / "dex_hand.urdf"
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


def _quat_rotate_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qn = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1.0e-8)
    qv = qn[..., :3]
    qw = qn[..., 3:4]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * t + torch.linalg.cross(qv, t, dim=-1)


@register_env("DiffDexInHandCube-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffDexInHandCubeEnv(DifferentiableEnv):
    """16-DOF palm-up dexterous hand continuous +Z in-hand cube reorientation."""

    _supports_replay = True

    _FINGER_NAMES: tuple[str, ...] = ("east", "north", "west", "south")
    _JOINT_SUFFIXES: tuple[str, ...] = ("abd", "mcp", "pip", "dip")
    _Q_HOLD_PER_FINGER: tuple[float, float, float, float] = (0.0, 0.55, 0.95, 0.75)
    _PALM_TARGET_LOCAL: tuple[float, float, float] = (0.0, 0.0, 0.042)
    _TIP_LOCAL_OFFSET: tuple[float, float, float] = (0.0, 0.0, 0.016)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffDexInHandCube-v1 requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError(
                "DiffDexInHandCube-v1 owns its 16-DOF dexterous hand URDF."
            )
        robot_cfg.fpath = str(_DEX_HAND_URDF)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(16,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(75,), dtype=np.float32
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
        self._bodies_per_world = int(inner.model.body_count) // self.num_envs
        body_to_nw = inner.mjc_body_to_newton.numpy()[0]

        # Resolve free cube joint and Newton local body index.
        free_jids = [
            j
            for j in range(int(mj_model.njnt))
            if int(mj_model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        if len(free_jids) != 1:
            raise RuntimeError(
                f"DiffDexInHandCube-v1 expected 1 freejoint (cube), found {len(free_jids)}."
            )
        cube_jid = free_jids[0]
        self._cube_qadr = int(mj_model.jnt_qposadr[cube_jid])
        self._cube_dadr = int(mj_model.jnt_dofadr[cube_jid])
        cube_mj_bid = int(mj_model.jnt_bodyid[cube_jid])
        self._cube_body_local = int(body_to_nw[cube_mj_bid]) % self._bodies_per_world

        # Resolve 16 hand joints in canonical finger order and map to position actuators.
        joint_hold_by_jid: dict[int, float] = {}
        canonical_jids: list[int] = []
        for fname in self._FINGER_NAMES:
            for suffix, q_nom in zip(self._JOINT_SUFFIXES, self._Q_HOLD_PER_FINGER):
                jid = self._resolve_mj_id(
                    mj_model,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    int(mj_model.njnt),
                    f"f_{fname}_{suffix}_jnt",
                )
                joint_hold_by_jid[jid] = q_nom
                canonical_jids.append(jid)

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

        hand_qadr: list[int] = []
        hand_dadr: list[int] = []
        q_hold_vals: list[float] = []
        jnt_low_vals: list[float] = []
        jnt_high_vals: list[float] = []
        ctrl_low_vals: list[float] = []
        ctrl_high_vals: list[float] = []
        self._slot_to_col: dict[int, int] = {}

        for col_idx, jid in enumerate(canonical_jids):
            slot_idx = jid_to_pos_slot[jid]
            act_idx = jid_to_pos_act[jid]
            self._slot_to_col[slot_idx] = col_idx
            hand_qadr.append(int(mj_model.jnt_qposadr[jid]))
            hand_dadr.append(int(mj_model.jnt_dofadr[jid]))
            q_hold_vals.append(joint_hold_by_jid[jid])
            j_lo = float(mj_model.jnt_range[jid, 0])
            j_hi = float(mj_model.jnt_range[jid, 1])
            jnt_low_vals.append(j_lo)
            jnt_high_vals.append(j_hi)
            if bool(mj_model.actuator_ctrllimited[act_idx]):
                ctrl_low_vals.append(float(mj_model.actuator_ctrlrange[act_idx, 0]))
                ctrl_high_vals.append(float(mj_model.actuator_ctrlrange[act_idx, 1]))
            else:
                ctrl_low_vals.append(j_lo)
                ctrl_high_vals.append(j_hi)

        self._hand_qadr = torch.tensor(hand_qadr, dtype=torch.long, device=self.device)
        self._hand_dadr = torch.tensor(hand_dadr, dtype=torch.long, device=self.device)
        self._q_hold = torch.tensor(
            q_hold_vals, dtype=torch.float32, device=self.device
        )
        self._jnt_low = torch.tensor(
            jnt_low_vals, dtype=torch.float32, device=self.device
        )
        self._jnt_high = torch.tensor(
            jnt_high_vals, dtype=torch.float32, device=self.device
        )
        self._ctrl_low = torch.tensor(
            ctrl_low_vals, dtype=torch.float32, device=self.device
        )
        self._ctrl_high = torch.tensor(
            ctrl_high_vals, dtype=torch.float32, device=self.device
        )

        # Resolve distal fingertip body indices for differentiable tip world positions.
        dist_locals = [
            int(
                body_to_nw[
                    self._resolve_mj_id(
                        mj_model,
                        mujoco.mjtObj.mjOBJ_BODY,
                        int(mj_model.nbody),
                        f"f_{fname}_dist",
                    )
                ]
            )
            % self._bodies_per_world
            for fname in self._FINGER_NAMES
        ]
        self._dist_body_locals = torch.tensor(
            dist_locals, dtype=torch.long, device=self.device
        )
        self._tip_local_offset = torch.tensor(
            self._TIP_LOCAL_OFFSET, dtype=torch.float32, device=self.device
        ).view(1, 1, 3)

        # Per-world palm center positions from fixed mocap root (includes arena_space & Z=0.10).
        self._palm_origins = torch.as_tensor(
            inner.mjw_data.mocap_pos.numpy()[:, 0],
            dtype=torch.float32,
            device=self.device,
        )
        self._palm_target_local = torch.tensor(
            self._PALM_TARGET_LOCAL, dtype=torch.float32, device=self.device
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
        if not hasattr(self, "_hand_qadr"):
            return None
        del ids, base
        count = self.num_envs
        st = torch.zeros(
            (count, self._nq + self._nv), dtype=torch.float32, device=self.device
        )
        noise = 0.03 * (
            2.0
            * torch.rand(
                (count, 16), dtype=torch.float32, device=self.device, generator=rng
            )
            - 1.0
        )
        st[:, self._hand_qadr] = torch.clamp(
            self._q_hold.unsqueeze(0) + noise, self._jnt_low, self._jnt_high
        )

        cq = self._cube_qadr
        st[:, cq : cq + 3] = self._palm_origins + self._palm_target_local.unsqueeze(0)
        yaw = (
            2.0
            * math.pi
            * torch.rand(
                (count,), dtype=torch.float32, device=self.device, generator=rng
            )
            - math.pi
        )
        st[:, cq + 3] = torch.cos(0.5 * yaw)
        st[:, cq + 6] = torch.sin(0.5 * yaw)
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        count = int(ids.numel())
        return {
            "prev_action": torch.zeros(
                (count, 16), dtype=torch.float32, device=self.device
            ),
            "cum_rot_z": torch.zeros((count,), dtype=torch.float32, device=self.device),
        }

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        a = action.clamp(-1.0, 1.0)
        target_16 = torch.clamp(
            self._q_hold.unsqueeze(0) + 0.45 * a, self._ctrl_low, self._ctrl_high
        )
        zeros = torch.zeros((a.shape[0],), dtype=a.dtype, device=a.device)
        n_slots = len(self.cfg.differentiation.actuator_names)
        cols = [
            target_16[:, self._slot_to_col[s]] if s in self._slot_to_col else zeros
            for s in range(n_slots)
        ]
        return {"target": torch.stack(cols, dim=-1)}

    def _body_kinematics(
        self, state: FunctionalSolverState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mj_state = state.history["mujoco_state"]
        body_q = state.physical["body_q"].reshape(
            self.num_envs, self._bodies_per_world, 7
        )
        cube_q = body_q[:, self._cube_body_local]
        cube_pos_palm = cube_q[:, :3] - self._palm_origins
        cube_mat = _quat_xyzw_to_mat(cube_q[:, 3:7])

        cd = self._cube_dadr
        omega_local = mj_state[:, self._nq + cd + 3 : self._nq + cd + 6]
        cube_omega = torch.einsum("bij,bj->bi", cube_mat, omega_local)

        dist_q = body_q[:, self._dist_body_locals]  # (B, 4, 7)
        tip_world = dist_q[..., :3] + _quat_rotate_xyzw(
            dist_q[..., 3:7], self._tip_local_offset.expand_as(dist_q[..., :3])
        )
        tip_palm = tip_world - self._palm_origins.unsqueeze(1)
        return cube_pos_palm, cube_mat, cube_omega, tip_palm

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if not hasattr(self, "_hand_qadr"):
            return torch.zeros(
                (self.num_envs, 75), dtype=torch.float32, device=self.device
            )
        B = self.num_envs
        mj_state = state.history["mujoco_state"]
        q_hand = mj_state[:, self._hand_qadr] - self._q_hold.unsqueeze(0)
        qd_hand = 0.1 * mj_state[:, self._nq + self._hand_dadr]

        cube_pos_palm, cube_mat, cube_omega, tip_palm = self._body_kinematics(state)
        cube_pos_rel = cube_pos_palm - self._palm_target_local.unsqueeze(0)
        cube_rot6d = cube_mat[:, :, :2].reshape(B, 6)
        cd = self._cube_dadr
        cube_v_lin = mj_state[:, self._nq + cd : self._nq + cd + 3]
        tip_rel = (tip_palm - cube_pos_palm.unsqueeze(1)).reshape(B, 12)

        return torch.cat(
            (
                q_hand,
                qd_hand,
                cube_pos_rel,
                cube_rot6d,
                cube_v_lin,
                cube_omega,
                tip_rel,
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
        cube_pos_palm, _, cube_omega, tip_palm = self._body_kinematics(successor)
        omega_x = cube_omega[:, 0]
        omega_y = cube_omega[:, 1]
        omega_z = cube_omega[:, 2]

        tip_rel = tip_palm - cube_pos_palm.unsqueeze(1)
        tip_dists = torch.sqrt((tip_rel * tip_rel).sum(dim=-1) + 1.0e-8)
        pos_err = cube_pos_palm - self._palm_target_local.unsqueeze(0)

        r_spin = 2.0 * torch.tanh(omega_z / 2.0) + 0.4 * omega_z.clamp(-2.0, 3.0)
        omega_xy_sq = omega_x * omega_x + omega_y * omega_y
        # Pseudo-Huber tilt-spin penalty: matches -0.12 * omega_xy^2 at small
        # rates while bounding extreme transient flick spikes.
        r_tilt = -0.96 * (torch.sqrt(1.0 + omega_xy_sq / 4.0) - 1.0)
        r_pos = -25.0 * (pos_err * pos_err).sum(dim=-1)
        r_tip = -3.0 * ((tip_dists - 0.036) ** 2).mean(dim=-1)
        r_act = -0.04 * ((a - task["prev_action"]) ** 2).mean(dim=-1) - 0.01 * (
            a * a
        ).mean(dim=-1)
        reward = r_spin + r_tilt + r_pos + r_tip + r_act + 0.5

        cube_xy = cube_pos_palm[:, :2]
        cube_z = cube_pos_palm[:, 2]
        terminated = (cube_z < 0.015) | ((cube_xy * cube_xy).sum(dim=-1) > 0.065**2)
        truncated = torch.zeros_like(terminated)

        control_dt = float(self.cfg.sim_cfg.physics_dt) * int(
            self.cfg.sim_steps_per_control
        )
        cum_rot_z = task["cum_rot_z"] + omega_z.detach() * control_dt
        next_task = {"prev_action": a, "cum_rot_z": cum_rot_z}
        info: dict[str, Any] = {
            "omega_z": omega_z.detach(),
            "cum_rot_z": cum_rot_z,
            "cube_dist": torch.linalg.vector_norm(pos_err, dim=-1).detach(),
            "success": ((cum_rot_z >= 1.57) & (~terminated)).detach(),
        }
        return reward, terminated, truncated, next_task, info
