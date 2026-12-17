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

"""18-DOF quadruped agile velocity tracking on differentiable DexUni MuJoCo."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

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

__all__ = ["DiffQuadrupedTrackEnv"]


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


@register_env(
    "DiffQuadrupedTrack-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffQuadrupedTrackEnv(DifferentiableEnv):
    """18-DOF floating-base quadruped agile forward velocity tracking task.

    Tracks a 1.2 m/s forward velocity command with 12 PD-actuated leg joints
    and spherical feet on a flat plane via DexUni MuJoCo analytic adjoints.
    """

    _supports_replay = True

    NOMINAL_Z: float = 0.305
    NOMINAL_ABD: float = 0.0
    NOMINAL_HIP: float = 0.55
    NOMINAL_KNEE: float = -0.95
    TARGET_VX: float = 1.2
    TARGET_Z: float = 0.28

    def _setup_scene(self, **kwargs: Any) -> None:
        if self.cfg.sim_cfg.ground_plane_attrs is None:
            self.cfg.sim_cfg.ground_plane_attrs = RigidBodyPhysicsCfg(
                collision_props=NewtonCollisionPropertiesCfg(condim=3),
                material_props=NewtonRigidBodyMaterialCfg(
                    static_friction=0.9,
                    dynamic_friction=0.9,
                    solref=(0.025, 1.0),
                    solimp=(0.9, 0.95, 0.004, 0.5, 2.0),
                ),
            )
        super()._setup_scene(**kwargs)

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffQuadrupedTrack-v1 requires managed dynamics differentiation."
            )
        robot = self.cfg.robot
        if robot.source is not None or robot.urdf_cfg is not None or robot.fpath:
            raise ValueError("DiffQuadrupedTrack-v1 owns its 18-DOF quadruped URDF.")
        robot.fpath = str(
            Path(__file__).parents[2]
            / "configs/tasks/locomotion/velocity/diff_quadruped/quadruped.urdf"
        )
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(12,), dtype=np.float32
        )
        return self.robot

    def _init_sim_state(self, **kwargs: Any) -> None:
        super()._init_sim_state(**kwargs)
        import mujoco

        service = self._executor.service
        assert service is not None
        mj_model = service.adjoint._model
        self._nq = int(mj_model.nq)
        self._nv = int(mj_model.nv)
        self._nu = int(mj_model.nu)

        root_jids = [
            j
            for j in range(int(mj_model.njnt))
            if int(mj_model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        if len(root_jids) != 1:
            raise RuntimeError(
                f"DiffQuadrupedTrack-v1 expected 1 freejoint, found {len(root_jids)}."
            )
        self._root_qadr = int(mj_model.jnt_qposadr[root_jids[0]])
        self._root_dadr = int(mj_model.jnt_dofadr[root_jids[0]])

        # Discover the 12 position-drive actuators (biasprm[:, 1] < 0) in declared
        # cfg.differentiation.actuator_names order; paired velocity-damping actuators
        # (biasprm[:, 2] < 0) receive zero velocity target.
        declared = self.cfg.differentiation.actuator_names
        model_act_names = service.param_spec.actuator_names
        act_qadr: list[int] = []
        act_dadr: list[int] = []
        q_nom_act: list[float] = []
        act_scale: list[float] = []
        jnt_low_act: list[float] = []
        jnt_high_act: list[float] = []
        ctrl_low_act: list[float] = []
        ctrl_high_act: list[float] = []
        slot_to_action_col: dict[int, int] = {}

        for slot_idx, act_name in enumerate(declared):
            a = model_act_names.index(act_name)
            # Velocity-damping actuators (biasprm[a, 1] == 0) take 0 velocity target.
            if float(mj_model.actuator_biasprm[a, 1]) >= 0.0:
                continue
            jid = int(mj_model.actuator_trnid[a, 0])
            jname = (
                mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid) or act_name
            )
            slot_to_action_col[slot_idx] = len(act_qadr)
            act_qadr.append(int(mj_model.jnt_qposadr[jid]))
            act_dadr.append(int(mj_model.jnt_dofadr[jid]))
            j_lo = float(mj_model.jnt_range[jid, 0])
            j_hi = float(mj_model.jnt_range[jid, 1])
            jnt_low_act.append(j_lo)
            jnt_high_act.append(j_hi)

            if bool(mj_model.actuator_ctrllimited[a]):
                c_lo = float(mj_model.actuator_ctrlrange[a, 0])
                c_hi = float(mj_model.actuator_ctrlrange[a, 1])
            else:
                c_lo, c_hi = j_lo, j_hi
            ctrl_low_act.append(c_lo)
            ctrl_high_act.append(c_hi)

            if jname.endswith("_hip_j"):
                qn = self.NOMINAL_HIP
                desired_scale = 0.60
            elif jname.endswith("_knee"):
                qn = self.NOMINAL_KNEE
                desired_scale = 0.65
            elif jname.endswith("_abd"):
                qn = self.NOMINAL_ABD
                desired_scale = 0.35
            else:
                raise RuntimeError(f"Unexpected actuated joint name: {jname!r}")

            margin = min(c_hi - qn, qn - c_lo)
            if margin <= 0.0:
                raise RuntimeError(
                    f"Nominal angle {qn} outside range [{c_lo}, {c_hi}] for {jname}."
                )
            q_nom_act.append(qn)
            act_scale.append(min(desired_scale, 0.92 * margin))

        if len(act_qadr) != 12:
            raise RuntimeError(
                f"DiffQuadrupedTrack-v1 expected 12 position actuators, found {len(act_qadr)}."
            )
        self._n_act_joints = len(act_qadr)
        self._slot_to_action_col = slot_to_action_col

        self._act_qadr = torch.tensor(act_qadr, dtype=torch.long, device=self.device)
        self._act_dadr = torch.tensor(act_dadr, dtype=torch.long, device=self.device)
        self._q_nom_act = torch.tensor(
            q_nom_act, dtype=torch.float32, device=self.device
        )
        self._act_scale = torch.tensor(
            act_scale, dtype=torch.float32, device=self.device
        )
        self._ctrl_low = torch.tensor(
            ctrl_low_act, dtype=torch.float32, device=self.device
        )
        self._ctrl_high = torch.tensor(
            ctrl_high_act, dtype=torch.float32, device=self.device
        )
        self._jnt_low_act = torch.tensor(
            jnt_low_act, dtype=torch.float32, device=self.device
        )
        self._jnt_high_act = torch.tensor(
            jnt_high_act, dtype=torch.float32, device=self.device
        )

        q0_np = np.array(mj_model.qpos0, dtype=np.float32, copy=True)
        q0_np[self._root_qadr : self._root_qadr + 3] = [0.0, 0.0, self.NOMINAL_Z]
        q0_np[self._root_qadr + 3 : self._root_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        for qadr, qn in zip(act_qadr, q_nom_act):
            q0_np[qadr] = qn
        self._base_qpos = torch.tensor(q0_np, dtype=torch.float32, device=self.device)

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

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        if not hasattr(self, "_base_qpos"):
            return None
        del ids, base
        qpos = self._base_qpos.unsqueeze(0).expand(self.num_envs, -1).clone()
        qvel = torch.zeros(
            (self.num_envs, self._nv), dtype=torch.float32, device=self.device
        )

        q_noise = 0.02 * torch.randn(
            (self.num_envs, self._n_act_joints),
            generator=rng,
            dtype=torch.float32,
            device=self.device,
        )
        q_j = torch.clamp(
            self._q_nom_act.unsqueeze(0) + q_noise,
            self._jnt_low_act.unsqueeze(0) + 0.05,
            self._jnt_high_act.unsqueeze(0) - 0.05,
        )
        qpos[:, self._act_qadr] = q_j
        qvel[:, self._act_dadr] = 0.05 * torch.randn(
            (self.num_envs, self._n_act_joints),
            generator=rng,
            dtype=torch.float32,
            device=self.device,
        )
        return self._functional_state_from_mujoco(torch.cat((qpos, qvel), dim=-1))

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        del rng
        count = int(ids.numel())
        return {
            "prev_action": torch.zeros(
                (count, 12), dtype=torch.float32, device=self.device
            ),
            "ep_vx_sum": torch.zeros(count, dtype=torch.float32, device=self.device),
        }

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        a = action.clamp(-1.0, 1.0)
        q_tgt = self._q_nom_act.unsqueeze(0) + self._act_scale.unsqueeze(0) * a
        q_tgt = torch.clamp(
            q_tgt, self._ctrl_low.unsqueeze(0), self._ctrl_high.unsqueeze(0)
        )
        if self._nu == self._n_act_joints:
            return {"target": q_tgt}
        zero_col = torch.zeros(a.shape[0], dtype=a.dtype, device=a.device)
        cols = [
            (
                q_tgt[:, self._slot_to_action_col[slot]]
                if slot in self._slot_to_action_col
                else zero_col
            )
            for slot in range(self._nu)
        ]
        return {"target": torch.stack(cols, dim=-1)}

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        if not hasattr(self, "_base_qpos"):
            return torch.zeros(
                (self.num_envs, 46), dtype=torch.float32, device=self.device
            )
        mj_state = state.history["mujoco_state"]
        qpos = mj_state[:, : self._nq]
        qvel = mj_state[:, self._nq :]

        z = qpos[:, self._root_qadr + 2 : self._root_qadr + 3]
        r_trunk = _quat_wxyz_to_rotmat(
            qpos[:, self._root_qadr + 3 : self._root_qadr + 7]
        )
        g_local = -r_trunk[:, 2, :]

        v_lin_world = qvel[:, self._root_dadr : self._root_dadr + 3]
        v_lin_body = torch.einsum("bji,bj->bi", r_trunk, v_lin_world)
        omega_body = qvel[:, self._root_dadr + 3 : self._root_dadr + 6]

        q_rel = qpos[:, self._act_qadr] - self._q_nom_act.unsqueeze(0)
        dq_scaled = 0.1 * qvel[:, self._act_dadr]

        return torch.cat(
            (z, g_local, v_lin_body, omega_body, q_rel, dq_scaled, task["prev_action"]),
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
        qpos = mj_state[:, : self._nq]
        qvel = mj_state[:, self._nq :]

        z = qpos[:, self._root_qadr + 2]
        r_trunk = _quat_wxyz_to_rotmat(
            qpos[:, self._root_qadr + 3 : self._root_qadr + 7]
        )
        r22 = r_trunk[:, 2, 2]

        v_lin_world = qvel[:, self._root_dadr : self._root_dadr + 3]
        v_lin_body = torch.einsum("bji,bj->bi", r_trunk, v_lin_world)
        vx = v_lin_body[:, 0]
        vy = v_lin_body[:, 1]

        omega_body = qvel[:, self._root_dadr + 3 : self._root_dadr + 6]
        wx = omega_body[:, 0]
        wy = omega_body[:, 1]
        wz = omega_body[:, 2]

        q_j = qpos[:, self._act_qadr]

        r_vel = 2.0 * torch.exp(-(((vx - self.TARGET_VX) / 0.6) ** 2)) + 1.0 * vx.clamp(
            -0.5, 1.8
        )
        r_drift = -0.3 * (vy**2) - 0.15 * (wz**2)
        r_upright = (
            0.6 * r22 - 4.0 * ((z - self.TARGET_Z) ** 2) - 0.25 * (wx**2 + wy**2)
        )
        r_reg = -0.05 * ((q_j - self._q_nom_act.unsqueeze(0)) ** 2).mean(
            dim=-1
        ) - 0.02 * ((a - task["prev_action"]) ** 2).mean(dim=-1)

        terminated = (z < 0.14) | (r22 < 0.35)
        truncated = torch.zeros_like(terminated)
        r_alive = 0.5 * (~terminated).to(r_vel.dtype)

        reward = r_vel + r_drift + r_upright + r_reg + r_alive

        ep_vx_sum = task["ep_vx_sum"] + vx.detach()
        step_count = (self._elapsed_steps + 1).clamp_min(1).to(vx.dtype)
        ep_mean_vx = ep_vx_sum / step_count
        success = (
            (ep_mean_vx > 0.8) & (z > 0.20) & (r22 > 0.75) & (~terminated)
        ).detach()

        next_task = {
            "prev_action": a,
            "ep_vx_sum": ep_vx_sum,
        }
        info: dict[str, Any] = {
            "success": success,
            "vx": vx.detach(),
            "ep_mean_vx": ep_mean_vx.detach(),
            "height": z.detach(),
        }
        return reward, terminated, truncated, next_task, info
