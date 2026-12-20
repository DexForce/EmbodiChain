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

"""Shared rigid-object physical state, SO(3) integration & observation helpers."""

from __future__ import annotations

from typing import Any

import mujoco
import torch

from ..arx5_base import (
    ARX5ManipulationEnv,
    mat_to_quat_wxyz,
    quat_conj_wxyz,
    quat_mul_wxyz,
    quat_to_mat_wxyz,
    quat_to_rotvec_wxyz,
    quat_to_six_wxyz,
    resolve_mj_id,
    rotvec_to_quat_wxyz,
    six_to_mat,
    six_to_quat_wxyz,
)


def _rand_u(
    shape: tuple[int, ...],
    lo: float,
    hi: float,
    gen: torch.Generator,
    dev: torch.device,
) -> torch.Tensor:
    return lo + (hi - lo) * torch.rand(
        shape, generator=gen, device=dev, dtype=torch.float32
    )


class ARX5RigidObjectEnv(ARX5ManipulationEnv):
    """Base for single free-object ARX5 manipulation tasks (BoxInBin, Lemon, Square, MugHang).

    Physical state ``s`` (31-D, matching supermimic_manipulation's RigidObjectMDP):
      ``[robot_q(8), robot_dq(8), obj_pos(3), obj_rot6d(6), obj_vel(6)]``
    Tangent delta ``delta`` (28-D):
      ``[d_robot_q(8), d_robot_dq(8), d_obj_pos(3), d_obj_rotvec(3), d_obj_vel(6)]``
    """

    OBJ_BODY_NAME: str = "object"
    OBJ_JOINT_NAME: str = "object_free"
    GOAL_POS: tuple[float, float, float] = (0.27, 0.08, 0.05)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        m = self.mj_model
        self._obj_bid = resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_BODY, int(m.nbody), self.OBJ_BODY_NAME
        )
        self._obj_jid = resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_JOINT, int(m.njnt), self.OBJ_JOINT_NAME
        )
        self._obj_qadr = int(m.jnt_qposadr[self._obj_jid])
        self._obj_dadr = int(m.jnt_dofadr[self._obj_jid])
        self._goal_pos_t = torch.tensor(
            self.GOAL_POS, dtype=torch.float32, device=self.device
        )

    @property
    def wm_state_dim(self) -> int:
        return 31

    @property
    def wm_delta_dim(self) -> int:
        return 28

    @property
    def obs_dim(self) -> int:
        return 56

    def extract_wm_state(self, phys_state: torch.Tensor) -> torch.Tensor:
        qpos = phys_state[:, : self.nq]
        qvel = phys_state[:, self.nq :]
        rq = qpos[:, :8]
        rdq = qvel[:, :8]
        oq = qpos[:, self._obj_qadr : self._obj_qadr + 7]
        ov = qvel[:, self._obj_dadr : self._obj_dadr + 6]
        return torch.cat((rq, rdq, oq[:, :3], quat_to_six_wxyz(oq[:, 3:7]), ov), dim=-1)

    def wm_targets(self, s: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        dq_r = s1[:, 0:16] - s[:, 0:16]
        dp_o = s1[:, 16:19] - s[:, 16:19]
        q0 = six_to_quat_wxyz(s[:, 19:25])
        q1 = six_to_quat_wxyz(s1[:, 19:25])
        drv = quat_to_rotvec_wxyz(quat_mul_wxyz(q1, quat_conj_wxyz(q0)))
        dv_o = s1[:, 25:31] - s[:, 25:31]
        return torch.cat((dq_r, dp_o, drv, dv_o), dim=-1)

    def wm_integrate(self, s: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        r_next = s[:, 0:16] + delta[:, 0:16]
        p_next = s[:, 16:19] + delta[:, 16:19]
        q_cur = six_to_quat_wxyz(s[:, 19:25])
        q_next = quat_mul_wxyz(rotvec_to_quat_wxyz(delta[:, 19:22]), q_cur)
        rot6_next = quat_to_six_wxyz(q_next)
        v_next = s[:, 25:31] + delta[:, 22:28]
        return torch.cat((r_next, p_next, rot6_next, v_next), dim=-1)

    def _obs_from_components(
        self,
        rq: torch.Tensor,
        rdq: torch.Tensor,
        grasp_pos: torch.Tensor,
        ee_R: torch.Tensor,
        obj_pos: torch.Tensor,
        obj_R: torch.Tensor,
        obj_vel: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> torch.Tensor:
        ee_rot6 = torch.cat((ee_R[:, :, 0], ee_R[:, :, 1]), dim=-1)
        obj_rot6 = torch.cat((obj_R[:, :, 0], obj_R[:, :, 1]), dim=-1)
        goal = self._goal_pos_t.unsqueeze(0)
        return torch.cat(
            (
                rq,  # 8
                0.1 * rdq,  # 8
                grasp_pos,  # 3
                ee_rot6,  # 6
                obj_pos,  # 3
                obj_rot6,  # 6
                0.2 * obj_vel,  # 6
                obj_pos - grasp_pos,  # 3
                goal - obj_pos,  # 3
                goal - grasp_pos,  # 3
                prev_action,  # 7
            ),
            dim=-1,
        )

    def _compute_obs(
        self,
        phys_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        con_out: torch.Tensor,
    ) -> torch.Tensor:
        del con_out
        qpos = phys_state[:, : self.nq]
        qvel = phys_state[:, self.nq :]
        rq = qpos[:, :8]
        rdq = qvel[:, :8]
        grasp_pos, ee_R = self._grasp_pos_and_rot(xpos, xmat)
        obj_pos = qpos[:, self._obj_qadr : self._obj_qadr + 3]
        obj_R = xmat[:, self._obj_bid]
        obj_vel = qvel[:, self._obj_dadr : self._obj_dadr + 6]
        return self._obs_from_components(
            rq, rdq, grasp_pos, ee_R, obj_pos, obj_R, obj_vel, self._prev_action
        )

    def _eval_reward_from_state_components(
        self,
        rq: torch.Tensor,
        rdq: torch.Tensor,
        grasp_pos: torch.Tensor,
        ee_R: torch.Tensor,
        obj_pos: torch.Tensor,
        obj_R: torch.Tensor,
        obj_vel: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Subclasses implement exact differentiable reward + hard success candidate."""
        raise NotImplementedError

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        del prev_state, con_out, step_count
        qpos = next_state[:, : self.nq]
        qvel = next_state[:, self.nq :]
        rq = qpos[:, :8]
        rdq = qvel[:, :8]
        grasp_pos, ee_R = self._grasp_pos_and_rot(xpos, xmat)
        obj_pos = qpos[:, self._obj_qadr : self._obj_qadr + 3]
        obj_R = xmat[:, self._obj_bid]
        obj_vel = qvel[:, self._obj_dadr : self._obj_dadr + 6]

        reward, candidate_bool, extra = self._eval_reward_from_state_components(
            rq, rdq, grasp_pos, ee_R, obj_pos, obj_R, obj_vel, action, prev_action
        )
        # Update consecutive hold counter (detached discrete success counter)
        cand_f = candidate_bool.detach().float()
        self._hold_count = torch.where(
            candidate_bool.detach(),
            self._hold_count + 1.0,
            torch.zeros_like(self._hold_count),
        )
        success = (self._hold_count >= float(self.required_hold_steps)).detach()
        # Only terminate if object falls wildly off workspace; keep episode alive to accumulate hold
        terminated = (obj_pos[:, 2] < -0.15) | (obj_pos[:, :2].norm(dim=-1) > 0.90)
        truncated = torch.zeros_like(terminated)
        metrics: dict[str, Any] = {
            "success": success,
            "candidate": cand_f,
            **extra,
        }
        return reward, terminated, truncated, metrics

    def wm_obs_and_reward(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        prev_a: torch.Tensor,
        s1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del s
        rq = s1[:, 0:8]
        rdq = s1[:, 8:16]
        obj_pos = s1[:, 16:19]
        obj_R = six_to_mat(s1[:, 19:25])
        obj_vel = s1[:, 25:31]
        grasp_pos, ee_R, _ = self._arx_kin.fk_and_jacobian(rq[:, :6])
        obs = self._obs_from_components(
            rq, rdq, grasp_pos, ee_R, obj_pos, obj_R, obj_vel, a
        )
        reward, _, _ = self._eval_reward_from_state_components(
            rq, rdq, grasp_pos, ee_R, obj_pos, obj_R, obj_vel, a, prev_a
        )
        done = ((obj_pos[:, 2] < -0.15) | (obj_pos[:, :2].norm(dim=-1) > 0.90)).float()
        return obs, reward, done
