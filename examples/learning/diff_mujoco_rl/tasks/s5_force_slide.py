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

"""Task S5: Force-Controlled Non-Prehensile Box Slide & Constant Normal Force Tracking.

Showcases analytic differentiable contact force gradients (``con_out[..., 16]``)
combined with ``plane-box`` / ``sphere-box`` narrowphase VJP in MuJoCo: a 3-DOF
Cartesian pusher arm presses onto the top face of a free dynamic box, regulates a
constant 6.0 N normal contact force, and friction-drags the box to randomized 2D
goal positions without slipping off or spiking contact forces.
"""

from __future__ import annotations

from typing import Any

import mujoco
import torch
import torch.nn.functional as F

from ..core.base_env import DiffMuJoCoBaseEnv

TARGET_NORMAL_FORCE: float = 6.0

# Friction design note:
# For top-face friction dragging of a 0.8 kg box (7.85 N weight) while regulating
# F_n = 6.0 N, Coulomb equilibrium requires mu_tip * F_n > mu_floor * (m*g + F_n).
# With mu_floor = mu_box = 0.05 (low-friction PTFE/Delrin slide surface) and
# mu_tip = 1.15 (high-grip silicone tip), floor resistance at 6 N is 0.69 N vs
# 6.90 N max tip traction (+6.21 N net margin), minimizing static-friction dead
# zones and box-pitching force cross-coupling while still requiring active normal
# force (lifted / zero-force tip cannot drag the box).
FORCE_SLIDE_BOX_XML = """
<mujoco model="force_slide_box">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast" solver="Newton" cone="pyramidal"
          iterations="60" tolerance="1e-10"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" condim="3"
          friction="0.05 0.05 0.005" solref="0.02 1.0" solimp="0.9 0.9 0.002 0.5 2"/>

    <body name="pusher_x" pos="0 0 0">
      <joint name="slide_x" type="slide" axis="1 0 0" limited="true" range="-0.25 0.55"
             damping="1.5" armature="0.01" solreflimit="0.02 1.0" solimplimit="0.9 0.9 0.002 0.5 2"/>
      <inertial pos="0 0 0" mass="0.10" diaginertia="0.001 0.001 0.001"/>
      <body name="pusher_y" pos="0 0 0">
        <joint name="slide_y" type="slide" axis="0 1 0" limited="true" range="-0.40 0.40"
               damping="1.5" armature="0.01" solreflimit="0.02 1.0" solimplimit="0.9 0.9 0.002 0.5 2"/>
        <inertial pos="0 0 0" mass="0.10" diaginertia="0.001 0.001 0.001"/>
        <body name="pusher_tip" pos="0 0 0">
          <joint name="slide_z" type="slide" axis="0 0 1" limited="true" range="0.06 0.30"
                 damping="1.5" armature="0.01" solreflimit="0.02 1.0" solimplimit="0.9 0.9 0.002 0.5 2"/>
          <inertial pos="0 0 0" mass="0.65" diaginertia="0.001 0.001 0.001"/>
          <geom name="tip_geom" type="sphere" pos="0 0 0" size="0.04" condim="3"
                friction="1.15 1.15 0.005" solref="0.02 1.0" solimp="0.9 0.9 0.002 0.5 2"/>
        </body>
      </body>
    </body>

    <body name="box" pos="0 0 0.06">
      <freejoint name="box_free"/>
      <geom name="box_geom" type="box" size="0.09 0.09 0.06" mass="0.8" condim="3"
            friction="0.05 0.05 0.005" solref="0.02 1.0" solimp="0.9 0.9 0.002 0.5 2"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_x" joint="slide_x" kp="220" kv="14" ctrlrange="-0.20 0.50" forcerange="-60 60"/>
    <position name="act_y" joint="slide_y" kp="220" kv="14" ctrlrange="-0.35 0.35" forcerange="-60 60"/>
    <position name="act_z" joint="slide_z" kp="220" kv="14" ctrlrange="0.08 0.26" forcerange="-60 60"/>
  </actuator>
</mujoco>
"""


def _resolve_mj_id(
    mj_model: mujoco.MjModel, obj_type: mujoco.mjtObj, count: int, name: str
) -> int:
    """Resolve a MuJoCo object id by exact name or Newton path-prefixed suffix."""
    exact = int(mujoco.mj_name2id(mj_model, obj_type, name))
    if exact >= 0:
        return exact
    matches: list[int] = []
    for idx in range(count):
        full = mujoco.mj_id2name(mj_model, obj_type, idx) or ""
        if (
            full == name
            or full.endswith(f"_{name}")
            or full.endswith(f"/{name}")
            or f"/{name}_" in full
        ):
            matches.append(idx)
    if len(matches) != 1:
        names = [mujoco.mj_id2name(mj_model, obj_type, i) for i in range(count)]
        raise KeyError(
            f"Expected unique match for {obj_type} {name!r}, found {matches} in {names}"
        )
    return matches[0]


def _resolve_actuator_for_joint(mj_model: mujoco.MjModel, jnt_id: int) -> int:
    """Resolve actuator index driving ``jnt_id`` via ``actuator_trnid``."""
    matches = [
        a
        for a in range(int(mj_model.nu))
        if int(mj_model.actuator_trnid[a, 0]) == jnt_id
    ]
    if len(matches) != 1:
        raise KeyError(f"Expected unique actuator for joint {jnt_id}, found {matches}")
    return matches[0]


class ForceSlideBoxEnv(DiffMuJoCoBaseEnv):
    """Force-controlled non-prehensile box slide with constant normal force tracking."""

    TARGET_NORMAL_FORCE: float = TARGET_NORMAL_FORCE

    # Action / workspace bounds
    X_BOUNDS: tuple[float, float] = (-0.15, 0.45)
    Y_BOUNDS: tuple[float, float] = (-0.30, 0.30)
    Z_BOUNDS: tuple[float, float] = (0.11, 0.22)
    # Incremental XY PD target: at full action applies ~12.1 N (box contact shear ~6.4 N
    # stays inside the 6.9 N tip-box friction cone at 6 N normal force), while actuator
    # kv=14 provides overdamped ~0.10 s velocity tracking (~0.74 m/s peak, crisp stop).
    XY_DELTA_SCALE: float = 0.055

    # Randomized 2D target box position bounds
    TARGET_X_RANGE: tuple[float, float] = (0.18, 0.34)
    TARGET_Y_RANGE: tuple[float, float] = (-0.14, 0.14)

    def __init__(
        self,
        num_envs: int = 256,
        *,
        precision_mode: str = "fp32_refined",
        device: str | torch.device = "cuda:0",
        seed: int = 0,
    ) -> None:
        super().__init__(
            xml=FORCE_SLIDE_BOX_XML,
            num_envs=num_envs,
            dt=0.005,
            control_substeps=2,
            max_episode_steps=100,
            nconmax=24,
            njmax=96,
            precision_mode=precision_mode,
            device=device,
            solver_iterations=60,
            seed=seed,
        )

        # Dynamically resolve joint, DOF, actuator, and body indices from mj_model.
        m = self.mj_model
        self._jnt_x = _resolve_mj_id(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt, "slide_x")
        self._jnt_y = _resolve_mj_id(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt, "slide_y")
        self._jnt_z = _resolve_mj_id(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt, "slide_z")
        self._jnt_box = _resolve_mj_id(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt, "box_free")

        self._qx = int(m.jnt_qposadr[self._jnt_x])
        self._qy = int(m.jnt_qposadr[self._jnt_y])
        self._qz = int(m.jnt_qposadr[self._jnt_z])
        self._qbox = int(m.jnt_qposadr[self._jnt_box])

        self._dx = int(m.jnt_dofadr[self._jnt_x])
        self._dy = int(m.jnt_dofadr[self._jnt_y])
        self._dz = int(m.jnt_dofadr[self._jnt_z])
        self._dbox = int(m.jnt_dofadr[self._jnt_box])

        self._act_x = _resolve_actuator_for_joint(m, self._jnt_x)
        self._act_y = _resolve_actuator_for_joint(m, self._jnt_y)
        self._act_z = _resolve_actuator_for_joint(m, self._jnt_z)

        self._tip_body_id = _resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_BODY, m.nbody, "pusher_tip"
        )
        self._box_body_id = _resolve_mj_id(m, mujoco.mjtObj.mjOBJ_BODY, m.nbody, "box")

        # Most observation features are naturally O(0.1..1.0) well-scaled physical
        # quantities, while contact-plane dims (tip_z, box_z, box_up, tip_rel_z)
        # have near-zero variance when the box rests flat on the floor. Normalize
        # only target_rel (indices 20, 21), which is randomized from step 0 with
        # healthy variance, preventing sqrt(var)+1e-8 gradient blowup in BPTT.
        obs_norm_mask = torch.zeros(self.obs_dim, dtype=torch.bool, device=self.device)
        obs_norm_mask[20:22] = True
        self.observation_normalize_mask = obs_norm_mask

        # Per-env randomized 2D goal position (preserved across checkpointed BPTT).
        self._target_xy = torch.zeros(
            (self.num_envs, 2), dtype=torch.float32, device=self.device
        )
        # Tracks the action applied to produce the current observation so that
        # obs from step(), detach_state(), and restore_checkpoint_state() match identically.
        self._obs_last_action = torch.zeros(
            (self.num_envs, self.action_dim), dtype=torch.float32, device=self.device
        )
        self._pending_reset_gen: torch.Generator | None = None

    @property
    def obs_dim(self) -> int:
        return 30

    @property
    def action_dim(self) -> int:
        return 3

    @staticmethod
    def _extract_tip_normal_force(con_out: torch.Tensor) -> torch.Tensor:
        """Exact, permutation-invariant, differentiable tip-box normal contact force.

        MuJoCo orders geom pairs by type (plane < sphere < box), so:
        - Floor contacts (plane->box and plane->sphere) have upward normal +Z,
          giving ``force_z == +fn`` (tangential friction lies in XY) -> ``fn - fz == 0``.
        - Tip-on-box-top contact (sphere->box) has downward normal -Z,
          giving ``force_z == -fn`` -> ``0.5 * (fn - fz) == fn_tip``.

        Because this projection is strictly linear and symmetric over contact slots,
        it is exact, has zero floor leakage, and is 100% invariant to GPU narrowphase
        contact-slot permutations across ``control_substeps`` averaged into ``con_out``.
        """
        return 0.5 * (con_out[..., 16] - con_out[..., 15]).sum(dim=-1)

    def _sample_targets(
        self, count: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        tx_lo, tx_hi = self.TARGET_X_RANGE
        ty_lo, ty_hi = self.TARGET_Y_RANGE
        u = torch.rand(
            (count, 2), dtype=torch.float32, device=self.device, generator=generator
        )
        tx = tx_lo + (tx_hi - tx_lo) * u[:, 0]
        ty = ty_lo + (ty_hi - ty_lo) * u[:, 1]
        return torch.stack((tx, ty), dim=-1)

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        # Stash generator so _reset_task_buffers(None) draws seeded targets reproducibly.
        self._pending_reset_gen = generator

        st = torch.zeros(
            (count, self.nq + self.nv), dtype=torch.float32, device=self.device
        )
        noise = torch.rand(
            (count, 4), dtype=torch.float32, device=self.device, generator=generator
        )

        # Box starts upright on the floor near origin with tiny XY jitter.
        bx = (noise[:, 0] - 0.5) * 0.02
        by = (noise[:, 1] - 0.5) * 0.02
        st[:, self._qbox + 0] = bx
        st[:, self._qbox + 1] = by
        st[:, self._qbox + 2] = 0.06
        st[:, self._qbox + 3] = 1.0  # unit WXYZ quaternion (1, 0, 0, 0)

        # Pusher tip starts directly on the top face of the box in light contact:
        # box top face z=0.12 + sphere radius 0.04 = 0.16 -> z=0.157 gives 3 mm contact.
        st[:, self._qx] = bx - 0.005 + (noise[:, 2] - 0.5) * 0.015
        st[:, self._qy] = by + (noise[:, 3] - 0.5) * 0.015
        st[:, self._qz] = 0.157
        return st

    def _reset_task_buffers(self, reset_mask: torch.Tensor | None) -> None:
        gen = self._pending_reset_gen
        self._pending_reset_gen = None
        if reset_mask is None:
            self._last_con_out = self._last_con_out.detach()
            self._target_xy = self._sample_targets(
                self.num_envs, generator=gen
            ).detach()
            self._obs_last_action = torch.zeros_like(self._prev_action)
        else:
            fresh = self._sample_targets(self.num_envs, generator=None).detach()
            self._target_xy = torch.where(
                reset_mask.unsqueeze(-1), fresh, self._target_xy
            )
            self._obs_last_action = torch.where(
                reset_mask.unsqueeze(-1),
                torch.zeros_like(self._obs_last_action),
                self._obs_last_action,
            )

    def _extra_checkpoint_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self._target_xy,)

    def _restore_extra_checkpoint_tensors(
        self, extra: tuple[torch.Tensor, ...]
    ) -> None:
        self._target_xy = extra[0]
        self._obs_last_action = self._prev_action

    def detach_state(self) -> torch.Tensor:
        self._target_xy = self._target_xy.detach()
        self._obs_last_action = self._prev_action.detach()
        return super().detach_state()

    @staticmethod
    def _soft_clamp(
        x: torch.Tensor, lo: float, hi: float, beta: float = 30.0
    ) -> torch.Tensor:
        """C-infinity soft clamp: near-identity in interior with non-zero boundary gradients."""
        x = lo + F.softplus(beta * (x - lo)) / beta
        x = hi - F.softplus(beta * (hi - x)) / beta
        return x

    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        self._obs_last_action = action
        a = action.clamp(-1.0, 1.0)
        cur_x = self._phys_state[:, self._qx]
        cur_y = self._phys_state[:, self._qy]

        # Smooth soft-clamped incremental XY position target keeps horizontal contact
        # shear inside the tip-box friction cone at 6 N with crisp kv-damped velocity
        # response and non-zero gradients near workspace boundaries; smooth cubic Z
        # target provides fine force regulation around contact.
        u_x = self._soft_clamp(cur_x + self.XY_DELTA_SCALE * a[:, 0], *self.X_BOUNDS)
        u_y = self._soft_clamp(cur_y + self.XY_DELTA_SCALE * a[:, 1], *self.Y_BOUNDS)
        # Smooth cubic Z mapping inside [0.11, 0.22]: fine resolution around contact
        # (~4.4 N/unit near a_z=0) for chatter-free force regulation while preserving
        # full authority to press hard (z=0.11) or lift completely off (z=0.22).
        z_lo, z_hi = self.Z_BOUNDS
        z_mid = 0.5 * (z_lo + z_hi)
        u_z = (z_mid + 0.020 * a[:, 2] + 0.035 * (a[:, 2] ** 3)).clamp(z_lo, z_hi)

        ctrl_cols: list[torch.Tensor] = [
            torch.zeros(a.shape[0], dtype=a.dtype, device=a.device)
            for _ in range(self.nu)
        ]
        ctrl_cols[self._act_x] = u_x
        ctrl_cols[self._act_y] = u_y
        ctrl_cols[self._act_z] = u_z
        return torch.stack(ctrl_cols, dim=-1)

    def _compute_obs(
        self,
        phys_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        con_out: torch.Tensor,
    ) -> torch.Tensor:
        tip_xyz = xpos[:, self._tip_body_id]
        tip_v = torch.stack(
            (
                phys_state[:, self.nq + self._dx],
                phys_state[:, self.nq + self._dy],
                phys_state[:, self.nq + self._dz],
            ),
            dim=-1,
        )

        box_xyz = xpos[:, self._box_body_id]
        box_R = xmat[:, self._box_body_id]
        box_up = box_R[:, :, 2]  # World-frame box Z-axis (3)
        # Smooth yaw cos/sin from world XY projection of box local X-axis (2)
        box_x_xy = box_R[:, :2, 0]
        box_x_norm = torch.sqrt((box_x_xy * box_x_xy).sum(dim=-1, keepdim=True) + 1e-8)
        yaw_cs = box_x_xy / box_x_norm  # (cos_yaw, sin_yaw)

        box_vel = phys_state[:, self.nq + self._dbox : self.nq + self._dbox + 6]

        target_rel = self._target_xy - box_xyz[:, :2]
        tip_rel = tip_xyz - box_xyz

        fn_tip = self._extract_tip_normal_force(con_out)
        fn_scaled = (fn_tip / 10.0).unsqueeze(-1)
        fn_err_scaled = ((fn_tip - self.TARGET_NORMAL_FORCE) / 10.0).unsqueeze(-1)

        return torch.cat(
            (
                tip_xyz,  # 3
                tip_v,  # 3
                box_xyz,  # 3
                box_up,  # 3
                yaw_cs,  # 2  (total orientation: 5)
                box_vel,  # 6
                target_rel,  # 2
                tip_rel,  # 3
                fn_scaled,  # 1
                fn_err_scaled,  # 1
                self._obs_last_action,  # 3
            ),
            dim=-1,
        )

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
        del prev_state, next_state, xmat, step_count

        box_xy = xpos[:, self._box_body_id, :2]
        tip_xy = xpos[:, self._tip_body_id, :2]
        fn_tip = self._extract_tip_normal_force(con_out)

        # 1. Box 2D position tracking
        pos_sq = ((box_xy - self._target_xy) ** 2).sum(dim=-1)
        r_pos = 2.0 * torch.exp(-pos_sq / 0.03) - 2.0 * torch.sqrt(pos_sq + 1e-4)

        # 2. Constant normal contact force tracking (F_target = 6.0 N)
        f_diff = fn_tip - self.TARGET_NORMAL_FORCE
        r_force = 2.0 * torch.exp(-((f_diff / 2.5) ** 2)) - 0.08 * (
            f_diff.clamp(-15.0, 15.0) ** 2
        )

        # 3. Tip-on-box centering (+ gentle smooth lift-off recovery so free air never has zero Z gradient)
        tip_z = xpos[:, self._tip_body_id, 2]
        box_z = xpos[:, self._box_body_id, 2]
        z_gap = F.softplus((tip_z - (box_z + 0.10)) * 40.0) / 40.0
        r_center = -1.5 * ((tip_xy - box_xy) ** 2).sum(dim=-1) - 15.0 * (z_gap**2)

        # 4. Action smoothness & contact force anti-spike
        r_smooth = -0.03 * ((action - prev_action) ** 2).sum(dim=-1) - 0.05 * (
            F.softplus(fn_tip - 14.0) ** 2
        )

        reward = r_pos + r_force + r_center + r_smooth

        terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        box_dist = torch.linalg.vector_norm(box_xy - self._target_xy, dim=-1).detach()
        force_err = (fn_tip - self.TARGET_NORMAL_FORCE).abs().detach()
        success = (box_dist < 0.05) & (force_err < 1.5)

        metrics: dict[str, Any] = {
            "box_dist": box_dist,
            "force_err": force_err,
            "fn_tip": fn_tip.detach(),
            "success": success,
        }
        return reward, terminated, truncated, metrics


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> ForceSlideBoxEnv:
    """Factory function matching the benchmark runner interface."""
    return ForceSlideBoxEnv(
        num_envs=num_envs,
        precision_mode=precision_mode,
        seed=seed,
    )


TASK_SPEC: dict[str, Any] = {
    "num_envs": 256,
    "eval_envs": 64,
    "total_steps": 200_000,
    "eval_interval_steps": 20_000,
    "horizon": 16,
    "actor_lr": 1e-3,
    "critic_lr": 2e-3,
    "ppo_lr": 5e-4,
}
