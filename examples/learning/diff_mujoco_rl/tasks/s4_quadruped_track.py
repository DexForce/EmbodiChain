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

"""Task S4: 18-DOF Quadruped Agile Velocity Tracking on Differentiable MuJoCo.

18-DOF floating-base quadruped (freejoint trunk + 4 legs x 3 hinges: abd, hip_j, knee)
with spherical feet on a plane floor (ultra-fast plane-sphere narrowphase path in
PureMuJoCoForestGPUAdjoint).
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import torch

from ..core.base_env import DiffMuJoCoBaseEnv


def quadruped_xml() -> str:
    """Build the 18-DOF quadruped MJCF XML verified for PureMuJoCoForestGPUAdjoint."""
    leg_len = 0.141  # thigh & calf length; standing crouch (hip=0.55, knee=-0.95) -> z_foot_bottom ~ 0.305 m
    half_len = 0.5 * leg_len
    legs = [
        ("fl", +0.18, +0.10),
        ("fr", +0.18, -0.10),
        ("rl", -0.18, +0.10),
        ("rr", -0.18, -0.10),
    ]
    leg_bodies: list[str] = []
    actuators: list[str] = []
    for name, sx, sy in legs:
        hip_off_y = 0.03 if sy > 0 else -0.03
        leg_bodies.append(f"""
      <body name="{name}_hip" pos="{sx:.3f} {sy:.3f} -0.02">
        <joint name="{name}_abd" type="hinge" axis="1 0 0" limited="true" range="-0.5 0.5"
               damping="0.15" armature="0.008" solreflimit="0.02 1.0" solimplimit="0.9 0.95 0.002 0.5 2"/>
        <inertial pos="0 0 -0.01" mass="0.25" diaginertia="0.001 0.001 0.001"/>
        <body name="{name}_thigh" pos="0 {hip_off_y:.3f} 0">
          <joint name="{name}_hip_j" type="hinge" axis="0 1 0" limited="true" range="-1.2 1.2"
                 damping="0.15" armature="0.01" solreflimit="0.02 1.0" solimplimit="0.9 0.95 0.002 0.5 2"/>
          <inertial pos="0 0 {-half_len:.4f}" mass="0.5" diaginertia="0.003 0.004 0.0015"/>
          <body name="{name}_calf" pos="0 0 {-leg_len:.4f}">
            <joint name="{name}_knee" type="hinge" axis="0 1 0" limited="true" range="-2.0 -0.15"
                   damping="0.12" armature="0.008" solreflimit="0.02 1.0" solimplimit="0.9 0.95 0.002 0.5 2"/>
            <inertial pos="0 0 {-half_len:.4f}" mass="0.35" diaginertia="0.002 0.002 0.001"/>
            <geom name="{name}_foot" type="sphere" pos="0 0 {-leg_len:.4f}" size="0.035"
                  condim="3" friction="0.9 0.9 0.005" solref="0.025 1.0" solimp="0.9 0.95 0.004 0.5 2"/>
          </body>
        </body>
      </body>""")
        actuators.append(
            f'    <position name="act_{name}_abd" joint="{name}_abd" kp="30" kv="1.5" ctrlrange="-0.5 0.5" forcerange="-18 18"/>'
        )
        actuators.append(
            f'    <position name="act_{name}_hip" joint="{name}_hip_j" kp="40" kv="2.0" ctrlrange="-1.2 1.2" forcerange="-24 24"/>'
        )
        actuators.append(
            f'    <position name="act_{name}_knee" joint="{name}_knee" kp="40" kv="2.0" ctrlrange="-2.0 -0.15" forcerange="-24 24"/>'
        )

    return f"""
<mujoco model="quadruped_18dof">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast" solver="Newton" cone="pyramidal" iterations="60" tolerance="1e-10"/>
  <worldbody>
    <geom name="floor" type="plane" size="50 50 0.1" condim="3" friction="0.9 0.9 0.005"
          solref="0.025 1.0" solimp="0.9 0.95 0.004 0.5 2"/>
    <body name="trunk" pos="0 0 0.305">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="4.5" diaginertia="0.07 0.11 0.13"/>
      {"".join(leg_bodies)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(actuators)}
  </actuator>
</mujoco>
"""


class QuadrupedVelTrackEnv(DiffMuJoCoBaseEnv):
    """18-DOF Quadruped Agile Velocity Tracking differentiable RL environment."""

    NOMINAL_Z: float = 0.305
    NOMINAL_ABD: float = 0.0
    NOMINAL_HIP: float = 0.55
    NOMINAL_KNEE: float = -0.95
    TARGET_VX: float = 1.2
    TARGET_Z: float = 0.28

    def __init__(
        self,
        *,
        num_envs: int,
        precision_mode: str = "fp32_refined",
        device: str | torch.device = "cuda:0",
        seed: int = 0,
        dt: float = 0.005,
        control_substeps: int = 2,
        max_episode_steps: int = 160,
        nconmax: int = 16,
        njmax: int = 96,
    ) -> None:
        self._in_step_phase: int = 0
        self._step_action: torch.Tensor | None = None

        super().__init__(
            xml=quadruped_xml(),
            num_envs=num_envs,
            dt=dt,
            control_substeps=control_substeps,
            max_episode_steps=max_episode_steps,
            nconmax=nconmax,
            njmax=njmax,
            precision_mode=precision_mode,
            device=device,
            seed=seed,
        )

        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(int(seed))

        # Dynamically discover freejoint (trunk) indexing from mj_model.
        root_jids = [
            j
            for j in range(self.mj_model.njnt)
            if int(self.mj_model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        if len(root_jids) != 1:
            raise RuntimeError(f"Expected 1 freejoint, found {len(root_jids)}")
        self._root_jid = root_jids[0]
        self._root_qadr = int(self.mj_model.jnt_qposadr[self._root_jid])
        self._root_dadr = int(self.mj_model.jnt_dofadr[self._root_jid])
        self._trunk_bid = int(self.mj_model.jnt_bodyid[self._root_jid])

        # Dynamically map actuators -> joint qpos/dof addresses, nominal crouch & ranges.
        if self.nu != 12:
            raise RuntimeError(f"Expected 12 actuators, found {self.nu}")

        act_qadr: list[int] = []
        act_dadr: list[int] = []
        q_nom_act: list[float] = []
        act_scale: list[float] = []
        jnt_low_act: list[float] = []
        jnt_high_act: list[float] = []

        for a in range(self.nu):
            jid = int(self.mj_model.actuator_trnid[a, 0])
            if jid < 0 or jid >= self.mj_model.njnt:
                raise RuntimeError(f"Actuator {a} targets invalid joint {jid}")
            jname = (
                mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
            )
            act_qadr.append(int(self.mj_model.jnt_qposadr[jid]))
            act_dadr.append(int(self.mj_model.jnt_dofadr[jid]))

            ctrl_lo = float(self.mj_model.actuator_ctrlrange[a, 0])
            ctrl_hi = float(self.mj_model.actuator_ctrlrange[a, 1])
            j_lo = float(self.mj_model.jnt_range[jid, 0])
            j_hi = float(self.mj_model.jnt_range[jid, 1])
            jnt_low_act.append(j_lo)
            jnt_high_act.append(j_hi)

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

            margin = min(ctrl_hi - qn, qn - ctrl_lo)
            if margin <= 0.0:
                raise RuntimeError(
                    f"Nominal angle {qn} outside ctrlrange [{ctrl_lo}, {ctrl_hi}] for {jname}"
                )
            q_nom_act.append(qn)
            act_scale.append(min(desired_scale, 0.92 * margin))

        self._act_qadr = torch.tensor(act_qadr, dtype=torch.long, device=self.device)
        self._act_dadr = torch.tensor(act_dadr, dtype=torch.long, device=self.device)
        self._q_nom_act = torch.tensor(
            q_nom_act, dtype=torch.float32, device=self.device
        )
        self._act_scale = torch.tensor(
            act_scale, dtype=torch.float32, device=self.device
        )
        self._ctrl_low = torch.as_tensor(
            self.mj_model.actuator_ctrlrange[:, 0],
            dtype=torch.float32,
            device=self.device,
        )
        self._ctrl_high = torch.as_tensor(
            self.mj_model.actuator_ctrlrange[:, 1],
            dtype=torch.float32,
            device=self.device,
        )
        self._jnt_low_act = torch.tensor(
            jnt_low_act, dtype=torch.float32, device=self.device
        )
        self._jnt_high_act = torch.tensor(
            jnt_high_act, dtype=torch.float32, device=self.device
        )

        # Build base nominal qpos vector dynamically.
        q0_np = np.array(self.mj_model.qpos0, dtype=np.float32, copy=True)
        q0_np[self._root_qadr : self._root_qadr + 3] = [0.0, 0.0, self.NOMINAL_Z]
        q0_np[self._root_qadr + 3 : self._root_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        for qadr, qn in zip(act_qadr, q_nom_act):
            q0_np[qadr] = qn
        self._base_qpos = torch.tensor(q0_np, dtype=torch.float32, device=self.device)

    @property
    def obs_dim(self) -> int:
        # z (1) + g_local (3) + v_body (3) + omega_body (3)
        # + q_rel (12) + dq_scaled (12) + prev_action (12) = 46
        return 46

    @property
    def action_dim(self) -> int:
        return 12

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        g = self._rng if generator is None else generator
        qpos = self._base_qpos.unsqueeze(0).expand(count, -1).clone()
        qvel = torch.zeros((count, self.nv), dtype=torch.float32, device=self.device)

        # Small perturbation on joint positions (keep safely within joint limits).
        q_noise = 0.02 * torch.randn(
            (count, self.nu), generator=g, dtype=torch.float32, device=self.device
        )
        q_j = torch.clamp(
            self._q_nom_act.unsqueeze(0) + q_noise,
            self._jnt_low_act.unsqueeze(0) + 0.05,
            self._jnt_high_act.unsqueeze(0) - 0.05,
        )
        qpos[:, self._act_qadr] = q_j

        # Small perturbation on joint velocities.
        qvel[:, self._act_dadr] = 0.05 * torch.randn(
            (count, self.nu), generator=g, dtype=torch.float32, device=self.device
        )

        return torch.cat((qpos, qvel), dim=-1)

    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        # Track the current step's action so pre_reset_obs matches post-step _prev_action
        # (and stays consistent with detach_state / restore_checkpoint_state).
        self._step_action = action
        self._in_step_phase = 1
        target = self._q_nom_act.unsqueeze(0) + self._act_scale.unsqueeze(0) * action
        return torch.clamp(
            target, self._ctrl_low.unsqueeze(0), self._ctrl_high.unsqueeze(0)
        )

    def _reset_task_buffers(self, reset_mask: torch.Tensor | None) -> None:
        if reset_mask is None:
            self._in_step_phase = 0
            self._step_action = None
        else:
            # BaseEnv calls _reset_task_buffers(done) right before computing fresh_obs.
            self._in_step_phase = 2

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        try:
            return super().step(action)
        finally:
            self._in_step_phase = 0
            self._step_action = None

    def _compute_obs(
        self,
        phys_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        con_out: torch.Tensor,
    ) -> torch.Tensor:
        del xpos, con_out
        qpos = phys_state[:, : self.nq]
        qvel = phys_state[:, self.nq :]

        z = qpos[:, self._root_qadr + 2 : self._root_qadr + 3]
        r_trunk = xmat[:, self._trunk_bid]  # (B, 3, 3), body -> world

        # Local gravity vector: R_trunk^T @ [0, 0, -1] = -row_2(R_trunk)
        g_local = -r_trunk[:, 2, :]

        # Trunk linear vel in MuJoCo freejoint is world-frame -> rotate to body frame.
        # Trunk angular vel in MuJoCo freejoint is already body-frame.
        v_lin_world = qvel[:, self._root_dadr : self._root_dadr + 3]
        v_lin_body = torch.einsum("bji,bj->bi", r_trunk, v_lin_world)
        omega_body = qvel[:, self._root_dadr + 3 : self._root_dadr + 6]

        q_rel = qpos[:, self._act_qadr] - self._q_nom_act.unsqueeze(0)
        dq_scaled = 0.1 * qvel[:, self._act_dadr]

        if self._in_step_phase == 1 and self._step_action is not None:
            prev_act = self._step_action
            self._in_step_phase = 0
        elif self._in_step_phase == 2:
            prev_act = torch.zeros_like(self._prev_action)
            self._in_step_phase = 0
        else:
            prev_act = self._prev_action

        return torch.cat(
            (z, g_local, v_lin_body, omega_body, q_rel, dq_scaled, prev_act), dim=-1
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
        del prev_state, xpos, con_out, step_count
        qpos = next_state[:, : self.nq]
        qvel = next_state[:, self.nq :]

        z = qpos[:, self._root_qadr + 2]
        r_trunk = xmat[:, self._trunk_bid]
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

        # Smooth differentiable velocity tracking reward
        r_vel = 2.0 * torch.exp(-(((vx - self.TARGET_VX) / 0.6) ** 2)) + 1.0 * vx.clamp(
            -0.5, 1.8
        )
        r_drift = -0.3 * (vy**2) - 0.15 * (wz**2)
        r_upright = (
            0.6 * r22 - 4.0 * ((z - self.TARGET_Z) ** 2) - 0.25 * (wx**2 + wy**2)
        )
        r_reg = -0.05 * ((q_j - self._q_nom_act.unsqueeze(0)) ** 2).mean(
            dim=-1
        ) - 0.02 * ((action - prev_action) ** 2).mean(dim=-1)

        terminated = (z < 0.14) | (r22 < 0.35)
        truncated = torch.zeros_like(terminated)
        r_alive = 0.5 * (~terminated).to(r_vel.dtype)

        reward = r_vel + r_drift + r_upright + r_reg + r_alive

        success = ((vx > 0.8) & (z > 0.20) & (r22 > 0.75)).detach()
        metrics: dict[str, Any] = {
            "success": success,
            "vx": vx.detach(),
            "height": z.detach(),
        }
        return reward, terminated, truncated, metrics


def make_env(
    num_envs: int,
    precision_mode: str = "fp32_refined",
    seed: int = 0,
) -> QuadrupedVelTrackEnv:
    """Factory for Task S4 (18-DOF Quadruped Agile Velocity Tracking)."""
    return QuadrupedVelTrackEnv(
        num_envs=num_envs,
        precision_mode=precision_mode,
        seed=seed,
    )


TASK_SPEC: dict[str, Any] = {
    "name": "s4_quadruped_track",
    "description": "18-DOF quadruped agile forward velocity tracking (v_target=1.2 m/s).",
    "num_envs": 256,
    "eval_envs": 64,
    "total_steps": 300_000,
    "eval_interval_steps": 25_000,
    "horizon": 16,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "actor_lr": 8e-4,
    "critic_lr": 5e-3,
    "ppo_lr": 5e-4,
    "ppo_horizon": 32,
    "ppo_epochs": 5,
    "ppo_minibatches": 4,
    "ppo_ent_coef": 0.005,
    "ppo_desired_kl": 0.015,
    "shac_ent_coef": 0.0,
    "shac_critic_epochs": 8,
    "action_adjoint_max_norm": 10.0,
    "ahac_min_segment": 4,
    "ahac_contact_threshold": None,
    "hidden": (256, 128),
}
