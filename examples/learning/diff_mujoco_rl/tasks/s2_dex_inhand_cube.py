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

"""Task S2: 16-DOF Palm-Up Dexterous Hand In-Hand Cube Reorientation.

Aligned with ``CumulusAlpha/Dex-Supermimic`` and ``EmbodiChain/wuji_inhand``:
a 4-finger anthropomorphic palm-up hand (4 hinge DOFs per finger = 16 DOF)
continuously reorients a free 5.6 cm cube about world ``+Z`` while cradling it
stably on the palm, using 100% primitive geoms (box, capsule, sphere) backed by
``PureMuJoCoForestGPUAdjoint``.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import torch

from ..core.base_env import DiffMuJoCoBaseEnv

_FINGER_NAMES: tuple[str, ...] = ("east", "north", "west", "south")
_JOINT_SUFFIXES: tuple[str, ...] = ("abd", "mcp", "pip", "dip")

# Nominal cradling finger angles (abd, mcp, pip, dip): centered inside limits
# [-0.45, 0.45], [-0.2, 1.3], [0.0, 1.4], [0.0, 1.2] with full +-0.45 authority.
_Q_HOLD_PER_FINGER: tuple[float, float, float, float] = (0.0, 0.55, 0.95, 0.75)

# Palm-target nominal cube resting center.
_PALM_TARGET: tuple[float, float, float] = (0.0, 0.0, 0.042)


def _quat_mul(
    q1: tuple[float, float, float, float], q2: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _axis_angle_quat(
    axis: tuple[float, float, float], angle: float
) -> tuple[float, float, float, float]:
    half = 0.5 * angle
    s = math.sin(half)
    c = math.cos(half)
    return (c, axis[0] * s, axis[1] * s, axis[2] * s)


def _fmt_quat(q: tuple[float, float, float, float]) -> str:
    return f"{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}"


def build_dex_inhand_cube_xml() -> str:
    """Build 100%-primitive MJCF for the 16-DOF palm-up hand + free cube."""
    # Outward splay of open-hand palm mounts and subtle anatomical curl so that
    # q_hold = (0.0, 0.55, 0.95, 0.75) places all 4 fingertips symmetrically at
    # ~0.0472 m from cube center with ~4.2 cm lateral abduction lever arm and
    # zero prox/mid penetration across all cube yaws.
    mount_tilt = math.radians(78.0)
    pre_pip = math.radians(30.0)
    pre_dip = math.radians(25.0)
    q_pre_pip = _fmt_quat(_axis_angle_quat((0.0, -1.0, 0.0), pre_pip))
    q_pre_dip = _fmt_quat(_axis_angle_quat((0.0, -1.0, 0.0), pre_dip))

    finger_mounts: tuple[tuple[str, tuple[float, float, float], float], ...] = (
        ("east", (0.052, 0.0, 0.012), 0.0),
        ("north", (0.0, 0.052, 0.012), 0.5 * math.pi),
        ("west", (-0.052, 0.0, 0.012), math.pi),
        ("south", (0.0, -0.052, 0.012), -0.5 * math.pi),
    )

    body_chunks: list[str] = []
    act_chunks: list[str] = []

    for fname, (px, py, pz), yaw in finger_mounts:
        q_yaw = _axis_angle_quat((0.0, 0.0, 1.0), yaw)
        q_tilt = _axis_angle_quat((0.0, 1.0, 0.0), mount_tilt)
        q_mount = _fmt_quat(_quat_mul(q_yaw, q_tilt))
        # Collision bitmasks (keeps total active geom pairs compact so nconmax
        # never overflows while preserving all finger-cube, palm-cube, palm-tip,
        # and fingertip-fingertip collisions):
        #   bit 0 (1): cube (collides with palm + all finger links)
        #   bit 1 (2): palm (collides with cube + fingertips; NOT prox/mid mounts)
        #   bit 2 (4): prox & mid capsules (collide with cube)
        #   bit 3 (8): distal tip spheres (collide with cube + palm + other tips)
        body_chunks.append(f"""
    <body name="f_{fname}_abd" pos="{px:.4f} {py:.4f} {pz:.4f}" quat="{q_mount}">
      <inertial pos="0 0 0" mass="0.015" diaginertia="2e-6 2e-6 2e-6"/>
      <joint name="f_{fname}_abd_jnt" type="hinge" axis="0 0 1"
             range="-0.45 0.45" limited="true" damping="0.02" armature="0.001"/>
      <body name="f_{fname}_prox" pos="0 0 0">
        <joint name="f_{fname}_mcp_jnt" type="hinge" axis="0 -1 0"
               range="-0.2 1.3" limited="true" damping="0.02" armature="0.001"/>
        <geom name="f_{fname}_prox_geom" type="capsule" fromto="0 0 0 0 0 0.036"
              size="0.010" mass="0.025" friction="1.0 1.0 0.005" solref="0.018 1.0"
              contype="4" conaffinity="1"/>
        <body name="f_{fname}_mid" pos="0 0 0.036" quat="{q_pre_pip}">
          <joint name="f_{fname}_pip_jnt" type="hinge" axis="0 -1 0"
                 range="0.0 1.4" limited="true" damping="0.02" armature="0.001"/>
          <geom name="f_{fname}_mid_geom" type="capsule" fromto="0 0 0 0 0 0.028"
                size="0.010" mass="0.020" friction="1.2 1.2 0.005" solref="0.018 1.0"
                contype="4" conaffinity="1"/>
          <body name="f_{fname}_dist" pos="0 0 0.028" quat="{q_pre_dip}">
            <joint name="f_{fname}_dip_jnt" type="hinge" axis="0 -1 0"
                   range="0.0 1.2" limited="true" damping="0.02" armature="0.001"/>
            <geom name="f_{fname}_tip_geom" type="sphere" pos="0 0 0.016"
                  size="0.013" mass="0.018" friction="1.5 1.5 0.005" solref="0.016 1.0"
                  contype="8" conaffinity="11"/>
          </body>
        </body>
      </body>
    </body>""")
        act_chunks.append(f"""
    <position name="f_{fname}_abd_act" joint="f_{fname}_abd_jnt"
              kp="4.5" kv="0.25" ctrllimited="true" ctrlrange="-0.45 0.45"
              forcelimited="true" forcerange="-1.8 1.8"/>
    <position name="f_{fname}_mcp_act" joint="f_{fname}_mcp_jnt"
              kp="4.5" kv="0.25" ctrllimited="true" ctrlrange="-0.2 1.3"
              forcelimited="true" forcerange="-1.8 1.8"/>
    <position name="f_{fname}_pip_act" joint="f_{fname}_pip_jnt"
              kp="4.5" kv="0.25" ctrllimited="true" ctrlrange="0.0 1.4"
              forcelimited="true" forcerange="-1.8 1.8"/>
    <position name="f_{fname}_dip_act" joint="f_{fname}_dip_jnt"
              kp="4.5" kv="0.25" ctrllimited="true" ctrlrange="0.0 1.2"
              forcelimited="true" forcerange="-1.8 1.8"/>""")

    return f"""<mujoco model="dex_inhand_cube">
  <compiler angle="radian" autolimits="true"/>
  <default>
    <geom margin="0.0002" gap="0"/>
  </default>
  <option timestep="0.005" integrator="implicitfast" solver="Newton" cone="pyramidal">
    <flag nativeccd="disable"/>
  </option>
  <worldbody>
    <geom name="palm_geom" type="box" pos="0 0 0" size="0.048 0.048 0.012"
          friction="1.0 1.0 0.005" solref="0.018 1.0" contype="2" conaffinity="1"/>
{"".join(body_chunks)}
    <body name="cube" pos="0 0 0.042">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.028 0.028 0.028" mass="0.06"
            friction="1.2 1.2 0.005" solref="0.018 1.0" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
  <actuator>
{"".join(act_chunks)}
  </actuator>
</mujoco>
"""


def _resolve_mj_id(
    mj_model: mujoco.MjModel,
    obj_type: mujoco.mjtObj,
    count: int,
    short_name: str,
) -> tuple[int, str]:
    """Resolve an object ID & full name from ``mj_model`` across raw or Newton-prefixed names."""
    direct = int(mujoco.mj_name2id(mj_model, obj_type, short_name))
    if direct >= 0:
        return direct, short_name

    matches: list[tuple[int, str]] = []
    for idx in range(count):
        full = mujoco.mj_id2name(mj_model, obj_type, idx) or ""
        if (
            full == short_name
            or full.endswith("_" + short_name)
            or full.endswith("/" + short_name)
            or f"/{short_name}_" in full
        ):
            matches.append((idx, full))
    if len(matches) != 1:
        raise ValueError(
            f"Expected unique match for {short_name!r} ({obj_type}), got {matches}"
        )
    return matches[0]


class DexInHandCubeEnv(DiffMuJoCoBaseEnv):
    """16-DOF palm-up dexterous hand in-hand cube reorientation about world ``+Z``."""

    def __init__(
        self,
        num_envs: int,
        *,
        precision_mode: str = "fp32_refined",
        device: str | torch.device = "cuda:0",
        seed: int = 0,
    ) -> None:
        self._obs_action_override: torch.Tensor | None = None
        super().__init__(
            xml=build_dex_inhand_cube_xml(),
            num_envs=num_envs,
            dt=0.005,
            control_substeps=2,
            max_episode_steps=120,
            nconmax=32,
            njmax=128,
            precision_mode=precision_mode,
            device=device,
            seed=seed,
        )

        m = self.mj_model
        # Resolve cube body and freejoint addresses dynamically.
        self._cube_bid, _ = _resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_BODY, int(m.nbody), "cube"
        )
        cube_jid, _ = _resolve_mj_id(
            m, mujoco.mjtObj.mjOBJ_JOINT, int(m.njnt), "cube_free"
        )
        self._cube_qadr = int(m.jnt_qposadr[cube_jid])
        self._cube_dadr = int(m.jnt_dofadr[cube_jid])

        # Resolve all 16 finger joints and align with actuator order via actuator_trnid.
        joint_hold_by_jid: dict[int, float] = {}
        for fname in _FINGER_NAMES:
            for j_suffix, q_nom in zip(_JOINT_SUFFIXES, _Q_HOLD_PER_FINGER):
                jid, _ = _resolve_mj_id(
                    m,
                    mujoco.mjtObj.mjOBJ_JOINT,
                    int(m.njnt),
                    f"f_{fname}_{j_suffix}_jnt",
                )
                joint_hold_by_jid[jid] = q_nom

        if self.nu != 16:
            raise ValueError(f"Expected 16 hand actuators, got nu={self.nu}")

        hand_jids: list[int] = []
        hand_qadr: list[int] = []
        hand_dadr: list[int] = []
        q_hold_vals: list[float] = []
        jnt_low_vals: list[float] = []
        jnt_high_vals: list[float] = []
        ctrl_low_vals: list[float] = []
        ctrl_high_vals: list[float] = []

        for act_idx in range(self.nu):
            jid = int(m.actuator_trnid[act_idx, 0])
            if jid not in joint_hold_by_jid:
                raise ValueError(
                    f"Actuator {act_idx} targets unexpected joint id {jid}"
                )
            hand_jids.append(jid)
            hand_qadr.append(int(m.jnt_qposadr[jid]))
            hand_dadr.append(int(m.jnt_dofadr[jid]))
            q_hold_vals.append(joint_hold_by_jid[jid])
            jnt_low_vals.append(float(m.jnt_range[jid, 0]))
            jnt_high_vals.append(float(m.jnt_range[jid, 1]))
            ctrl_low_vals.append(float(m.actuator_ctrlrange[act_idx, 0]))
            ctrl_high_vals.append(float(m.actuator_ctrlrange[act_idx, 1]))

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

        # Resolve fingertip geom names for differentiable BatchedMuJoCoFK queries.
        self._tip_geom_names: tuple[str, ...] = tuple(
            _resolve_mj_id(
                m, mujoco.mjtObj.mjOBJ_GEOM, int(m.ngeom), f"f_{fname}_tip_geom"
            )[1]
            for fname in _FINGER_NAMES
        )
        self._palm_target = torch.tensor(
            _PALM_TARGET, dtype=torch.float32, device=self.device
        )

    @property
    def obs_dim(self) -> int:
        # 16 q_hand_rel + 16 qd_hand*0.1 + 3 cube_pos_rel + 6 cube_rot6d
        # + 3 cube_v_lin + 3 cube_v_ang + 12 tip_rel_cube + 16 prev_action = 75
        return 75

    @property
    def action_dim(self) -> int:
        return 16

    def _sample_initial_state(
        self, count: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        state = torch.zeros(
            (count, self.nq + self.nv), dtype=torch.float32, device=self.device
        )

        # Finger joint angles around nominal cradle pose q_hold + small noise.
        noise = 0.03 * (
            2.0
            * torch.rand(
                (count, 16),
                dtype=torch.float32,
                device=self.device,
                generator=generator,
            )
            - 1.0
        )
        q_hand = torch.clamp(
            self._q_hold.unsqueeze(0) + noise, self._jnt_low, self._jnt_high
        )
        state[:, self._hand_qadr] = q_hand

        # Cube placed stably on palm with uniform random yaw in [-pi, pi].
        cq = self._cube_qadr
        state[:, cq : cq + 3] = self._palm_target.unsqueeze(0)
        yaw = (
            2.0
            * math.pi
            * torch.rand(
                (count,),
                dtype=torch.float32,
                device=self.device,
                generator=generator,
            )
            - math.pi
        )
        state[:, cq + 3] = torch.cos(0.5 * yaw)
        state[:, cq + 6] = torch.sin(0.5 * yaw)
        return state

    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        target = self._q_hold.unsqueeze(0) + 0.45 * action
        return torch.clamp(target, self._ctrl_low, self._ctrl_high)

    def _reset_task_buffers(self, reset_mask: torch.Tensor | None) -> None:
        if reset_mask is not None:
            # Used by base_env.step() right before computing fresh_obs for auto-reset envs.
            self._obs_action_override = torch.zeros(
                (self.num_envs, self.action_dim),
                dtype=torch.float32,
                device=self.device,
            )

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        # Ensure pre_reset_obs sees the action just executed (matching detach_state
        # and checkpoint restore) while _compute_reward_and_done still receives
        # the previous step's action via self._prev_action.
        self._obs_action_override = action.to(device=self.device, dtype=torch.float32)
        try:
            return super().step(action)
        finally:
            self._obs_action_override = None

    def _cube_world_omega(
        self, phys_state: torch.Tensor, xmat: torch.Tensor
    ) -> torch.Tensor:
        """Convert MuJoCo freejoint body-frame angular velocity to world frame."""
        cd = self._cube_dadr
        omega_local = phys_state[:, self.nq + cd + 3 : self.nq + cd + 6]
        cube_mat = xmat[:, self._cube_bid]
        return torch.einsum("bij,bj->bi", cube_mat, omega_local)

    def _tip_world_positions(
        self, xpos: torch.Tensor, xmat: torch.Tensor
    ) -> torch.Tensor:
        """Return differentiable `(B, 4, 3)` world positions of the 4 fingertips."""
        return torch.stack(
            [
                self.fk.geom_world_pos(xpos, xmat, gname)
                for gname in self._tip_geom_names
            ],
            dim=1,
        )

    def _compute_obs(
        self,
        phys_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        con_out: torch.Tensor,
    ) -> torch.Tensor:
        del con_out
        B = phys_state.shape[0]
        q_hand = phys_state[:, self._hand_qadr] - self._q_hold.unsqueeze(0)
        qd_hand = 0.1 * phys_state[:, self.nq + self._hand_dadr]

        cube_pos = xpos[:, self._cube_bid]
        cube_pos_rel = cube_pos - self._palm_target.unsqueeze(0)
        cube_mat = xmat[:, self._cube_bid]
        cube_rot6d = cube_mat[:, :, :2].reshape(B, 6)

        cd = self._cube_dadr
        cube_v_lin = phys_state[:, self.nq + cd : self.nq + cd + 3]
        cube_v_ang = self._cube_world_omega(phys_state, xmat)

        tip_pos = self._tip_world_positions(xpos, xmat)
        tip_rel = (tip_pos - cube_pos.unsqueeze(1)).reshape(B, 12)

        prev_act = (
            self._obs_action_override
            if self._obs_action_override is not None
            else self._prev_action
        )
        return torch.cat(
            (
                q_hand,
                qd_hand,
                cube_pos_rel,
                cube_rot6d,
                cube_v_lin,
                cube_v_ang,
                tip_rel,
                prev_act,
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
        del prev_state, con_out, step_count
        cube_pos = xpos[:, self._cube_bid]
        cube_omega = self._cube_world_omega(next_state, xmat)
        omega_x = cube_omega[:, 0]
        omega_y = cube_omega[:, 1]
        omega_z = cube_omega[:, 2]

        tip_pos = self._tip_world_positions(xpos, xmat)
        tip_rel = tip_pos - cube_pos.unsqueeze(1)
        tip_dists = torch.sqrt((tip_rel * tip_rel).sum(dim=-1) + 1e-8)

        pos_err = cube_pos - self._palm_target.unsqueeze(0)

        # Smooth differentiable Dex-Supermimic / wuji_inhand continuous Z-spin reward.
        r_spin = 2.0 * torch.tanh(omega_z / 2.0) + 0.4 * omega_z.clamp(-2.0, 3.0)
        r_tilt = -0.12 * (omega_x * omega_x + omega_y * omega_y)
        r_pos = -25.0 * (pos_err * pos_err).sum(dim=-1)
        r_tip = -3.0 * ((tip_dists - 0.036) ** 2).mean(dim=-1)
        r_act = -0.04 * ((action - prev_action) ** 2).mean(dim=-1) - 0.01 * (
            action * action
        ).mean(dim=-1)
        reward = r_spin + r_tilt + r_pos + r_tip + r_act + 0.5

        cube_xy = cube_pos[:, :2]
        cube_z = cube_pos[:, 2]
        terminated = (cube_z < 0.015) | ((cube_xy * cube_xy).sum(dim=-1) > 0.065**2)
        truncated = torch.zeros_like(terminated)

        metrics = {
            "omega_z": omega_z.detach(),
            "cube_dist": torch.linalg.vector_norm(pos_err, dim=-1).detach(),
            "success": ((omega_z > 0.8) & (~terminated)).detach(),
        }
        return reward, terminated, truncated, metrics


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> DexInHandCubeEnv:
    """Factory function for the S2 dexterous in-hand cube reorientation task."""
    return DexInHandCubeEnv(
        num_envs=num_envs,
        precision_mode=precision_mode,
        device="cuda:0",
        seed=seed,
    )


TASK_SPEC: dict[str, Any] = {
    "name": "s2_dex_inhand_cube",
    "num_envs": 256,
    "eval_envs": 64,
    "total_steps": 300_000,
    "eval_interval_steps": 25_000,
    "horizon": 16,
    "actor_lr": 2e-3,
    "critic_lr": 5e-3,
    "ppo_lr": 3e-4,
}
