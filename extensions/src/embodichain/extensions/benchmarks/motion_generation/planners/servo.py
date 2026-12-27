# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Second-order kinodynamically bounded analytical-Jacobian DLS / Joint-PD reactive baseline."""

from __future__ import annotations

from typing import Any

import torch

from ..contracts import (
    MotionCase,
    MotionLimitSpec,
    OnlineStepCommand,
    OnlineTarget,
)
from ..robots import quat_to_rotmat
from .base import OnlineController

__all__ = ["DlsServoOnlineController"]


def _rotvec_error(
    current_quat: torch.Tensor, target_quat: torch.Tensor
) -> torch.Tensor:
    """World-frame 3D rotation error vector ``(B, 3)`` from ``current`` to ``target``."""
    r_cur = quat_to_rotmat(current_quat)
    r_tgt = quat_to_rotmat(target_quat)
    r_err = torch.matmul(r_tgt, r_cur.transpose(-1, -2))
    trace = r_err[:, 0, 0] + r_err[:, 1, 1] + r_err[:, 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_theta)
    sin_theta = torch.sin(theta).clamp_min(1e-6)
    skew_vec = torch.stack(
        (
            r_err[:, 2, 1] - r_err[:, 1, 2],
            r_err[:, 0, 2] - r_err[:, 2, 0],
            r_err[:, 1, 0] - r_err[:, 0, 1],
        ),
        dim=-1,
    )
    scale = torch.where(
        theta > 1e-4,
        0.5 * theta / sin_theta,
        torch.full_like(theta, 0.5),
    )
    return skew_vec * scale.unsqueeze(-1)


def _max_safe_speed(
    dist: torch.Tensor, approach_v: torch.Tensor, a_max: torch.Tensor, dt: float
) -> torch.Tensor:
    room = (dist - 0.5 * dt * approach_v).clamp_min(0.0)
    denom = (a_max * (dt * dt)).clamp_min(1e-12)
    steps_k = ((torch.sqrt(1.0 + 8.0 * room / denom) - 1.0) * 0.5).floor()
    return room / ((steps_k + 1.0) * dt) + 0.5 * steps_k * a_max * dt


def _safe_braking_velocity_bounds(
    q: torch.Tensor,
    dq: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    v_lim: torch.Tensor,
    a_lim: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact discrete second-order braking box matching NMG kinodynamics."""
    v_eff = v_lim * 0.9995
    a_eff = a_lim * 0.994
    v_high = torch.minimum(
        torch.minimum(dq + a_eff * dt, torch.maximum(v_eff, dq - a_eff * dt)),
        _max_safe_speed(upper - q, dq, a_eff, dt),
    )
    v_low = torch.maximum(
        torch.maximum(dq - a_eff * dt, torch.minimum(-v_eff, dq + a_eff * dt)),
        -_max_safe_speed(q - lower, -dq, a_eff, dt),
    )
    fallback = torch.where(dq > 0, v_low, v_high)
    crossed = v_low > v_high
    v_low = torch.where(crossed, fallback, v_low)
    v_high = torch.where(crossed, fallback, v_high)
    return v_low, v_high


class DlsServoOnlineController(OnlineController):
    """Analytical-Jacobian damped-least-squares + second-order braking-box reactive controller."""

    def reset(self, case: MotionCase) -> dict[str, Any]:
        dev = self.context.device
        any_cart = any(m != "joint" for m in case.goal_modalities)
        return {
            "steps": 0,
            "any_cart": any_cart,
            "limits_key": (case.limits.velocity_rad_s, case.limits.acceleration_rad_s2),
            "v_lim": torch.tensor(
                case.limits.velocity_rad_s, dtype=torch.float32, device=dev
            ),
            "a_lim": torch.tensor(
                case.limits.acceleration_rad_s2, dtype=torch.float32, device=dev
            ),
            "eye6": torch.eye(6, dtype=torch.float32, device=dev).unsqueeze(0),
            "eye_dof": torch.eye(case.dof, dtype=torch.float32, device=dev).unsqueeze(
                0
            ),
        }

    def step(
        self,
        q: torch.Tensor,
        dq: torch.Tensor,
        tcp_pos: torch.Tensor,
        tcp_quat: torch.Tensor,
        target: OnlineTarget,
        limits: MotionLimitSpec,
        state: Any,
    ) -> tuple[OnlineStepCommand, Any]:
        dev = self.context.device
        kin = self.context.kinematics
        dt = float(self.context.control_dt_s)
        kp_joint = float(self.spec.params.get("kp_joint", 4.0))
        kp_pos = float(self.spec.params.get("kp_pos", 4.5))
        kp_rot = float(self.spec.params.get("kp_rot", 3.5))
        damping = float(self.spec.params.get("damping", 0.05))

        b = q.shape[0]
        l_key = (limits.velocity_rad_s, limits.acceleration_rad_s2)
        if isinstance(state, dict) and state.get("limits_key") == l_key:
            v_lim = state["v_lim"]
            a_lim = state["a_lim"]
            eye6 = state["eye6"]
            eye_dof = state["eye_dof"]
            any_cart = bool(state.get("any_cart", True))
        else:
            v_lim = torch.tensor(limits.velocity_rad_s, dtype=torch.float32, device=dev)
            a_lim = torch.tensor(
                limits.acceleration_rad_s2, dtype=torch.float32, device=dev
            )
            eye6 = torch.eye(6, dtype=torch.float32, device=dev).unsqueeze(0)
            eye_dof = torch.eye(q.shape[1], dtype=torch.float32, device=dev).unsqueeze(
                0
            )
            any_cart = True

        # Unreachable geometric pre-check on position- or joint-constrained rows
        pos_tol = float(self.context.tolerances.position_m)
        joint_tol = float(self.context.tolerances.joint_rad)
        pos_norm = torch.linalg.vector_norm(
            torch.nan_to_num(target.target_position, nan=0.0), dim=-1
        )
        cart_unreach = (
            target.valid
            & target.modality_position_required
            & (
                (~torch.isfinite(target.target_position).all(dim=-1))
                | (pos_norm > self.context.robot.reach_radius_bound_m + pos_tol + 1e-4)
            )
        )
        safe_q_check = torch.nan_to_num(target.target_qpos, nan=0.0)
        joint_unreach = (
            target.valid
            & target.modality_joint_required
            & (
                (~torch.isfinite(target.target_qpos))
                | (safe_q_check < kin.lower.unsqueeze(0) - joint_tol)
                | (safe_q_check > kin.upper.unsqueeze(0) + joint_tol)
            ).any(dim=-1)
        )
        unreachable = cart_unreach | joint_unreach
        active = target.valid & (~unreachable)

        # Desired joint velocity for joint-modality rows
        q_tgt = torch.nan_to_num(target.target_qpos, nan=0.0)
        q_err = q_tgt - q
        v_joint_des = kp_joint * q_err
        v_joint_brake = torch.sqrt(
            (2.0 * 0.8 * a_lim.unsqueeze(0) * q_err.abs()).clamp_min(0.0)
        )
        v_joint_des = torch.sign(v_joint_des) * torch.minimum(
            v_joint_des.abs(), v_joint_brake
        )

        # Analytical geometric spatial Jacobian for Cartesian rows (zero FD loops, zero CUDA sync)
        if any_cart:
            _, j_full = kin.spatial_jacobian(q)
            p_err = target.target_position - tcp_pos
            r_err = _rotvec_error(tcp_quat, target.target_quaternion)
            v_task = torch.cat(
                (
                    torch.where(
                        target.modality_position_required.unsqueeze(-1),
                        kp_pos * p_err,
                        torch.zeros_like(p_err),
                    ),
                    torch.where(
                        target.modality_orientation_required.unsqueeze(-1),
                        kp_rot * r_err,
                        torch.zeros_like(r_err),
                    ),
                ),
                dim=-1,
            )  # (B, 6)
            mask6 = torch.cat(
                (
                    target.modality_position_required.unsqueeze(-1).expand(b, 3),
                    target.modality_orientation_required.unsqueeze(-1).expand(b, 3),
                ),
                dim=-1,
            ).to(torch.float32)
            j_masked = j_full * mask6.unsqueeze(-1)
            jjt = torch.matmul(j_masked, j_masked.transpose(1, 2))
            reg = (damping * damping) * eye6
            v_cart_des = torch.matmul(
                j_masked.transpose(1, 2),
                torch.linalg.solve(jjt + reg, v_task.unsqueeze(-1)),
            ).squeeze(-1)

            # Task-error-gated nullspace joint centering (fades to 0 at arrival so arm rests cleanly)
            q_mid = 0.5 * (kin.lower + kin.upper)
            j_pinv_j = torch.matmul(
                j_masked.transpose(1, 2),
                torch.linalg.solve(jjt + reg, j_masked),
            )
            null_proj = eye_dof - j_pinv_j
            task_activity = (
                torch.linalg.vector_norm(v_task, dim=-1, keepdim=True) / 0.15
            ).clamp(0.0, 1.0)
            v_null = torch.matmul(
                null_proj, (q_mid.unsqueeze(0) - q).unsqueeze(-1)
            ).squeeze(-1)
            v_cart_des = v_cart_des + (0.3 * task_activity) * v_null
        else:
            v_cart_des = torch.zeros_like(q)

        v_des = torch.where(
            target.modality_joint_required.unsqueeze(-1), v_joint_des, v_cart_des
        )
        v_des = torch.where(active.unsqueeze(-1), v_des, torch.zeros_like(v_des))

        lo, hi = _safe_braking_velocity_bounds(
            q,
            dq,
            kin.lower.unsqueeze(0),
            kin.upper.unsqueeze(0),
            v_lim.unsqueeze(0),
            a_lim.unsqueeze(0),
            dt,
        )
        v_next = v_des.clamp(lo, hi)
        q_next = q + 0.5 * dt * (dq + v_next)
        next_state = (
            {**state, "steps": int(state.get("steps", 0)) + 1}
            if isinstance(state, dict)
            else {"steps": 1}
        )
        return (
            OnlineStepCommand(
                position=q_next,
                velocity=v_next,
                kinodynamically_feasible=torch.ones((b,), dtype=torch.bool, device=dev),
                unreachable=unreachable,
            ),
            next_state,
        )
