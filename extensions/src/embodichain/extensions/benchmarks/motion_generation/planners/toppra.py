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

"""Zero-simulator Masked-IK + TOPPRA classical offline baseline for all 5+ robots."""

from __future__ import annotations

import time

import torch

from embodichain.compute.kinematics._masked_ik import _solve_masked_ik
from embodichain.compute.trajectory.toppra import (
    retime_joint_paths,
    retime_joint_paths_at_arrivals,
)

from ..contracts import MotionCase, OfflinePlanOutput
from ..robots import quat_to_rotmat
from .base import OfflinePlanner

__all__ = ["ToppraOfflinePlanner"]


class ToppraOfflinePlanner(OfflinePlanner):
    """Sequential masked DLS IK + joint interpolation + differentiable Warp TOPPRA."""

    def plan(self, case: MotionCase) -> OfflinePlanOutput:
        dev = self.context.device
        kin = self.context.kinematics
        c = case.to(device=dev, dtype=torch.float32)

        sample_dt = float(self.spec.params.get("sample_dt", 0.01))
        interp_steps = max(2, int(self.spec.params.get("interp_steps_per_segment", 8)))
        ik_iters = int(self.spec.params.get("ik_iterations", 96))
        ik_restarts = int(self.spec.params.get("ik_restarts", 6))
        pos_tol = float(
            self.spec.params.get(
                "position_tolerance_m", min(0.005, c.tolerances.position_m * 0.5)
            )
        )
        rot_tol = float(
            self.spec.params.get(
                "rotation_tolerance_rad", min(0.05, c.tolerances.orientation_rad * 0.5)
            )
        )

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        lower = kin.lower
        upper = kin.upper
        current = c.start_qpos.clone()
        alive = torch.ones((c.batch_size,), dtype=torch.bool, device=dev)
        waypoint_qs: list[torch.Tensor] = [current.clone()]

        def _batched_fk_mat(q_bnd: torch.Tensor) -> torch.Tensor:
            return kin.forward_tcp_matrix(q_bnd)

        for k, mod in enumerate(c.goal_modalities):
            if mod == "joint":
                gq = c.goal_qpos[:, k]
                ok = torch.isfinite(gq).all(dim=-1) & (
                    (gq >= lower - 1e-5) & (gq <= upper + 1e-5)
                ).all(dim=-1)
                solved = torch.where(ok.unsqueeze(-1), gq, current)
            else:
                target_mat = (
                    torch.eye(4, dtype=torch.float32, device=dev)
                    .unsqueeze(0)
                    .expand(c.batch_size, 4, 4)
                    .clone()
                )
                target_mat[:, :3, 3] = c.goal_position[:, k]
                target_mat[:, :3, :3] = quat_to_rotmat(c.goal_quaternion[:, k])
                ok, solved = _solve_masked_ik(
                    target_mat,
                    current,
                    lower,
                    upper,
                    _batched_fk_mat,
                    mod,
                    iterations=ik_iters,
                    restarts=ik_restarts,
                    position_tolerance=pos_tol,
                    rotation_tolerance=rot_tol,
                )
            alive &= ok
            current = torch.where(alive.unsqueeze(-1), solved, current)
            waypoint_qs.append(current.clone())

        ok_indices = alive.nonzero(as_tuple=False).squeeze(-1)
        if ok_indices.numel() == 0:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            wall_ms = (time.perf_counter() - t0) * 1e3
            hold_pos = c.start_qpos.unsqueeze(1)
            return OfflinePlanOutput(
                positions=hold_pos,
                velocities=torch.zeros_like(hold_pos),
                time_deltas=torch.zeros(
                    (c.batch_size, 1), dtype=torch.float32, device=dev
                ),
                valid_steps=torch.ones((c.batch_size,), dtype=torch.int64, device=dev),
                reported_success=torch.zeros(
                    (c.batch_size,), dtype=torch.bool, device=dev
                ),
                plan_wall_time_ms=wall_ms,
                timing_is_solved=True,
            )

        # Build piecewise-linear joint knot array (B_ok, 1 + K * interp_steps, D)
        segments: list[torch.Tensor] = [
            waypoint_qs[0].index_select(0, ok_indices).unsqueeze(1)
        ]
        visit_knots: list[int] = []
        knot_cursor = 0
        alphas = torch.linspace(
            0.0, 1.0, interp_steps + 1, dtype=torch.float32, device=dev
        )[1:].view(1, interp_steps, 1)
        for k in range(c.num_goals):
            q0 = waypoint_qs[k].index_select(0, ok_indices).unsqueeze(1)
            q1 = waypoint_qs[k + 1].index_select(0, ok_indices).unsqueeze(1)
            seg = q0 + alphas * (q1 - q0)
            segments.append(seg)
            knot_cursor += interp_steps
            if c.goal_stop_required[k]:
                visit_knots.append(knot_cursor)

        dense_path = torch.cat(segments, dim=1)
        v_lim = torch.tensor(c.limits.velocity_rad_s, dtype=torch.float32, device=dev)
        a_lim = torch.tensor(
            c.limits.acceleration_rad_s2, dtype=torch.float32, device=dev
        )

        if visit_knots:
            arrivals = (
                torch.tensor(visit_knots, dtype=torch.int64, device=dev)
                .unsqueeze(0)
                .expand(ok_indices.numel(), len(visit_knots))
                .contiguous()
            )
            q_rt, qd_rt, qdd_rt, dt_rt, top_ok, len_rt, _ = (
                retime_joint_paths_at_arrivals(
                    dense_path,
                    v_lim,
                    a_lim,
                    arrivals,
                    sample_dt=sample_dt,
                    output_dtype=torch.float32,
                )
            )
        else:
            q_rt, qd_rt, qdd_rt, dt_rt, top_ok, len_rt = retime_joint_paths(
                dense_path,
                v_lim,
                a_lim,
                sample_dt=sample_dt,
                output_dtype=torch.float32,
            )

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall_ms = (time.perf_counter() - t0) * 1e3

        m_max = max(int(q_rt.shape[1]), 1)
        out_pos = c.start_qpos.unsqueeze(1).expand(c.batch_size, m_max, c.dof).clone()
        out_vel = torch.zeros_like(out_pos)
        out_acc = torch.zeros_like(out_pos)
        out_dt = torch.zeros((c.batch_size, m_max), dtype=torch.float32, device=dev)
        out_len = torch.ones((c.batch_size,), dtype=torch.int64, device=dev)
        out_ok = torch.zeros((c.batch_size,), dtype=torch.bool, device=dev)

        ok_rows = [int(v) for v in ok_indices.detach().cpu().tolist()]
        top_ok_list = [bool(v) for v in top_ok.detach().cpu().tolist()]
        len_rt_list = [int(v) for v in len_rt.detach().cpu().tolist()]
        for local_i, r in enumerate(ok_rows):
            ln = len_rt_list[local_i]
            if top_ok_list[local_i] and ln >= 1:
                out_pos[r, :ln] = q_rt[local_i, :ln]
                out_vel[r, :ln] = qd_rt[local_i, :ln]
                out_acc[r, :ln] = qdd_rt[local_i, :ln]
                out_dt[r, :ln] = dt_rt[local_i, :ln]
                out_len[r] = ln
                out_ok[r] = True

        return OfflinePlanOutput(
            positions=out_pos,
            velocities=out_vel,
            accelerations=out_acc,
            time_deltas=out_dt,
            valid_steps=out_len,
            reported_success=out_ok,
            plan_wall_time_ms=wall_ms,
            timing_is_solved=True,
        )
