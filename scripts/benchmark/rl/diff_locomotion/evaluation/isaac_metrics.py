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
"""Physical reference metrics for native Isaac Lab policies."""

from __future__ import annotations

from typing import Any

from ..envs.isaac import stratify_rough_terrain

__all__ = ["evaluate_isaac_policy"]


def evaluate_isaac_policy(
    vec_env: Any,
    policy: Any,
    *,
    num_scenes: int,
    horizon: int,
    eval_seed: int,
    foot_regex: str,
    vel_yaw_th: float,
    yaw_frame: bool,
    world_w: bool,
    is_rough: bool,
) -> dict[str, float]:
    """Evaluate one native policy against the physical tracking thresholds.

    Args:
        vec_env: RSL-RL environment wrapper.
        policy: Native policy for inference.
        num_scenes: Evaluation batch size.
        horizon: Original episode length in control steps.
        eval_seed: Scenario seed.
        foot_regex: Pattern for resolving foot bodies.
        vel_yaw_th: Yaw-rate threshold in radians per second.
        yaw_frame: Express planar velocity in the yaw frame.
        world_w: Compare yaw rates in the world frame.
        is_rough: Stratify the initial terrain levels.

    Returns:
        Aggregated scenario and tracking metrics.
    """
    import torch

    raw_env = vec_env.unwrapped
    device = raw_env.device
    robot = raw_env.scene["robot"]
    contact_sensor = raw_env.scene.sensors.get("contact_forces", None)
    step_dt = float(raw_env.step_dt)
    H = int(horizon)
    N = min(int(num_scenes), int(raw_env.num_envs))

    foot_body_ids, _ = robot.find_bodies(foot_regex)
    foot_body_ids_t = torch.tensor(foot_body_ids, dtype=torch.long, device=device)
    if contact_sensor is not None:
        c_foot_ids, _ = contact_sensor.find_bodies(foot_regex)
        c_foot_ids_t = torch.tensor(c_foot_ids, dtype=torch.long, device=device)
    else:
        c_foot_ids_t = None

    # Re-seed deterministically and stratify rough terrain across ALL rows x ALL cols
    torch.manual_seed(int(eval_seed))
    torch.cuda.manual_seed_all(int(eval_seed))
    strat = stratify_rough_terrain(raw_env, N) if is_rough else None
    raw_env.reset(seed=int(eval_seed))
    if strat is not None:
        # Ensure stratified levels/types remained intact across reset
        t_levels, n_rows, _n_cols = strat
    else:
        t_levels, n_rows = None, 0

    obs = vec_env.get_observations()
    alive = torch.ones(N, dtype=torch.bool, device=device)
    survived = torch.ones(N, dtype=torch.bool, device=device)
    surv_steps = torch.zeros(N, dtype=torch.float32, device=device)
    vel_steps = torch.zeros(N, dtype=torch.float32, device=device)
    ep_ret = torch.zeros(N, dtype=torch.float32, device=device)
    sum_xy = torch.zeros(N, dtype=torch.float32, device=device)
    sum_yaw = torch.zeros(N, dtype=torch.float32, device=device)
    sum_slip = torch.zeros(N, dtype=torch.float32, device=device)
    sum_work = torch.zeros(N, dtype=torch.float32, device=device)
    sum_dist = torch.zeros(N, dtype=torch.float32, device=device)
    sum_stumble = torch.zeros(N, dtype=torch.float32, device=device)

    def _safe_add(
        acc: torch.Tensor, val: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        clean = torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)
        return acc + torch.where(mask, clean, torch.zeros_like(clean))

    with torch.no_grad():
        for step_i in range(H):
            # Capture active command BEFORE vec_env.step() mutates/resets commands
            cmd_pre = raw_env.command_manager.get_command("base_velocity")[:N].clone()
            actions = policy(obs)
            obs, rewards, dones, extras = vec_env.step(actions)
            r_sub = rewards[:N].to(torch.float32)

            # Exact termination check from termination_manager (never dropped on simultaneous timeout)
            if hasattr(raw_env, "termination_manager") and hasattr(
                raw_env.termination_manager, "terminated"
            ):
                term_sub = raw_env.termination_manager.terminated[:N].bool()
            elif hasattr(raw_env, "reset_terminated"):
                term_sub = raw_env.reset_terminated[:N].bool()
            else:
                timeouts = extras.get("time_outs", None)
                to_sub = (
                    timeouts[:N].bool()
                    if timeouts is not None
                    else torch.zeros(N, dtype=torch.bool, device=device)
                )
                term_sub = dones[:N].bool() & (~to_sub)

            d_sub = dones[:N].bool() | term_sub
            # Because episode_length_s >= 100s during clean eval, surviving envs NEVER auto-reset
            # inside 0..H-1, so (alive & ~term_sub) frames are 100% true pre-reset states!
            state_valid = alive & (~term_sub)

            if yaw_frame:
                from isaaclab.utils.math import quat_apply_inverse, yaw_quat

                q_w = robot.data.root_quat_w
                q_w_t = (q_w.torch if hasattr(q_w, "torch") else q_w)[:N]
                v_w = robot.data.root_lin_vel_w
                v_w_t = (v_w.torch if hasattr(v_w, "torch") else v_w)[:N, :3]
                v_xy = quat_apply_inverse(yaw_quat(q_w_t), v_w_t)[:, :2]
            else:
                v_b = robot.data.root_lin_vel_b
                v_xy = (v_b.torch if hasattr(v_b, "torch") else v_b)[:N, :2]

            w_src = robot.data.root_ang_vel_w if world_w else robot.data.root_ang_vel_b
            w_z = (w_src.torch if hasattr(w_src, "torch") else w_src)[:N, 2]
            err_xy = torch.linalg.norm(cmd_pre[:, :2] - v_xy, dim=-1)
            err_yaw = torch.abs(cmd_pre[:, 2] - w_z)

            b_vel_w = robot.data.body_lin_vel_w
            b_vel_t = b_vel_w.torch if hasattr(b_vel_w, "torch") else b_vel_w
            f_vel_xy = torch.linalg.norm(b_vel_t[:N, foot_body_ids_t, :2], dim=-1)
            if contact_sensor is not None and c_foot_ids_t is not None:
                nf_src = contact_sensor.data.net_forces_w
                nf_t = nf_src.torch if hasattr(nf_src, "torch") else nf_src
                net_f = nf_t[:N, c_foot_ids_t, :]
                fn_mag = torch.linalg.norm(net_f, dim=-1)
                in_con = (fn_mag > 1.0).float()
                f_xy_mag = torch.linalg.norm(net_f[:, :, :2], dim=-1)
                f_z_mag = torch.abs(net_f[:, :, 2])
                stumble = (
                    ((in_con > 0.5) & (f_xy_mag > 1.0) & (f_xy_mag > 4.0 * f_z_mag))
                    .any(dim=-1)
                    .float()
                )
            else:
                in_con = torch.ones_like(f_vel_xy)
                stumble = torch.zeros(N, dtype=torch.float32, device=device)

            con_cnt = in_con.sum(dim=-1).clamp_min(1.0)
            slip = (f_vel_xy * in_con).sum(dim=-1) / con_cnt

            tau_src = getattr(robot.data, "applied_torque", None)
            if tau_src is None:
                tau_src = getattr(robot.data, "computed_torque", None)
            jv_src = robot.data.joint_vel
            jv_t = (jv_src.torch if hasattr(jv_src, "torch") else jv_src)[:N]
            tau_t = (
                (tau_src.torch if hasattr(tau_src, "torch") else tau_src)[:N]
                if tau_src is not None
                else torch.zeros_like(jv_t)
            )
            mech_p = torch.sum(torch.abs(tau_t * jv_t), dim=-1)
            rv_w = robot.data.root_lin_vel_w
            rv_w_t = (rv_w.torch if hasattr(rv_w, "torch") else rv_w)[:N, :2]
            step_dist = torch.linalg.norm(rv_w_t, dim=-1) * step_dt

            ep_ret = _safe_add(ep_ret, r_sub, alive)
            surv_steps = surv_steps + alive.float()
            vel_steps = vel_steps + state_valid.float()
            sum_xy = _safe_add(sum_xy, err_xy, state_valid)
            sum_yaw = _safe_add(sum_yaw, err_yaw, state_valid)
            sum_slip = _safe_add(sum_slip, slip, state_valid)
            sum_work = _safe_add(sum_work, mech_p * step_dt, state_valid)
            sum_dist = _safe_add(sum_dist, step_dist, state_valid)
            sum_stumble = _safe_add(sum_stumble, stumble, state_valid)

            fell_now = alive & term_sub
            survived = survived & (~fell_now)
            alive = alive & (~d_sub)
            if (step_i + 1) % 25 == 0 and not bool(alive.any()):
                break

    denom = vel_steps.clamp_min(1.0)
    m_xy = (sum_xy / denom).cpu()
    m_yaw = (sum_yaw / denom).cpu()
    m_slip = (sum_slip / denom).cpu()
    m_stumble = (sum_stumble / denom).cpu()
    ret_c = ep_ret.cpu()
    surv_c = survived.cpu()
    steps_c = surv_steps.cpu()
    work_c = sum_work.cpu()
    dist_c = sum_dist.cpu()

    full_ep = steps_c >= float(H)
    primary_succ = surv_c & full_ep & (m_xy < 0.5) & (m_yaw < float(vel_yaw_th))
    strict_succ = surv_c & full_ep & (m_xy < 0.25) & (m_yaw < 0.25)
    moving = dist_c > 0.5
    moving_frac = float(moving.float().mean().item())
    if bool(moving.any()):
        jpm = float((work_c[moving] / dist_c[moving]).mean().item())
    else:
        jpm = float((work_c.sum() / dist_c.sum().clamp_min(1e-3)).item())

    out: dict[str, float] = {
        "eval_scenes": float(N),
        "eval_return": float(ret_c.mean().item()),
        "eval_return_std": float(ret_c.std().item()),
        "eval_isaac_raw_return": float(ret_c.mean().item()),
        "eval_isaac_raw_return_std": float(ret_c.std().item()),
        "eval_success": float(primary_succ.float().mean().item()),
        "eval_strict_success": float(strict_succ.float().mean().item()),
        "eval_survival_rate": float((surv_c & full_ep).float().mean().item()),
        "eval_survival_time_s": float((steps_c * step_dt).mean().item()),
        "eval_error_vel_xy": float(m_xy.mean().item()),
        "eval_error_vel_xy_p90": float(torch.quantile(m_xy, 0.90).item()),
        "eval_error_vel_yaw": float(m_yaw.mean().item()),
        "eval_error_vel_yaw_p90": float(torch.quantile(m_yaw, 0.90).item()),
        "eval_foot_slip_mps": float(m_slip.mean().item()),
        "eval_mech_work_jpm": jpm,
        "eval_moving_scene_frac": moving_frac,
        "eval_mean_dist_m": float(dist_c.mean().item()),
    }
    if is_rough:
        out["eval_stumbling_rate"] = float(m_stumble.mean().item())
        if t_levels is not None and n_rows > 0:
            tl_cpu = t_levels.cpu()
            max_lvl_any = -1
            max_lvl_contig = -1
            contig_open = True
            lvl_succs: list[float] = []
            for lvl in range(n_rows):
                m = tl_cpu == lvl
                if bool(m.any()):
                    s_l = float(primary_succ[m].float().mean().item())
                    out[f"eval_level_{lvl}_success"] = s_l
                    lvl_succs.append(s_l)
                    if s_l >= 0.80:
                        max_lvl_any = lvl
                        if contig_open:
                            max_lvl_contig = lvl
                    else:
                        contig_open = False
            out["eval_max_terrain_level"] = float(max_lvl_contig)
            out["eval_max_terrain_level_contiguous"] = float(max_lvl_contig)
            out["eval_max_terrain_level_any"] = float(max_lvl_any)
            out["eval_avg_level_success"] = float(
                sum(lvl_succs) / max(1, len(lvl_succs))
            )
    return out
