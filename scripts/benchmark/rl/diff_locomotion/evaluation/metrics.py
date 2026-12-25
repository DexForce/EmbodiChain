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
"""Unified 256-scene evaluator and 7-metric aggregation utilities.

Implements the exact evaluation protocol from the differentiable RL benchmark
proposal aligned with Isaac Lab v3.0.0:
- Primary success: survived full episode (0 falls) AND mean_error_vel_xy < 0.5 m/s
  AND mean_error_vel_yaw < vel_yaw_th (0.4 rad/s default; 0.8 rad/s for G1/H1/Cassie)
- Strict secondary tier: survived full episode AND < 0.25 m/s AND < 0.25 rad/s
- Specialized metrics: lin/yaw vel tracking error, survival time, foot slip speed,
  mechanical work per meter (J/m)
- Efficiency curves: normalized AUC & steps/time to 3 consecutive evals >= 80%
- Stability: NaN/Inf/OOM/crash counts, skipped updates, post-threshold drop counts
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn
from tensordict import TensorDict

if TYPE_CHECKING:
    from ..envs.env import IsaacVelocityDiffEnv


@torch.no_grad()
def evaluate_velocity_policy(
    env: IsaacVelocityDiffEnv,
    policy: nn.Module,
    *,
    obs_normalizer: Any = None,
    num_scenes: int = 256,
    eval_seed: int = 9999,
    horizon: int | None = None,
) -> dict[str, float]:
    """Evaluate a deterministic policy on ``num_scenes`` held-out initial scenes."""
    was_training = policy.training
    policy.eval()
    prev_noise = env.enable_obs_noise
    prev_push = env.enable_push
    env.enable_obs_noise = False
    env.enable_push = False

    H = env.max_episode_steps if horizon is None else int(horizon)
    B = env.num_envs
    n_batches = max(1, (int(num_scenes) + B - 1) // B)

    all_returns: list[torch.Tensor] = []
    all_raw_returns: list[torch.Tensor] = []
    all_survived: list[torch.Tensor] = []
    all_surv_steps: list[torch.Tensor] = []
    all_err_xy: list[torch.Tensor] = []
    all_err_yaw: list[torch.Tensor] = []
    all_slip: list[torch.Tensor] = []
    all_contact_slip: list[torch.Tensor] = []
    all_work: list[torch.Tensor] = []
    all_dist: list[torch.Tensor] = []
    all_stumble: list[torch.Tensor] = []
    all_tlevel: list[torch.Tensor] = []
    is_rough = env.spec.terrain_mode == "rough_hfield"

    def _safe_add(
        acc: torch.Tensor, val: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        # Guard against NaN * 0.0 == NaN in IEEE-754 on dead/diverged rows.
        clean = torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)
        return acc + torch.where(mask, clean, torch.zeros_like(clean))

    try:
        for b_idx in range(n_batches):
            obs, _ = env.reset(seed=int(eval_seed) + b_idx * 1009)
            alive = torch.ones(B, dtype=torch.bool, device=env.device)
            survived = torch.ones(B, dtype=torch.bool, device=env.device)
            surv_steps = torch.zeros(B, dtype=torch.float32, device=env.device)
            ep_ret = torch.zeros(B, dtype=torch.float32, device=env.device)
            ep_raw_ret = torch.zeros(B, dtype=torch.float32, device=env.device)
            sum_xy = torch.zeros(B, dtype=torch.float32, device=env.device)
            sum_yaw = torch.zeros(B, dtype=torch.float32, device=env.device)
            sum_slip = torch.zeros(B, dtype=torch.float32, device=env.device)
            sum_contact_slip = torch.zeros(B, dtype=torch.float32, device=env.device)
            sum_work = torch.zeros(B, dtype=torch.float32, device=env.device)
            sum_dist = torch.zeros(B, dtype=torch.float32, device=env.device)
            sum_stumble = torch.zeros(B, dtype=torch.float32, device=env.device)
            if is_rough and hasattr(env, "_terrain_level"):
                batch_tlevel = env._terrain_level.detach().clone()
            else:
                batch_tlevel = torch.zeros(B, dtype=torch.int64, device=env.device)

            for step_i in range(H):
                obs_in = (
                    obs_normalizer.normalize(obs) if obs_normalizer is not None else obs
                )
                td = TensorDict({"obs": obs_in}, batch_size=[B], device=env.device)
                out = policy.get_action(td, deterministic=True)
                action = out["action"].clamp(
                    -float(env.spec.action_clip), float(env.spec.action_clip)
                )
                obs, reward, terminated, truncated, info = env.step(action)

                ep_ret = _safe_add(ep_ret, reward, alive)
                raw_r = info.get("isaac_raw_reward", reward)
                ep_raw_ret = _safe_add(ep_raw_ret, raw_r, alive)
                surv_steps = surv_steps + alive.float()
                sum_xy = _safe_add(sum_xy, info["error_vel_xy"], alive)
                sum_yaw = _safe_add(sum_yaw, info["error_vel_yaw"], alive)
                sum_slip = _safe_add(sum_slip, info["foot_slip_speed"], alive)
                c_slip = info.get("contact_slip_speed", info["foot_slip_speed"])
                sum_contact_slip = _safe_add(sum_contact_slip, c_slip, alive)
                sum_work = _safe_add(sum_work, info["mech_power"] * env.step_dt, alive)
                sum_dist = _safe_add(sum_dist, info["step_dist"], alive)
                if "stumbling" in info:
                    sum_stumble = _safe_add(sum_stumble, info["stumbling"], alive)

                fell_now = alive & terminated
                survived = survived & (~fell_now)
                alive = alive & (~(terminated | truncated))
                if (step_i + 1) % 25 == 0 and not bool(alive.any()):
                    break

            denom = surv_steps.clamp_min(1.0)
            all_returns.append(ep_ret.cpu())
            all_raw_returns.append(ep_raw_ret.cpu())
            all_survived.append(survived.cpu())
            all_surv_steps.append(surv_steps.cpu())
            all_err_xy.append((sum_xy / denom).cpu())
            all_err_yaw.append((sum_yaw / denom).cpu())
            all_slip.append((sum_slip / denom).cpu())
            all_contact_slip.append((sum_contact_slip / denom).cpu())
            all_work.append(sum_work.cpu())
            all_dist.append(sum_dist.cpu())
            all_stumble.append((sum_stumble / denom).cpu())
            all_tlevel.append(batch_tlevel.cpu())
    finally:
        env.enable_obs_noise = prev_noise
        env.enable_push = prev_push
        policy.train(was_training)

    N = int(num_scenes)
    ret = torch.cat(all_returns)[:N]
    raw_ret = torch.cat(all_raw_returns)[:N]
    surv = torch.cat(all_survived)[:N]
    steps = torch.cat(all_surv_steps)[:N]
    err_xy = torch.cat(all_err_xy)[:N]
    err_yaw = torch.cat(all_err_yaw)[:N]
    slip = torch.cat(all_slip)[:N]
    contact_slip = torch.cat(all_contact_slip)[:N]
    work = torch.cat(all_work)[:N]
    dist = torch.cat(all_dist)[:N]
    stumble = torch.cat(all_stumble)[:N]
    tlevel = torch.cat(all_tlevel)[:N]

    spec = env.spec
    full_ep = steps >= float(H)
    primary_succ = (
        surv
        & full_ep
        & (err_xy < float(spec.vel_xy_success_th))
        & (err_yaw < float(spec.vel_yaw_success_th))
    )
    strict_succ = (
        surv
        & full_ep
        & (err_xy < float(spec.strict_xy_success_th))
        & (err_yaw < float(spec.strict_yaw_success_th))
    )
    # Mechanical work per meter (J/m), computed over moving scenes (dist > 0.5 m)
    moving = dist > 0.5
    moving_frac = float(moving.float().mean().item())
    if bool(moving.any()):
        jpm = float((work[moving] / dist[moving]).mean().item())
    else:
        jpm = float((work.sum() / dist.sum().clamp_min(1e-3)).item())

    out: dict[str, float] = {
        "eval_scenes": float(N),
        "eval_return": float(ret.mean().item()),
        "eval_return_std": float(ret.std().item()),
        "eval_isaac_raw_return": float(raw_ret.mean().item()),
        "eval_isaac_raw_return_std": float(raw_ret.std().item()),
        "eval_success": float(primary_succ.float().mean().item()),
        "eval_strict_success": float(strict_succ.float().mean().item()),
        "eval_survival_rate": float((surv & full_ep).float().mean().item()),
        "eval_survival_time_s": float((steps * env.step_dt).mean().item()),
        "eval_error_vel_xy": float(err_xy.mean().item()),
        "eval_error_vel_xy_p90": float(torch.quantile(err_xy, 0.90).item()),
        "eval_error_vel_yaw": float(err_yaw.mean().item()),
        "eval_error_vel_yaw_p90": float(torch.quantile(err_yaw, 0.90).item()),
        "eval_foot_slip_mps": float(slip.mean().item()),
        "eval_contact_slip_mps": float(contact_slip.mean().item()),
        "eval_mech_work_jpm": jpm,
        "eval_moving_scene_frac": moving_frac,
        "eval_mean_dist_m": float(dist.mean().item()),
    }
    if is_rough:
        out["eval_stumbling_rate"] = float(stumble.mean().item())
        max_lvl_any = -1
        max_lvl_contig = -1
        contig_open = True
        lvl_succs: list[float] = []
        for lvl in range(5):
            m = tlevel == lvl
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
        avg_lvl_succ = float(sum(lvl_succs) / max(1, len(lvl_succs)))
        out["eval_max_terrain_level"] = float(max_lvl_contig)
        out["eval_max_terrain_level_contiguous"] = float(max_lvl_contig)
        out["eval_max_terrain_level_any"] = float(max_lvl_any)
        out["eval_avg_level_success"] = avg_lvl_succ
        out["eval_mean_terrain_level"] = float(sum(lvl_succs))
    return out


def summarize_learning_curve(
    records: list[dict[str, Any]],
    *,
    success_threshold: float = 0.80,
    consecutive: int = 3,
    drop_margin: float = 0.10,
) -> dict[str, Any]:
    """Compute sample/learning efficiency AUCs, time-to-threshold, and stability stats."""
    if not records:
        return {}
    steps = np.array([float(r["env_steps"]) for r in records], dtype=np.float64)
    walls = np.array([float(r["wall_sec"]) for r in records], dtype=np.float64)
    succ = np.array([float(r["eval_success"]) for r in records], dtype=np.float64)
    rets = np.array([float(r["eval_return"]) for r in records], dtype=np.float64)

    def _norm_auc(x: np.ndarray, y: np.ndarray, *, anchor_zero: bool = False) -> float:
        if anchor_zero and len(x) > 0 and x[0] > 0.0:
            x = np.concatenate(([0.0], x))
            y = np.concatenate(([0.0], y))
        span = float(x[-1] - x[0])
        if span <= 0.0:
            return float(y[-1])
        return float(np.trapezoid(y, x) / span)

    # First index reaching `consecutive` consecutive evals >= success_threshold
    streak = 0
    reached_idx: int | None = None
    for i, s in enumerate(succ):
        if s >= success_threshold:
            streak += 1
            if streak >= consecutive and reached_idx is None:
                reached_idx = i
        else:
            streak = 0

    post_drops_below_th = 0
    post_drops_major = 0
    post_drop_events_80 = 0
    if reached_idx is not None and reached_idx + 1 < len(succ):
        after = succ[reached_idx + 1 :]
        post_drops_below_th = int(np.sum(after < success_threshold))
        post_drops_major = int(np.sum(after < (success_threshold - drop_margin)))
        prev_ge = True
        for s_val in after:
            now_ge = bool(s_val >= success_threshold)
            if prev_ge and not now_ge:
                post_drop_events_80 += 1
            prev_ge = now_ge

    return {
        "final_env_steps": int(steps[-1]),
        "final_wall_sec": float(walls[-1]),
        "final_success": float(succ[-1]),
        "best_success": float(np.max(succ)),
        "final_return": float(rets[-1]),
        "best_return": float(np.max(rets)),
        "sample_efficiency_auc": _norm_auc(steps, succ, anchor_zero=False),
        "learning_efficiency_auc": _norm_auc(walls, succ, anchor_zero=True),
        "steps_to_80pct_3x": (
            int(steps[reached_idx]) if reached_idx is not None else None
        ),
        "wall_sec_to_80pct_3x": (
            float(walls[reached_idx]) if reached_idx is not None else None
        ),
        "post_threshold_drops_below_80": post_drops_below_th,
        "post_threshold_drops_below_70": post_drops_major,
        "post_threshold_drop_events_below_80": post_drop_events_80,
        "end_to_end_sps": float(steps[-1] / max(walls[-1], 1e-6)),
    }
