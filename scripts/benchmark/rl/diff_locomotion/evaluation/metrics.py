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
"""Score velocity tracking from DexSim or native Isaac Lab episodes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from .scoring import summarize_learning_curve

__all__ = ["evaluate_velocity_policy", "summarize_learning_curve"]

if TYPE_CHECKING:
    from ..envs.env import IsaacVelocityDiffEnv
    from ..envs.robots import LocoTaskSpec
    from .trajectory import Trajectory


def _safe_add(acc: torch.Tensor, val: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Guard against NaN * 0.0 == NaN in IEEE-754 on dead/diverged rows.
    clean = torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)
    return acc + torch.where(mask, clean, torch.zeros_like(clean))


def _score_scenes(
    spec: LocoTaskSpec,
    *,
    horizon: int,
    step_dt: float,
    ret: torch.Tensor,
    raw_ret: torch.Tensor,
    surv: torch.Tensor,
    steps: torch.Tensor,
    err_xy: torch.Tensor,
    err_yaw: torch.Tensor,
    slip: torch.Tensor,
    work: torch.Tensor,
    dist: torch.Tensor,
    contact_slip: torch.Tensor | None = None,
    stumble: torch.Tensor | None = None,
    tlevel: torch.Tensor | None = None,
    levels: int = 0,
    include_level_totals: bool = False,
) -> dict[str, float]:
    """Reduce one CPU value per scene after each backend applies its reset mask."""
    full_ep = steps >= float(horizon)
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
        "eval_scenes": float(ret.numel()),
        "eval_return": float(ret.mean().item()),
        "eval_return_std": float(ret.std().item()),
        "eval_isaac_raw_return": float(raw_ret.mean().item()),
        "eval_isaac_raw_return_std": float(raw_ret.std().item()),
        "eval_success": float(primary_succ.float().mean().item()),
        "eval_strict_success": float(strict_succ.float().mean().item()),
        "eval_survival_rate": float((surv & full_ep).float().mean().item()),
        "eval_survival_time_s": float((steps * step_dt).mean().item()),
        "eval_error_vel_xy": float(err_xy.mean().item()),
        "eval_error_vel_xy_p90": float(torch.quantile(err_xy, 0.90).item()),
        "eval_error_vel_yaw": float(err_yaw.mean().item()),
        "eval_error_vel_yaw_p90": float(torch.quantile(err_yaw, 0.90).item()),
        "eval_foot_slip_mps": float(slip.mean().item()),
        "eval_mech_work_jpm": jpm,
        "eval_moving_scene_frac": moving_frac,
        "eval_mean_dist_m": float(dist.mean().item()),
    }
    if contact_slip is not None:
        out["eval_contact_slip_mps"] = float(contact_slip.mean().item())
    if stumble is not None:
        out["eval_stumbling_rate"] = float(stumble.mean().item())
    if tlevel is not None and levels > 0:
        max_lvl_any = -1
        max_lvl_contig = -1
        contig_open = True
        lvl_succs: list[float] = []
        for lvl in range(levels):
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
        if include_level_totals:
            out["eval_sum_level_success"] = float(sum(lvl_succs))
            out["eval_mean_terrain_level"] = float(tlevel.float().mean())
    return out


def _policy_action(
    policy: nn.Module, obs: torch.Tensor, normalizer: Any, bound: float
) -> torch.Tensor:
    """Use SDK inference in DexSim without loading the SDK in native Isaac Lab."""
    from embodichain.learning.rl.evaluation import infer_policy_action

    action = infer_policy_action(
        policy,
        obs,
        device=obs.device,
        num_envs=obs.shape[0],
        observation_transform=normalizer.normalize if normalizer is not None else None,
    )
    return action.clamp(-float(bound), float(bound))


@torch.no_grad()
def evaluate_velocity_policy(
    env: IsaacVelocityDiffEnv,
    policy: nn.Module,
    *,
    obs_normalizer: Any = None,
    num_scenes: int = 256,
    eval_seed: int = 9999,
    horizon: int | None = None,
    trace: Trajectory | None = None,
) -> dict[str, float]:
    """Evaluate a deterministic policy on ``num_scenes`` held-out initial scenes."""
    if trace is not None and (
        env.num_envs != num_scenes or not env.record_tracking or trace.frames
    ):
        raise ValueError(
            "A trajectory needs a fresh recording and one full evaluation batch."
        )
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
                action = _policy_action(
                    policy, obs, obs_normalizer, env.spec.action_clip
                )
                if trace is not None and step_i == 0:
                    trace.begin(obs, action)
                obs, reward, terminated, truncated, info = env.step(action)
                if trace is not None:
                    trace.append(info, alive, terminated, truncated)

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

    def join(parts: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(parts)[:num_scenes]

    return _score_scenes(
        env.spec,
        horizon=H,
        step_dt=env.step_dt,
        ret=join(all_returns),
        raw_ret=join(all_raw_returns),
        surv=join(all_survived),
        steps=join(all_surv_steps),
        err_xy=join(all_err_xy),
        err_yaw=join(all_err_yaw),
        slip=join(all_slip),
        contact_slip=join(all_contact_slip),
        work=join(all_work),
        dist=join(all_dist),
        stumble=join(all_stumble) if is_rough else None,
        tlevel=join(all_tlevel) if is_rough else None,
        levels=5,
        include_level_totals=True,
    )
