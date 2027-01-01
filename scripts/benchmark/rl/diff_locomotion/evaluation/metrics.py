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
    from ..envs.spec import LocoTaskSpec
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
    tilt_deg: torch.Tensor | None = None,
    pelvis_ratio: torch.Tensor | None = None,
    ankle_dev: torch.Tensor | None = None,
    duty_l: torch.Tensor | None = None,
    duty_r: torch.Tensor | None = None,
    step_hz: torch.Tensor | None = None,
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
    if tilt_deg is not None and pelvis_ratio is not None:
        is_biped = spec.rewards.feet_air_time_mode == "biped"
        min_pelvis_ratio = 0.86 if is_biped else 0.65
        max_tilt_deg = 15.0 if is_biped else 20.0
        gait_valid = (tilt_deg < max_tilt_deg) & (pelvis_ratio > min_pelvis_ratio)
        if is_biped:
            if ankle_dev is not None:
                gait_valid = gait_valid & (ankle_dev < 0.45)
            if duty_l is not None and duty_r is not None:
                duty_asym = (duty_l - duty_r).abs()
                min_duty = torch.minimum(duty_l, duty_r)
                # Only require alternating stepping on moving scenes (dist > 0.5 m).
                alt_ok = (~moving) | ((duty_asym < 0.25) & (min_duty > 0.15))
                if step_hz is not None:
                    alt_ok = alt_ok & ((~moving) | (step_hz > 0.8))
                gait_valid = gait_valid & alt_ok
                out["eval_foot_duty_asym"] = float(duty_asym.mean().item())
                out["eval_foot_min_duty"] = float(min_duty.mean().item())
            if step_hz is not None:
                out["eval_step_hz"] = float(step_hz.mean().item())
        out["eval_mean_tilt_deg"] = float(tilt_deg.mean().item())
        out["eval_mean_pelvis_ratio"] = float(pelvis_ratio.mean().item())
        if ankle_dev is not None:
            out["eval_mean_ankle_dev_rad"] = float(ankle_dev.mean().item())
        out["eval_gait_valid_rate"] = float(gait_valid.float().mean().item())
        out["eval_gait_strict_success"] = float(
            (strict_succ & gait_valid).float().mean().item()
        )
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
    from .episodes import collect_scenes

    limit = env.max_episode_steps if horizon is None else int(horizon)
    if limit <= 0 or num_scenes <= 0:
        raise ValueError("Evaluation requires a positive horizon and scene count.")
    scenes = collect_scenes(
        env,
        policy,
        normalizer=obs_normalizer,
        count=int(num_scenes),
        seed=int(eval_seed),
        horizon=limit,
        trace=trace,
    )
    return _score_scenes(
        env.spec,
        horizon=limit,
        step_dt=env.step_dt,
        **scenes,
        levels=5,
        include_level_totals=True,
    )
