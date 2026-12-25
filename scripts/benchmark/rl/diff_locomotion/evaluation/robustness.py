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
"""Zero-Shot Physical Perturbation Robustness Evaluator (Proposal Metric #7).

Loads a portable checkpoint (``best.pt`` / ``latest.pt``) from any method
(PPO / APG / SHAC / CG-SHAC / AHAC / SuperMimic) and evaluates it zero-shot
on 256 held-out initial scenes across:
- nominal (mass 1.0, friction 1.0)
- mass -20% (0.8) and mass +20% (1.2)
- friction -20% (0.8) and friction +20% (1.2)
- worst corners: (mass 1.2, friction 0.8) and (mass 0.8, friction 1.2)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..envs.env import IsaacVelocityDiffEnv
from ..runners.train import build_loco_actor_critic, build_loco_actor_only
from .metrics import evaluate_velocity_policy


class _PortableObsNorm:
    def __init__(
        self,
        mean: torch.Tensor,
        var: torch.Tensor | None = None,
        eps: float = 1e-8,
        std: torch.Tensor | None = None,
        eps_mode: str = "outside_sqrt",
        normalize_mask: torch.Tensor | None = None,
    ) -> None:
        self.mean = mean.reshape(-1)
        if std is not None:
            self.std = std.reshape(-1)
        else:
            assert var is not None
            v = var.reshape(-1).clamp_min(0.0)
            if eps_mode == "outside_sqrt":
                # Exact parity with EmbodiChain normalization.py:133: (obs - mean) / (var.sqrt() + eps)
                self.std = torch.sqrt(v) + float(eps)
            else:
                self.std = torch.sqrt(v + float(eps))
        self.normalize_mask = (
            normalize_mask.reshape(-1).bool() if normalize_mask is not None else None
        )

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        out = (obs - self.mean) / self.std
        if self.normalize_mask is not None:
            out = torch.where(self.normalize_mask.unsqueeze(0), out, obs)
        return out


def load_portable_policy(
    ckpt_path: Path, device: torch.device
) -> tuple[dict[str, Any], nn.Module, Any]:
    """Reconstruct policy & optional external obs normalizer from portable checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    obs_dim = int(ckpt["obs_dim"])
    act_dim = int(ckpt["action_dim"])
    hidden = tuple(int(h) for h in ckpt["policy_hidden"])
    cls_name = str(ckpt["policy_class"])
    sd = ckpt["policy_state_dict"]

    external_norm: Any = None
    if cls_name == "LocomotionActor":
        from ..runners.supermimic import LocomotionActor

        policy: nn.Module = LocomotionActor(
            obs_dim,
            act_dim,
            hidden,
            float(ckpt["action_clip"]),
            action_tanh_bound=ckpt.get("action_tanh_bound"),
        ).to(device)
        policy.load_state_dict(sd)
    elif cls_name == "ActorOnly":
        policy = build_loco_actor_only(obs_dim, act_dim, device, hidden=hidden)
        policy.load_state_dict(sd)
        if ckpt.get("obs_normalizer") is not None:
            ns = ckpt["obs_normalizer"]
            external_norm = _PortableObsNorm(
                ns["mean"].to(device),
                ns["var"].to(device) if "var" in ns else None,
                float(ns.get("eps", 1e-8)),
                std=ns["std"].to(device) if "std" in ns else None,
                eps_mode=str(ns.get("eps_mode", "outside_sqrt")),
                normalize_mask=(
                    ns["normalize_mask"].to(device)
                    if ns.get("normalize_mask") is not None
                    else None
                ),
            )
    else:
        has_actor_norm = any(k.startswith("actor_obs_normalizer.") for k in sd)
        has_critic_norm = any(k.startswith("critic_obs_normalizer.") for k in sd)
        policy = build_loco_actor_critic(
            obs_dim,
            act_dim,
            device,
            hidden=hidden,
            actor_obs_norm=has_actor_norm,
            critic_obs_norm=has_critic_norm,
        )
        policy.load_state_dict(sd)
        if not has_actor_norm and ckpt.get("obs_normalizer") is not None:
            ns = ckpt["obs_normalizer"]
            external_norm = _PortableObsNorm(
                ns["mean"].to(device),
                ns["var"].to(device) if "var" in ns else None,
                float(ns.get("eps", 1e-8)),
                std=ns["std"].to(device) if "std" in ns else None,
                eps_mode=str(ns.get("eps_mode", "outside_sqrt")),
                normalize_mask=(
                    ns["normalize_mask"].to(device)
                    if ns.get("normalize_mask") is not None
                    else None
                ),
            )

    policy.eval()
    return ckpt, policy, external_norm


ROBUSTNESS_REGIMES: tuple[tuple[str, float, float], ...] = (
    ("nominal", 1.0, 1.0),
    ("mass_0.8", 0.8, 1.0),
    ("mass_1.2", 1.2, 1.0),
    ("friction_0.8", 1.0, 0.8),
    ("friction_1.2", 1.0, 1.2),
    ("corner_heavy_slippery", 1.2, 0.8),
    ("corner_light_sticky", 0.8, 1.2),
)


def evaluate_checkpoint_robustness(
    ckpt_path: Path,
    *,
    num_scenes: int = 256,
    batch_size: int = 256,
    eval_seed: int = 9999,
    device: str = "cuda:0",
) -> dict[str, Any]:
    dev = torch.device(device)
    ckpt, policy, obs_norm = load_portable_policy(ckpt_path, dev)
    task_id = str(ckpt["task_id"])

    env = IsaacVelocityDiffEnv(
        task_id,
        num_envs=min(num_scenes, batch_size),
        precision_mode="fp32",
        device=dev,
        seed=eval_seed,
        enable_dr=True,
        enable_obs_noise=False,
        enable_push=False,
        enable_physics_dr=False,
        mass_scale_override=1.0,
        friction_scale_override=1.0,
        eval_mode=True,
    )
    regimes_out: dict[str, Any] = {}
    try:
        for name, m_scale, f_scale in ROBUSTNESS_REGIMES:
            env.set_robustness_scales(mass_scale=m_scale, friction_scale=f_scale)
            ev = evaluate_velocity_policy(
                env,
                policy,
                obs_normalizer=obs_norm,
                num_scenes=num_scenes,
                eval_seed=eval_seed,
            )
            regimes_out[name] = {
                "mass_scale": m_scale,
                "friction_scale": f_scale,
                **ev,
            }
            print(
                f"[ROBUST][{task_id}][{ckpt['method']} s={ckpt['seed']}][{name:22s}] "
                f"succ={ev['eval_success']*100:5.1f}% surv={ev['eval_survival_rate']*100:5.1f}% "
                f"exy={ev['eval_error_vel_xy']:.3f} eyaw={ev['eval_error_vel_yaw']:.3f}",
                flush=True,
            )
    finally:
        env.close()

    nom_succ = regimes_out["nominal"]["eval_success"]
    single_keys = ("mass_0.8", "mass_1.2", "friction_0.8", "friction_1.2")
    corner_keys = ("corner_heavy_slippery", "corner_light_sticky")
    perturbed = {k: v for k, v in regimes_out.items() if k != "nominal"}
    worst_name = min(perturbed, key=lambda k: perturbed[k]["eval_success"])
    worst_succ = perturbed[worst_name]["eval_success"]
    mean_pert_succ = sum(v["eval_success"] for v in perturbed.values()) / len(perturbed)

    single_pert = {k: regimes_out[k] for k in single_keys if k in regimes_out}
    worst_single = min(single_pert, key=lambda k: single_pert[k]["eval_success"])
    mean_single = sum(v["eval_success"] for v in single_pert.values()) / len(
        single_pert
    )

    corner_pert = {k: regimes_out[k] for k in corner_keys if k in regimes_out}
    worst_corner = min(corner_pert, key=lambda k: corner_pert[k]["eval_success"])
    mean_corner = sum(v["eval_success"] for v in corner_pert.values()) / len(
        corner_pert
    )

    return {
        "checkpoint": str(ckpt_path),
        "task": task_id,
        "method": ckpt["method"],
        "seed": ckpt["seed"],
        "env_steps": ckpt["env_steps"],
        "nominal_success": nom_succ,
        "mean_single_factor_success": round(mean_single, 4),
        "single_factor_success_drop": round(nom_succ - mean_single, 4),
        "worst_single_factor_regime": worst_single,
        "worst_single_factor_success": single_pert[worst_single]["eval_success"],
        "mean_corner_success": round(mean_corner, 4),
        "worst_corner_regime": worst_corner,
        "worst_corner_success": corner_pert[worst_corner]["eval_success"],
        "mean_perturbed_success": round(mean_pert_succ, 4),
        "mean_success_drop": round(nom_succ - mean_pert_succ, 4),
        "worst_regime": worst_name,
        "worst_success": worst_succ,
        "worst_success_drop": round(nom_succ - worst_succ, 4),
        "regimes": regimes_out,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="Zero-Shot Mass/Friction Robustness Evaluator"
    )
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--num-scenes", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-seed", type=int, default=9999)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=str, required=True)
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    done_ckpts: set[str] = set()
    if args.resume and out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
        done_ckpts = {str(r["checkpoint"]) for r in results}

    for c in args.checkpoints:
        if str(c) in done_ckpts:
            print(f"[ROBUST] Skipping completed checkpoint {c}", flush=True)
            continue
        res = evaluate_checkpoint_robustness(
            Path(c),
            num_scenes=args.num_scenes,
            batch_size=args.batch_size,
            eval_seed=args.eval_seed,
            device=args.device,
        )
        results.append(res)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved robustness report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
