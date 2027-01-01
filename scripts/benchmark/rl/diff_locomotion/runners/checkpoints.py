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
"""Portable policy I/O shared by training, evaluation, rendering and transfer."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from ..algorithms.networks import build_loco_actor_critic, build_loco_actor_only

if TYPE_CHECKING:
    from ..envs.env import IsaacVelocityDiffEnv

__all__ = ["save_portable_checkpoint", "load_portable_policy", "replay_reward"]


def replay_reward(ckpt: dict[str, Any], override: str | None) -> str:
    """Resolve reward semantics independently of the scoring thresholds.

    Args:
        ckpt: Portable checkpoint metadata.
        override: Explicit evaluation mode, required for unlabelled snapshots.

    Returns:
        Reward mode passed to the evaluation environment.
    """
    mode = override or ckpt.get("reward_mode")
    if mode not in ("diff_smooth", "diff_smooth_v2", "isaac_raw"):
        raise ValueError(
            "Missing or unknown checkpoint reward. Supply --reward-mode from the training run."
        )
    return mode


def save_portable_checkpoint(
    path: Path,
    *,
    task_id: str,
    method: str,
    seed: int,
    env: IsaacVelocityDiffEnv,
    policy: nn.Module,
    obs_normalizer: Any,
    env_steps: int,
    wall_sec: float,
    eval_metrics: dict[str, float],
    variant: str | None = None,
) -> None:
    """Write a portable policy snapshot for replay and transfer.

    Args:
        path: Destination replaced after serialization completes.
        task_id: Benchmark task name.
        method: Training algorithm.
        seed: Training seed.
        env: Source of joint ordering and action conventions.
        policy: Policy with an ELU actor.
        obs_normalizer: External normalizer, if used.
        env_steps: Cumulative training samples.
        wall_sec: Elapsed time when evaluated.
        eval_metrics: Metrics for this exact set of parameters.
        variant: Named experimental arm if selected.
    """
    norm_state: dict[str, Any] | None = None
    if obs_normalizer is not None:
        # Exact parity with EmbodiChain normalization.py:133: (obs - mean) / (var.sqrt() + eps)
        eps_n = float(getattr(obs_normalizer, "epsilon", 1e-8))
        mean_cpu = obs_normalizer.mean.detach().cpu().reshape(-1)
        var_cpu = obs_normalizer.var.detach().cpu().reshape(-1)
        std_cpu = torch.sqrt(var_cpu.clamp_min(0.0)) + eps_n
        mask_attr = getattr(obs_normalizer, "normalize_mask", None)
        norm_state = {
            "mean": mean_cpu,
            "var": var_cpu,
            "std": std_cpu,
            "eps": eps_n,
            "eps_mode": "outside_sqrt",
            "normalize_mask": (
                mask_attr.detach().cpu().reshape(-1)
                if isinstance(mask_attr, torch.Tensor)
                else None
            ),
        }
    elif hasattr(policy, "obs_norm") and hasattr(policy.obs_norm, "mean"):
        eps_n = float(getattr(policy.obs_norm, "eps", 1e-2))
        mean_cpu = policy.obs_norm.mean.detach().cpu().reshape(-1)
        var_cpu = policy.obs_norm.var.detach().cpu().reshape(-1)
        norm_state = {
            "mean": mean_cpu,
            "var": var_cpu,
            "std": torch.sqrt(var_cpu + eps_n * eps_n),
            "eps": eps_n * eps_n,
            "eps_mode": "inside_sqrt",
        }
    elif getattr(policy, "actor_obs_normalizer", None) is not None:
        an = policy.actor_obs_normalizer
        if hasattr(an, "mean") and hasattr(an, "scale"):
            norm_state = {
                "mean": an.mean.detach().cpu().reshape(-1),
                "std": an.scale.detach().cpu().reshape(-1),
            }
        elif hasattr(an, "mean") and hasattr(an, "var"):
            eps_n = float(getattr(an, "epsilon", getattr(an, "eps", 1e-8)))
            mean_cpu = an.mean.detach().cpu().reshape(-1)
            var_cpu = an.var.detach().cpu().reshape(-1)
            norm_state = {
                "mean": mean_cpu,
                "var": var_cpu,
                "std": torch.sqrt(var_cpu.clamp_min(0.0)) + eps_n,
                "eps": eps_n,
                "eps_mode": "outside_sqrt",
            }

    critic_mod = getattr(policy, "critic", None)
    dist_critic_meta: dict[str, Any] | None = None
    if critic_mod is not None and hasattr(critic_mod, "hl_gauss_loss"):
        dist_critic_meta = {
            "num_critics": int(critic_mod.num_critics),
            "num_bins": int(critic_mod.num_bins),
            "v_min": float(critic_mod.v_min),
            "v_max": float(critic_mod.v_max),
            "use_symlog": bool(critic_mod.use_symlog),
        }
    actor_mod = getattr(policy, "actor", None)
    z2_meta: dict[str, Any] | None = None
    if (
        actor_mod is not None
        and hasattr(actor_mod, "obs_perm")
        and hasattr(actor_mod, "out_perm")
    ):
        z2_meta = {
            "obs_perm": actor_mod.obs_perm.detach().cpu().tolist(),
            "obs_sign": actor_mod.obs_sign.detach().cpu().tolist(),
            "out_perm": (
                None
                if actor_mod.out_perm is None
                else actor_mod.out_perm.detach().cpu().tolist()
            ),
            "out_sign": (
                None
                if actor_mod.out_sign is None
                else actor_mod.out_sign.detach().cpu().tolist()
            ),
        }

    payload = {
        "task_id": task_id,
        "method": method,
        "variant": variant,
        "reward_mode": env.reward_mode,
        "seed": seed,
        "env_steps": int(env_steps),
        "wall_sec": float(wall_sec),
        "obs_dim": int(env.obs_dim),
        "action_dim": int(env.action_dim),
        "joint_names": list(env.joint_names),
        "default_joint_pos": env._q_default.detach().cpu().tolist(),
        "action_scale": float(env.spec.action_scale),
        "action_clip": float(env.spec.action_clip),
        "action_tanh_bound": getattr(policy, "action_tanh_bound", None),
        "policy_hidden": list(env.spec.policy_hidden),
        "policy_class": type(policy).__name__,
        "distributional_critic": dist_critic_meta,
        "z2_symmetry": z2_meta,
        "policy_state_dict": {
            k: v.detach().cpu() for k, v in policy.state_dict().items()
        },
        "obs_normalizer": norm_state,
        "eval_metrics": dict(eval_metrics),
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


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
        """Apply recorded statistics to the fields selected during training."""
        out = (obs - self.mean) / self.std
        if self.normalize_mask is not None:
            out = torch.where(self.normalize_mask.unsqueeze(0), out, obs)
        return out


def load_portable_policy(
    ckpt_path: Path, device: torch.device
) -> tuple[dict[str, Any], nn.Module, Any]:
    """Restore a supported policy and its original normalization order.

    Args:
        ckpt_path: Portable checkpoint written by the locomotion runner.
        device: Target for tensors and modules.

    Returns:
        Checkpoint metadata, policy in evaluation mode and optional input normalizer.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    obs_dim = int(ckpt["obs_dim"])
    act_dim = int(ckpt["action_dim"])
    hidden = tuple(int(h) for h in ckpt["policy_hidden"])
    cls_name = str(ckpt["policy_class"])
    sd = ckpt["policy_state_dict"]

    external_norm = None
    needs_external_norm = True
    if cls_name == "LocomotionActor":
        from ..algorithms.world_model import LocomotionActor

        needs_external_norm = False

        policy: nn.Module = LocomotionActor(
            obs_dim,
            act_dim,
            hidden,
            float(ckpt["action_clip"]),
            action_tanh_bound=ckpt.get("action_tanh_bound"),
        ).to(device)
    elif cls_name == "ActorOnly":
        policy = build_loco_actor_only(obs_dim, act_dim, device, hidden=hidden)
    elif cls_name == "ActorCritic":
        has_actor_norm = any(k.startswith("actor_obs_normalizer.") for k in sd)
        has_critic_norm = any(k.startswith("critic_obs_normalizer.") for k in sd)
        dc = ckpt.get("distributional_critic")
        z2 = ckpt.get("z2_symmetry")
        z2_tuple = (
            (z2["obs_perm"], z2["obs_sign"], z2["out_perm"], z2["out_sign"])
            if z2 is not None and z2.get("out_perm") is not None
            else None
        )
        policy = build_loco_actor_critic(
            obs_dim,
            act_dim,
            device,
            hidden=hidden,
            actor_obs_norm=has_actor_norm,
            critic_obs_norm=has_critic_norm,
            distributional_critic=dc is not None,
            critic_num_ensembles=int(dc["num_critics"]) if dc else 2,
            critic_num_bins=int(dc["num_bins"]) if dc else 32,
            critic_v_min=float(dc["v_min"]) if dc else -4.0,
            critic_v_max=float(dc["v_max"]) if dc else 20.0,
            critic_use_symlog=bool(dc["use_symlog"]) if dc else False,
            z2_symmetry=z2_tuple,
        )
        needs_external_norm = not has_actor_norm
    else:
        raise ValueError(f"Unsupported locomotion policy class: {cls_name!r}")
    policy.load_state_dict(sd)
    ns = ckpt.get("obs_normalizer")
    if needs_external_norm and ns is not None:
        external_norm = _PortableObsNorm(
            ns["mean"],
            ns.get("var"),
            float(ns.get("eps", 1e-8)),
            std=ns.get("std"),
            eps_mode=str(ns.get("eps_mode", "outside_sqrt")),
            normalize_mask=ns.get("normalize_mask"),
        )
    policy.eval()
    return ckpt, policy, external_norm
