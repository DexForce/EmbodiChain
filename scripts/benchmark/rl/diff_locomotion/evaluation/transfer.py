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
"""PyTorch policy conversion and open-loop replay metrics."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

__all__ = ["extract_actor", "build_actor", "joint_order", "drift_metrics"]


def extract_actor(
    policy: nn.Module, obs_norm: Any, ckpt: dict[str, Any]
) -> dict[str, Any]:
    """Export the parameters needed for deterministic inference.

    Args:
        policy: Loaded DexSim policy.
        obs_norm: Optional external observation statistics.
        ckpt: Portable policy metadata.

    Returns:
        Plain tensors and dimensions for cross-engine evaluation.
    """
    if hasattr(policy, "net") and isinstance(policy.net, nn.Sequential):
        seq = policy.net
    elif hasattr(policy, "actor") and isinstance(policy.actor, nn.Sequential):
        seq = policy.actor
    else:
        raise TypeError(f"Cannot extract Sequential actor from {type(policy).__name__}")

    mean = None
    std = None
    if obs_norm is not None:
        mean = obs_norm.mean.detach().cpu()
        std = obs_norm.std.detach().cpu()
        mask = getattr(obs_norm, "normalize_mask", None)
        if mask is not None:
            mean = torch.where(mask.cpu(), mean, 0.0)
            std = torch.where(mask.cpu(), std, 1.0)
    elif hasattr(policy, "obs_norm") and hasattr(policy.obs_norm, "mean"):
        mean = policy.obs_norm.mean.detach().cpu()
        std = policy.obs_norm.std().detach().cpu()
    elif getattr(policy, "actor_obs_normalizer", None) is not None:
        an = policy.actor_obs_normalizer
        if hasattr(an, "mean") and hasattr(an, "scale"):
            mean = an.mean.detach().cpu().reshape(-1)
            std = an.scale.detach().cpu().reshape(-1)
        elif hasattr(an, "mean") and hasattr(an, "var"):
            mean = an.mean.detach().cpu().reshape(-1)
            std = torch.sqrt(an.var.detach().cpu().reshape(-1) + 1e-8)

    return {
        "obs_dim": int(ckpt["obs_dim"]),
        "action_dim": int(ckpt["action_dim"]),
        "hidden": list(ckpt["policy_hidden"]),
        "action_scale": float(ckpt["action_scale"]),
        "action_clip": float(ckpt["action_clip"]),
        "action_tanh_bound": ckpt.get(
            "action_tanh_bound", getattr(policy, "action_tanh_bound", None)
        ),
        "actor_state_dict": {k: v.detach().cpu() for k, v in seq.state_dict().items()},
        "norm_mean": mean,
        "norm_std": std,
    }


def build_actor(
    spec: dict[str, Any], device: torch.device
) -> tuple[nn.Sequential, torch.Tensor | None, torch.Tensor | None]:
    """Restore the policy mean and external statistics in PyTorch.

    Args:
        spec: Output of extract_actor.
        device: Destination device for inference.

    Returns:
        Network, means and scales with the original normalization mask applied.
    """
    layers: list[nn.Module] = []
    d = int(spec["obs_dim"])
    for h in spec["hidden"]:
        layers.append(nn.Linear(d, int(h)))
        layers.append(nn.ELU())
        d = int(h)
    layers.append(nn.Linear(d, int(spec["action_dim"])))
    net = nn.Sequential(*layers).to(device)
    net.load_state_dict(spec["actor_state_dict"])
    net.eval()
    mean = spec["norm_mean"].to(device) if spec["norm_mean"] is not None else None
    std = spec["norm_std"].to(device) if spec["norm_std"] is not None else None
    return net, mean, std


def joint_order(
    source: list[str], target: list[str], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Resolve both joint permutations if the correspondence is unique.

    Args:
        source: Joint order used by the exported policy.
        target: Joint order in the receiving simulator.
        device: Destination of the permutation indices.

    Returns:
        Target indices in source order and the inverse, or None for a mismatch.
    """
    if len(source) != len(target) or not source:
        return None
    if set(source) != set(target):
        source = [name.removesuffix("_joint") for name in source]
        target = [name.removesuffix("_joint") for name in target]
    if len(set(source)) != len(source) or set(source) != set(target):
        return None
    perm = torch.tensor(
        [target.index(name) for name in source], device=device, dtype=torch.long
    )
    return perm, perm.argsort()


def drift_metrics(
    frames: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    step_dt: float,
) -> dict[str, int | float | None]:
    """Measure drift only when both simulations are still active.

    Args:
        frames: Joint survival mask, root-position error and joint-position
            error for each post-step frame.
        step_dt: Control interval in seconds.

    Returns:
        Exact-time survivor counts and RMS errors. Missing frames and empty
        cohorts have null errors.
    """
    if not math.isfinite(step_dt) or step_dt <= 0:
        raise ValueError("Expected a finite positive replay interval.")
    result: dict[str, int | float | None] = {}
    for time in (0.2, 0.5, 1.0):
        step = round(time / step_dt)
        tag = f"{time:.1f}s"
        count = None
        root = joint = None
        if 1 <= step <= len(frames) and math.isclose(
            step * step_dt, time, rel_tol=1.0e-5
        ):
            active, dx, dq = frames[step - 1]
            count = int(active.sum())
            if count:
                root = round(float(dx[active].square().mean().sqrt()), 5)
                joint = round(float(dq[active].square().mean().sqrt()), 5)
                if not (math.isfinite(root) and math.isfinite(joint)):
                    raise ValueError(f"Nonfinite drift on active rows at {tag}.")
        result[f"active_{tag}"] = count
        result[f"root_pos_rmse_{tag}_m"] = root
        result[f"joint_pos_rmse_{tag}_rad"] = joint
    return result
