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

"""Algorithm registry and construction helpers."""

from __future__ import annotations

from typing import Any, Dict, Tuple, Type

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from embodichain.learning.rl.utils import (
    coerce_lr_scheduler_cfg,
    coerce_optimizer_cfg,
)

from .apg import (
    APG,
    APGCfg,
    complete_discounted_return,
    segmented_discounted_return,
)
from .apg_actor_critic import (
    APGActorCritic,
    APGActorCriticCfg,
    differentiable_lambda_returns,
)
from .base import BaseAlgorithm, RolloutKind
from .common import compute_gae
from .grpo import GRPO, GRPOCfg
from .hybrid_apg import HybridAPGActorCritic, HybridAPGActorCriticCfg
from .ppo import PPO, PPOCfg, clipped_policy_loss

_ALGO_REGISTRY: Dict[str, Tuple[Type[Any], Type[Any]]] = {
    "apg": (APGCfg, APG),
    "apg_actor_critic": (APGActorCriticCfg, APGActorCritic),
    "hybrid_apg": (HybridAPGActorCriticCfg, HybridAPGActorCritic),
    "ppo": (PPOCfg, PPO),
    "grpo": (GRPOCfg, GRPO),
}


def get_registered_algo_names() -> list[str]:
    return list(_ALGO_REGISTRY.keys())


def _normalize_algo_cfg_kwargs(cfg_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce nested optimizer/scheduler mappings from YAML/JSON."""
    normalized = dict(cfg_kwargs)
    for name in ("optimizer", "critic_optimizer"):
        if name in normalized:
            normalized[name] = coerce_optimizer_cfg(normalized[name])
    if "lr_scheduler" in normalized:
        normalized["lr_scheduler"] = coerce_lr_scheduler_cfg(normalized["lr_scheduler"])
    return normalized


def build_algo(
    name: str,
    cfg_kwargs: Dict[str, Any],
    policy,
    device: torch.device,
    *,
    distributed: bool = False,
):
    key = name.lower()
    if key not in _ALGO_REGISTRY:
        raise ValueError(
            f"Algorithm '{name}' not found. Available: {get_registered_algo_names()}"
        )
    CfgCls, AlgoCls = _ALGO_REGISTRY[key]
    cfg = CfgCls(device=str(device), **_normalize_algo_cfg_kwargs(cfg_kwargs))
    if distributed:
        if AlgoCls.rollout_kind is RolloutKind.DIFFERENTIABLE:
            raise ValueError(
                "Differentiable algorithms do not support distributed training."
            )
        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            raise RuntimeError(
                "Distributed training requested (distributed=True), but "
                "torch.distributed is not initialized. Please call "
                "torch.distributed.init_process_group() before building the "
                "algorithm, or set distributed=False."
            )
        policy = DDP(
            policy, device_ids=[device.index] if device.index is not None else None
        )
    return AlgoCls(cfg, policy)


__all__ = [
    "BaseAlgorithm",
    "RolloutKind",
    "APGActorCritic",
    "APGActorCriticCfg",
    "HybridAPGActorCritic",
    "HybridAPGActorCriticCfg",
    "differentiable_lambda_returns",
    "APGCfg",
    "APG",
    "complete_discounted_return",
    "segmented_discounted_return",
    "PPOCfg",
    "PPO",
    "clipped_policy_loss",
    "GRPOCfg",
    "GRPO",
    "compute_gae",
    "get_registered_algo_names",
    "build_algo",
]
