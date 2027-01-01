# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared optimizer and learning-rate scheduler configuration dataclasses."""

from __future__ import annotations

from typing import Any

from embodichain.utils import configclass

__all__ = ["LRSchedulerCfg", "OptimizerCfg"]


@configclass
class OptimizerCfg:
    """Shared optimizer configuration for RL and supervised learners.

    Standard optimizers (``adam``, ``adamw``, ``sgd``, ``rmsprop``) forward
    ``kwargs`` directly to the matching PyTorch optimizer. The opt-in ``muon``
    optimizer (backed by :class:`~embodichain.learning.optim.HiddenMuon`)
    additionally accepts ``base_optimizer`` (``"adam"`` or ``"adamw"``),
    ``adam_lr``, ``include_input_layer``, ``momentum``, ``nesterov``,
    ``ns_coefficients``, ``ns_steps``, ``muon_weight_decay``, ``muon_eps``,
    ``adjust_lr_fn``, ``targets``, and ``cuda_graph`` while forwarding
    remaining keyword arguments to the base Adam/AdamW optimizer.
    """

    name: str = "adam"
    learning_rate: float = 3e-4
    kwargs: dict[str, Any] = dict()


@configclass
class LRSchedulerCfg:
    """Optional LR scheduler. ``name=None`` disables scheduling.

    Horizon keys (``total_iters`` / ``T_max``) may be omitted and bound later by
    ``BaseAlgorithm.bind_schedule`` or ``bind_scheduler_horizon``.
    """

    name: str | None = None
    kwargs: dict[str, Any] = dict()
