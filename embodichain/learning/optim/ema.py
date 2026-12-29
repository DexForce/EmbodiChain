# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Initialize and update the running average of the projected actor."""

from __future__ import annotations

import torch

__all__ = ["build_ema", "update_ema"]


def build_ema(
    actor: torch.nn.Module, *, decay: float, use_buffers: bool
) -> torch.optim.swa_utils.AveragedModel:
    """Initialize a running average after any initial weight projection.

    Args:
        actor: Source module.
        decay: Weight assigned to the existing average.
        use_buffers: Whether to average buffers with the same rule.

    Returns:
        An independently owned copy with a zero update count.
    """
    return torch.optim.swa_utils.AveragedModel(
        actor,
        use_buffers=use_buffers,
        multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(decay),
    )


def update_ema(
    ema: torch.optim.swa_utils.AveragedModel | None,
    actor: torch.nn.Module,
    *,
    skipped: bool,
) -> None:
    """Average only successful projected steps.

    Args:
        ema: Optional running model.
        actor: Live module after weight projection.
        skipped: Whether the optimizer skipped the attempted update.
    """
    if ema is not None and not skipped:
        ema.update_parameters(actor)
