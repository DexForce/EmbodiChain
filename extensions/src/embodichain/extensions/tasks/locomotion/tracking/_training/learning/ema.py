# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Initialize and update the running average of the projected actor."""

from __future__ import annotations

import torch

__all__: list[str] = []


def build_ema(
    actor: torch.nn.Module, cfg: dict
) -> torch.optim.swa_utils.AveragedModel | None:
    """Copy the actor only after the initial weight projection."""
    if not cfg["enabled"]:
        return None
    return torch.optim.swa_utils.AveragedModel(
        actor,
        use_buffers=cfg["use_buffers"],
        multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg["decay"]),
    )


def update_ema(
    ema: torch.optim.swa_utils.AveragedModel | None,
    actor: torch.nn.Module,
    *,
    skipped: bool,
) -> None:
    """Average successful projected steps, excluding failed optimizer attempts."""
    if ema is not None and not skipped:
        ema.update_parameters(actor)
