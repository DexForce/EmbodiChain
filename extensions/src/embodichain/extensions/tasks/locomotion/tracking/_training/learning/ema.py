# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Actor averaging and the single evaluation weight selection rule."""

from __future__ import annotations

import torch

__all__: list[str] = []


def build_ema(
    actor: torch.nn.Module, cfg: dict
) -> torch.optim.swa_utils.AveragedModel | None:
    """Copy the actor only after the initial weight projection."""
    if not cfg["enabled"]:
        return None
    blend = torch.optim.swa_utils.get_ema_multi_avg_fn(cfg["decay"])

    def average(
        target: list[torch.Tensor], source: list[torch.Tensor], step: torch.Tensor
    ) -> None:
        # AveragedModel groups buffers by dtype. Reflection permutations are
        # discrete indices. Floating-point interpolation can change even identical IDs.
        if target[0].is_floating_point():
            blend(target, source, step)
        else:
            for dst, src in zip(target, source, strict=True):
                dst.copy_(src)

    return torch.optim.swa_utils.AveragedModel(
        actor,
        use_buffers=cfg["use_buffers"],
        multi_avg_fn=average,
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
