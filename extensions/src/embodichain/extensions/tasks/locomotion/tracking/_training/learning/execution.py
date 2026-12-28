# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CUDA graph invocation and process-local execution status."""

from __future__ import annotations

import torch

__all__: list[str] = []


def stage_path(
    enabled: bool, device: torch.device, observed: str, *, fallback: str = "eager"
) -> str:
    """Explain the backend used by a stage that ran in this invocation."""
    if not enabled:
        return f"{fallback} (graph disabled)"
    if device.type != "cuda":
        return f"{fallback} (requires CUDA)"
    return observed


def compile_path(mode: str | None) -> str:
    """Describe the requested compiler without claiming a kernel was generated."""
    if mode is None:
        return "eager"
    if torch._dynamo.config.disable:
        return "eager (torch.compile disabled)"
    return "torch.compile requested"
