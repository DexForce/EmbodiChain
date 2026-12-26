# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Run metadata helpers shared across Newton Neural workflows."""

from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
import platform
from typing import Any

import torch


def split_worlds(worlds: int, *, group_size: int = 1) -> tuple[int, int]:
    """Return first validation and test world indices (~80/10/10 split).

    When ``group_size > 1`` (for example, interleaved 4-regime recordings),
    every split boundary is aligned to a multiple of ``group_size`` so train,
    validation, and test partitions contain identical regime counts.
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if worlds % group_size != 0:
        raise ValueError(
            f"Recorded worlds ({worlds}) must be divisible by group_size ({group_size})"
        )
    groups = worlds // group_size
    if groups < 3:
        raise ValueError(
            f"Training and evaluation require at least {3 * group_size} recorded "
            f"worlds (3 groups of {group_size}), got {worlds}"
        )
    held_out_groups = max(1, groups // 10)
    held_out = held_out_groups * group_size
    return worlds - 2 * held_out, worlds - held_out


def runtime_info(device: str | torch.device) -> dict[str, Any]:
    """Collect hardware and installed package versions for report provenance."""
    device = torch.device(device)
    return {
        "python": platform.python_version(),
        "device": str(device),
        "hardware": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.machine()
        ),
        "cuda": torch.version.cuda,
        "versions": {
            name: version(name)
            for name in (
                "embodichain",
                "embodichain-extensions",
                "dexsim-engine",
                "newton",
                "newton-neural",
                "warp-lang",
                "torch",
                "mujoco-warp",
            )
        },
    }


def write_report(path: Path, data: dict[str, Any]) -> None:
    """Atomically write a JSON report without NaN/Inf values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)
