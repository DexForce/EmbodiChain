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

"""Run metadata shared by the dynamics and PPO workflows."""

from __future__ import annotations

from importlib.metadata import version
import json
from pathlib import Path
import platform
from typing import Any

import torch


def split_worlds(worlds: int) -> tuple[int, int]:
    """Return first validation and test world indices."""
    if worlds < 3:
        raise ValueError(
            "Training and evaluation require at least three recorded worlds"
        )
    held_out = max(1, worlds // 10)
    return worlds - 2 * held_out, worlds - held_out


def runtime_info(device: str | torch.device) -> dict[str, Any]:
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
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)
