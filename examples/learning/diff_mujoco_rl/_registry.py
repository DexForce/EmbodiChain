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

"""Register the lift and insertion example factories."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import torch

from embodichain.learning.rl.env import register_learning_env

__all__ = [
    "DIFF_MUJOCO_ENV_SPECS",
    "ALL_REGISTERED_ENV_NAMES",
    "register_all_envs",
]

DIFF_MUJOCO_ENV_SPECS: dict[str, tuple[str, str]] = {
    "DiffMuJoCoPandaPin-v1": (
        "examples.learning.diff_mujoco_rl.tasks.panda_pin",
        "panda_pin",
    ),
    "DiffMuJoCoPandaLift-v1": (
        "examples.learning.diff_mujoco_rl.tasks.panda_lift",
        "panda_lift",
    ),
    "DiffMuJoCoOpenArmLift-v1": (
        "examples.learning.diff_mujoco_rl.tasks.openarm_lift",
        "openarm_lift",
    ),
}
ALL_REGISTERED_ENV_NAMES = tuple(DIFF_MUJOCO_ENV_SPECS)


def _make_standard_factory(module_path: str) -> Callable[..., Any]:
    def _factory(
        *,
        num_envs: int = 64,
        device: torch.device | str = "cuda:0",
        precision_mode: str = "fp32_refined",
        seed: int = 0,
    ) -> Any:
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError(
                "Differentiable MuJoCo GPU adjoint environments require a CUDA device."
            )
        torch.cuda.set_device(dev)
        mod = importlib.import_module(module_path)
        kwargs: dict[str, Any] = {
            "num_envs": int(num_envs),
            "precision_mode": str(precision_mode),
            "seed": int(seed),
            "device": dev,
        }
        return mod.make_env(**kwargs)

    return _factory


def register_all_envs() -> tuple[str, ...]:
    """Register the three learning environments defined by this example."""
    for name, (module_path, _) in DIFF_MUJOCO_ENV_SPECS.items():
        register_learning_env(name, _make_standard_factory(module_path), override=True)
    return ALL_REGISTERED_ENV_NAMES
