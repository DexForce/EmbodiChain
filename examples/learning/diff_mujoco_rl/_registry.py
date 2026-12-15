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

"""PR #1378 learning_env & BPTT strategy registration for the DiffMuJoCo tasks."""

from __future__ import annotations

import importlib
from inspect import signature
from typing import Any

import torch

from embodichain.learning.rl.env import register_learning_env

__all__ = [
    "DIFF_MUJOCO_ENV_SPECS",
    "SUPERMIMIC_ENV_SPECS",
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
    "DiffMuJoCoBimanualFlip-v1": (
        "examples.learning.diff_mujoco_rl.tasks.s1_bimanual_flip",
        "s1_bimanual_flip",
    ),
    "DiffMuJoCoDexInHandCube-v1": (
        "examples.learning.diff_mujoco_rl.tasks.s2_dex_inhand_cube",
        "s2_dex_inhand_cube",
    ),
    "DiffMuJoCoArmPegInsert-v1": (
        "examples.learning.diff_mujoco_rl.tasks.s3_arm_peg_insert",
        "s3_arm_peg_insert",
    ),
    "DiffMuJoCoQuadrupedTrack-v1": (
        "examples.learning.diff_mujoco_rl.tasks.s4_quadruped_track",
        "s4_quadruped_track",
    ),
    "DiffMuJoCoForceSlide-v1": (
        "examples.learning.diff_mujoco_rl.tasks.s5_force_slide",
        "s5_force_slide",
    ),
}

SUPERMIMIC_ENV_SPECS: dict[str, tuple[str, str]] = {
    "DiffMuJoCoARX5BoxInBin-v1": (
        "examples.learning.diff_mujoco_rl.supermimic.tasks.t1_box_in_bin",
        "box_in_bin",
    ),
    "DiffMuJoCoARX5Lemon-v1": (
        "examples.learning.diff_mujoco_rl.supermimic.tasks.t2_lemon",
        "lemon",
    ),
    "DiffMuJoCoARX5Square-v1": (
        "examples.learning.diff_mujoco_rl.supermimic.tasks.t3_square",
        "square",
    ),
    "DiffMuJoCoARX5MugHang-v1": (
        "examples.learning.diff_mujoco_rl.supermimic.tasks.t4_mug_hang",
        "mug_hang",
    ),
    "DiffMuJoCoARX5Drawer-v1": (
        "examples.learning.diff_mujoco_rl.supermimic.tasks.t5_drawer",
        "drawer",
    ),
}

ALL_REGISTERED_ENV_NAMES: tuple[str, ...] = tuple(
    (*DIFF_MUJOCO_ENV_SPECS.keys(), *SUPERMIMIC_ENV_SPECS.keys())
)


def _make_standard_factory(module_path: str):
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
        options = (
            {"device": str(dev)}
            if "device" in signature(mod.make_env).parameters
            else {}
        )
        return mod.make_env(
            **options,
            num_envs=int(num_envs),
            precision_mode=str(precision_mode),
            seed=int(seed),
        )

    return _factory


def _make_arx5_factory(module_path: str):
    def _factory(
        *,
        num_envs: int = 64,
        device: torch.device | str = "cuda:0",
        precision_mode: str = "fp32_refined",
        seed: int = 0,
        bank_seed: int | None = None,
    ) -> Any:
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError(
                "Differentiable ARX5 MuJoCo environments require a CUDA device."
            )
        torch.cuda.set_device(dev)
        mod = importlib.import_module(module_path)
        return mod.make_env(
            num_envs=int(num_envs),
            precision_mode=str(precision_mode),
            seed=int(seed),
            bank_seed=int(seed) if bank_seed is None else int(bank_seed),
        )

    return _factory


def register_all_envs() -> tuple[str, ...]:
    """Register the DiffMuJoCo learning_envs and the ``cuda_graph_shac`` BPTT plugin."""
    # Register the CUDA-Graph SHAC BPTT strategy ("cuda_graph_shac" / "cg_shac").
    import examples.learning.diff_mujoco_rl.core.cuda_graph_bptt  # noqa: F401

    for env_name, (module_path, _) in DIFF_MUJOCO_ENV_SPECS.items():
        register_learning_env(
            env_name,
            _make_standard_factory(module_path),
            override=True,
        )
    for env_name, (module_path, _) in SUPERMIMIC_ENV_SPECS.items():
        register_learning_env(
            env_name,
            _make_arx5_factory(module_path),
            override=True,
        )
    return ALL_REGISTERED_ENV_NAMES
