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

"""Dataset resolution, asset-download helpers, preset asset registries, and shared constants/enums used by simulation tasks and training pipelines."""

from __future__ import annotations

import os
from importlib import import_module
from typing import TYPE_CHECKING, Any

from .constants import EMBODICHAIN_DEFAULT_DATABASE_ROOT
from .default_materials import get_default_material_info, list_default_materials
from .resources import snapshot_urdf_resources

if TYPE_CHECKING:
    from .dataset import (
        DEFAULT_DATA_MODULES,
        EmbodiChainDataset,
        get_data_class,
        get_data_path,
    )

database_dir = EMBODICHAIN_DEFAULT_DATABASE_ROOT
database_2d_dir = os.path.join(database_dir, "2dasset")
database_agent_prompt_dir = os.path.join(database_dir, "agent_prompt")
database_demo_dir = os.path.join(database_dir, "demostration")

__all__ = [
    "assets",
    "snapshot_urdf_resources",
    "EMBODICHAIN_DEFAULT_DATABASE_ROOT",
    "database_dir",
    "database_2d_dir",
    "database_agent_prompt_dir",
    "database_demo_dir",
    "EmbodiChainDataset",
    "DEFAULT_DATA_MODULES",
    "get_data_class",
    "get_data_path",
    "list_default_materials",
    "get_default_material_info",
]


def __getattr__(name: str) -> Any:
    if name == "assets":
        # Providers import the dataset base while their classes are being defined.
        value = import_module(".assets", __name__)
    elif name in (
        "DEFAULT_DATA_MODULES",
        "EmbodiChainDataset",
        "get_data_class",
        "get_data_path",
    ):
        # Load Open3D only when a dataset export is accessed.
        value = getattr(import_module(".dataset", __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
