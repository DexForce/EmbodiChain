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

"""Clearpath Ridgeback chassis from the bundled URDF."""

from __future__ import annotations

from typing import Any, ClassVar

from embodichain.data import get_data_path
from embodichain.data.urdf import materialize_urdf_subtree
from embodichain.utils import configclass

from .._native_urdf import _NativeUrdfCfg

__all__ = ["RidgeBackCfg"]


@configclass
class RidgeBackCfg(_NativeUrdfCfg):
    """Configure the Ridgeback chassis with its native fixed wheel geometry."""

    _catalog_id = "RidgeBack"
    _asset_path = "RidgeBack/RidgeBack.urdf"
    _fixed_base = False

    def _resolve_asset(self, options: dict[str, Any]) -> str:
        source = super()._resolve_asset(options)
        if options.get("fpath"):
            return source
        derivative = materialize_urdf_subtree(
            source,
            "base_link",
            mesh_paths={
                "../Visual/ridge_back.dae": get_data_path(
                    "RidgeBack/Visual/ridge_back.dae"
                ),
                "../Collision/ridge_back.stl": get_data_path(
                    "RidgeBack/Collision/ridge_back.stl"
                ),
            },
        )
        return self._assemble_derivative(str(derivative), component_type="chassis")
