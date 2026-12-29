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

"""Standalone joint-space gripper presets."""

from __future__ import annotations

from collections.abc import Mapping
import re

from embodichain.utils import configclass

from ..._native_urdf import _NativeJointSpaceGripperCfg
from ._gripper_defaults import get_gripper_defaults

__all__ = ["ChangingTekCTM2F110Cfg"]


@configclass
class ChangingTekCTM2F110Cfg(_NativeJointSpaceGripperCfg):
    """Configure the ChangingTek CTM2F110 using native joint-space commands."""

    @classmethod
    def get_gripper_defaults(cls, variant: str | None = None) -> dict[str, object]:
        """Return the authored joint-space defaults without asset access."""
        return get_gripper_defaults(variant)

    def _build_defaults(self, init_dict: dict[str, object] | None = None) -> None:
        """Keep the pad contact response local to this hand and overridable."""
        from embodichain.lab.sim.cfg import link_attrs_from_dict

        super()._build_defaults(init_dict)
        # Keep the native contact settings only on pads without a user group.
        if "pad_links" in (init_dict or {}) and self.pad_links is None:
            return
        pads = list(self.pad_links or ("left_pad", "right_pad"))
        groups = (init_dict or {}).get("link_attrs")
        if isinstance(groups, Mapping):
            for name, group in groups.items():
                if name == "zh_pads":
                    continue
                patterns = (
                    group.get("link_names_expr", ())
                    if isinstance(group, Mapping)
                    else getattr(group, "link_names_expr", ())
                )
                if isinstance(patterns, str):
                    patterns = [patterns]
                pads = [
                    pad
                    for pad in pads
                    if not any(re.fullmatch(pattern, pad) for pattern in patterns)
                ]
        if not pads:
            return
        self.link_attrs = link_attrs_from_dict(
            {
                "zh_pads": {
                    "link_names_expr": pads,
                    "attrs": {
                        "collision_props": {
                            "backend": "newton",
                            "priority": 1,
                            "condim": 4,
                        },
                        "material_props": {
                            "backend": "newton",
                            "torsional_friction": 0.01,
                            "solref": (0.005, 1.0),
                            "solimp": (0.99, 0.999, 0.001, 0.5, 2.0),
                        },
                    },
                }
            }
        )
