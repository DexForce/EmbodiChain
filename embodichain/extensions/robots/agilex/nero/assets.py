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

"""Pinned source URDF and meshes for the AgileX Nero arm."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from .._arm_assets import _AgilexArmAsset, _REVISION

__all__ = ["AgilexNero"]

_ARM_URDF = "nero/urdf/nero_description.urdf"
_FLANGE_XACRO = "nero/urdf/nero_with_flange_description.xacro"
_SOURCE_FILES = {
    _ARM_URDF: "40a01570071775a1c76acc4aa047f3db8d0c2e9daa7b1cabd750c62a90975477",
    _FLANGE_XACRO: "9029e40c95ccc29474bc16a487908313259b49df4d257eb07aab4dd020af480e",
    "nero/meshes/base_link.stl": "540462fb56e52091daa3cd1ad3acc3c19a43f120b2f11bae5a69b32b08c738b6",
    "nero/meshes/flange.stl": "1ae6d1c5af001582a3328564839e8eb5f2acec02e7e2b19e65fc3c43f8a9c95a",
    "nero/meshes/link1.stl": "0e38bf33ce41f04d7e70e471768c00fa144ba4016a878b9a6d8303c319736e09",
    "nero/meshes/link2.stl": "fc9eb85db9fbd351c9f6e119f5fed33c6f0dd3bc3b11698a0f96aaeb2d36c721",
    "nero/meshes/link3.stl": "44c70f731ad5067d608ebebc9e59f3c231988f992dfac6cb01ee7a6bb4b053f1",
    "nero/meshes/link4.stl": "47242e9b5d8b06c912261756f24dddb1e7f54ac6e718232a25889115298b966d",
    "nero/meshes/link5.stl": "dc497f5a9bab2d0d314250134d4ec86617abea7205d122db41b765acdb86ae7e",
    "nero/meshes/link6.stl": "66417d30596e33c890f4f141781023bd3ea15709a502e7f59b30f6676f556022",
    "nero/meshes/link7.stl": "70a2f415358f9e46088673c92bfe78ca5b1072dd73b7ea24464ba3ebb4c3e647",
    "nero/meshes/dae/base_link.dae": "a369d27a339834e4f59cd2b16065d62a37cb8e1bdd503e150787149e998f03f6",
    "nero/meshes/dae/flange.dae": "93b4fd381b2edd42a3ec946567027aa3392c65be2f3f00c5711b86f4070980fa",
    "nero/meshes/dae/link1.dae": "8aafc23509ce76d9c6fdcf8ef49931a8def1b5bfd1f974cbe677031334da9404",
    "nero/meshes/dae/link2.dae": "00b3eb4a91c8efd95f3c161ee5318b66cb3e2fa55dac5c139077cdd67463c2ac",
    "nero/meshes/dae/link3.dae": "cd3f0f08ce02aa36bddc0c89efa7d040b927e589e1816da1fd14417511d2b7bc",
    "nero/meshes/dae/link4.dae": "ea607e157c173ca81d0982a24f2fdd7e98c695d94e0055b58028ce36b09b8708",
    "nero/meshes/dae/link5.dae": "7733ac4afd30e38360e7a7e833b0ed6192d6fd20c99062b636a236f06b8bfb97",
    "nero/meshes/dae/link6.dae": "260e1808d888da15e7e4e417a3ab0340f2223a5ed4b37e330278862096ed6f85",
    "nero/meshes/dae/link7.dae": "8c2498c59bcf574386cbd7e01fd5d81ff2483e26ae2f0e919deec62a04bce77d",
}


class AgilexNero(_AgilexArmAsset):
    """Cache the official bare arm and mounting flange as ``nero.urdf``.

    Args:
        data_root: Optional override for the EmbodiChain asset cache root.
    """

    cache_prefix = f"AgilexNero_{_REVISION[:12]}_v1"

    def __init__(self, data_root: str | None = None) -> None:
        super().__init__(
            data_root,
            source_urdf=_ARM_URDF,
            urdf_md5="9f1d62a3aef69ee71ed5731f0d6d59b9",
            source_files=_SOURCE_FILES,
            output_urdf="nero.urdf",
        )

    def _portable_urdf(self, extracted: Path, source_urdf: str) -> bytes:
        arm = ET.parse(extracted / source_urdf).getroot()
        # The consumer mounts the arm at base_link.
        arm.remove(arm.find("link[@name='world']"))
        arm.remove(arm.find("joint[@name='world_to_base_link']"))
        flange = ET.parse(extracted / _FLANGE_XACRO).getroot()
        arm.append(flange.find("link[@name='flange_link']"))
        arm.append(flange.find("joint[@name='flange_joint']"))
        ET.indent(arm)
        return ET.tostring(arm, encoding="utf-8", xml_declaration=True)
