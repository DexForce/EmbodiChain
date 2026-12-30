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

"""Asset source and cache identity for UnitreeG1."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

import open3d as o3d

from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.data.dataset import EmbodiChainDataset, _dataset_download_lock
from embodichain.data._locomotion_asset import _LocomotionAsset

__all__ = ["UnitreeG1Locomotion", "UnitreeG1Motion"]


class UnitreeG1Locomotion(_LocomotionAsset):
    """Robot descriptions and dependencies for UnitreeG1Locomotion."""

    archive_md5 = "617102145c54e678bc46f6f9421ee497"


class UnitreeG1Motion(EmbodiChainDataset):
    """Pinned Unitree G1 29-DoF URDF, referenced meshes and upstream license."""

    _source = (
        "https://raw.githubusercontent.com/unitreerobotics/unitree_ros/"
        "adb48c7910ef8404ca34a07df95fc3acbb09f318"
    )

    def __init__(self, data_root: str | None = None) -> None:
        prefix = type(self).__name__
        root = EMBODICHAIN_DEFAULT_DATA_ROOT if data_root is None else data_root
        super().__init__(
            prefix,
            o3d.data.DataDescriptor(
                f"{self._source}/LICENSE", "148f740fa039553edc326ac693b6e1ee"
            ),
            root,
        )
        with _dataset_download_lock(root, prefix):
            self._install_files(Path(self.extract_dir), self._sources())

    @staticmethod
    def _sources() -> dict[str, str]:
        return json.loads(Path(__file__).with_name("motion_sources.json").read_text())

    @staticmethod
    def _matches(target: Path, expected: str) -> bool:
        return target.is_file() and sha256(target.read_bytes()).hexdigest() == expected

    @classmethod
    def _is_complete(cls, directory: Path) -> bool:
        return all(
            cls._matches(directory / name, expected)
            for name, expected in cls._sources().items()
        )

    @classmethod
    def _install_files(cls, directory: Path, sources: dict[str, str]) -> None:
        for name, expected in sources.items():
            target = directory / name
            if cls._matches(target, expected):
                continue
            path = name if name == "LICENSE" else f"robots/g1_description/{name}"
            url = f"{cls._source}/{path}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if sha256(data).hexdigest() != expected:
                raise RuntimeError(f"Source integrity mismatch: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            staging = target.with_suffix(target.suffix + ".part")
            staging.write_bytes(data)
            staging.replace(target)
