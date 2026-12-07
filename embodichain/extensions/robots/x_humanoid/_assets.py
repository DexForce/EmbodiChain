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

"""Prepare the URDF entry points from locally supplied X-Humanoid archives."""

from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import ClassVar

import open3d as o3d

from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.data.dataset import EmbodiChainDataset, _dataset_download_lock

__all__ = []


class _XHumanoidSourceAsset(EmbodiChainDataset):
    archive_name: ClassVar[str]
    archive_md5: ClassVar[str]
    source_directory: ClassVar[str]
    ros_package: ClassVar[str]
    urdf_name: ClassVar[str]

    def __init__(self, data_root: str | None = None) -> None:
        root = Path(data_root or EMBODICHAIN_DEFAULT_DATA_ROOT).expanduser().resolve()
        source = root / "source" / self.archive_name
        cached = root / "download" / self.cache_prefix / source.name
        if not source.is_file() and not cached.is_file():
            raise FileNotFoundError(
                f"Place the {self.cache_prefix} source archive at {source}."
            )
        descriptor = o3d.data.DataDescriptor(source.as_uri(), self.archive_md5)
        super().__init__(self.cache_prefix, descriptor, str(root))

        with _dataset_download_lock(str(root), self.cache_prefix):
            directory = Path(self.extract_dir)
            original = directory / "urdf" / self.urdf_name
            portable = original.read_bytes().replace(
                f'filename="package://{self.ros_package}/meshes/'.encode(),
                b'filename="meshes/',
            )
            target = directory / self.urdf_name
            if target.is_file() and target.read_bytes() == portable:
                return
            with NamedTemporaryFile(dir=directory, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    stream.write(portable)
                    stream.close()
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)

    @property
    def extract_dir(self) -> str:
        """Return the model directory with the portable URDF beside its meshes."""
        return str(Path(super().extract_dir) / self.source_directory)
