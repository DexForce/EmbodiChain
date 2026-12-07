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

"""Load the ready-to-use X-Humanoid asset archives from the local cache."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import open3d as o3d

from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.data.dataset import EmbodiChainDataset

__all__ = []


class _XHumanoidAsset(EmbodiChainDataset):
    archive_name: ClassVar[str]
    archive_md5: ClassVar[str]

    def __init__(self, data_root: str | None = None) -> None:
        root = Path(data_root or EMBODICHAIN_DEFAULT_DATA_ROOT).expanduser().resolve()
        source = root / "source" / self.archive_name
        cached = root / "download" / self.cache_prefix / source.name
        if not source.is_file() and not cached.is_file():
            raise FileNotFoundError(
                f"Place the prepared PBR asset archive at {source}."
            )
        descriptor = o3d.data.DataDescriptor(source.as_uri(), self.archive_md5)
        super().__init__(self.cache_prefix, descriptor, str(root))
