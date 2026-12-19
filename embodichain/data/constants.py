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
from __future__ import annotations


import os
from pathlib import Path

__all__ = [
    "EMBODICHAIN_DOWNLOAD_PREFIX",
    "EMBODICHAIN_DEFAULT_DATA_ROOT",
    "EMBODICHAIN_DEFAULT_DATASET_ROOT",
    "EMBODICHAIN_DEFAULT_DATABASE_ROOT",
]

_NMG_REPO_ID = "GS-World/nmg"

EMBODICHAIN_DOWNLOAD_PREFIX = (
    os.environ.get("EMBODICHAIN_DOWNLOAD_PREFIX")
    or "https://hf-mirror.com/datasets/DexForceAI/embodichain_data/resolve/main/"
)
# Some consumers append "robot_assets/..." directly, so always end with "/".
if not EMBODICHAIN_DOWNLOAD_PREFIX.endswith("/"):
    EMBODICHAIN_DOWNLOAD_PREFIX += "/"
EMBODICHAIN_DEFAULT_DATA_ROOT = os.environ.get(
    "EMBODICHAIN_DATA_ROOT", str(Path.home() / ".cache" / "embodichain_data")
)
EMBODICHAIN_DEFAULT_DATASET_ROOT = os.environ.get(
    "EMBODICHAIN_DATASET_ROOT", str(Path.home() / ".cache" / "embodichain_datasets")
)
EMBODICHAIN_DEFAULT_DATABASE_ROOT = str(
    Path.home() / ".cache" / "embodichain" / "database"
)
