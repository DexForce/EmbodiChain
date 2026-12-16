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

"""Source and default output paths for the 3DGS report experiment."""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "ASSETS_DIR",
    "DEFAULT_OUTPUT_ROOT",
    "EXPERIMENT_DIR",
    "PLATFORMS_DIR",
    "PLATFORMS_PACKAGE",
]

EXPERIMENT_DIR = Path(__file__).resolve().parent
_TECH_REPORTS = EXPERIMENT_DIR.parents[2]
ASSETS_DIR = _TECH_REPORTS / "assets" / "rendering" / EXPERIMENT_DIR.name
PLATFORMS_DIR = _TECH_REPORTS / "rendering" / "platforms" / EXPERIMENT_DIR.name
PLATFORMS_PACKAGE = (
    "scripts.benchmark.tech_reports.rendering.platforms.gaussian_splatting"
)
DEFAULT_OUTPUT_ROOT = (
    Path(
        os.environ.get("BENCH_OUTPUT_ROOT")
        or _TECH_REPORTS.parents[2] / "outputs" / "benchmarks" / "3dgs"
    )
    .expanduser()
    .absolute()
)
