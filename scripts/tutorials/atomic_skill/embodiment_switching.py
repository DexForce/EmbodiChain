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

"""Reuse the same Atomic Skills with six robots and interchangeable grippers.

Change --robot and --gripper; neither task recipe branches on hardware.
Physical calibration is owned by examples/sim/atomic_skill/embodiments.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.sim.atomic_skill.embodiment_switching import handover, main, pick_place
from examples.sim.atomic_skill.support import run_tutorial

__all__ = ["handover", "main", "pick_place"]


if __name__ == "__main__":
    run_tutorial(main)
