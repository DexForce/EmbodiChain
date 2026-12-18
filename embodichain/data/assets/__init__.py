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

"""Preset configuration objects for scene assets (robots, end-effectors, objects, materials, sensors, planners, solvers, demo scenes and task bundles) ready to reference from task configs."""

from __future__ import annotations

from importlib.util import find_spec as _find_spec

from . import locomotion_assets, robot_assets, so101_assets, w1_assets
from .materials import *
from .demo_assets import *
from .obj_assets import *
from .scene_assets import *
from .solver_assets import *
from .planner_assets import *
from .task_assets import *
from .rl_assets import *

# Legacy robot aliases resolve into the optional distribution. Core datasets
# in the same modules are available in either installation.
_extension_spec = _find_spec("embodichain.extensions")
_official_extensions_available = (
    _extension_spec is not None and _extension_spec.origin is not None
)
for _module in (w1_assets, robot_assets, locomotion_assets, so101_assets):
    for _name in _module.__all__:
        if _official_extensions_available or _name in vars(_module):
            globals()[_name] = getattr(_module, _name)
