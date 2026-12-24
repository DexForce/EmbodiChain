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

"""Domain-randomization event functors (physics, visual, spatial, geometry).

Implemented as event functors registered via ``EventCfg`` and dispatched by ``EventManager`` at startup / reset / interval modes.
"""

from .calibrated import *  # noqa: F401, F403
from .physics import *  # noqa: F401, F403
from .visual import *  # noqa: F401, F403
from .spatial import *  # noqa: F401, F403
from .geometry import *  # noqa: F401, F403

"""
Randomization are all implemented as Event functors.
"""
