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

"""Official task environments for EmbodiChain.

Importing this package triggers auto-registration of all task environments
via recursive module import. Each task-named module executes its
``@register_env`` decorator, registering the environment in gymnasium's global
registry.
"""

from __future__ import annotations

from embodichain.lab.gym.utils.gym_utils import register_manager_modules

from .utils.importer import import_packages

__all__: list[str] = []

_BLACKLIST = [
    "utils",
    *(
        f"locomotion.tracking.{name}"
        for name in (
            "_training",
            "_storage",
            "evaluation",
            "workflow",
            "_config",
            "_components",
            "_world",
        )
    ),
]

register_manager_modules(
    [
        "embodichain.extensions.tasks.manipulation.assembly.functors",
        "embodichain.extensions.tasks.manipulation.assembly._control",
        "embodichain.extensions.tasks.manipulation.assembly._state",
        "embodichain.extensions.tasks.locomotion.managers.observations",
        "embodichain.extensions.tasks.locomotion.managers.rewards",
    ]
)

import_packages(__name__, _BLACKLIST)
