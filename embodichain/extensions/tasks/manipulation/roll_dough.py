# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Flatten a dough volume in two passes with a passive roller."""

from __future__ import annotations

from embodichain.lab.gym.utils.registration import register_env

from ._w1_mpm import _W1MPMEnv
from ._w1_mpm_program import _W1ProgramFactory

__all__ = ["RollDoughW1MPMEnv"]


@register_env(
    "RollDough-DexforceW1V030-DexUni-v1",
    max_episode_steps=421,
    task_program_adapter_factory=_W1ProgramFactory("roll_dough"),
)
class RollDoughW1MPMEnv(_W1MPMEnv):
    """Flatten a dough volume in two passes with a passive roller."""

    task = "roll_dough"
