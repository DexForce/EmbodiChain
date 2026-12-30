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

"""Differentiable Kuka-Allegro object reorientation, following the Isaac Lab task."""

from __future__ import annotations

from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_kuka import (
    DiffKukaAllegroEnv,
)
from embodichain.lab.gym.utils.registration import register_env

__all__ = ["DiffKukaAllegroReorientEnv"]


@register_env(
    "DiffKukaAllegroReorient-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffKukaAllegroReorientEnv(DiffKukaAllegroEnv):
    """Grasp an object on a table and bring it to a commanded position and orientation.

    Progress and success count both the distance and the angle to the commanded
    pose; see :class:`DiffKukaAllegroEnv` for the scene, observation and options."""

    _REORIENT = True
