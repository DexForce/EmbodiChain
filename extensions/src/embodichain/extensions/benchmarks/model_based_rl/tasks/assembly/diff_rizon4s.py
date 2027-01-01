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

"""Mesh a gear using a Rizon 4s with a 100 mm parallel gripper."""

from __future__ import annotations

from embodichain.lab.gym.utils.registration import register_env

from ._cad_assembly import CADAssemblyEnv

__all__ = ["DiffRizon4sEnv"]


@register_env("DiffRizon4s-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffRizon4sEnv(CADAssemblyEnv):
    """Mesh a gear using a Rizon 4s with a 100 mm parallel gripper."""

    _task = "rizon4s"
