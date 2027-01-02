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

"""Insert a mixed batch of round, rectangular and threaded NIST parts."""

from __future__ import annotations

from embodichain.lab.gym.utils.registration import register_env

from ._threaded_assembly import ThreadedAssemblyEnv

__all__ = ["DiffNistEnv"]


@register_env("DiffNist-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffNistEnv(ThreadedAssemblyEnv):
    """Insert a mixed batch of round, rectangular and threaded NIST parts."""

    _task = "nist"
