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

"""Read robot state in, and attach controllers to, a borrowed DexSim session.

``run`` (robot state) stays the package entry point. Controllers attach through
the submodules, e.g. ``Session.invoke("embodichain.lab.sim.dexsim_session.policies", ...)``.
"""

from __future__ import annotations

from .robot_state import read_robot_state, run

__all__ = ["read_robot_state", "run"]
