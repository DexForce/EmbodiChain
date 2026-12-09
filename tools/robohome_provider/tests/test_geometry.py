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

from __future__ import annotations
import math
import pytest
from embodichain_robohome.collisions import check_fixtures


def test_support_contact_and_rotated_overlap():
    support = dict(center=[0, 0, 0.5], half_extents=[1, 0.15, 0.5], yaw_rad=math.pi / 2)
    item = dict(center=[0, 0.9, 1.1], half_extents=[0.1, 0.1, 0.1])
    bodies = {"support": [support], "item": [item]}
    check_fixtures(bodies, {"item"})
    item["center"][2] -= 0.01
    with pytest.raises(ValueError, match="penetrates"):
        check_fixtures(bodies, {"item"})
    item["center"][0] = 0.5
    check_fixtures(bodies, {"item"})
