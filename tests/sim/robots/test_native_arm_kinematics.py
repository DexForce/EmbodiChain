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

"""Verify the tool frames supplied by the native robot archives."""

from __future__ import annotations

import pytest
import torch

from embodichain.robot_registry import resolve_robot_cfg


@pytest.mark.slow
@pytest.mark.parametrize(
    "name, position, tool_axis",
    [
        # The E05 stack includes the 156.5 mm wrist offset at Joint6.
        ("HansE05", (0.0, 0.0, 1.1765), (0.0, 0.0, 1.0)),
        # The R900's fixed tool joint rotates local Z onto base X.
        ("KukaKR6R900", (0.98, 0.0, 0.435), (1.0, 0.0, 0.0)),
    ],
)
def test_zero_pose_tool_frame(
    name: str,
    position: tuple[float, float, float],
    tool_axis: tuple[float, float, float],
) -> None:
    """Check both the tool position in metres and the direction of its Z axis."""
    arm = resolve_robot_cfg(name).build_pk_serial_chain()["arm"]
    pose = arm.forward_kinematics(torch.zeros(1, 6)).get_matrix()[0]
    assert pose[:3, 3].tolist() == pytest.approx(position, abs=1e-6)
    assert pose[:3, 2].tolist() == pytest.approx(tool_axis, abs=1e-5)
