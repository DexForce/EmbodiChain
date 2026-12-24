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

"""Check active-to-full hand mapping and FK with analytical joint poses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from embodichain.compute.kinematics.hand import HandFK

_HAND = """<robot name="mimic">
<link name="palm"/><link name="prox"/><link name="dist"/><link name="fixed"/><link name="tip"/>
<joint type="prismatic" name="last">
<parent link="dist"/><child link="tip"/>
<axis xyz="0 1 0"/><limit lower="0" upper="0.5"/>
<mimic joint="follower" multiplier="2" offset="0.1"/></joint>
<joint type="revolute" name="yaw"><parent link="palm"/><child link="fixed"/>
<axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>
<joint type="prismatic" name="slide"><parent link="fixed"/><child link="prox"/>
<limit lower="0" upper="0.8"/></joint>
<joint type="prismatic" name="follower"><parent link="prox"/><child link="dist"/>
<axis xyz="0 0 1"/><limit lower="0" upper="0.5"/>
<mimic joint="slide" multiplier="-1" offset="0.3"/></joint>
</robot>"""


def test_mimic_chain_tightens_limits_and_preserves_full_urdf_order(
    tmp_path: Path,
) -> None:
    path = tmp_path / "hand.urdf"
    path.write_text(_HAND)
    kin = HandFK(path, active_names=("slide", "yaw"))
    assert kin.full_names == ("last", "yaw", "slide", "follower")
    np.testing.assert_allclose(kin.limits, [[0.1, 0.3], [-2, 2]])
    inputs = np.array([[0.2, np.pi / 2], [0.3, 0]])
    np.testing.assert_allclose(
        kin.expand(inputs), [[0.3, np.pi / 2, 0.2, 0.1], [0.1, 0.0, 0.3, 0.0]]
    )
    tips = kin.fk(inputs)[:, kin.link_names.index("tip")]
    np.testing.assert_allclose(
        tips[:, :3, 3], [[-0.3, 0.2, 0.1], [0.3, 0.1, 0.0]], atol=1e-15
    )
    np.testing.assert_allclose(
        tips[0, :3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-15
    )
    assert path.read_text() == _HAND
    with pytest.raises(ValueError, match="slide"):
        kin.fk([0.05, 0.0])  # Only the chained follower violates its limit.


@pytest.mark.parametrize("ref", ["unknown", "last"])
def test_invalid_mimic_dependency_fails_before_fk(tmp_path: Path, ref: str) -> None:
    path = tmp_path / "bad.urdf"
    path.write_text(_HAND.replace('mimic joint="slide"', f'mimic joint="{ref}"'))
    with pytest.raises(ValueError, match="mimic target"):
        HandFK(path)
