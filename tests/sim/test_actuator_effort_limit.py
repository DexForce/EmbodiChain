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

"""The opt-in actuator effort limit authors the MuJoCo actuator force range."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.no_sim


def _compile(**drive: Any) -> dict[str, Any]:
    from embodichain.lab.sim.cfg import ArticulationCfg, JointDrivePropertiesCfg
    from embodichain.lab.sim.spawn.descriptors import _compile_joint_properties

    cfg = ArticulationCfg(
        joint_drive_props=JointDrivePropertiesCfg.from_dict(
            {
                "backend": "newton",
                "target_mode": "position",
                "stiffness": 3.0,
                "damping": 0.1,
                **drive,
            }
        )
    )
    desc = SimpleNamespace(
        joints=[SimpleNamespace(name="proximal"), SimpleNamespace(name="distal")]
    )
    drives, *_ = _compile_joint_properties(desc, cfg, newton_solver_type="dexuni")
    return {name: newton for name, (_, newton) in drives.items()}


def test_actuator_effort_limit_is_opt_in() -> None:
    limits = {"proximal": 0.5, "distal": 0.9}
    for name, newton in _compile(max_effort=limits).items():
        assert newton.actuator_forcerange is None, name

    limited = _compile(max_effort=limits, actuator_effort_limit=True)
    for name, limit in limits.items():
        assert limited[name].actuator_forcerange == (-limit, limit)
        assert limited[name].actuator_forcelimited is True

    partial = _compile(max_effort={"proximal": 0.5}, actuator_effort_limit=True)
    assert partial["proximal"].actuator_forcerange == (-0.5, 0.5)
    assert partial["distal"].actuator_forcerange is None


def test_actuator_effort_limit_requires_max_effort() -> None:
    with pytest.raises(ValueError, match="requires max_effort"):
        _compile(actuator_effort_limit=True)
