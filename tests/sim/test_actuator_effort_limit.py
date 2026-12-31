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


def _compile(*, solver: str | None = "dexuni", **drive: Any) -> dict[str, Any]:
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
    drives, *_ = _compile_joint_properties(desc, cfg, newton_solver_type=solver)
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


def test_actuator_effort_limit_rejects_implicit_robot_default_and_invalid_values() -> (
    None
):
    from embodichain.lab.sim.cfg import RobotCfg
    from embodichain.lab.sim.spawn.descriptors import _compile_joint_properties

    desc = SimpleNamespace(
        joints=[SimpleNamespace(name="proximal"), SimpleNamespace(name="distal")]
    )
    # RobotCfg supplies the implicit 1e10 sentinel default; actuator_effort_limit
    # must reject it rather than writing (-1e10, 1e10) onto the actuator.
    implicit_cfg = RobotCfg.from_dict(
        {
            "joint_drive_props": {
                "backend": "newton",
                "target_mode": "position",
                "actuator_effort_limit": True,
            }
        }
    )
    assert not implicit_cfg.joint_drive_props.has_explicit_max_effort
    with pytest.raises(ValueError, match="requires max_effort"):
        _compile_joint_properties(desc, implicit_cfg, newton_solver_type="dexuni")

    # Explicit all-joints override on RobotCfg is accepted.
    explicit_cfg = RobotCfg.from_dict(
        {
            "joint_drive_props": {
                "backend": "newton",
                "target_mode": "position",
                "max_effort": {".*": 10.0},
                "actuator_effort_limit": True,
            }
        }
    )
    drives, *_ = _compile_joint_properties(
        desc, explicit_cfg, newton_solver_type="dexuni"
    )
    assert drives["proximal"][1].actuator_forcerange == (-10.0, 10.0)
    assert drives["proximal"][1].actuator_forcelimited is True

    for invalid in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite nonnegative"):
            _compile(max_effort=invalid, actuator_effort_limit=True)


@pytest.mark.parametrize("solver", ["dexuni", "mujoco_warp", "mjwarp"])
def test_actuator_effort_limit_accepts_mujoco_backed_newton_solvers(
    solver: str,
) -> None:
    drives = _compile(solver=solver, max_effort=0.5, actuator_effort_limit=True)
    assert drives["proximal"].actuator_forcerange == (-0.5, 0.5)
    assert drives["proximal"].actuator_forcelimited is True


def test_actuator_effort_limit_rejects_default_and_non_mujoco_solvers() -> None:
    with pytest.raises(ValueError, match="Newton backend"):
        _compile(solver=None, max_effort=0.5, actuator_effort_limit=True)

    for solver in ("xpbd", "featherstone", "semi_implicit", "dexunicha"):
        with pytest.raises(ValueError, match="MuJoCo-backed Newton solver"):
            _compile(solver=solver, max_effort=0.5, actuator_effort_limit=True)


def test_configure_articulation_desc_writes_actuator_effort_limit_and_guards_dexsim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import dexsim
    import numpy as np
    from dexsim.spawn import ArticulationDesc, JointDesc, LinkDesc
    from embodichain.lab.sim.cfg import ArticulationCfg, JointDrivePropertiesCfg
    from embodichain.lab.sim.spawn import descriptors as desc_mod

    cfg = ArticulationCfg(
        asset_physics_mode="overlay",
        joint_drive_props=JointDrivePropertiesCfg.from_dict(
            {
                "backend": "newton",
                "target_mode": "position",
                "stiffness": 3.0,
                "damping": 0.1,
                "max_effort": {"proximal": 0.5},
                "actuator_effort_limit": True,
            }
        ),
    )
    identity = np.eye(4, dtype=np.float32)
    desc = ArticulationDesc(
        name="robot",
        links=[
            LinkDesc("base", "", identity),
            LinkDesc("tip", "base", identity),
        ],
        joints=[
            JointDesc("proximal", "base", "tip", dexsim.engine.JointType.REVOLUTE),
        ],
        root_link_name="base",
    )
    desc_mod.configure_articulation_desc(desc, cfg, newton_solver_type="dexuni")
    resolved = desc.get_joint_desc("proximal").newton
    assert resolved.actuator_forcerange == (-0.5, 0.5)
    assert resolved.actuator_forcelimited is True

    class _LegacyNewtonJointDesc:
        def __init__(self) -> None:
            self.target_ke = None
            self.target_kd = None
            self.damping = None
            self.effort_limit = None
            self.velocity_limit = None
            self.friction = None
            self.limit_ke = None
            self.limit_kd = None

    monkeypatch.setattr(desc_mod, "NewtonJointDesc", _LegacyNewtonJointDesc)
    with pytest.raises(RuntimeError, match="actuator_forcerange"):
        desc_mod._compile_joint_properties(desc, cfg, newton_solver_type="dexuni")
