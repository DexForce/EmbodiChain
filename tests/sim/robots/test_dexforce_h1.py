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

"""Check DexForce H1 motion geometry and configuration validation."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Literal
import xml.etree.ElementTree as ET

import pytest

from embodichain.extensions.robots import DexforceH1Cfg
from embodichain.extensions.robots.dexforce.h1 import motion
from embodichain.robot_registry import resolve_robot_cfg


@pytest.mark.no_sim
@pytest.mark.usefixtures("h1_motion_asset")
def test_h1_motion_collisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the motion preset suppresses imported visual collision proxies."""
    default = resolve_robot_cfg("DexforceH1")
    source = Path(default.fpath)
    original = source.read_bytes()
    model = ET.fromstring(original)
    visual_only = {
        link.attrib["name"]
        for link in model.findall("link")
        if link.find("visual") is not None and link.find("collision") is None
    }
    assert len(visual_only) == 13
    monkeypatch.setattr(motion, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(tmp_path))
    box = motion.h1_motion_robot_cfg()
    spheres = motion.h1_motion_robot_cfg(foot_collision="spheres")
    for cfg in (box, spheres):
        cfg.validate()
        assert not cfg.root_props.fixed_base and cfg.root_props.self_collision_enabled
        (group,) = cfg.link_attrs.values()
        assert set(group.link_names_expr) == visual_only
        assert group.attrs.collision_props.collision_enabled is False
    assert Path(box.fpath) == source
    assert len(model.findall("link/collision/geometry/box")) == 2
    derived = Path(spheres.fpath)
    assert derived.is_relative_to(tmp_path)
    pads = ET.parse(derived)
    assert len(pads.findall("link/collision/geometry/capsule")) == 17
    assert not pads.findall("link/collision/geometry/box")
    for side in ("l", "r"):
        foot = pads.find(f"link[@name='{side}_ankle_x_link']")
        contacts = foot.findall("collision")
        assert len(contacts) == 10
        for contact in contacts:
            assert float(contact.find("geometry/sphere").attrib["radius"]) == 0.005
            assert float(contact.find("origin").attrib["xyz"].split()[2]) == -0.036
    for mesh in pads.iter("mesh"):
        name = mesh.attrib["filename"]
        assert (derived.parent / name).samefile(source.parent / name)
    assert source.read_bytes() == original
    assert resolve_robot_cfg("DexforceH1").to_dict() == default.to_dict()


@pytest.mark.no_sim
def test_h1_motion_rejects_unknown_foot_collision() -> None:
    with pytest.raises(ValueError, match="foot_collision"):
        motion.h1_motion_robot_cfg(foot_collision="mesh")


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.subprocess_sim
@pytest.mark.usefixtures("h1_motion_asset")
@pytest.mark.parametrize("foot_collision", ["box", "spheres"])
def test_h1_motion_dexuni_geometry(foot_collision: str) -> None:
    """Check the compiled solver model, where visual meshes used to reappear."""
    # The headless training backend needs its own no-render engine instance.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_check_geometry'](sys.argv[2])",
            str(Path(__file__).resolve()),
            foot_collision,
        ],
        check=True,
    )


def _check_geometry(foot_collision: Literal["box", "spheres"]) -> None:
    from collections import Counter

    from dexsim.engine.newton_physics.backend_registry import get_newton_backend
    from mujoco import mjtGeom

    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            enable_ground_plane=False,
            startup_summary="off",
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                use_cuda_graph=False, solver_cfg={"solver_type": "dexuni"}
            ),
        )
    )
    try:
        sim.add_robot(cfg=motion.h1_motion_robot_cfg(foot_collision=foot_collision))
        sim.prepare()
        model = get_newton_backend(sim.get_world()).mujoco_solver.mj_model
        expected = {mjtGeom.mjGEOM_CAPSULE: 17}
        if foot_collision == "box":
            expected[mjtGeom.mjGEOM_BOX] = 2
        else:
            expected[mjtGeom.mjGEOM_SPHERE] = 20
        assert Counter(mjtGeom(int(kind)) for kind in model.geom_type) == expected
        if foot_collision == "spheres":
            from embodichain.extensions.robots.dexforce.h1.retargeting._projection import (
                Projector,
            )

            # Retargeting uses one common pad layout for both ankle targets.
            Projector(model)
            right = model.body("arena_0_r_ankle_x_link").id
            pad = next(i for i, body in enumerate(model.geom_bodyid) if body == right)
            model.geom_pos[pad, 2] += 0.01
            with pytest.raises(ValueError, match="matching H1 foot pad layouts"):
                Projector(model)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


@pytest.mark.no_sim
def test_dexforce_h1_rejects_unknown_appearance() -> None:
    with pytest.raises(ValueError, match="DexforceH1 appearance 'blue'"):
        DexforceH1Cfg.from_dict({"appearance": "blue"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-m", "no_sim"]))
