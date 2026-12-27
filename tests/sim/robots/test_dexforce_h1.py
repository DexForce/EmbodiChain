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

"""Check the DexForce H1 preset against its 31-joint asset."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Literal
import xml.etree.ElementTree as ET

import pytest
import trimesh

from embodichain.data import get_data_path
from embodichain.extensions.robots import DexforceH1Cfg, motion as robot_motion
from embodichain.extensions.robots._catalog import ROBOT_CONFIGS
from embodichain.extensions.robots.dexforce.h1 import _appearance, motion
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.robot_registry import resolve_robot_cfg


@pytest.fixture
def h1_appearance_asset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise material preparation and caching without downloading h1.zip."""
    from embodichain.data import constants
    from scripts.tools.prepare_dexforce_h1_assets import _align_plastics

    # Supply source materials, then let the production converter author the
    # palette textures and UVs. Each shell mesh needs its own cache entry.
    scene = trimesh.Scene()
    for name in ("塑胶", "塑胶 (1)", "塑胶 (2)"):
        mesh = trimesh.creation.box()
        mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                name=name, baseColorFactor=[0, 0, 0, 255], roughnessFactor=0.15
            )
        )
        scene.add_geometry(mesh)
    prepared = _align_plastics(scene.export(file_type="glb"))
    root = tmp_path / "DexforceH1"
    (root / "glb").mkdir(parents=True)
    model = ET.parse(Path(__file__).parents[2] / "fixtures/kinematics/dexforce_h1.urdf")
    # The prepared model has 25 shell meshes, including the head.
    for link in model.findall("link[inertial]")[-25:]:
        filename = f"glb/{link.attrib['name']}.glb"
        geometry = ET.SubElement(ET.SubElement(link, "visual"), "geometry")
        ET.SubElement(geometry, "mesh", filename=filename)
        (root / filename).write_bytes(prepared)
    model.write(root / "h1.urdf", encoding="utf-8")
    monkeypatch.setattr(constants, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(_appearance, "EMBODICHAIN_DEFAULT_DATA_ROOT", tmp_path)


@pytest.mark.no_sim
@pytest.mark.usefixtures("h1_appearance_asset")
@pytest.mark.parametrize(
    ("appearance", "shell_rgb"),
    [("yellow", (248, 195, 73)), ("white", (232, 231, 225))],
)
def test_dexforce_h1_plastics_use_catalog_palette(
    appearance: str,
    shell_rgb: tuple[int, int, int],
) -> None:
    """Read each shell finish and its trim with an independent GLB reader."""
    cfg = resolve_robot_cfg("DexforceH1", variant=appearance)
    if appearance == "white":
        assert cfg.to_dict()["fpath"] == "DexforceH1/h1.urdf"
    scene = trimesh.load_scene(
        Path(cfg.fpath).parent / "glb/head_y_link.glb", process=False
    )
    visuals = {
        mesh.visual.material.name: mesh.visual for mesh in scene.geometry.values()
    }
    for name, rgb in (("塑胶 (2)", shell_rgb), ("塑胶", (46, 46, 46))):
        visual = visuals[name]
        material = visual.material
        assert material.baseColorTexture.getpixel((0, 0)) == rgb
        assert material.baseColorFactor.tolist() == [255, 255, 255, 255]
        assert material.metallicFactor == 0.0
        assert material.roughnessFactor == pytest.approx(0.408248290463863)
        assert visual.uv is not None

    visor = visuals["塑胶 (1)"].material
    assert visor.baseColorFactor.tolist() == [0, 0, 0, 255]
    assert visor.roughnessFactor == pytest.approx(0.15)


@pytest.mark.no_sim
@pytest.mark.usefixtures("h1_appearance_asset")
def test_dexforce_h1_white_appearance_round_trips() -> None:
    """Check the white cache, the canonical URDF and selection after serialization."""
    source = Path(get_data_path("DexforceH1/h1.urdf"))
    cfg = resolve_robot_cfg("DexforceH1", {"appearance": "white", "fpath": str(source)})
    assert cfg.appearance == "white"
    assert Path(cfg.fpath).read_bytes() == source.read_bytes()
    fields = cfg.copy().to_dict()
    assert fields["fpath"] == str(source)
    assert DexforceH1Cfg.from_dict(fields).fpath == cfg.fpath
    yellow = DexforceH1Cfg.from_dict({**fields, "appearance": "yellow"})
    assert yellow.fpath == str(source)
    assert RobotCfg.from_dict(yellow.to_dict()).to_dict() == yellow.to_dict()


@pytest.mark.no_sim
@pytest.mark.usefixtures("h1_motion_asset")
def test_h1_motion_collisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the motion preset suppresses imported visual collision proxies."""
    default = resolve_robot_cfg("DexforceH1")
    source = Path(default.fpath)
    original = source.read_bytes()
    model = ET.fromstring(original)
    # Both foot models must preserve the catalogued controller ordering and
    # the limits of the offline physics reference.
    spec = ROBOT_CONFIGS["DexforceH1"]
    limits = {
        joint.attrib["name"]: joint.find("limit").attrib
        for joint in model.findall("joint[@type='revolute']")
    }
    assert len(limits) == spec["dof"] == 31
    assert spec["control_parts"] == {
        name: len(ids) for name, ids in default.control_parts.items()
    }
    assert default.joint_drive_props.max_effort == {
        name: float(limit["effort"]) for name, limit in limits.items()
    }
    assert default.joint_drive_props.max_velocity == {
        name: float(limit["velocity"]) for name, limit in limits.items()
    }
    chains = default.build_pk_serial_chain()
    assert chains.keys() == {"left_arm", "right_arm"}
    for part, chain in chains.items():
        assert chain.get_joint_parameter_names() == default.control_parts[part]

    visual_only = {
        link.attrib["name"]
        for link in model.findall("link")
        if link.find("visual") is not None and link.find("collision") is None
    }
    assert len(visual_only) == 13
    monkeypatch.setattr(robot_motion, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(tmp_path))
    box = motion.h1_motion_robot_cfg()
    spheres = motion.h1_motion_robot_cfg(foot_collision="spheres")
    for cfg in (box, spheres):
        cfg.validate()
        assert cfg.control_parts == default.control_parts
        assert {
            joint for group in cfg.control_parts.values() for joint in group
        } == limits.keys()
        assert not cfg.root_props.fixed_base and cfg.root_props.self_collision_enabled
        (group,) = cfg.link_attrs.values()
        assert set(group.link_names_expr) == visual_only | {"imu_link"}
        assert all(
            model.find(f"link[@name='{name}']/collision") is None
            for name in group.link_names_expr
        )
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
def test_h1_sphere_contacts_without_visual_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The physics-only training URDF must work in an empty data root."""
    monkeypatch.setattr(robot_motion, "EMBODICHAIN_DEFAULT_DATA_ROOT", tmp_path)
    source = tmp_path / "h1.urdf"
    source.write_bytes(
        (
            Path(__file__).parents[2] / "fixtures/kinematics/dexforce_h1.urdf"
        ).read_bytes()
    )
    cfg = motion.h1_motion_robot_cfg(fpath=str(source), foot_collision="spheres")
    derived = Path(cfg.fpath)
    assert len(ET.parse(derived).findall("link/collision/geometry/sphere")) == 20
    assert not (derived.parent / "glb").is_symlink()
    renamed = tmp_path / "renamed.urdf"
    renamed.write_bytes(source.read_bytes())
    second = motion.h1_motion_robot_cfg(fpath=str(renamed), foot_collision="spheres")
    assert Path(second.fpath).read_bytes() == derived.read_bytes()
    assert Path(second.fpath).name == renamed.name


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
    import numpy as np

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
            from embodichain.extensions.robots.motion import load_retarget_rig
            from embodichain.lab.sim.motion.solvers.retargeting._projection import (
                collision_model,
            )

            rig = load_retarget_rig("dexforce/h1")
            offline = collision_model(rig.asset, rig.root, rig.capsule_length)
            for body in range(1, model.nbody):
                if not model.body_geomnum[body]:
                    continue
                link = model.body(body).name.removeprefix("arena_0_")
                ids = offline.geom_bodyid == offline.body(link).id
                online = model.geom_bodyid == body
                np.testing.assert_array_equal(
                    offline.geom_type[ids], model.geom_type[online]
                )
                width = 1 if model.geom_type[online][0] == mjtGeom.mjGEOM_SPHERE else 2
                np.testing.assert_allclose(
                    offline.geom_size[ids, :width],
                    model.geom_size[online, :width],
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    offline.geom_pos[ids], model.geom_pos[online], atol=1e-6
                )
    finally:
        sim.close()


@pytest.mark.no_sim
def test_dexforce_h1_rejects_unknown_appearance() -> None:
    with pytest.raises(ValueError, match="DexforceH1 appearance 'blue'"):
        DexforceH1Cfg.from_dict({"appearance": "blue"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-m", "no_sim"]))
