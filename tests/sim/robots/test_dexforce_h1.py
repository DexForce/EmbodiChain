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
import xml.etree.ElementTree as ET

import pytest
import trimesh

from embodichain.data import get_data_path
from embodichain.extensions.robots import DexforceH1Cfg
from embodichain.extensions.robots._catalog import ROBOT_CONFIGS
from embodichain.extensions.robots.dexforce.h1 import _appearance
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.robot_registry import resolve_robot_cfg


@pytest.mark.no_sim
@pytest.mark.slow
def test_dexforce_h1_preset_matches_asset() -> None:
    """Exercise catalog resolution, source limits, ordered chains and round trips."""
    cfg = resolve_robot_cfg("DexforceH1")
    assert isinstance(cfg, DexforceH1Cfg)
    assert cfg.appearance == "yellow"
    cfg.validate()
    urdf = Path(cfg.fpath)
    model = ET.parse(urdf)
    joints = {
        joint.attrib["name"]: joint.find("limit").attrib
        for joint in model.findall("joint")
        if joint.attrib["type"] == "revolute"
    }
    controlled = [joint for group in cfg.control_parts.values() for joint in group]
    assert len(controlled) == len(joints) == 31
    assert set(controlled) == joints.keys()
    assert not model.findall(".//mimic")
    assert cfg.joint_drive_props.max_effort == {
        name: float(limit["effort"]) for name, limit in joints.items()
    }
    assert cfg.joint_drive_props.max_velocity == {
        name: float(limit["velocity"]) for name, limit in joints.items()
    }
    capsules = {
        collision.attrib["name"]: capsule.attrib
        for collision in model.findall(".//collision")
        if (capsule := collision.find("geometry/capsule")) is not None
    }
    assert len(capsules) == 17
    assert all(
        float(capsule["length"]) > 2 * float(capsule["radius"])
        for capsule in capsules.values()
    )
    assert float(capsules["torso_collision"]["length"]) == pytest.approx(0.41)
    assert float(capsules["l_knee_y_collision"]["length"]) == pytest.approx(0.22)
    for mesh in model.findall(".//mesh"):
        path = (urdf.parent / mesh.attrib["filename"]).resolve()
        assert path.is_relative_to(urdf.parent) and path.is_file()

    spec = ROBOT_CONFIGS["DexforceH1"]
    assert spec["dof"] == 31
    assert spec["control_parts"] == {
        part: len(names) for part, names in cfg.control_parts.items()
    }
    chains = cfg.build_pk_serial_chain()
    assert chains.keys() == {"left_arm", "right_arm"}
    for part, chain in chains.items():
        assert chain.get_joint_parameter_names() == cfg.control_parts[part]

    fields = cfg.to_dict()
    assert RobotCfg.from_dict(fields).to_dict() == fields
    assert DexforceH1Cfg.from_dict(fields).to_dict() == fields


@pytest.mark.no_sim
@pytest.mark.slow
@pytest.mark.parametrize(
    ("appearance", "shell_rgb"),
    [("yellow", (248, 195, 73)), ("white", (232, 231, 225))],
)
def test_dexforce_h1_plastics_use_catalog_palette(
    appearance: str,
    shell_rgb: tuple[int, int, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Read each shell finish and its trim with an independent GLB reader."""
    monkeypatch.setattr(_appearance, "EMBODICHAIN_DEFAULT_DATA_ROOT", tmp_path)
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
@pytest.mark.slow
def test_dexforce_h1_white_appearance_round_trips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the white cache, the canonical URDF and selection after serialization."""
    monkeypatch.setattr(_appearance, "EMBODICHAIN_DEFAULT_DATA_ROOT", tmp_path)
    source = Path(get_data_path("DexforceH1/h1.urdf"))
    cfg = resolve_robot_cfg("DexforceH1", {"appearance": "white", "fpath": str(source)})
    assert cfg.appearance == "white"
    assert Path(cfg.fpath).read_bytes() == source.read_bytes()
    fields = cfg.copy().to_dict()
    assert fields["fpath"] == str(source)
    assert DexforceH1Cfg.from_dict(fields).fpath == cfg.fpath
    assert DexforceH1Cfg.from_dict({**fields, "appearance": "yellow"}).fpath == str(
        source
    )


@pytest.mark.no_sim
def test_dexforce_h1_rejects_unknown_appearance() -> None:
    with pytest.raises(ValueError, match="DexforceH1 appearance 'blue'"):
        DexforceH1Cfg.from_dict({"appearance": "blue"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-m", "no_sim"]))
