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

"""Check the local-archive and kinematics contracts for X-Humanoid presets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from struct import pack, unpack
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest
import torch

from embodichain.data import get_data_class
from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.extensions.robots._catalog import ROBOT_CONFIGS
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.robot_registry import resolve_robot_cfg

pytestmark = pytest.mark.no_sim


def _glb_material_data(path: Path) -> dict:
    with path.open("rb") as stream:
        magic, version, _, length, chunk = unpack("<4sIII4s", stream.read(20))
        assert (magic, version, chunk) == (b"glTF", 2, b"JSON")
        return json.loads(stream.read(length))


def test_local_archive_extracts_embedded_material_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The regular asset loader publishes the packaged visual as-is."""
    cls = get_data_class("XHumanoidTiangong3")
    source = tmp_path / "source" / cls.archive_name
    with pytest.raises(FileNotFoundError, match=str(source)):
        cls(data_root=str(tmp_path))

    source.parent.mkdir()
    urdf = (
        '<robot name="fixture"><link name="pelvis"><visual><geometry>'
        '<mesh filename="visuals/pelvis.glb"/>'
        "</geometry></visual><collision><geometry>"
        '<mesh filename="meshes/pelvis.STL"/>'
        "</geometry></collision></link></robot>"
    )
    pbr = {"baseColorFactor": [0.25, 0.5, 0.75, 1.0]}
    gltf = json.dumps(
        {"asset": {"version": "2.0"}, "materials": [{"pbrMetallicRoughness": pbr}]}
    ).encode()
    gltf += b" " * (-len(gltf) % 4)
    glb = pack("<4sIII4s", b"glTF", 2, 20 + len(gltf), len(gltf), b"JSON") + gltf
    with ZipFile(source, "w") as archive:
        archive.mkdir("visuals")
        archive.mkdir("meshes")
        archive.writestr("tiangong3.urdf", urdf)
        archive.writestr("visuals/pelvis.glb", glb)
        archive.writestr("meshes/pelvis.STL", b"collision fixture")
    monkeypatch.setattr(
        cls, "archive_md5", hashlib.md5(source.read_bytes()).hexdigest()
    )

    directory = Path(cls(data_root=str(tmp_path)).extract_dir)
    entry = directory / "tiangong3.urdf"
    assert entry.read_text() == urdf
    model = ET.parse(entry)
    visual = directory / model.find(".//visual/geometry/mesh").attrib["filename"]
    collision = directory / model.find(".//collision/geometry/mesh").attrib["filename"]
    assert visual.read_bytes() == glb
    assert _glb_material_data(visual)["materials"][0]["pbrMetallicRoughness"] == pbr
    assert collision.read_bytes() == b"collision fixture"
    source.unlink()
    assert Path(cls(data_root=str(tmp_path)).extract_dir) == directory


@pytest.mark.parametrize(
    "robot_id,dof,arm_root,arm_tips,right_wrist",
    [
        (
            "XHumanoidTianyi2Pro",
            21,
            "body_yaw_link",
            ("wrist_roll_l_link", "wrist_roll_r_link"),
            "wrist_roll_r_joinst",
        ),
        (
            "XHumanoidTiangong3",
            31,
            "waist_pitch_link",
            ("left_tcp_link", "right_tcp_link"),
            "wrist_roll_r_joint",
        ),
    ],
)
def test_preset_matches_supplied_urdf(
    robot_id: str,
    dof: int,
    arm_root: str,
    arm_tips: tuple[str, str],
    right_wrist: str,
) -> None:
    """Keep the catalog, articulated joint limits, PK chains and config in sync."""
    try:
        cfg = resolve_robot_cfg(robot_id)
    except FileNotFoundError:
        asset = get_data_class(robot_id)
        data_root = Path(EMBODICHAIN_DEFAULT_DATA_ROOT)
        if (data_root / "source" / asset.archive_name).is_file() or (
            data_root / "download" / asset.cache_prefix / asset.archive_name
        ).is_file():
            raise
        pytest.skip(f"{asset.archive_name} is required for source-model validation")

    cfg.validate()
    path = Path(cfg.fpath)
    model = ET.parse(path)
    limits = {
        joint.attrib["name"]: joint.find("limit").attrib
        for joint in model.findall("joint")
        if joint.attrib["type"] == "revolute"
    }
    controlled = [name for part in cfg.control_parts.values() for name in part]
    spec = ROBOT_CONFIGS[robot_id]
    assert len(controlled) == len(limits) == spec["dof"] == dof
    assert set(controlled) == limits.keys()
    assert spec["control_parts"] == {
        part: len(names) for part, names in cfg.control_parts.items()
    }
    assert cfg.control_parts["right_arm"][-1] == right_wrist
    assert cfg.joint_drive_props.max_effort == {
        name: float(limit["effort"]) for name, limit in limits.items()
    }
    assert cfg.joint_drive_props.max_velocity == {
        name: float(limit["velocity"]) for name, limit in limits.items()
    }
    assert cfg.root_props.fixed_base
    for mesh in model.findall(".//mesh"):
        path_to_mesh = (path.parent / mesh.attrib["filename"]).resolve()
        assert path_to_mesh.is_relative_to(path.parent) and path_to_mesh.is_file()

    for mesh in model.findall(".//visual/geometry/mesh"):
        visual_path = path.parent / mesh.attrib["filename"]
        assert visual_path.suffix == ".glb"
        gltf = _glb_material_data(visual_path)
        assert gltf["materials"] and gltf["images"]
        assert all(
            "baseColorTexture" in material["pbrMetallicRoughness"]
            for material in gltf["materials"]
        )
        assert all("bufferView" in image for image in gltf["images"])
    assert all(
        Path(mesh.attrib["filename"]).suffix.lower() == ".stl"
        for mesh in model.findall(".//collision/geometry/mesh")
    )

    arms = ("left_arm", "right_arm")
    chains = cfg.build_pk_serial_chain()
    assert set(chains) == set(arms)
    for part, tip in zip(arms, arm_tips):
        assert cfg.solver_cfg[part].root_link_name == arm_root
        assert cfg.solver_cfg[part].end_link_name == tip
        chain = chains[part]
        assert chain.get_joint_parameter_names() == cfg.control_parts[part]
        assert torch.isfinite(
            chain.forward_kinematics(torch.zeros(7)).get_matrix()
        ).all()

    fields = cfg.to_dict()
    assert RobotCfg.from_dict(fields).to_dict() == fields
    assert type(cfg).from_dict(fields).to_dict() == fields


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
