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

"""URDF assembly preserves the resources referenced by component meshes."""

from __future__ import annotations

import builtins
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from embodichain.toolkits.urdf_assembly import URDFAssemblyManager
from embodichain.toolkits.urdf_assembly.component import URDFComponentManager
from embodichain.toolkits.urdf_assembly.file_writer import URDFFileWriter
from embodichain.toolkits.urdf_assembly.mesh import URDFMeshManager
from embodichain.toolkits.urdf_assembly.sensor import URDFSensorManager
from embodichain.toolkits.urdf_assembly.signature import URDFAssemblySignatureManager


def _intercept_partial_write(monkeypatch: pytest.MonkeyPatch, on_partial) -> None:
    """Run a callback after a real, flushed partial text write."""
    original_open = builtins.open

    class PartialWrite:
        def __init__(self, stream):
            self.stream = stream
            self.first_write = True

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def write(self, text):
            if not self.first_write:
                return self.stream.write(text)
            self.first_write = False
            split = max(1, len(text) // 2)
            count = self.stream.write(text[:split])
            self.stream.flush()
            on_partial()
            return count + self.stream.write(text[split:])

    def intercepted_open(file, mode="r", *args, **kwargs):
        stream = original_open(file, mode, *args, **kwargs)
        return PartialWrite(stream) if mode == "w" else stream

    monkeypatch.setattr(builtins, "open", intercepted_open)


def test_urdf_readers_see_complete_document_during_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "robot.urdf"
    original = b'<robot name="original"><link name="base"/></robot>'
    output.write_bytes(original)
    partial_written, finish_write = Event(), Event()

    def pause_after_partial_write():
        partial_written.set()
        assert finish_write.wait(timeout=10), "reader did not release writer"

    _intercept_partial_write(monkeypatch, pause_after_partial_write)
    replacement = ET.fromstring('<robot name="replacement"><link name="new"/></robot>')
    writer = URDFFileWriter()
    header = '<?xml version="1.0"?>\n<!-- deterministic header -->\n'
    monkeypatch.setattr(writer, "generate_header", lambda *_: header)

    with output.open("rb") as prior_reader, ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(writer.write_urdf, replacement, str(output))
        try:
            assert partial_written.wait(
                timeout=10
            ), "writer did not reach partial write"
            # The reader is intentionally independent of the writer's synchronization.
            visible = output.read_bytes()
            assert visible == original
            assert ET.fromstring(visible).get("name") == "original"
        finally:
            finish_write.set()
        pending.result(timeout=10)
        assert prior_reader.read() == original

    published = output.read_text()
    assert published.startswith(header)
    assert ET.fromstring(published).get("name") == "replacement"
    assert ET.fromstring(published).find("link").get("name") == "new"
    assert set(tmp_path.iterdir()) == {output}


@pytest.mark.parametrize("failure_point", ["partial_write", "replace"])
def test_failed_urdf_publication_preserves_previous_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_point: str
) -> None:
    output = tmp_path / "robot.urdf"
    original = b'<robot name="original"><link name="base"/></robot>'
    output.write_bytes(original)
    failure = OSError("injected publication failure")

    def fail(*_):
        raise failure

    if failure_point == "partial_write":
        _intercept_partial_write(monkeypatch, fail)
    else:
        monkeypatch.setattr("os.replace", fail)

    with pytest.raises(OSError, match="injected publication failure") as caught:
        URDFFileWriter().write_urdf(
            ET.Element("robot", name="replacement"), str(output)
        )

    assert caught.value is failure
    assert output.read_bytes() == original
    assert ET.parse(output).getroot().get("name") == "original"
    assert set(tmp_path.iterdir()) == {output}


def test_dual_arm_assembly_restores_declared_obj_materials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    robot = source / "X5A.urdf"
    robot.write_text(
        '<robot name="X5A"><link name="base_link"><visual><geometry>'
        '<mesh filename="link6_visual.obj"/></geometry></visual></link></robot>'
    )
    (source / "link6_visual.obj").write_text(
        "mtllib link6.mtl\nusemtl black\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    )
    material = b"newmtl black\nKd 0 0 0\n"
    (source / "link6.mtl").write_bytes(material)

    manager = URDFAssemblyManager()
    assert manager.add_component("left_arm", robot)
    assert manager.add_component("right_arm", robot)
    output = tmp_path / "assembled" / "X5A_X5A.urdf"

    hash_signature = URDFAssemblySignatureManager._calculate_string_md5

    def legacy_signature(
        signature_manager: URDFAssemblySignatureManager, serialized: str
    ) -> str:
        payload = json.loads(serialized)
        payload.pop("mesh_copy_version", None)
        return hash_signature(signature_manager, json.dumps(payload, sort_keys=True))

    with monkeypatch.context() as legacy:
        legacy.setattr(
            URDFAssemblySignatureManager, "_calculate_string_md5", legacy_signature
        )
        old = manager.merge_urdfs(str(output))
    paths = [output.parent / mesh.attrib["filename"] for mesh in old.findall(".//mesh")]
    assert len(paths) == 2 and paths[0] != paths[1]
    for path in paths:
        path.with_name("link6.mtl").unlink(missing_ok=True)

    manager.merge_urdfs(str(output))

    for path in paths:
        assert "mtllib link6.mtl" in path.read_text().splitlines()
        assert path.with_name("link6.mtl").read_bytes() == material


@pytest.fixture
def mesh_sources(tmp_path: Path) -> tuple[Path, Path]:
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    (meshes / "source.stl").write_text("solid test\nendsolid test\n")
    paths = []
    for filename, link in (("arm", "ArmBase"), ("camera", "body")):
        path = tmp_path / f"{filename}.urdf"
        path.write_text(
            f'<robot name="{filename}"><link name="{link}"><visual><geometry>'
            '<mesh filename="meshes/source.stl"/></geometry></visual></link></robot>'
        )
        paths.append(path)
    return paths[0], paths[1]


@pytest.mark.parametrize("injection", ["all", "component_only"])
def test_injected_managers_follow_output_and_name_policy_across_merges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mesh_sources: tuple[Path, Path],
    injection: str,
) -> None:
    source, _ = mesh_sources
    mesh = URDFMeshManager(str(tmp_path / "unused"))
    component = URDFComponentManager(mesh)
    sensor = URDFSensorManager(mesh)
    ensure_dirs = Mock(wraps=mesh.ensure_dirs)
    process_component = Mock(wraps=component.process_component)
    process_sensors = Mock(wraps=sensor.process_sensor_attachments)
    monkeypatch.setattr(mesh, "ensure_dirs", ensure_dirs)
    monkeypatch.setattr(component, "process_component", process_component)
    monkeypatch.setattr(sensor, "process_sensor_attachments", process_sensors)
    manager = (
        URDFAssemblyManager(
            mesh_manager=mesh, component_manager=component, sensor_manager=sensor
        )
        if injection == "all"
        else URDFAssemblyManager(component_manager=component)
    )
    assert manager.add_component("arm", str(source))

    for directory, casing, expected_name in (
        ("lower", "lower", "armbase"),
        ("upper", "upper", "ARMBASE"),
    ):
        manager.name_case = {"link": casing, "joint": "original"}
        output = tmp_path / directory / "robot.urdf"

        root = manager.merge_urdfs(str(output), use_signature_check=False)

        assert output.is_file()
        assert root.find(f"link[@name='{expected_name}']") is not None
        assert mesh.output_dir == str(output.parent)
        assert (output.parent / "Visual").is_dir()
        assert (output.parent / "Collision").is_dir()
        for reference in root.findall(".//mesh"):
            assert (output.parent / reference.get("filename")).is_file()

    ensure_dirs.assert_called()
    process_component.assert_called()
    if injection == "all":
        process_sensors.assert_called()


def test_injected_sensor_manager_does_not_retain_removed_registrations(
    tmp_path: Path, mesh_sources: tuple[Path, Path]
) -> None:
    arm, camera = mesh_sources
    sensors = URDFSensorManager(URDFMeshManager(str(tmp_path / "unused")))
    manager = URDFAssemblyManager(sensor_manager=sensors)
    assert manager.add_component("arm", str(arm))
    assert manager.attach_sensor("cam", str(camera), "arm", "ArmBase")
    output = tmp_path / "output" / "robot.urdf"

    root = manager.merge_urdfs(str(output), use_signature_check=False)

    assert root.find("link[@name='cam_body']") is not None
    for reference in root.findall(".//mesh"):
        assert (output.parent / reference.get("filename")).is_file()

    manager.sensor_registry.remove("cam")
    root = manager.merge_urdfs(str(output), use_signature_check=False)

    assert root.find("link[@name='cam_body']") is None
    assert sensors.attached_sensors == {}


def test_preloaded_sensor_templates_survive_repeated_and_failed_merges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mesh_sources: tuple[Path, Path],
) -> None:
    arm, camera = mesh_sources
    mesh = URDFMeshManager(str(tmp_path / "unused"))
    sensors = URDFSensorManager(mesh)
    assert sensors.attach_sensor("cam", str(camera), "arm", "ArmBase")
    sources = sensors.attached_sensors
    source_link = sources["cam"]["links"][0]
    source_xml = ET.tostring(source_link)
    manager = URDFAssemblyManager(mesh_manager=mesh, sensor_manager=sensors)
    assert manager.add_component("arm", str(arm))

    for directory in ("first", "second"):
        output = tmp_path / directory / "robot.urdf"
        root = manager.merge_urdfs(str(output), use_signature_check=False)

        assert root.find("link[@name='cam_body']") is not None
        for reference in root.findall(".//mesh"):
            assert (output.parent / reference.get("filename")).is_file()
        assert sensors.attached_sensors is sources
        assert ET.tostring(source_link) == source_xml

    failure = OSError("test write failure")
    monkeypatch.setattr(manager.file_writer, "write_urdf", Mock(side_effect=failure))

    with pytest.raises(OSError, match="test write failure"):
        manager.merge_urdfs(
            str(tmp_path / "failure" / "robot.urdf"), use_signature_check=False
        )

    assert sensors.attached_sensors is sources
    assert sensors.attached_sensors["cam"]["links"][0] is source_link
    assert ET.tostring(source_link) == source_xml


@pytest.mark.parametrize("mode", ["root", "internal", "external"])
def test_sensor_mount_connects_root_without_changing_internal_fk(
    tmp_path: Path, mode: str
) -> None:
    arm = tmp_path / "arm.urdf"
    arm.write_text('<robot name="arm"><link name="flange"/></robot>')
    sensor = tmp_path / "sensor.urdf"
    subtree = (
        '<link name="lens"/><joint name="optical" type="fixed">'
        '<parent link="sensor_root"/><child link="lens"/>'
        '<origin xyz="0 0 0.03" rpy="0 0 0"/></joint>'
        if mode == "internal"
        else ""
    )
    if mode == "external":
        subtree = (
            '<joint name="mount" type="fixed"><parent link="flange"/>'
            '<child link="sensor_root"/></joint>'
        )
    sensor.write_text(
        '<robot name="sensor"><link name="sensor_root"/>' + subtree + "</robot>"
    )
    manager = URDFAssemblyManager()
    manager.add_component("arm", arm)
    mount = np.eye(4)
    mount[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    mount[2, 3] = 0.2  # Authored flange-to-sensor translation.
    manager.attach_sensor("sensor", str(sensor), "arm", "flange", transform=mount)
    result = manager.merge_urdfs(str(tmp_path / "assembled.urdf"))
    root_joint = next(
        j
        for j in result.findall("joint")
        if j.find("child").get("link") == "sensor_root"
    )
    assert root_joint.get("type") == "fixed"
    assert root_joint.find("parent").get("link") == "flange"
    assert np.fromstring(
        root_joint.find("origin").get("xyz"), sep=" "
    ) == pytest.approx([0, 0, 0.2])
    assert np.fromstring(
        root_joint.find("origin").get("rpy"), sep=" "
    ) == pytest.approx([0, 0, np.pi / 2])
    if mode == "internal":
        optical = next(
            j
            for j in result.findall("joint")
            if j.find("child").get("link") == "sensor_lens"
        )
        assert optical.find("origin").get("xyz") == "0 0 0.03"
        assert optical.find("origin").get("rpy") == "0 0 0"
    assert result.find("link[@name='sensor_root']") is not None


@pytest.mark.parametrize("change", ["mount", "source"])
def test_cached_sensor_assembly_rebuilds_after_attachment_change(
    tmp_path: Path, change: str
) -> None:
    arm = tmp_path / "arm.urdf"
    arm.write_text('<robot name="arm"><link name="flange"/></robot>')
    sensor = tmp_path / "sensor.urdf"
    sensor.write_text('<robot name="sensor"><link name="sensor_root"/></robot>')
    manager = URDFAssemblyManager()
    manager.add_component("arm", arm)
    mount = np.eye(4)
    manager.attach_sensor("sensor", str(sensor), "arm", "flange", transform=mount)
    output = str(tmp_path / "assembled.urdf")
    manager.merge_urdfs(output)
    if change == "mount":
        mount[2, 3] = 0.2
    else:
        sensor.write_text('<robot name="sensor"><link name="sensor_revised"/></robot>')
    result = manager.merge_urdfs(output)
    if change == "mount":
        connector = next(
            j
            for j in result.findall("joint")
            if j.find("child").get("link") == "sensor_root"
        )
        assert np.fromstring(
            connector.find("origin").get("xyz"), sep=" "
        ) == pytest.approx([0, 0, 0.2])
    else:
        assert result.find("link[@name='sensor_revised']") is not None
        assert result.find("link[@name='sensor_root']") is None
