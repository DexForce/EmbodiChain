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

import os
import shutil
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from embodichain.toolkits.urdf_assembly import _publication
from embodichain.toolkits.urdf_assembly.mesh import URDFMeshManager


def _resource_case(tmp_path: Path, kind: str):
    source = tmp_path / "source"
    source.mkdir()
    urdf = source / "robot.urdf"
    urdf.write_text('<robot name="test"><link name="base"/></robot>')
    old_dependency = b"old complete dependency\n"
    new_dependency = b"new complete dependency with more bytes\n"
    dependency = None
    if kind == "obj":
        (source / "meshes").mkdir()
        (source / "materials").mkdir()
        mesh = source / "meshes" / "model.obj"
        dependency = source / "materials" / "surface.mtl"
        old_mesh = b"mtllib ../materials/surface.mtl\nv 0 0 0\n"
        new_mesh = b"mtllib ../materials/surface.mtl\nv 1 2 3\n"
    elif kind == "dae":
        mesh = source / "model.dae"
        dependency = source / "texture.png"
        old_mesh = (
            b'<COLLADA><library_images><image id="old">'
            b"<init_from>texture.png</init_from></image></library_images></COLLADA>"
        )
        new_mesh = old_mesh.replace(b'"old"', b'"new"')
    else:
        mesh = source / "model.stl"
        old_mesh = b"solid old\nendsolid old\n"
        new_mesh = b"solid new complete mesh\nendsolid new complete mesh\n"
    mesh.write_bytes(old_mesh)
    if dependency is not None:
        dependency.write_bytes(old_dependency)
    output = tmp_path / "assembled"
    manager = URDFMeshManager(str(output))
    reference = mesh.relative_to(source).as_posix()
    relative = manager.copy_and_modify_mesh_file(str(urdf), reference, "Visual", "arm")
    published = output / relative
    if kind == "obj":
        material_reference = (
            published.read_text().splitlines()[0].removeprefix("mtllib ")
        )
        published_dependency = published.parent / material_reference
    elif kind == "dae":
        published_dependency = published.parent / "texture.png"
    else:
        published_dependency = published
    previous_mesh = published.read_bytes()
    previous_resource = published_dependency.read_bytes()
    mesh.write_bytes(new_mesh)
    if dependency is not None:
        dependency.write_bytes(new_dependency)
    return {
        "manager": manager,
        "urdf": urdf,
        "reference": reference,
        "output": output,
        "mesh": mesh,
        "copy_source": dependency or mesh,
        "published": published,
        "resource": published_dependency,
        "previous_mesh": previous_mesh,
        "previous_resource": previous_resource,
        "expected_resource": new_dependency if dependency else new_mesh,
    }


def _rebuild(case):
    return case["manager"].copy_and_modify_mesh_file(
        str(case["urdf"]), case["reference"], "Visual", "arm"
    )


@pytest.mark.parametrize("kind", ["stl", "obj", "dae"])
def test_readers_keep_complete_resources_during_rebuild(tmp_path, monkeypatch, kind):
    case = _resource_case(tmp_path, kind)
    writing, release = Event(), Event()
    original_copy = shutil.copyfile

    def partial_copy(source, destination):
        if Path(source).resolve() != case["copy_source"].resolve():
            return original_copy(source, destination)
        data = Path(source).read_bytes()
        with open(destination, "wb") as stream:
            stream.write(data[:5])
            stream.flush()
            writing.set()
            assert release.wait(10), "reader did not release the staged writer"
            stream.write(data[5:])
        return destination

    monkeypatch.setattr(shutil, "copyfile", partial_copy)
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(_rebuild, case)
        try:
            assert writing.wait(10), "writer did not reach the partial-copy boundary"
            # This also requires the referring mesh to stay old while its new
            # material or texture is still being copied.
            assert case["published"].read_bytes() == case["previous_mesh"]
            assert case["resource"].read_bytes() == case["previous_resource"]
        finally:
            release.set()
        assert case["output"] / result.result(timeout=10) == case["published"]
    assert case["resource"].read_bytes() == case["expected_resource"]
    if kind == "obj":
        lines = case["published"].read_text().splitlines()
        assert lines[1] == "v 1 2 3"
        material = case["published"].parent / lines[0].removeprefix("mtllib ")
        assert material.is_relative_to(case["output"])
        assert material.read_bytes() == case["expected_resource"]
    else:
        assert case["published"].read_bytes() == case["mesh"].read_bytes()
    assert not list(case["output"].rglob("*.tmp"))


@pytest.mark.parametrize("kind", ["stl", "obj", "dae"])
def test_failed_copy_preserves_published_resources(tmp_path, monkeypatch, kind):
    case = _resource_case(tmp_path, kind)
    original_copy = shutil.copyfile

    def fail_after_partial_copy(source, destination):
        if Path(source).resolve() != case["copy_source"].resolve():
            return original_copy(source, destination)
        Path(destination).write_bytes(b"partial")
        raise OSError("injected resource copy failure")

    monkeypatch.setattr(shutil, "copyfile", fail_after_partial_copy)
    if kind == "stl":
        # The original direct-mesh copy fallback remains available.
        assert _rebuild(case) == case["reference"]
    else:
        with pytest.raises(OSError, match="injected resource copy failure"):
            _rebuild(case)
    assert case["published"].read_bytes() == case["previous_mesh"]
    assert case["resource"].read_bytes() == case["previous_resource"]
    assert not list(case["output"].rglob("*.tmp"))


def test_failed_mesh_publication_preserves_existing_file(tmp_path, monkeypatch):
    case = _resource_case(tmp_path, "stl")

    def fail_replace(source, destination):
        raise OSError("injected publication failure")

    monkeypatch.setattr(_publication.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected publication failure"):
        _rebuild(case)
    assert case["published"].read_bytes() == case["previous_mesh"]
    assert not list(case["output"].rglob("*.tmp"))


def test_first_mesh_is_not_visible_until_copy_completes(tmp_path, monkeypatch):
    case = _resource_case(tmp_path, "stl")
    case["published"].unlink()
    original_copy = shutil.copyfile

    def observe_copy(source, destination):
        Path(destination).write_bytes(b"partial")
        assert not case["published"].exists()
        return original_copy(source, destination)

    monkeypatch.setattr(shutil, "copyfile", observe_copy)
    assert case["output"] / _rebuild(case) == case["published"]
    assert case["published"].read_bytes() == case["mesh"].read_bytes()
    assert not list(case["output"].rglob("*.tmp"))


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions and umask")
def test_resource_publication_preserves_mode_and_respects_new_file_umask(tmp_path):
    case = _resource_case(tmp_path, "stl")
    case["published"].chmod(0o640)
    _rebuild(case)
    assert stat.S_IMODE(case["published"].stat().st_mode) == 0o640

    # Change umask only in a fresh process, never in the concurrent test runner.
    output = tmp_path / "new.urdf"
    program = (
        "import os,sys; import xml.etree.ElementTree as ET; "
        "from embodichain.toolkits.urdf_assembly.file_writer import URDFFileWriter; "
        "os.umask(0o027); "
        "URDFFileWriter().write_urdf(ET.Element('robot',name='test'),sys.argv[1])"
    )
    subprocess.run(
        [sys.executable, "-c", program, str(output)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert stat.S_IMODE(output.stat().st_mode) == 0o640
