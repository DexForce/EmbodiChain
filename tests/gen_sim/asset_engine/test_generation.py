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

import hashlib
import json
from pathlib import Path

import pytest

from embodichain.gen_sim.asset_engine.pipeline._generation import generate_mesh
from embodichain.gen_sim.services import (
    GenSimServices,
    GenSimServicesCfg,
    GeometryRequest,
    GeometryResult,
    ReconstructedObject,
)
from embodichain.gen_sim.services._telemetry import record_request_id
from embodichain.gen_sim.services.errors import ServiceResponseError, ServiceTimeout

Image = pytest.importorskip("PIL.Image")

_SIZE = (4, 3)
_OBJECT_PIXEL = (1, 1)
_INPUT_FOREGROUND = 1
_PROVIDER_FOREGROUND = 255
_ROLE = "geometry_reconstruction"
_REQUEST_ID = "mesh-test-job"
_POSITION = (1.0, -2.0, 3.0)
_ROTATION = (-0.5, 0.5, -0.5, 0.5)
_SCALE = (2.0, 3.0, 4.0)
_SOURCE_ROTATION = (0.5, 0.5, -0.5, 0.5)


class _Geometry:
    def __init__(self, glb: bytes = b"", *, timeout: bool = False) -> None:
        self.glb = glb
        self.timeout = timeout
        self.health_checks = 0
        self.requests: list[tuple[str, bytes, str | None, tuple, int]] = []

    def check_health(self) -> None:
        self.health_checks += 1

    def reconstruct(self, request: GeometryRequest) -> GeometryResult:
        ((object_id, mask_path),) = request.object_masks
        with Image.open(mask_path) as mask:
            self.requests.append(
                (
                    object_id,
                    request.image_path.read_bytes(),
                    mask.format,
                    mask.size,
                    mask.convert("L").getpixel(_OBJECT_PIXEL),
                )
            )
        record_request_id(_REQUEST_ID)
        mesh_path = request.output_root / "provider.glb"
        mesh_path.write_bytes(self.glb)
        if self.timeout:
            raise ServiceTimeout("Polling timed out")
        return GeometryResult(
            (
                ReconstructedObject(
                    object_id=object_id,
                    mesh_path=mesh_path,
                    position=_POSITION,
                    quaternion_xyzw=_ROTATION,
                    scale=_SCALE,
                    source_quaternion_wxyz=_SOURCE_ROTATION,
                    pose_coordinate_system="glb_y_up",
                    pose_convention="sam3d_row_conjugated",
                    pose_convention_source="response_object",
                ),
            )
        )


def _services(geometry: _Geometry) -> GenSimServices:
    return GenSimServices(GenSimServicesCfg(), injected={_ROLE: geometry})


@pytest.fixture
def image_and_mask(tmp_path: Path) -> tuple[Path, Path]:
    image_path, mask_path = tmp_path / "image.jpg", tmp_path / "mask.png"
    Image.new("RGB", _SIZE, color="white").save(image_path)
    mask = Image.new("L", _SIZE)
    mask.putpixel(_OBJECT_PIXEL, _INPUT_FOREGROUND)
    mask.save(mask_path)
    return image_path, mask_path


def test_generate_mesh_publishes_one_unchanged_glb_with_provider_pose(
    tmp_path: Path, image_and_mask: tuple[Path, Path]
) -> None:
    trimesh = pytest.importorskip("trimesh")
    triangle = trimesh.Trimesh(
        vertices=[(0, 0, 0), (1, 0, 0), (0, 1, 0)], faces=[(0, 1, 2)], process=False
    )
    glb = triangle.export(file_type="glb")
    geometry = _Geometry(glb)
    image, mask = image_and_mask
    output = tmp_path / "run"

    with _services(geometry) as services:
        result = generate_mesh(image, mask, output, services=services)

    assert geometry.health_checks == 1
    assert geometry.requests == [
        ("asset", image.read_bytes(), "PNG", _SIZE, _PROVIDER_FOREGROUND)
    ]
    assert result.artifact_path == output / "asset.glb"
    assert result.artifact_path.read_bytes() == glb
    assert list(output.rglob("*.glb")) == [result.artifact_path]
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["schema_version"] == "asset_engine.generation/v1"
    assert manifest["operation"] == "generate-mesh"
    assert manifest["status"] == "succeeded"
    assert manifest["request_id"] == _REQUEST_ID
    assert manifest["inputs"] == {
        name: {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for name, path in (("image", image), ("mask", mask))
    }
    assert manifest["pose"] == {
        "position": list(_POSITION),
        "quaternion_xyzw": list(_ROTATION),
        "scale": list(_SCALE),
        "coordinate_system": "glb_y_up",
        "source_quaternion_wxyz": list(_SOURCE_ROTATION),
        "source_pose_coordinate_system": "glb_y_up",
        "source_pose_convention": "sam3d_row_conjugated",
        "source_pose_convention_source": "response_object",
    }
    assert manifest["outputs"]["artifact"] == "asset.glb"
    telemetry = json.loads(result.service_calls_path.read_text())
    assert manifest["services"] == telemetry["selections"]
    assert telemetry["calls"][0]["request_id"] == _REQUEST_ID


@pytest.mark.parametrize(
    ("mask_size", "foreground"),
    [((2, 2), 255), (_SIZE, 128), (_SIZE, 0)],
    ids=["unaligned", "nonbinary", "empty"],
)
def test_invalid_mask_is_rejected_before_provider_health_check(
    tmp_path: Path,
    image_and_mask: tuple[Path, Path],
    mask_size: tuple[int, int],
    foreground: int,
) -> None:
    image, mask = image_and_mask
    mask_image = Image.new("L", mask_size)
    mask_image.putpixel(_OBJECT_PIXEL, foreground)
    mask_image.save(mask)
    geometry = _Geometry()

    with _services(geometry) as services, pytest.raises(ValueError):
        generate_mesh(image, mask, tmp_path / "run", services=services)

    assert geometry.health_checks == 0
    assert not geometry.requests


def test_existing_output_is_rejected_before_provider_health_check(
    tmp_path: Path, image_and_mask: tuple[Path, Path]
) -> None:
    output = tmp_path / "run"
    output.mkdir()
    existing_asset = output / "asset.glb"
    existing_asset.write_bytes(b"existing asset")
    geometry = _Geometry()

    with _services(geometry) as services, pytest.raises(FileExistsError):
        generate_mesh(*image_and_mask, output, services=services)

    assert geometry.health_checks == 0
    assert not geometry.requests
    assert existing_asset.read_bytes() == b"existing asset"


@pytest.mark.parametrize(
    ("timeout", "error"),
    [(True, ServiceTimeout), (False, ServiceResponseError)],
    ids=["provider-timeout", "invalid-glb"],
)
def test_failed_generation_keeps_diagnostics_without_publishing_mesh(
    tmp_path: Path,
    image_and_mask: tuple[Path, Path],
    timeout: bool,
    error: type[Exception],
) -> None:
    output = tmp_path / "run"
    geometry = _Geometry(b"glTF-truncated", timeout=timeout)

    with _services(geometry) as services, pytest.raises(error):
        generate_mesh(*image_and_mask, output, services=services)

    assert not list(output.rglob("*.glb"))
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["outputs"]["artifact"] is None
    assert manifest["request_id"] == _REQUEST_ID
    assert manifest["error"]
    telemetry = json.loads((output / "service_calls.json").read_text())
    assert telemetry["calls"][0]["request_id"] == _REQUEST_ID
    assert telemetry["selections"][_ROLE]["adapter"] == "injected"
