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
import struct

import pytest

from embodichain.gen_sim.asset_engine.pipeline._generation import (
    generate_articulation,
    generate_mesh,
)
from embodichain.gen_sim.services import (
    ArticulationRequest,
    ArticulationResult,
    GenSimServices,
    GenSimServicesCfg,
    GeometryRequest,
    GeometryResult,
    ReconstructedObject,
)
from embodichain.gen_sim.services._telemetry import record_request_id
from embodichain.gen_sim.services.errors import (
    ServiceConfigurationError,
    ServiceResponseError,
    ServiceTimeout,
)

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
    assert telemetry["calls"][0]["artifacts"] == ["asset.glb"]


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


def test_standalone_mesh_rejects_external_visual_resource(
    tmp_path: Path, image_and_mask: tuple[Path, Path]
) -> None:
    trimesh = pytest.importorskip("trimesh")
    glb = trimesh.creation.box().export(file_type="glb")
    json_length = int.from_bytes(glb[12:16], "little")
    document = json.loads(glb[20 : 20 + json_length])
    document["images"] = [{"uri": "external-texture.png"}]
    metadata = json.dumps(document).encode()
    metadata += b" " * (-len(metadata) % 4)
    body = (
        struct.pack("<I4s", len(metadata), b"JSON") + metadata + glb[20 + json_length :]
    )
    external_glb = struct.pack("<4sII", b"glTF", 2, len(body) + 12) + body
    output = tmp_path / "run"

    with _services(_Geometry(external_glb)) as services:
        with pytest.raises(ServiceResponseError, match="contain all of its resources"):
            generate_mesh(*image_and_mask, output, services=services)

    assert not (output / "asset.glb").exists()


_ARTICULATION_ROLE = "articulated_generation"
_ARTICULATION_ID = "oven-test-job"
_ARTICULATION_PROMPT = "A cabinet with one hinged door."


class _Articulation:
    def __init__(self, usdc: bytes = b"", *, timeout: bool = False) -> None:
        self.usdc = usdc
        self.timeout = timeout
        self.health_checks = 0
        self.requests: list[tuple[str, bytes | None]] = []

    def check_health(self) -> None:
        self.health_checks += 1

    def generate(self, request: ArticulationRequest) -> ArticulationResult:
        image = (
            request.image_path.read_bytes() if request.image_path is not None else None
        )
        self.requests.append((request.prompt, image))
        evidence = request.output_path.with_suffix(".request.json")
        evidence.write_text(json.dumps({"request_id": _ARTICULATION_ID}))
        if self.timeout:
            raise ServiceTimeout("Polling timed out")
        request.output_path.write_bytes(self.usdc)
        return ArticulationResult(request.output_path, evidence)


def _articulation_services(client: _Articulation) -> GenSimServices:
    return GenSimServices(GenSimServicesCfg(), injected={_ARTICULATION_ROLE: client})


@pytest.fixture
def hinged_asset(tmp_path: Path) -> bytes:
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics

    path = tmp_path / "cabinet.usdc"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Cabinet")
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    base = UsdGeom.Cube.Define(stage, "/Cabinet/Base")
    door = UsdGeom.Cube.Define(stage, "/Cabinet/Door")
    for prim in (base.GetPrim(), door.GetPrim()):
        UsdPhysics.RigidBodyAPI.Apply(prim)
    joint = UsdPhysics.RevoluteJoint.Define(stage, "/Cabinet/Hinge")
    joint.CreateBody0Rel().SetTargets([base.GetPath()])
    joint.CreateBody1Rel().SetTargets([door.GetPath()])
    joint.CreateAxisAttr("Y")
    joint.CreateLowerLimitAttr(0.0)
    joint.CreateUpperLimitAttr(90.0)
    stage.GetRootLayer().Save()
    return path.read_bytes()


@pytest.mark.parametrize(
    "with_image", [False, True], ids=["prompt", "prompt-and-image"]
)
def test_articulation_publishes_valid_usdc_and_retains_request_evidence(
    tmp_path: Path,
    image_and_mask: tuple[Path, Path],
    hinged_asset: bytes,
    with_image: bool,
) -> None:
    image = image_and_mask[0] if with_image else None
    client = _Articulation(hinged_asset)
    output = tmp_path / "run"

    with _articulation_services(client) as services:
        result = generate_articulation(
            f" {_ARTICULATION_PROMPT} ", output, image_path=image, services=services
        )

    assert client.requests == [
        (_ARTICULATION_PROMPT, image.read_bytes() if image else None)
    ]
    assert result.artifact_path == output / "asset.usdc"
    assert result.artifact_path.read_bytes() == hinged_asset
    assert result.evidence_path == output / "asset.request.json"
    assert (
        json.loads(result.evidence_path.read_text())["request_id"] == _ARTICULATION_ID
    )
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["operation"] == "generate-articulation"
    assert manifest["status"] == "succeeded"
    assert manifest["request_id"] == _ARTICULATION_ID
    assert manifest["inputs"]["image"] == (
        {"path": str(image), "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}
        if image
        else None
    )
    assert (
        manifest["inputs"]["prompt"]["sha256"]
        == hashlib.sha256(_ARTICULATION_PROMPT.encode()).hexdigest()
    )
    assert manifest["outputs"] == {
        "artifact": "asset.usdc",
        "service_calls": "service_calls.json",
        "request_evidence": "asset.request.json",
    }
    assert json.loads(result.service_calls_path.read_text())["calls"][0][
        "artifacts"
    ] == ["asset.usdc"]


@pytest.mark.parametrize(
    ("timeout", "error"),
    [(True, ServiceTimeout), (False, ServiceResponseError)],
    ids=["timeout-after-submit", "invalid-usdc"],
)
def test_articulation_failure_preserves_evidence_and_omits_final_usdc(
    tmp_path: Path, timeout: bool, error: type[Exception]
) -> None:
    output = tmp_path / "run"
    client = _Articulation(b"invalid artifact", timeout=timeout)

    with _articulation_services(client) as services, pytest.raises(error):
        generate_articulation(_ARTICULATION_PROMPT, output, services=services)

    assert not list(output.rglob("*.usdc"))
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["request_id"] == _ARTICULATION_ID
    assert manifest["outputs"]["artifact"] is None
    assert manifest["outputs"]["request_evidence"] == "asset.request.json"
    assert (output / "asset.request.json").is_file()
    calls = json.loads((output / "service_calls.json").read_text())["calls"]
    assert calls[0]["artifacts"] == []


@pytest.mark.parametrize("invalid", ["prompt", "image", "existing", "sealed"])
def test_articulation_preflight_runs_before_service_health_check(
    tmp_path: Path, invalid: str
) -> None:
    output = tmp_path / "run"
    prompt = _ARTICULATION_PROMPT
    image = None
    if invalid == "prompt":
        prompt = "  "
        error = ValueError
    elif invalid == "image":
        image = tmp_path / "invalid.png"
        image.write_bytes(b"not an image")
        error = ValueError
    elif invalid == "existing":
        output.mkdir()
        error = FileExistsError
    else:
        (tmp_path / "integration_fingerprint.json").write_text("{}")
        error = ServiceConfigurationError
    client = _Articulation()

    with _articulation_services(client) as services, pytest.raises(error):
        generate_articulation(prompt, output, image_path=image, services=services)

    assert client.health_checks == 0
    assert client.requests == []
    assert output.exists() == (invalid == "existing")


def test_unhealthy_articulation_service_keeps_its_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.gen_sim.services.adapters.normalized import ArticulationAdapter

    client = ArticulationAdapter(
        base_url="http://127.0.0.1:1",
        timeout_s=1,
        max_attempts=1,
        health_path="/health",
        generate_path="/generate_articulation",
    )
    calls = []

    def request(method: str, path: str) -> dict[str, bool]:
        calls.append((method, path))
        return {"ok": False}

    monkeypatch.setattr(client, "_request_json", request)
    output = tmp_path / "run"
    try:
        with GenSimServices(
            GenSimServicesCfg(), injected={_ARTICULATION_ROLE: client}
        ) as services:
            with pytest.raises(ServiceResponseError):
                generate_articulation(_ARTICULATION_PROMPT, output, services=services)
    finally:
        client.close()

    assert calls == [("get", "/health")]
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["services"][_ARTICULATION_ROLE]["adapter"] == "injected"
    assert manifest["status"] == "failed"
    assert not (output / "asset.usdc").exists()


def test_standalone_usdc_rejects_an_external_layer(
    tmp_path: Path, hinged_asset: bytes
) -> None:
    from pxr import Sdf

    dependency = Sdf.Layer.CreateNew(str(tmp_path / "shared.usda"))
    dependency.Save()
    source = tmp_path / "with_dependency.usdc"
    source.write_bytes(hinged_asset)
    authored = Sdf.Layer.FindOrOpen(str(source))
    authored.subLayerPaths = ["shared.usda"]
    authored.Save()
    output = tmp_path / "run"

    with _articulation_services(_Articulation(source.read_bytes())) as services:
        with pytest.raises(ServiceResponseError, match="contain all of its resources"):
            generate_articulation(_ARTICULATION_PROMPT, output, services=services)

    assert not (output / "asset.usdc").exists()
    assert (output / "asset.request.json").is_file()
