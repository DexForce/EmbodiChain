# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Standalone single-asset generation over configured GenSim services."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from typing import Any

from embodichain.gen_sim.services.compat import reconstruct
from embodichain.gen_sim.services.contracts import ArticulationRequest, GeometryRequest
from embodichain.gen_sim.services.errors import ServiceError, ServiceResponseError
from embodichain.gen_sim.services.runtime import (
    GenSimServices,
    service_scope,
    validate_service_record_destination,
)
from ._delivery import (
    MESH_ARTIFACT_NAME,
    MESH_SOURCE_NAME,
    PACKAGE_NAME,
    discard_delivery,
    stage_delivery,
)

__all__ = ["GenerationResult", "generate_articulation", "generate_mesh"]

_GEOMETRY_ROLE = "geometry_reconstruction"
_ARTICULATION_ROLE = "articulated_generation"


@dataclass(frozen=True)
class GenerationResult:
    """Paths published by a successful generation run."""

    artifact_path: Path
    manifest_path: Path
    service_calls_path: Path
    evidence_path: Path | None = None
    package_path: Path | None = None


def generate_mesh(
    image_path: str | Path,
    mask_path: str | Path,
    output_root: str | Path,
    *,
    services: GenSimServices | None = None,
    package: bool = False,
) -> GenerationResult:
    """Generate one USD mesh from a PNG or JPEG and an aligned binary mask.

    Args:
        image_path: Source image containing the object.
        mask_path: Single-channel binary image with nonempty foreground.
        output_root: Fresh destination for the asset and run records.
        services: Optional caller-owned service run for injection.
        package: Also deliver a DexTrove AssetRevision ZIP.

    Returns:
        Paths to the USD, run records, and optional AssetRevision package.

    Raises:
        ValueError: The input image or mask is invalid.
        FileExistsError: The output destination already exists.
        ServiceResponseError: Reconstruction returned an invalid mesh.
    """
    image_path = Path(image_path).expanduser().resolve()
    mask_path = Path(mask_path).expanduser().resolve()
    source, source_format, image_size = _read_source_image(image_path)
    mask, provider_mask = _read_mask(mask_path, image_size)
    inputs = {
        "image": _input_reference(image_path, source),
        "mask": _input_reference(mask_path, mask),
    }
    with _generation_run(
        output_root,
        operation="generate-mesh",
        artifact_name=MESH_ARTIFACT_NAME,
        role=_GEOMETRY_ROLE,
        inputs=inputs,
        services=services,
        package=package,
    ) as (result, stage, run, manifest):
        image_snapshot = stage / f"source.{source_format}"
        mask_snapshot = stage / "mask.png"
        image_snapshot.write_bytes(source)
        mask_snapshot.write_bytes(provider_mask)
        output = stage / "provider"
        output.mkdir()
        request = GeometryRequest(image_snapshot, (("asset", mask_snapshot),), output)
        geometry = run.get(_GEOMETRY_ROLE)
        (mesh,) = reconstruct(geometry, request).objects
        staged_asset = _stage_file(mesh.mesh_path, output, "mesh")
        _validate_glb(staged_asset)
        staged_asset.replace(stage / MESH_SOURCE_NAME)
        manifest["pose"] = {
            "position": mesh.position,
            "quaternion_xyzw": mesh.quaternion_xyzw,
            "scale": mesh.scale,
            "coordinate_system": "glb_y_up",
            "source_quaternion_wxyz": mesh.source_quaternion_wxyz,
            "source_pose_coordinate_system": mesh.pose_coordinate_system,
            "source_pose_convention": mesh.pose_convention,
            "source_pose_convention_source": mesh.pose_convention_source,
        }
    return result


def generate_articulation(
    prompt: str,
    output_root: str | Path,
    *,
    image_path: str | Path | None = None,
    services: GenSimServices | None = None,
    package: bool = False,
) -> GenerationResult:
    """Generate one validated articulated USDC from text and an optional image.

    Args:
        prompt: Nonblank description of the asset and its movable parts.
        output_root: Fresh destination for the asset and run records.
        image_path: Optional PNG or JPEG reference image.
        services: Optional caller-owned service run for injection.
        package: Also deliver a DexTrove AssetRevision ZIP.

    Returns:
        Paths to the USDC, run records, available evidence, and optional package.

    Raises:
        ValueError: The prompt or reference image is invalid.
        FileExistsError: The output destination already exists.
        ServiceResponseError: The service returned an invalid USDC.
    """
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Articulation prompt must not be empty.")
    inputs: dict[str, Any] = {
        "prompt": {"sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()},
        "image": None,
    }
    image_data = None
    image_format = None
    if image_path is not None:
        image_path = Path(image_path).expanduser().resolve()
        image_data, image_format, _ = _read_source_image(image_path)
        inputs["image"] = _input_reference(image_path, image_data)
    with _generation_run(
        output_root,
        operation="generate-articulation",
        artifact_name="asset.usdc",
        evidence_name="asset.request.json",
        role=_ARTICULATION_ROLE,
        inputs=inputs,
        services=services,
        package=package,
    ) as (result, stage, run, _):
        reference = None
        if image_data is not None:
            reference = stage / f"reference.{image_format}"
            reference.write_bytes(image_data)
        output = stage / result.artifact_path.name
        generated = run.get(_ARTICULATION_ROLE).generate(
            ArticulationRequest(prompt=prompt, output_path=output, image_path=reference)
        )
        if generated.evidence_path is not None:
            evidence = _stage_file(generated.evidence_path, stage, "request evidence")
            evidence.replace(stage / "asset.request.json")
        artifact = _stage_file(generated.path, stage, "USDC")
        _validate_usdc(artifact)
        artifact.replace(output)
    if result.evidence_path is not None and not result.evidence_path.is_file():
        return replace(result, evidence_path=None)
    return result


def _input_reference(path: Path, content: bytes) -> dict[str, str]:
    reference = str(path)
    try:
        reference.encode("utf-8")
    except UnicodeEncodeError:
        reference = path.as_uri()
    return {"path": reference, "sha256": hashlib.sha256(content).hexdigest()}


@contextmanager
def _generation_run(
    output_root: str | Path,
    *,
    operation: str,
    artifact_name: str,
    role: str,
    inputs: dict[str, Any],
    services: GenSimServices | None,
    evidence_name: str | None = None,
    package: bool = False,
) -> Iterator[tuple[GenerationResult, Path, GenSimServices, dict[str, Any]]]:
    root = Path(output_root).expanduser().absolute()
    validate_service_record_destination(root / "service_calls.json")
    root.mkdir(parents=True)
    root = root.resolve()
    result = GenerationResult(
        root / artifact_name,
        root / "run_manifest.json",
        root / "service_calls.json",
        root / evidence_name if evidence_name else None,
        root / PACKAGE_NAME if package else None,
    )
    outputs = {"artifact": None, "service_calls": result.service_calls_path.name}
    if evidence_name:
        outputs["request_evidence"] = None
    if package:
        outputs["package"] = None
    manifest: dict[str, Any] = {
        "schema_version": "asset_engine.generation/v1",
        "operation": operation,
        "inputs": inputs,
        "outputs": outputs,
        "services": {},
        "request_id": None,
    }
    records: list[dict[str, Any]] = []
    published: list[Path] = []

    try:
        with TemporaryDirectory(prefix=".generation-", dir=root) as directory:
            stage = Path(directory)
            failure = None
            try:
                with service_scope(services) as run, run.capture_records() as records:
                    yield result, stage, run, manifest
            except BaseException as error:
                failure = error
                raise
            finally:
                _record_service_details(manifest, role, records)
                try:
                    _retain_evidence(stage, result, manifest)
                except (OSError, ServiceError) as evidence_error:
                    if failure is None:
                        raise
                    failure.add_note(
                        f"Unable to retain request evidence: {evidence_error}"
                    )
            members = stage_delivery(stage, artifact_name, package=package)
            validate_service_record_destination(result.service_calls_path)
            for member in members:
                published.append(member.replace(root / member.name))
        outputs["artifact"] = artifact_name
        if package:
            outputs["package"] = PACKAGE_NAME
        manifest["status"] = "succeeded"
        _write_run_records(result, manifest, records)
    except BaseException as error:
        outputs["artifact"] = None
        if package:
            outputs["package"] = None
        manifest["status"] = "failed"
        manifest["error"] = getattr(error, "code", type(error).__name__)
        discard_delivery(published, error)
        try:
            _write_run_records(result, manifest, records)
        except (OSError, ServiceError) as record_error:
            error.add_note(f"Unable to write generation records: {record_error}")
        raise


def _stage_file(path: Path, directory: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise ServiceResponseError(f"Invalid {label} path in the service result.")
    return path


def _record_service_details(
    manifest: dict[str, Any], role: str, records: list[dict[str, Any]]
) -> None:
    for record in records:
        if record["role"] != role:
            continue
        profile = {
            key: record[key]
            for key in ("adapter", "model", "source")
            if record.get(key) is not None
        }
        if profile:
            manifest["services"][role] = profile
        if record.get("request_id"):
            manifest["request_id"] = record["request_id"]


def _retain_evidence(
    stage: Path, result: GenerationResult, manifest: dict[str, Any]
) -> None:
    destination = result.evidence_path
    if destination is None:
        return
    evidence = stage / destination.name
    if not evidence.is_file():
        return
    validate_service_record_destination(destination)
    _stage_file(evidence, stage, "request evidence").replace(destination)
    manifest["outputs"]["request_evidence"] = destination.name
    if manifest["request_id"] is None:
        try:
            document = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(document, dict) and isinstance(document.get("request_id"), str):
            manifest["request_id"] = document["request_id"]


def _write_run_records(
    result: GenerationResult,
    manifest: dict[str, Any],
    records: list[dict[str, Any]],
) -> None:
    validate_service_record_destination(result.service_calls_path)
    artifact = manifest["outputs"]["artifact"]
    calls = [
        {
            **record,
            "artifacts": (
                [artifact]
                if artifact
                and record["role"] in manifest["services"]
                and record.get("artifacts")
                else []
            ),
        }
        for record in records
    ]
    _write_json(
        result.service_calls_path, {"selections": manifest["services"], "calls": calls}
    )
    _write_json(result.manifest_path, manifest)


def _validate_usdc(path: Path) -> None:
    from embodichain.gen_sim.services.adapters.articulated_generation import (
        _validate_articulated_usdc,
    )
    from pxr import Tf, UsdUtils

    with path.open("rb") as stream:
        if stream.read(8) != b"PXR-USDC":
            raise ServiceResponseError("Articulation service returned a non-USDC file.")
    try:
        _validate_articulated_usdc(path)
        # A named reference to this layer can resolve here and break on rename.
        authored_dependencies = UsdUtils.ExtractExternalReferences(str(path))
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    except (RuntimeError, Tf.ErrorException) as error:
        raise ServiceResponseError(str(error)) from error
    if (
        any(authored_dependencies)
        or assets
        or unresolved
        or any(Path(layer.realPath).resolve() != path for layer in layers)
    ):
        raise ServiceResponseError("Standalone USDC must contain all of its resources.")


def _read_input_file(path: Path) -> bytes:
    if not path.is_file():
        raise ValueError(f"Input must be a regular file: {path}")
    return path.read_bytes()


def _read_source_image(path: Path) -> tuple[bytes, str, tuple[int, int]]:
    from PIL import Image

    source = _read_input_file(path)
    try:
        with Image.open(BytesIO(source), formats=("PNG", "JPEG")) as image:
            image.load()
            return source, image.format.lower(), image.size
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"Cannot decode PNG or JPEG source image: {path}") from error


def _read_mask(path: Path, image_size: tuple[int, int]) -> tuple[bytes, bytes]:
    from PIL import Image

    original = _read_input_file(path)
    try:
        with Image.open(BytesIO(original)) as mask:
            if mask.size != image_size:
                raise ValueError(
                    "Object mask must have the same dimensions as the source image."
                )
            if mask.mode in {"1", "L"}:
                pixels = mask.convert("L")
            elif mask.mode in {"I", "I;16", "I;16L", "I;16B", "I;16N"}:
                # Retain sample values until validation. Narrowing directly to L
                # would clamp a nonbinary value such as 256 to valid white.
                pixels = mask.convert("I")
            else:
                raise ValueError("Object mask must be single-channel.")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"Cannot decode object mask: {path}") from error
    # PNG masks commonly encode foreground as white. Accept grayscale 0/1
    # masks as well, and use white foreground consistently on the wire.
    colors = pixels.getcolors(maxcolors=2)
    if colors is None or {value for _, value in colors} not in (
        {1},
        {255},
        {0, 1},
        {0, 255},
    ):
        raise ValueError("Object mask must be binary with nonempty foreground.")
    encoded = BytesIO()
    if pixels.mode != "L":
        pixels = pixels.convert("L")
    pixels.point([0] + [255] * 255).save(encoded, format="PNG")
    return original, encoded.getvalue()


def _validate_glb(path: Path) -> None:
    import numpy as np
    import trimesh

    if not path.is_file():
        raise ServiceResponseError("Reconstruction did not produce a GLB file.")
    try:
        with path.open("rb") as stream:
            magic, version, length, json_length, kind = struct.unpack(
                "<4sIII4s", stream.read(20)
            )
            if (magic, version, length) != (b"glTF", 2, path.stat().st_size):
                raise ValueError("Invalid GLB header.")
            if kind != b"JSON" or json_length > length - 20:
                raise ValueError("Invalid GLB JSON chunk.")
            document = json.loads(stream.read(json_length))
            for item in document.get("buffers", []) + document.get("images", []):
                if (uri := item.get("uri")) and not uri.startswith("data:"):
                    raise ServiceResponseError(
                        "Standalone GLB must contain all of its resources."
                    )
            stream.seek(0)
            scene = trimesh.load(stream, file_type="glb", force="scene", process=False)
    except ServiceResponseError:
        raise
    except Exception as error:
        raise ServiceResponseError("Reconstruction returned an invalid GLB.") from error
    has_triangles = False
    for geometry in scene.geometry.values():
        vertices = geometry.vertices
        if not np.isfinite(vertices).all():
            raise ServiceResponseError(
                "Reconstruction GLB contains non-finite vertex positions."
            )
        if isinstance(geometry, trimesh.Trimesh) and len(geometry.faces):
            has_triangles = True
            faces = geometry.faces
            if faces.min() < 0 or faces.max() >= len(vertices):
                raise ServiceResponseError(
                    "Reconstruction GLB contains out-of-range face indices."
                )
    if not has_triangles:
        raise ServiceResponseError("Reconstruction GLB contains no triangle mesh.")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
