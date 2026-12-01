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

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from typing import Any

from embodichain.gen_sim.services.compat import reconstruct
from embodichain.gen_sim.services.contracts import GeometryRequest
from embodichain.gen_sim.services.errors import ServiceResponseError
from embodichain.gen_sim.services.runtime import GenSimServices, service_scope

__all__ = ["GenerationResult", "generate_mesh"]

_GEOMETRY_ROLE = "geometry_reconstruction"


@dataclass(frozen=True)
class GenerationResult:
    """Paths published by a successful generation run."""

    artifact_path: Path
    manifest_path: Path
    service_calls_path: Path


def generate_mesh(
    image_path: str | Path,
    mask_path: str | Path,
    output_root: str | Path,
    *,
    services: GenSimServices | None = None,
) -> GenerationResult:
    """Generate one GLB from a PNG or JPEG and an aligned binary mask.

    Args:
        image_path: Source image containing the object.
        mask_path: Single-channel binary image with nonempty foreground.
        output_root: Fresh destination for the asset and run records.
        services: Optional caller-owned service run for injection.

    Returns:
        Paths to the validated GLB, run manifest, and call records.

    Raises:
        ValueError: The input image or mask is invalid.
        FileExistsError: The output destination already exists.
        ServiceResponseError: Reconstruction returned an invalid mesh.
    """
    image_path = Path(image_path).expanduser().resolve()
    mask_path = Path(mask_path).expanduser().resolve()
    source, source_format, image_size = _read_source_image(image_path)
    mask, provider_mask = _read_mask(mask_path, image_size)
    root = Path(output_root).expanduser().absolute()
    root.mkdir(parents=True)
    root = root.resolve()
    result = GenerationResult(
        root / "asset.glb", root / "run_manifest.json", root / "service_calls.json"
    )
    manifest: dict[str, Any] = {
        "schema_version": "asset_engine.generation/v1",
        "operation": "generate-mesh",
        "inputs": {
            "image": {
                "path": str(image_path),
                "sha256": hashlib.sha256(source).hexdigest(),
            },
            "mask": {
                "path": str(mask_path),
                "sha256": hashlib.sha256(mask).hexdigest(),
            },
        },
        "outputs": {"artifact": None, "service_calls": result.service_calls_path.name},
        "services": {},
        "request_id": None,
    }

    try:
        with TemporaryDirectory(prefix=".generation-", dir=root) as directory:
            stage = Path(directory)
            image_snapshot = stage / f"source.{source_format}"
            mask_snapshot = stage / "mask.png"
            image_snapshot.write_bytes(source)
            mask_snapshot.write_bytes(provider_mask)
            output = stage / "provider"
            output.mkdir()
            request = GeometryRequest(
                image_snapshot, (("asset", mask_snapshot),), output
            )
            with service_scope(services) as run:
                first_call = len(run.records())
                try:
                    geometry = run.get(_GEOMETRY_ROLE)
                    (mesh,) = reconstruct(geometry, request).objects
                    staged_asset = mesh.mesh_path.resolve()
                    if not staged_asset.is_relative_to(output):
                        raise ServiceResponseError(
                            "Reconstruction returned a mesh outside its output directory."
                        )
                    _validate_glb(staged_asset)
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
                finally:
                    selection = run.selections().get(_GEOMETRY_ROLE)
                    if selection is not None:
                        manifest["services"][_GEOMETRY_ROLE] = selection
                    for call in run.records()[first_call:]:
                        if call["role"] == _GEOMETRY_ROLE and call.get("request_id"):
                            manifest["request_id"] = call["request_id"]
                    run.write_records(result.service_calls_path)
            staged_asset.replace(result.artifact_path)
        manifest["outputs"]["artifact"] = result.artifact_path.name
        manifest["status"] = "succeeded"
        _write_json(result.manifest_path, manifest)
    except BaseException as error:
        result.artifact_path.unlink(missing_ok=True)
        manifest["outputs"]["artifact"] = None
        manifest["status"] = "failed"
        manifest["error"] = getattr(error, "code", type(error).__name__)
        try:
            if not result.service_calls_path.exists():
                _write_json(result.service_calls_path, {"selections": {}, "calls": []})
            _write_json(result.manifest_path, manifest)
        except OSError as record_error:
            error.add_note(f"Unable to write generation records: {record_error}")
        raise
    return result


def _read_source_image(path: Path) -> tuple[bytes, str, tuple[int, int]]:
    from PIL import Image

    source = path.read_bytes()
    try:
        with Image.open(BytesIO(source), formats=("PNG", "JPEG")) as image:
            image.load()
            return source, image.format.lower(), image.size
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError(f"Cannot decode PNG or JPEG source image: {path}") from error


def _read_mask(path: Path, image_size: tuple[int, int]) -> tuple[bytes, bytes]:
    from PIL import Image

    original = path.read_bytes()
    try:
        with Image.open(BytesIO(original)) as mask:
            if mask.size != image_size:
                raise ValueError(
                    "Object mask must have the same dimensions as the source image."
                )
            if mask.mode not in {"1", "L"}:
                raise ValueError("Object mask must be single-channel.")
            pixels = mask.convert("L")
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
    pixels.point([0] + [255] * 255).save(encoded, format="PNG")
    return original, encoded.getvalue()


def _validate_glb(path: Path) -> None:
    import trimesh

    if not path.is_file():
        raise ServiceResponseError("Reconstruction did not produce a GLB file.")
    try:
        with path.open("rb") as stream:
            magic, version, length = struct.unpack("<4sII", stream.read(12))
            if (magic, version, length) != (b"glTF", 2, path.stat().st_size):
                raise ValueError("Invalid GLB header.")
            stream.seek(0)
            scene = trimesh.load(stream, file_type="glb", force="scene", process=False)
    except Exception as error:
        raise ServiceResponseError("Reconstruction returned an invalid GLB.") from error
    if not any(
        isinstance(geometry, trimesh.Trimesh) and len(geometry.faces)
        for geometry in scene.geometry.values()
    ):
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
