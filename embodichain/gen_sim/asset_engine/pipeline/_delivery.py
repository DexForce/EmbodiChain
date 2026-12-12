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

"""Prepare standalone Asset Engine outputs with DexSim's USD tools."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any

__all__: list[str] = []

_USD_ENTRY = "asset.usda"
MESH_SOURCE_NAME = "asset.glb"
MESH_ARTIFACT_NAME = f"usd/{_USD_ENTRY}"
PACKAGE_NAME = "asset_package.zip"


def stage_delivery(stage: Path, artifact_name: str, *, package: bool) -> list[Path]:
    """Prepare the requested USD output and return the files to publish together."""
    artifact = stage / artifact_name
    package_path = stage / PACKAGE_NAME if package else None
    if artifact_name == MESH_ARTIFACT_NAME:
        convert_glb_to_usd(
            stage / MESH_SOURCE_NAME, artifact.parent, package_path=package_path
        )
    if not artifact.is_file():
        raise RuntimeError("Generation did not stage the USD entry point.")

    # Publish the containing directory for a loose USD with relative dependencies.
    members = [stage / Path(artifact_name).parts[0]]
    if package_path is not None:
        if artifact_name != MESH_ARTIFACT_NAME:
            export_asset_revision(artifact, package_path)
        if not package_path.is_file():
            raise RuntimeError("Generation did not stage the AssetRevision package.")
        members.append(package_path)
    return members


def discard_delivery(published: list[Path], error: BaseException) -> None:
    """Remove outputs published by a run that could not finish successfully."""
    for path in reversed(published):
        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
        except OSError as cleanup_error:
            error.add_note(f"Unable to remove published output: {cleanup_error}")


def convert_glb_to_usd(
    source: Path, output_root: Path, *, package_path: Path | None = None
) -> Path:
    """Convert a validated GLB and publish its relocatable USD dependency closure.

    Args:
        source: GLB containing asset-local geometry, in glTF Y-up metres.
        output_root: New directory for the USD entry and its dependencies.
        package_path: Optional new ZIP path for the same DexSim conversion.

    Returns:
        The canonical ``asset.usda`` path below ``output_root``.
    """
    output_root = _new_destination(output_root)
    if package_path is not None:
        package_path = _new_destination(package_path)
        if package_path.suffix.lower() != ".zip" or package_path == output_root:
            raise ValueError("The AssetRevision package requires a separate ZIP path.")

    try:
        from dexsim.kit.simready import (
            convert_asset,
            open_asset_package,
            validate_asset_revision,
        )
    except ImportError as error:
        raise RuntimeError(
            "GLB-to-USD conversion requires DexSim asset conversion."
        ) from error

    options = {}
    if package_path is not None:
        catalog, registry = _asset_revision_metadata()
        options = {"catalog": catalog, "registry": registry}

    try:
        with TemporaryDirectory(
            prefix=".asset-usd-", dir=output_root.parent
        ) as directory:
            workspace = Path(directory)
            package = convert_asset(source, workspace / "asset_package.zip", **options)
            staging = workspace / "usd"
            staging.mkdir()
            with open_asset_package(package, workspace=workspace) as unpacked:
                package_root = Path(unpacked).resolve(strict=True)
                if (
                    package_path is not None
                    and validate_asset_revision(package_root) is None
                ):
                    raise ValueError("Converted package has no AssetRevision manifest.")
                _copy_usd_dependencies(package_root / _USD_ENTRY, staging)

            _usd_dependencies(staging / _USD_ENTRY)
            staging.rename(_new_destination(output_root))
            try:
                if package_path is not None:
                    package_path.hardlink_to(package)
            except BaseException:
                shutil.rmtree(output_root)
                raise
    except Exception as error:
        raise RuntimeError(f"DexSim GLB-to-USD conversion failed: {error}") from error

    return output_root / _USD_ENTRY


def _new_destination(path: Path) -> Path:
    path = path.expanduser().absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    return path.parent.resolve(strict=True) / path.name


def export_asset_revision(source: Path, destination: Path) -> Path:
    """Package a processed USD layer and its local, relative dependency closure.

    Args:
        source: Existing USD entry. Its parent owns every dependency.
        destination: Fresh ZIP path in an existing output directory.

    Returns:
        Absolute path to the validated AssetRevision ZIP.

    Raises:
        FileExistsError: The destination already exists.
        ValueError: The source or its dependency closure cannot be packaged.
        RuntimeError: The required DexSim packager is unavailable.
    """
    source = source.expanduser().absolute()
    destination = destination.expanduser().absolute()
    if destination.suffix.lower() != ".zip":
        raise ValueError("AssetRevision destination must have a .zip extension.")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if source.suffix.lower() not in {".usd", ".usda", ".usdc"} or not source.is_file():
        raise ValueError("AssetRevision source must be a USD layer.")

    try:
        from dexsim.kit.simready import open_asset_package, validate_asset_revision
        from dexsim.kit.simready._usd_package import export_processed_usd
    except ImportError as error:
        raise RuntimeError(
            "AssetRevision export requires a DexSim build with "
            "AssetRevision 2.0-draft processed-USD packaging."
        ) from error

    destination = destination.parent.resolve(strict=True) / destination.name
    with TemporaryDirectory(
        prefix="asset-revision-", dir=destination.parent
    ) as directory:
        workspace = Path(directory)
        staged = workspace / "source"
        staged.mkdir()
        _copy_usd_dependencies(source, staged)

        catalog, registry = _asset_revision_metadata()
        packaged = export_processed_usd(
            staged / source.name,
            workspace / "asset.zip",
            source_root=staged,
            catalog=catalog,
            registry=registry,
        )
        with open_asset_package(packaged, workspace=workspace) as extracted:
            if validate_asset_revision(extracted) is None:
                raise ValueError("Packaged USD has no AssetRevision manifest.")
        destination.hardlink_to(packaged)
    return destination


def _copy_usd_dependencies(source: Path, destination: Path) -> None:
    for path in sorted(_usd_dependencies(source)):
        target = destination / path.relative_to(source.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def _usd_dependencies(source: Path) -> set[Path]:
    """Find the USD entry and its resolved regular files within its directory."""
    from pxr import Tf, UsdUtils

    source = source.expanduser().absolute()
    if not source.is_file():
        raise FileNotFoundError(source)
    root = source.parent.resolve(strict=True)

    try:
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(source))
    except Tf.ErrorException as error:
        raise ValueError(
            f"Unable to inspect USD package dependencies: {error}"
        ) from error
    if unresolved:
        raise ValueError(f"USD has unresolved package dependencies: {unresolved}")
    if not layers:
        raise ValueError(f"USD has no readable entry layer: {source}")

    dependencies = {source} | {Path(layer.realPath) for layer in layers}
    dependencies.update(Path(asset) for asset in assets)
    for path in dependencies:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise ValueError(f"USD dependency escapes its package: {path}")
        if path != resolved or not resolved.is_file():
            raise ValueError(f"USD dependency must be a regular local file: {path}")
    return dependencies


def _asset_revision_metadata() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the catalog and packaging registry consumed by the DexSim SDK."""
    catalog = {
        "name": "GenSim asset",
        "contributor": "EmbodiChain Asset Engine",
        "contributor_origin": "declared",
        "annotation": "Generated single-asset USD package. Runtime qualification and certification require separate evaluation.",
        "version_number": 0,
        "version": "v0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "published_at": None,
        "permission": "private",
        "tags": ["gensim", "asset-engine"],
    }
    return catalog, _packaging_registry()


def _packaging_registry() -> dict[str, Any]:
    version = "1.0.0"
    rule_id = "GENSIM-PACKAGE-DEPENDENCIES"
    inventory = "asset_package_inventory"
    return {
        "schema_version": "2.0-draft",
        "registry_id": "embodichain-gensim-asset-packaging",
        "version": version,
        "rules": [
            {
                "rule_id": rule_id,
                "version": version,
                "domain": "ci",
                "title": "Asset package dependency closure",
                "requirement": "Inventory local USD layers and assets with content digests.",
                "capability_id": inventory,
                "source": {
                    "namespace": "embodichain",
                    "document_uri": "urn:embodichain:gensim:asset-package:1",
                    "version": version,
                    "retrieved_at": "2026-11-11T00:00:00Z",
                    "document_digest": None,
                    "requirement_id": rule_id,
                    "mapping": "none",
                },
                "usd_binding": None,
                "applicability": {
                    "asset_kinds": [],
                    "formats": ["usd", "usda", "usdc"],
                    "required_declarations": [],
                    "subject_scope": "asset",
                    "condition_description": "Asset Engine USD packages.",
                },
                "checker": {
                    "id": "dexsim-processed-usd-package",
                    "version": version,
                    "method": "static",
                    "parameters_schema": {"type": "object"},
                    "implementation": "partial",
                },
                "acceptance": "Relative dependencies resolve and inventory digests match.",
                "default_severity": "error",
                "evidence_kinds": ["log"],
            }
        ],
        "capabilities": [
            {
                "capability_id": inventory,
                "version": version,
                "domain": "ci",
                "requirement_ids": [rule_id],
            }
        ],
        "features": [
            {
                "feature_id": inventory,
                "version": version,
                "required_rules": [{"rule_id": rule_id, "version": version}],
                "runtime_test_ids": [],
                "dependencies": [],
            }
        ],
        "profiles": [
            {
                "profile_id": "embodichain-asset-packaging",
                "version": version,
                "namespace": "embodichain",
                "source": None,
                "features": [{"feature_id": inventory, "version": version}],
                "required_runtime_tests": [],
                "asset_kinds": [],
                "target_runtimes": [],
                "policy": {
                    "policy_version": version,
                    "blocking_rule_ids": [rule_id],
                    "allow_manual_evidence": False,
                    "required_evaluation_methods": ["static"],
                    "parameters": {},
                },
            }
        ],
    }
