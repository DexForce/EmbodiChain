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
"""Resolve verified 3DGS inputs from local files or a pinned Hugging Face bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Any

__all__ = ["build_parser", "load_manifest", "run", "verify_file"]
SCHEMA = "dexsim.3dgs_assets/v1"
RESULT_SCHEMA = "dexsim.3dgs_asset_download/v1"
DEFAULT_MANIFEST = Path(__file__).with_name("assets_manifest.json")


def _default_cache_dir() -> Path:
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return Path(
        os.environ.get("BENCH_3DGS_CACHE_DIR")
        or cache_home / "embodichain" / "report-assets" / "3dgs"
    ).expanduser()


def _relative_path(raw: str) -> PurePosixPath:
    if (
        not isinstance(raw, str)
        or not raw
        or any(character in raw for character in ("\\", "\n", "\r", "\x00"))
        or any(part in {"", ".", ".."} for part in raw.split("/"))
    ):
        raise ValueError(f"invalid relative asset path: {raw!r}")
    value = PurePosixPath(raw)
    if value.is_absolute() or ":" in value.parts[0]:
        raise ValueError(f"asset path must be relative: {raw!r}")
    return value


def _destination(root: Path, raw: str) -> Path:
    return root.joinpath(*_relative_path(raw).parts)


def load_manifest(path: Path) -> dict[str, Any]:
    """Validate path, identity, checksum and license-record structure before I/O."""
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ValueError("unsupported asset manifest schema")
    records = document.get("assets")
    if not isinstance(records, list) or not records:
        raise ValueError("manifest requires nonempty assets")
    ids, paths = set(), set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("asset records must be objects")
        identifier = record.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in ids:
            raise ValueError("asset IDs must be nonempty and unique")
        relative = str(_relative_path(record.get("path")))
        if record.get("store", "assets") not in {"assets", "relighting"}:
            raise ValueError(f"invalid asset store: {identifier}")
        if record.get("store") == "relighting" and relative not in {
            "garden_normals.ply",
            "garden_normals.ply.gsmesh",
        }:
            raise ValueError(f"unsupported relighting destination: {identifier}")
        if "required" in record and type(record["required"]) is not bool:
            raise ValueError(f"invalid required flag: {identifier}")
        if relative in paths:
            raise ValueError(f"duplicate asset path {relative}")
        if type(record.get("size_bytes")) is not int or record["size_bytes"] < 0:
            raise ValueError(f"invalid asset byte count: {identifier}")
        if not isinstance(record.get("sha256"), str) or not re.fullmatch(
            r"[0-9a-f]{64}", record["sha256"]
        ):
            raise ValueError(f"invalid asset SHA256: {identifier}")
        if not isinstance(record.get("license"), dict) or not record["license"].get(
            "status"
        ):
            raise ValueError(f"missing asset license status: {identifier}")
        license_path = record["license"].get("file")
        if license_path:
            _relative_path(license_path)
        ids.add(identifier)
        paths.add(relative)
    for record in records:
        license_path = record["license"].get("file")
        if license_path and license_path not in paths:
            raise ValueError(f"license file missing from manifest: {license_path}")
    return document


def verify_file(path: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Stream SHA256; leave existing data untouched on any mismatch."""
    if not path.is_file():
        return {"valid": False, "reason": "missing"}
    size = path.stat().st_size
    if size != record["size_bytes"]:
        return {"valid": False, "reason": "size_mismatch", "actual_size_bytes": size}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    actual = digest.hexdigest()
    return {
        "valid": actual == record["sha256"],
        "reason": None if actual == record["sha256"] else "sha256_mismatch",
        "actual_size_bytes": size,
        "actual_sha256": actual,
    }


def _record_destination(
    root: Path, relighting_ply: Path, record: dict[str, Any]
) -> Path:
    if record.get("store") == "relighting":
        suffix = ".gsmesh" if record["path"].endswith(".gsmesh") else ""
        return _destination(relighting_ply.parent, relighting_ply.name + suffix)
    return _destination(root, record["path"])


def _hub_path(prefix: str, record: dict[str, Any]) -> str:
    directory = "Garden/" if record.get("store") == "relighting" else ""
    return f"{prefix}/{directory}{record['path']}"


def _hub_download(
    bundle: dict[str, Any],
    name: str,
    args: argparse.Namespace,
    *,
    force_download: bool = False,
) -> Path:
    revision = bundle.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError(
            f"{bundle['repo_id']} has no pinned 3DGS release. Supply verified local "
            "files with --asset-root."
        )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise RuntimeError(
            "Install huggingface_hub in the benchmark tool environment."
        ) from error

    offline = args.offline or args.verify_only
    try:
        return Path(
            hf_hub_download(
                repo_id=bundle["repo_id"],
                repo_type="dataset",
                revision=revision,
                filename=name,
                endpoint="https://huggingface.co",
                cache_dir=args.cache_dir,
                token=bundle["private"] and not offline,
                local_files_only=offline,
                force_download=force_download,
            )
        )
    except Exception as error:
        hint = (
            "Populate the pinned cache online or supply --asset-root."
            if offline
            else (
                "Use hf auth login or HF_TOKEN with read access to the Garden dataset."
                if bundle["private"]
                else "Check Hugging Face availability or supply --asset-root."
            )
        )
        raise RuntimeError(
            f"{bundle['repo_id']}@{revision} could not provide {name} "
            f"({type(error).__name__}). {hint}"
        ) from error


def _verify_bundle_index(
    path: Path,
    bundle: dict[str, Any],
    hub: dict[str, Any],
    records: list[dict[str, Any]],
    prefix: str,
) -> None:
    index = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(index, dict) or not isinstance(index.get("bundles"), dict):
        raise ValueError("Invalid Hugging Face 3DGS asset index")
    entry = index["bundles"].get(bundle["bundle_id"])
    if not isinstance(entry, dict) or not isinstance(entry.get("files"), list):
        raise ValueError(f"HF index is missing the pinned {bundle['bundle_id']} bundle")
    expected = {
        _hub_path(prefix, record): (record["size_bytes"], record["sha256"])
        for record in records
        if record["id"] in bundle["asset_ids"]
    }
    files = entry.get("files", [])
    actual = {
        file["path"]: (file["size_bytes"], file["sha256"])
        for file in files
        if isinstance(file, dict)
        and {"path", "size_bytes", "sha256"} <= file.keys()
        and isinstance(file["path"], str)
    }
    if (
        index.get("schema_version") != 1
        or entry.get("report_id") != hub["report_id"]
        or entry.get("benchmark_id") != hub["benchmark_id"]
        or len(actual) != len(files)
        or actual != expected
    ):
        raise ValueError(
            f"HF index differs from the pinned {bundle['bundle_id']} manifest"
        )


def _resolve_record(
    record: dict[str, Any],
    destination: Path,
    document: dict[str, Any],
    args: argparse.Namespace,
    checked_bundles: set[str],
) -> dict[str, Any]:
    if destination.is_file():
        check = verify_file(destination, record)
        return {
            "path": str(destination),
            "source": "local",
            "status": (
                "verified_existing" if check["valid"] else "corrupt_existing_preserved"
            ),
            **check,
        }
    if destination.exists() or destination.is_symlink():
        return {
            "path": str(destination),
            "source": "local",
            "status": "corrupt_existing_preserved",
            "valid": False,
            "reason": "expected a regular file",
        }

    hub = document.get("hub", {})
    bundle = next(
        (item for item in hub.get("bundles", []) if record["id"] in item["asset_ids"]),
        None,
    )
    if bundle is None:
        return {
            "path": str(destination),
            "status": "missing",
            "valid": False,
            "reason": "Provide this optional input under --asset-root.",
        }

    prefix = f"reports/{hub['report_id']}/inputs/{hub['benchmark_id']}"
    if bundle["bundle_id"] not in checked_bundles:
        index = _hub_download(bundle, "index.json", args)
        _verify_bundle_index(index, bundle, hub, document["assets"], prefix)
        checked_bundles.add(bundle["bundle_id"])

    remote = _hub_path(prefix, record)
    cached = _hub_download(bundle, remote, args)
    check = verify_file(cached, record)
    if not check["valid"] and not (args.offline or args.verify_only):
        cached = _hub_download(bundle, remote, args, force_download=True)
        check = verify_file(cached, record)
    return {
        "path": str(_absolute(cached)),
        "source": "huggingface",
        "repo_id": bundle["repo_id"],
        "revision": bundle["revision"],
        "status": "verified_hub" if check["valid"] else "corrupt_hub",
        **check,
    }


def _absolute(path: Path) -> Path:
    # Preserve snapshot filenames. The SDK's symlink targets have hashed names.
    return Path(os.path.abspath(path.expanduser()))


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Verify selected inputs and return their actual paths, in request order."""
    document = load_manifest(args.manifest)
    records = document["assets"]
    root = _absolute(args.asset_root or args.cache_dir / "inputs")
    relighting_ply = _absolute(
        args.relighting_ply or root / "Garden" / "garden_normals.ply"
    )
    assets = {record["id"]: record for record in records}
    groups = {record.get("group") for record in records}
    if set(args.asset or []) - assets.keys() or set(args.group or []) - groups:
        raise ValueError(
            "Unknown asset or group. Use assets --list to inspect the manifest."
        )

    by_id = {
        identifier: _record_destination(root, relighting_ply, record)
        for identifier, record in assets.items()
    }
    by_path = {path: identifier for identifier, path in by_id.items()}
    requested = [_absolute(path) for path in args.ensure_inputs or []]
    selected_ids = set(args.asset or [])
    selected_ids.update(by_path[path] for path in requested if path in by_path)
    selected_groups = set(args.group or [])
    explicit = bool(args.asset or args.group or requested)
    cohort = [
        record
        for record in records
        if (
            record["id"] in selected_ids or record.get("group") in selected_groups
            if explicit
            else args.all or args.list or record.get("required", False)
        )
    ]
    licenses = {
        record["license"]["file"] for record in cohort if record["license"].get("file")
    }
    selected_ids = {record["id"] for record in cohort}
    selected = [
        record
        for record in records
        if record["id"] in selected_ids or record["path"] in licenses
    ]
    if args.list:
        return {"schema": RESULT_SCHEMA, "status": "listed", "assets": selected}

    rows: dict[Path, dict[str, Any]] = {}
    checked_bundles: set[str] = set()
    for record in selected:
        destination = by_id[record["id"]]
        try:
            resolved = _resolve_record(
                record, destination, document, args, checked_bundles
            )
        except (OSError, RuntimeError, ValueError) as error:
            resolved = {
                "path": str(destination),
                "status": "failed",
                "valid": False,
                "reason": str(error),
            }
        rows[destination] = {
            "id": record["id"],
            "expected_size_bytes": record["size_bytes"],
            "expected_sha256": record["sha256"],
            "license": record["license"],
            **resolved,
        }

    for path in requested:
        if path not in rows:
            available = path.is_file() and path.stat().st_size > 0
            rows[path] = {
                "id": None,
                "path": str(path),
                "source": "local",
                "status": (
                    "existing_unverified" if available else "missing_unknown_input"
                ),
                "valid": available,
                "reason": None if available else "Provide the requested local input.",
            }

    return {
        "schema": RESULT_SCHEMA,
        "status": "ok" if all(row["valid"] for row in rows.values()) else "failed",
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "asset_root": str(root),
        "files": list(rows.values()),
        "requested_paths": [rows[path]["path"] for path in requested],
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the asset tool CLI. Listing and verification work offline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--asset-root", type=Path, default=os.environ.get("BENCH_ASSET_ROOT")
    )
    parser.add_argument(
        "--relighting-ply", type=Path, default=os.environ.get("BENCH_RELIGHTING_PLY")
    )
    parser.add_argument("--cache-dir", type=Path, default=_default_cache_dir())
    parser.add_argument("--asset", nargs="+", help="Select manifest IDs")
    parser.add_argument("--group", nargs="+", help="Select scene groups")
    parser.add_argument(
        "--all", action="store_true", help="Include optional local assets"
    )
    parser.add_argument("--ensure-inputs", type=Path, nargs="+", help=argparse.SUPPRESS)
    parser.add_argument("--print-paths", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--offline",
        action="store_true",
        default=(
            os.environ.get("BENCH_3DGS_OFFLINE") == "1"
            or os.environ.get("HF_HUB_OFFLINE", "").upper()
            in {"1", "ON", "YES", "TRUE"}
        ),
        help="Read local inputs or an existing pinned Hub cache",
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Verify without downloading"
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--output", type=Path, help="Write the asset result JSON")
    return parser


def main() -> int:
    """Resolve requested assets and report any failure before worker startup."""
    args = build_parser().parse_args()
    try:
        result = run(args)
    except (OSError, ValueError) as error:
        print(f"Asset preparation failed: {error}", file=sys.stderr)
        return 1
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for row in result.get("files", []):
        if not row["valid"]:
            print(f"{row['path']}: {row['status']} ({row['reason']})", file=sys.stderr)
    if args.print_paths:
        if result["status"] != "failed":
            print(*result["requested_paths"], sep="\n")
    else:
        print("RESULT_JSON=" + json.dumps(result, sort_keys=True, ensure_ascii=False))
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
