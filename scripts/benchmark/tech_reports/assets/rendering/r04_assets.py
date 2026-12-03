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

"""Prepare the immutable Preview V4 inputs for R-04."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZipFile

__all__ = [
    "BUNDLE_ID",
    "DATASET_ID",
    "INPUT_PREFIX",
    "load_manifest",
    "prepare_assets",
    "sha256_file",
]

DATASET_ID = "DexForceAI/embodichain_reports"
REPORT_ID = "simulation-report-2026-10-28"
BENCHMARK_ID = "r-04"
BUNDLE_ID = f"{REPORT_ID}-{BENCHMARK_ID}"
INPUT_PREFIX = f"reports/{REPORT_ID}/inputs/{BENCHMARK_ID}"
_MANIFEST = Path(__file__).with_name("r04_preview_v4.json")
_CACHE_DIR = Path.home() / ".cache/embodichain/report-assets"


def load_manifest() -> dict:
    """Return the checked-in list of required assets and frozen digests."""
    return json.loads(_MANIFEST.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    """Hash a file without loading its full contents into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_file(path: Path, digest: str, size: int | None = None) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Missing R-04 asset: {path}")
    actual_size = path.stat().st_size
    if (size is not None and actual_size != size) or sha256_file(path) != digest:
        raise ValueError(f"R-04 asset checksum or size mismatch: {path}")
    return actual_size


def _validate_root(root: Path, files: dict[str, str]) -> list[dict]:
    return [
        {
            "path": name,
            "size_bytes": _validate_file(root / name, digest),
            "sha256": digest,
        }
        for name, digest in files.items()
    ]


def _extract_archive(archive: Path, destination: Path, manifest: dict) -> list[dict]:
    _validate_file(archive, manifest["archive_sha256"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        staging = Path(scratch) / "preview-v4"
        with ZipFile(archive) as bundle:
            for name in manifest["files"]:
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with (
                    bundle.open(f'{manifest["archive_root"]}/{name}') as source,
                    target.open("wb") as output,
                ):
                    shutil.copyfileobj(source, output)
        records = _validate_root(staging, manifest["files"])
        staging.rename(destination)
    return records


def _index_files(index: dict, files: dict[str, str]) -> list[dict]:
    bundles = index.get("bundles") if isinstance(index, dict) else None
    bundle = bundles.get(BUNDLE_ID) if isinstance(bundles, dict) else None
    if (
        not isinstance(bundle, dict)
        or index.get("schema_version") != 1
        or bundle.get("report_id") != REPORT_ID
        or bundle.get("benchmark_id") != BENCHMARK_ID
        or not isinstance(bundle.get("files"), list)
    ):
        raise ValueError(f"Invalid or missing dataset bundle: {BUNDLE_ID}")
    expected = {f"{INPUT_PREFIX}/{name}": digest for name, digest in files.items()}
    for record in bundle["files"]:
        if not isinstance(record, dict):
            raise ValueError(f"Invalid file record in dataset bundle: {BUNDLE_ID}")
        path = record.get("path")
        size = record.get("size_bytes")
        if (
            not isinstance(path, str)
            or path not in expected
            or expected.pop(path) != record.get("sha256")
            or type(size) is not int
            or size <= 0
        ):
            raise ValueError(
                f"Unexpected path, digest or size in dataset bundle: {path}"
            )
    if expected:
        raise ValueError(f"Incomplete dataset bundle: missing {sorted(expected)}")
    return bundle["files"]


def _download_assets(
    manifest: dict, revision: str, cache_dir: Path | None, offline: bool
) -> tuple[Path, dict]:
    from huggingface_hub import hf_hub_download

    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("R-04 dataset revision must be a full lowercase commit SHA")

    def download(name: str, *, force_download: bool = False) -> Path:
        try:
            return Path(
                hf_hub_download(
                    repo_id=DATASET_ID,
                    repo_type="dataset",
                    endpoint="https://huggingface.co",
                    filename=name,
                    revision=revision,
                    token=False,
                    cache_dir=cache_dir or _CACHE_DIR,
                    local_files_only=offline,
                    force_download=force_download,
                )
            )
        except Exception as error:
            mode = "offline cache" if offline else "Hugging Face"
            raise RuntimeError(
                f"R-04 {mode} cannot read {name} at {revision}: {error}"
            ) from error

    index_path = download("index.json")
    files = _index_files(
        json.loads(index_path.read_text(encoding="utf-8")), manifest["files"]
    )
    for record in files:
        name, digest, size = (
            record["path"],
            record["sha256"],
            record["size_bytes"],
        )
        path = download(name)
        try:
            _validate_file(path, digest, size)
        except (FileNotFoundError, ValueError):
            if offline:
                raise
            _validate_file(download(name, force_download=True), digest, size)
    return index_path.parent / INPUT_PREFIX, {
        "source": "huggingface",
        "repo_id": DATASET_ID,
        "revision": revision,
        "bundle_id": BUNDLE_ID,
        "index_sha256": sha256_file(index_path),
        "files": files,
    }


def prepare_assets(
    *,
    destination: Path,
    asset_root: Path | None = None,
    asset_archive: Path | None = None,
    revision: str | None = None,
    cache_dir: Path | None = None,
    offline: bool = False,
) -> tuple[Path, dict]:
    """Return a verified asset root and its provenance before worker creation."""
    manifest = load_manifest()
    if asset_root is not None:
        root = asset_root.expanduser().resolve(strict=True)
        return root, {
            "source": "local_directory",
            "files": _validate_root(root, manifest["files"]),
        }
    if asset_archive is not None:
        root = destination.resolve()
        return root, {
            "source": "local_archive",
            "archive_sha256": manifest["archive_sha256"],
            "files": _extract_archive(asset_archive.expanduser(), root, manifest),
        }
    selected_revision = revision or manifest["dataset_revision"]
    if selected_revision is None:
        raise ValueError("Supply a dataset commit, --asset-root or --asset-archive")
    return _download_assets(manifest, selected_revision, cache_dir, offline)
