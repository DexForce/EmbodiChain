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

"""Pinned NMG exports and cache checks independent of model execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from types import MappingProxyType

from embodichain.data.constants import _NMG_REPO_ID

__all__ = [
    "PretrainedBundleSpec",
    "PRETRAINED_BUNDLES",
    "get_cached_bundle_path",
    "download_pretrained_bundle",
]


@dataclass(frozen=True)
class PretrainedBundleSpec:
    """Public export metadata for discovery without loading the graph.

    Joint names are in policy order. The keys in ``export_sha256`` are the
    available formats and correspond to ``policy.<format>`` in the subfolder.
    """

    subfolder: str
    joint_names: tuple[str, ...]
    manifest_sha256: str
    export_sha256: Mapping[str, str]
    control_dt_s: float = 0.05
    repo_id: str = _NMG_REPO_ID
    revision: str = "a6849fe3bbfc788242ad9a827916a6b6a6dfc3c5"


PRETRAINED_BUNDLES: Mapping[str, PretrainedBundleSpec] = MappingProxyType(
    {
        "franka": PretrainedBundleSpec(
            subfolder="v2/franka",
            joint_names=tuple(f"fr3_joint{i}" for i in range(1, 8)),
            manifest_sha256="e6072df1d2e9a5917841fc9c2769bb38c9347c8d3c0427dd562e3c0ef9a588ff",
            export_sha256=MappingProxyType(
                {
                    "onnx": "91fa39ecfd9bace9911e14b9c5bd792d5d55d0d69059dcb291024b152e993b93",
                    "pt2": "013d716a2edb6ace5f6a9ac6e0d419142d120bb14be936224053b22266ce428a",
                }
            ),
        ),
        "piper": PretrainedBundleSpec(
            subfolder="v2/piper",
            joint_names=tuple(f"joint{i}" for i in range(1, 7)),
            manifest_sha256="a5d415d4ebb30ffc57068fa845c24138ac435a0e6b859c4e4c46efb8c1d26393",
            export_sha256=MappingProxyType(
                {
                    "onnx": "61f65ff3284f15bfd31c628267f7e162f98447502a52269bd7208584542059a9",
                    "pt2": "5679cfa6db6d27638954cc850248fdfdc62acd17cad368e1533062d26ed1de1a",
                }
            ),
        ),
    }
)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _cache_root(cache_dir: str | Path | None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    default = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        / "embodichain"
        / "nmg"
    )
    return Path(os.environ.get("EMBODICHAIN_NMG_CACHE_DIR") or default).expanduser()


def _bundle_files(name: str, format: str, root: Path) -> tuple[Path, dict[str, str]]:
    if name not in PRETRAINED_BUNDLES:
        raise ValueError(
            f"Unknown pretrained bundle {name!r}; available: {sorted(PRETRAINED_BUNDLES)}"
        )
    spec = PRETRAINED_BUNDLES[name]
    if format not in spec.export_sha256:
        raise ValueError("format must be 'onnx' or 'pt2'")
    directory = root / "pretrained" / name / spec.revision[:12]
    return directory, {
        "manifest.json": spec.manifest_sha256,
        f"policy.{format}": spec.export_sha256[format],
    }


def _verified(path: Path, digest: str) -> bool:
    return path.is_file() and not path.is_symlink() and _sha256(path) == digest


def get_cached_bundle_path(
    name: str, *, format: str = "onnx", cache_dir: str | Path | None = None
) -> Path | None:
    """Return the verified directory for the selected export or None.

    This reads only the local manifest and selected policy. It never creates
    files, contacts the Hub or imports an inference backend.
    """
    directory, files = _bundle_files(name, format, _cache_root(cache_dir))
    if all(
        _verified(directory / filename, digest) for filename, digest in files.items()
    ):
        return directory
    return None


def download_pretrained_bundle(
    name: str,
    *,
    format: str = "onnx",
    cache_dir: str | Path | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Prepare a verified NMG bundle without loading an executor.

    A local-only request may also materialize files from the Hub's local cache.
    Use :func:`get_cached_bundle_path` for a read-only check.
    """
    root = _cache_root(cache_dir)
    directory, files = _bundle_files(name, format, root)
    spec = PRETRAINED_BUNDLES[name]
    for leaf, digest in files.items():
        dest = directory / leaf
        if _verified(dest, digest):
            continue
        from huggingface_hub import hf_hub_download

        filename = f"{spec.subfolder}/{leaf}"
        cached = Path(
            hf_hub_download(
                repo_id=spec.repo_id,
                filename=filename,
                revision=spec.revision,
                token=(
                    token if token is not None else (os.environ.get("HF_TOKEN") or None)
                ),
                endpoint=(
                    endpoint
                    or os.environ.get("HF_ENDPOINT")
                    or "https://huggingface.co"
                ).rstrip("/"),
                cache_dir=root / ".hub",
                local_files_only=local_files_only,
            )
        )
        directory.mkdir(parents=True, exist_ok=True)
        # Each worker verifies its own staged copy before publishing it.
        with NamedTemporaryFile(dir=directory, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            shutil.copyfile(cached, tmp)
            if _sha256(tmp) != digest:
                raise ValueError(f"SHA256 mismatch for downloaded {filename}")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return directory
