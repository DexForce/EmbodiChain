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

__all__ = [
    "PretrainedBundleSpec",
    "PRETRAINED_BUNDLES",
    "get_cached_bundle_path",
    "download_pretrained_bundle",
]


_V2_REVISION = "a6849fe3bbfc788242ad9a827916a6b6a6dfc3c5"
_V3_REVISION = "b3cafa9fec3ca8e79a4f93b05f812c1477295554"
_V4_REVISION = "19358a6ecb13ff94315f5bc4208ca706c2752d78"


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
    repo_id: str = "GS-World/nmg"
    revision: str = _V4_REVISION


PRETRAINED_BUNDLES: Mapping[str, PretrainedBundleSpec] = MappingProxyType(
    {
        "franka": PretrainedBundleSpec(
            subfolder="v4/franka",
            joint_names=tuple(f"fr3_joint{i}" for i in range(1, 8)),
            manifest_sha256="f861f69915fad8b1da934c6bb7d7a5bd5931822fdf5504c056272dc14609c4d1",
            export_sha256=MappingProxyType(
                {
                    "onnx": "8683fbd9cac67c814f2cc4f56c08e977afe73e600a10ea2e5e94aa3ad19ce69e",
                    "pt2": "2fee29d251bb139bda79ecf6dc365b6fa0ddec476c130b36932b663584bf4899",
                }
            ),
        ),
        "piper": PretrainedBundleSpec(
            subfolder="v4/piper",
            joint_names=tuple(f"joint{i}" for i in range(1, 7)),
            manifest_sha256="8a15d832e9a8d7fc126f72543e3e3bbb3886e293140efc347684480b21b72735",
            export_sha256=MappingProxyType(
                {
                    "onnx": "fb6524cfecdd36eccaab5694c6425db8ac2b778d689815a8585aececb93fb12a",
                    "pt2": "42d394f094729e684d678a231558b1fad23e3e5c66b97b17c68a117527a8da12",
                }
            ),
        ),
        "ur5": PretrainedBundleSpec(
            subfolder="v4/ur5",
            joint_names=tuple(f"joint{i}" for i in range(1, 7)),
            manifest_sha256="969b13aa8d4f4073d113c9e446fc470f502b12122f392c01e3a11724e1ed5bf1",
            export_sha256=MappingProxyType(
                {
                    "onnx": "7eccdd68ba46e162c6ae13cb10c4efab00062323a9d711cb6b83b387fb44c848",
                    "pt2": "a155d5b3c5c4127f0cbc79041a160c76f6333dd742f412c933a1f683e1eedc5b",
                }
            ),
        ),
        "tianji_left": PretrainedBundleSpec(
            subfolder="v4/tianji_left",
            joint_names=(
                "SHOULDER_PITCH_L_J1",
                "SHOULDER_ROLL_L_J2",
                "ELBOW_PITCH_L_J3",
                "ELBOW_YAW_L_J4",
                "WRIST_PITCH_L_J5",
                "WRIST_YAW_L_J6",
                "WRIST_ROLL_L_J7",
            ),
            manifest_sha256="018f6b3d8439ecf1b07ff0cdec237b298da055c26627df7b6b3aedf4c949a7a8",
            export_sha256=MappingProxyType(
                {
                    "onnx": "99d2730e79ec869581b8d4cec91bbce4e7ad90e8b6447849e256c1d580c6eb86",
                    "pt2": "1772e66400fb19545cffd54dc67f03b3fbc7ed1d7c9c95eea894d2de4cbc8226",
                }
            ),
        ),
        "w1_left": PretrainedBundleSpec(
            subfolder="v4/w1_left",
            joint_names=tuple(f"LEFT_J{i}" for i in range(1, 8)),
            manifest_sha256="ed4ad114d5b2980755c5541a089cad8a7ad967e5ae313b10a083cda04d78e19f",
            export_sha256=MappingProxyType(
                {
                    "onnx": "aa2c50bc745ff26951128622e7f933318b7c074ea4ea54ac74e58e639047edd2",
                    "pt2": "532ccac15106572c9fb0d3b40042ddf128472b5f91f624d43a6becc962691a52",
                }
            ),
        ),
        "franka_v3": PretrainedBundleSpec(
            revision=_V3_REVISION,
            subfolder="v3/franka",
            joint_names=tuple(f"fr3_joint{i}" for i in range(1, 8)),
            manifest_sha256="62722443bb6c33d99507ad588228223f312d6fba557237355533a9ccb552dabb",
            export_sha256=MappingProxyType(
                {
                    "onnx": "08894338f878e9f1a1e78464264adc8baf91a95516735243392797da915f85a9",
                    "pt2": "6d887e5f02ec44b75443687d37dbc71b2414445d7d0a5cf20c7a9c12407670ca",
                }
            ),
        ),
        "piper_v3": PretrainedBundleSpec(
            revision=_V3_REVISION,
            subfolder="v3/piper",
            joint_names=tuple(f"joint{i}" for i in range(1, 7)),
            manifest_sha256="8bf770f77bf3417f6040715f367cb03285215974960ad144e7991324d80d8fcf",
            export_sha256=MappingProxyType(
                {
                    "onnx": "c4694078e50058e0e07ebd68966786b7188059f56a493695bef2624122f131de",
                    "pt2": "7d5e126ee0d7179a9d21d5b7fc3c12a9ecb1a98b8079320048162f9b0b554aff",
                }
            ),
        ),
        "ur5_v3": PretrainedBundleSpec(
            revision=_V3_REVISION,
            subfolder="v3/ur5",
            joint_names=tuple(f"joint{i}" for i in range(1, 7)),
            manifest_sha256="f99f56d3f10afbd8ee0f219e1371c5b1cb84c2875bb75aa381a67e139cdf98f4",
            export_sha256=MappingProxyType(
                {
                    "onnx": "e1bb0a0a2e058f0f32298e376bb3e50a0cb6f3bde6c713bf9e8c6db218bff282",
                    "pt2": "b06df55fcb68d41178c7c95298481f7466402a3301a03f1d3a61fa4f616ad371",
                }
            ),
        ),
        "tianji_left_v3": PretrainedBundleSpec(
            revision=_V3_REVISION,
            subfolder="v3/tianji_left",
            joint_names=(
                "SHOULDER_PITCH_L_J1",
                "SHOULDER_ROLL_L_J2",
                "ELBOW_PITCH_L_J3",
                "ELBOW_YAW_L_J4",
                "WRIST_PITCH_L_J5",
                "WRIST_YAW_L_J6",
                "WRIST_ROLL_L_J7",
            ),
            manifest_sha256="76ca077a3d3adaaf29afc86a34dadb66a6656a09333ea73000378c3cbee3330e",
            export_sha256=MappingProxyType(
                {
                    "onnx": "b4ca4f524a4401b1db58e29bd16dae98e63fd0113ee39b81486c49852dc96363",
                    "pt2": "1f5c8cc06198afc4bc341a91fd9c36e61a8207c92de88182c6323ca7e636c962",
                }
            ),
        ),
        "franka_v2": PretrainedBundleSpec(
            revision=_V2_REVISION,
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
        "piper_v2": PretrainedBundleSpec(
            revision=_V2_REVISION,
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
    # The v2 aliases retain their original cache locations. The pinned
    # revision already separates them from the current bundles.
    cache_name = name.removesuffix("_v2").removesuffix("_v3")
    directory = root / "pretrained" / cache_name / spec.revision[:12]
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
