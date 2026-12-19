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

"""Resolve, verify and load NMG exports for ONNX Runtime and PyTorch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from types import MappingProxyType
from typing import Any, cast

from huggingface_hub import hf_hub_download
import torch

from embodichain.data.constants import _NMG_REPO_ID
from embodichain.learning.inference import (
    TensorGraphExecutor,
    TensorSignature,
    TensorSpec,
)
from embodichain.neural_planning import NeuralModelSpec

_HF_ENDPOINT = "https://huggingface.co"
_REVISION = "a6849fe3bbfc788242ad9a827916a6b6a6dfc3c5"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_EXPORT_FORMATS = {"onnx": ".onnx", "pt2": ".pt2"}
_MODALITIES = ("joint", "position", "orientation", "pose")

PRETRAINED_BUNDLES: Mapping[str, tuple[str, str, Mapping[str, tuple[str, str]]]] = (
    MappingProxyType(
        {
            "franka": (
                "v2/franka",
                "e6072df1d2e9a5917841fc9c2769bb38c9347c8d3c0427dd562e3c0ef9a588ff",
                MappingProxyType(
                    {
                        "onnx": (
                            "policy.onnx",
                            "91fa39ecfd9bace9911e14b9c5bd792d5d55d0d69059dcb291024b152e993b93",
                        ),
                        "pt2": (
                            "policy.pt2",
                            "013d716a2edb6ace5f6a9ac6e0d419142d120bb14be936224053b22266ce428a",
                        ),
                    }
                ),
            ),
            "piper": (
                "v2/piper",
                "a5d415d4ebb30ffc57068fa845c24138ac435a0e6b859c4e4c46efb8c1d26393",
                MappingProxyType(
                    {
                        "onnx": (
                            "policy.onnx",
                            "61f65ff3284f15bfd31c628267f7e162f98447502a52269bd7208584542059a9",
                        ),
                        "pt2": (
                            "policy.pt2",
                            "5679cfa6db6d27638954cc850248fdfdc62acd17cad368e1533062d26ed1de1a",
                        ),
                    }
                ),
            ),
        }
    )
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_digest(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _HEX64.match(value):
        raise ValueError(f"{name} must be a 64-character lowercase SHA256 digest")
    return value


def _safe_bundle_file(root: Path, name: Any, *, must_exist: bool) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Bundle artifact path must be a relative POSIX filename")
    rel = PurePosixPath(name)
    if rel.is_absolute() or any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError("Bundle artifact path cannot escape bundle directory")
    candidate = root.joinpath(*rel.parts)
    if must_exist:
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError("Bundle artifact file must exist inside the bundle")
        return resolved
    return candidate


def download_pretrained_bundle(
    name: str,
    *,
    format: str = "onnx",
    cache_dir: str | Path | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Download and SHA256-verify an official pretrained ONNX/PT2 bundle."""
    if name not in PRETRAINED_BUNDLES:
        raise ValueError(
            f"Unknown pretrained bundle {name!r}; available: {sorted(PRETRAINED_BUNDLES)}"
        )
    if format not in _EXPORT_FORMATS:
        raise ValueError("format must be 'onnx' or 'pt2'")
    prefix, manifest_sha, format_files = PRETRAINED_BUNDLES[name]
    art_file, art_sha = format_files[format]
    base = (
        Path(cache_dir).expanduser()
        if cache_dir is not None
        else Path(
            os.environ.get("EMBODICHAIN_NMG_CACHE_DIR")
            or (
                Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                / "embodichain"
                / "nmg"
            )
        ).expanduser()
    )
    target_dir = base / "pretrained" / name / _REVISION[:12]
    target_dir.mkdir(parents=True, exist_ok=True)
    resolved_endpoint = (
        endpoint or os.environ.get("HF_ENDPOINT") or _HF_ENDPOINT
    ).rstrip("/")
    resolved_token = (
        token if token is not None else (os.environ.get("HF_TOKEN") or None)
    )

    for filename, expected_sha in (
        ("manifest.json", manifest_sha),
        (art_file, art_sha),
    ):
        dest = target_dir / filename
        if dest.is_file() and _sha256(dest) == expected_sha:
            continue
        cached = Path(
            hf_hub_download(
                repo_id=_NMG_REPO_ID,
                filename=f"{prefix}/{filename}",
                revision=_REVISION,
                token=resolved_token,
                endpoint=resolved_endpoint,
                cache_dir=base / ".hub",
                local_files_only=local_files_only,
            )
        )
        if _sha256(cached) != expected_sha:
            raise ValueError(f"SHA256 mismatch for downloaded {prefix}/{filename}")
        tmp = target_dir / f".{filename}.{os.getpid()}.part"
        shutil.copyfile(cached, tmp)
        os.replace(tmp, dest)
    return target_dir


def _policy_signature(dof: int, window_capacity: int) -> TensorSignature:
    f32, boolean = torch.float32, torch.bool
    return TensorSignature(
        inputs={
            "joint_position": TensorSpec(f32, ("batch", dof)),
            "joint_velocity": TensorSpec(f32, ("batch", dof)),
            "tcp_position": TensorSpec(f32, ("batch", 3)),
            "tcp_quaternion": TensorSpec(f32, ("batch", 4)),
            "previous_action": TensorSpec(f32, ("batch", dof)),
            "velocity_limit": TensorSpec(f32, ("batch", dof)),
            "acceleration_limit": TensorSpec(f32, ("batch", dof)),
            "target_position": TensorSpec(f32, ("batch", window_capacity, 3)),
            "target_quaternion": TensorSpec(f32, ("batch", window_capacity, 4)),
            "target_joint_position": TensorSpec(f32, ("batch", window_capacity, dof)),
            "valid": TensorSpec(boolean, ("batch", window_capacity)),
            "position_required": TensorSpec(boolean, ("batch", window_capacity)),
            "orientation_required": TensorSpec(boolean, ("batch", window_capacity)),
            "joint_required": TensorSpec(boolean, ("batch", window_capacity)),
            "stop_required": TensorSpec(boolean, ("batch", window_capacity)),
        },
        outputs={"normalized_action": TensorSpec(f32, ("batch", dof))},
    )


@dataclass(frozen=True)
class ModelBundle:
    """Verified ``manifest.json`` + exported ``policy.onnx`` / ``policy.pt2`` bundle."""

    root: Path
    manifest_sha256: str
    joint_names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    velocity_limit_rad_s: tuple[float, ...]
    acceleration_limit_rad_s2: tuple[float, ...]
    control_dt_s: float
    tcp_link: str
    policy_reference_link: str
    tcp_offset: tuple[float, ...]
    policy_reference_offset: tuple[float, ...]
    window_capacity: int
    batch_size_range: tuple[int, int]
    artifacts: Mapping[str, tuple[str, str]]
    preferred_format: str | None = None

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    @classmethod
    def from_pretrained(
        cls,
        name: str,
        *,
        format: str = "onnx",
        cache_dir: str | Path | None = None,
        endpoint: str | None = None,
        token: str | None = None,
        local_files_only: bool = False,
    ) -> ModelBundle:
        """Verify a pinned export and retain the selected format for later loads."""
        directory = download_pretrained_bundle(
            name,
            format=format,
            cache_dir=cache_dir,
            endpoint=endpoint,
            token=token,
            local_files_only=local_files_only,
        )
        bundle = cls.load(
            directory, expected_manifest_sha256=PRETRAINED_BUNDLES[name][1]
        )
        return replace(bundle, preferred_format=format)

    @classmethod
    def load(
        cls, path: str | Path, *, expected_manifest_sha256: str | None = None
    ) -> ModelBundle:
        """Verify a local manifest and its available exports before use."""
        manifest = Path(path)
        if manifest.is_dir():
            manifest = manifest / "manifest.json"
        expected_root = manifest.parent.resolve(strict=True)
        manifest = manifest.resolve(strict=True)
        if manifest.parent != expected_root:
            raise ValueError("Manifest symlink cannot escape the bundle directory")
        raw = manifest.read_bytes()
        fingerprint = hashlib.sha256(raw).hexdigest()
        if expected_manifest_sha256 is not None and fingerprint != _check_digest(
            expected_manifest_sha256.lower(), "expected_manifest_sha256"
        ):
            raise ValueError("Manifest SHA256 mismatch")

        data = json.loads(raw)
        if (
            not isinstance(data, dict)
            or data.get("schema_version") != 1
            or data.get("input_contract") != "nmg-physical-inputs"
        ):
            raise ValueError("Unsupported model bundle manifest contract")

        window_capacity = (
            data.get("model", {}).get("parameters", {}).get("window_capacity")
        )
        if type(window_capacity) is not int or window_capacity < 1:
            raise ValueError("window_capacity must be a positive integer")
        ctrl = data.get("control", {})
        joint_names = tuple(ctrl["joint_names"])
        dof = len(joint_names)
        control_dt_s = float(ctrl["control_dt_s"])
        v_lim = tuple(float(v) for v in ctrl["velocity_limit_rad_s"])
        a_lim = tuple(float(a) for a in ctrl["acceleration_limit_rad_s2"])
        if (
            control_dt_s <= 0
            or len(v_lim) != dof
            or len(a_lim) != dof
            or any(v <= 0 or not math.isfinite(v) for v in v_lim)
            or any(a <= 0 or not math.isfinite(a) for a in a_lim)
        ):
            raise ValueError("Invalid control limits or control_dt_s in manifest")

        artifacts = data.get("artifacts", {})
        if not isinstance(artifacts, dict) or not (
            set(artifacts) & set(_EXPORT_FORMATS)
        ):
            raise ValueError("Bundle must declare an onnx or pt2 artifact")
        parsed_artifacts: dict[str, tuple[str, str]] = {}
        max_batch: int | None = None
        present_export = False
        for fmt, entry in artifacts.items():
            if fmt not in (*_EXPORT_FORMATS, "weights") or not isinstance(entry, dict):
                raise ValueError(f"Unsupported bundle artifact format {fmt!r}")
            rel_path = _safe_bundle_file(
                manifest.parent, entry.get("file"), must_exist=False
            )
            art_sha = _check_digest(entry.get("sha256"), f"artifacts.{fmt}.sha256")
            if rel_path.is_file():
                if _sha256(rel_path) != art_sha:
                    raise ValueError(f"Artifact SHA256 mismatch: {entry['file']}")
                if fmt in _EXPORT_FORMATS:
                    present_export = True
            b_range = entry.get("batch_size_range")
            if (
                not isinstance(b_range, list)
                or len(b_range) != 2
                or b_range[0] != 1
                or type(b_range[1]) is not int
                or b_range[1] < 2
            ):
                raise ValueError("batch_size_range must be [1, maximum]")
            max_batch = b_range[1] if max_batch is None else min(max_batch, b_range[1])
            if fmt in _EXPORT_FORMATS:
                parsed_artifacts[fmt] = (entry["file"], art_sha)
        if not present_export or max_batch is None:
            raise ValueError("Exported artifact file must exist inside the bundle")

        bundle = cls(
            root=manifest.parent,
            manifest_sha256=fingerprint,
            joint_names=joint_names,
            lower=tuple(float(v) for v in ctrl["lower"]),
            upper=tuple(float(v) for v in ctrl["upper"]),
            velocity_limit_rad_s=v_lim,
            acceleration_limit_rad_s2=a_lim,
            control_dt_s=control_dt_s,
            tcp_link=ctrl["tcp_link"],
            policy_reference_link=ctrl["policy_reference_link"],
            tcp_offset=tuple(float(v) for v in ctrl["tcp_offset"]),
            policy_reference_offset=tuple(
                float(v) for v in ctrl["policy_reference_offset"]
            ),
            window_capacity=window_capacity,
            batch_size_range=(1, max_batch),
            artifacts=MappingProxyType(parsed_artifacts),
        )
        bundle.to_model_spec(goal_capacity=max(12, window_capacity))
        return bundle

    def to_model_spec(self, *, goal_capacity: int) -> NeuralModelSpec:
        return NeuralModelSpec(
            identity=self.manifest_sha256,
            joint_names=self.joint_names,
            lower=self.lower,
            upper=self.upper,
            reference_link=self.policy_reference_link,
            reference_offset=self.policy_reference_offset,
            tcp_link=self.tcp_link,
            tcp_offset=self.tcp_offset,
            modalities=_MODALITIES,
            window_capacity=self.window_capacity,
            goal_capacity=goal_capacity,
            batch_size_range=self.batch_size_range,
            velocity_limit_rad_s=self.velocity_limit_rad_s,
            acceleration_limit_rad_s2=self.acceleration_limit_rad_s2,
        )

    def resolve_format(self, format: str | None = None) -> str:
        """Prefer the requested export even if another format shares the cache."""
        if format is None:
            format = self.preferred_format
        if format is None:
            for candidate in ("onnx", "pt2"):
                if (
                    candidate in self.artifacts
                    and (self.root / self.artifacts[candidate][0]).is_file()
                ):
                    return candidate
            raise ValueError("Bundle has no local onnx or pt2 artifact")
        if format not in _EXPORT_FORMATS:
            raise ValueError(
                f"Built-in NMG provider supports format='onnx' or 'pt2' (received {format!r})"
            )
        if format not in self.artifacts:
            raise ValueError(f"Bundle does not declare {format!r} artifact")
        if not (self.root / self.artifacts[format][0]).is_file():
            raise FileNotFoundError(
                f"NMG bundle is missing the selected {format!r} file"
            )
        return format

    def load_executor(
        self,
        format: str | None = None,
        *,
        device: str | torch.device = "cpu",
        stream: torch.cuda.Stream | None = None,
    ) -> TensorGraphExecutor:
        """Open the verified policy. PT2 freezes weights and respects the caller's grad mode."""
        selected = self.resolve_format(format)
        filename, expected_sha = self.artifacts[selected]
        path = _safe_bundle_file(self.root, filename, must_exist=True)
        return TensorGraphExecutor(
            path,
            _policy_signature(self.num_joints, self.window_capacity),
            format=cast(Any, selected),
            device=device,
            stream=stream,
            expected_sha256=expected_sha,
        )
