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

"""Built-in exported-graph (ONNX / PT2) neural planning bundle runtime."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import wraps
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from types import MappingProxyType
from typing import Any, Concatenate, ParamSpec, TypeVar, cast

from huggingface_hub import hf_hub_download
import torch

from embodichain.data.constants import _NMG_REPO_ID
from embodichain.learning.inference import (
    TensorGraphExecutor,
    TensorSignature,
    TensorSpec,
)
from embodichain.planning._neural import (
    NeuralModelSpec,
    NeuralPlanOutput,
    NeuralPlanRequest,
    NeuralSceneBinding,
    NeuralTrajectoryOptions,
)
from embodichain.utils.math import quat_from_matrix

__all__ = [
    "PRETRAINED_ONNX_BUNDLES",
    "OnnxModelBundle",
    "OnnxTaskConfig",
    "OnnxStepResult",
    "OnnxMotionRuntime",
    "create_onnx_provider",
    "download_pretrained_onnx_bundle",
]

_HF_ENDPOINT = "https://huggingface.co"
_REVISION = "a6849fe3bbfc788242ad9a827916a6b6a6dfc3c5"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_EXPORT_FORMATS = {"onnx": ".onnx", "pt2": ".pt2"}
_MODALITIES = ("joint", "position", "orientation", "pose")
_ALLOWED_PROVIDER_FIELDS = frozenset(
    {
        "bundle_path",
        "enable_grad",
        "pretrained",
        "format",
        "expected_manifest_sha256",
        "task_config",
        "bindings",
        "trajectory",
        "cache_dir",
        "endpoint",
        "token",
        "local_files_only",
    }
)
_VEL_FD_GUARD = 0.9995
_ACC_FD_GUARD = 0.994

PRETRAINED_ONNX_BUNDLES: Mapping[
    str, tuple[str, str, Mapping[str, tuple[str, str]]]
] = MappingProxyType(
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


def download_pretrained_onnx_bundle(
    name: str,
    *,
    format: str = "onnx",
    cache_dir: str | Path | None = None,
    endpoint: str | None = None,
    token: str | None = None,
    local_files_only: bool = False,
) -> Path:
    """Download and SHA256-verify an official pretrained ONNX/PT2 bundle."""
    if name not in PRETRAINED_ONNX_BUNDLES:
        raise ValueError(
            f"Unknown pretrained bundle {name!r}; available: {sorted(PRETRAINED_ONNX_BUNDLES)}"
        )
    if format not in _EXPORT_FORMATS:
        raise ValueError("format must be 'onnx' or 'pt2'")
    prefix, manifest_sha, format_files = PRETRAINED_ONNX_BUNDLES[name]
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
class OnnxModelBundle:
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
    ) -> OnnxModelBundle:
        """Verify a pinned export and retain the selected format for later loads."""
        directory = download_pretrained_onnx_bundle(
            name,
            format=format,
            cache_dir=cache_dir,
            endpoint=endpoint,
            token=token,
            local_files_only=local_files_only,
        )
        bundle = cls.load(
            directory, expected_manifest_sha256=PRETRAINED_ONNX_BUNDLES[name][1]
        )
        return replace(bundle, preferred_format=format)

    @classmethod
    def load(
        cls, path: str | Path, *, expected_manifest_sha256: str | None = None
    ) -> OnnxModelBundle:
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


@dataclass(frozen=True)
class OnnxTaskConfig:
    """Waypoint tolerances and step budget for second-order closed-loop rollouts."""

    goal_capacity: int = 12
    steps_per_goal: int = 75
    terminal_settle_steps: int = 0
    position_tolerance_m: float = 0.01
    orientation_tolerance_rad: float = 0.1
    joint_tolerance_rad: float = 0.01
    stop_velocity_tolerance_rad_s: float = 0.05


@dataclass(frozen=True)
class OnnxStepResult:
    """Single-step second-order command and goal progression flags."""

    joint_target: torch.Tensor
    joint_velocity_target: torch.Tensor
    arrived: torch.Tensor
    reached: torch.Tensor
    goal_index_before: torch.Tensor
    alive: torch.Tensor


def _max_safe_speed(
    dist: torch.Tensor, approach_v: torch.Tensor, a_max: torch.Tensor, dt: float
) -> torch.Tensor:
    room = (dist - 0.5 * dt * approach_v).clamp_min(0.0)
    denom = (a_max * (dt * dt)).clamp_min(1e-12)
    steps_k = ((torch.sqrt(1.0 + 8.0 * room / denom) - 1.0) * 0.5).floor().detach()
    return room / ((steps_k + 1.0) * dt) + 0.5 * steps_k * a_max * dt


def _integrate_joints(
    q: torch.Tensor,
    v: torch.Tensor,
    action: torch.Tensor,
    *,
    alive: torch.Tensor,
    waiting: torch.Tensor,
    steps: torch.Tensor,
    deadline: torch.Tensor,
    v_limit: torch.Tensor,
    a_limit: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    v_eff = v_limit * _VEL_FD_GUARD
    a_eff = a_limit * _ACC_FD_GUARD
    v_high = torch.minimum(
        torch.minimum(v + a_eff * dt, torch.maximum(v_eff, v - a_eff * dt)),
        _max_safe_speed(upper - q, v, a_eff, dt),
    )
    v_low = torch.maximum(
        torch.maximum(v - a_eff * dt, torch.minimum(-v_eff, v + a_eff * dt)),
        -_max_safe_speed(q - lower, -v, a_eff, dt),
    )
    mid = 0.5 * (v_low + v_high)
    crossed = v_low > v_high
    v_low = torch.where(crossed, mid, v_low)
    v_high = torch.where(crossed, mid, v_high)

    rem_steps = (deadline - 1 - steps).clamp_min(0).to(q.dtype)[:, None]
    v_horizon = a_eff * (rem_steps * dt)
    cone = (deadline >= 15)[:, None]
    v_low = torch.where(cone, torch.maximum(v_low, -v_horizon), v_low)
    v_high = torch.where(cone, torch.minimum(v_high, v_horizon), v_high)
    v_mid = 0.5 * (v_low + v_high)
    v_low, v_high = torch.minimum(v_low, v_mid), torch.maximum(v_high, v_mid)

    alive_col = alive[:, None]
    policy_v = 0.5 * (v_low + v_high) + 0.5 * (v_high - v_low) * action
    rest_v = torch.zeros_like(v).clamp(min=v_low, max=v_high)
    next_v = torch.where(
        alive_col,
        torch.where(waiting[:, None], rest_v, policy_v),
        torch.zeros_like(v),
    )
    next_q = torch.where(
        alive_col, (q + 0.5 * dt * (v + next_v)).clamp(min=lower, max=upper), q
    )
    return next_q, next_v


def _goal_reached(
    q: torch.Tensor,
    v: torch.Tensor,
    tcp_pos: torch.Tensor,
    tcp_quat: torch.Tensor,
    win: dict[str, torch.Tensor],
    cfg: OnnxTaskConfig,
) -> torch.Tensor:
    valid = win["valid"][:, 0]
    pos_req = win["position_required"][:, 0] & valid
    ori_req = win["orientation_required"][:, 0] & valid
    jnt_req = win["joint_required"][:, 0] & valid
    stop_req = win["stop_required"][:, 0] & valid

    pos_err = torch.linalg.vector_norm(
        torch.where(pos_req[:, None], tcp_pos - win["target_position"][:, 0], 0.0),
        dim=-1,
    )
    ident = torch.zeros_like(tcp_quat)
    ident[:, 3] = 1.0
    q1 = torch.where(ori_req[:, None], tcp_quat, ident)
    q2 = torch.where(ori_req[:, None], win["target_quaternion"][:, 0], ident)
    aligned = q2 * torch.where((q1 * q2).sum(dim=-1, keepdim=True) >= 0, 1.0, -1.0)
    ori_err = 4.0 * torch.atan2(
        torch.linalg.vector_norm(q1 - aligned, dim=-1),
        torch.linalg.vector_norm(q1 + aligned, dim=-1),
    )
    jnt_err = (
        torch.where(jnt_req[:, None], q - win["target_joint_position"][:, 0], 0.0)
        .abs()
        .amax(dim=-1)
    )
    speed_ok = (~stop_req) | (v.abs().amax(dim=-1) <= cfg.stop_velocity_tolerance_rad_s)
    return (
        valid
        & (pos_err <= cfg.position_tolerance_m)
        & (ori_err <= cfg.orientation_tolerance_rad)
        & (jnt_err <= cfg.joint_tolerance_rad)
        & speed_ok
    )


def _upsample_positions(
    positions: torch.Tensor,
    velocities: torch.Tensor,
    lengths: torch.Tensor,
    arrivals: torch.Tensor,
    completions: torch.Tensor,
    control_dt_s: float,
    sample_dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ratio = control_dt_s / sample_dt
    substeps = int(round(ratio))
    if substeps < 1 or abs(ratio - substeps) > 1e-6:
        raise ValueError(
            f"control_dt_s ({control_dt_s}) must be an integer multiple of sample_dt ({sample_dt})"
        )
    if substeps == 1 or positions.shape[1] <= 1:
        return positions, lengths, arrivals, completions
    batch, num_knots, dof = positions.shape
    q64 = positions.to(torch.float64)
    v64 = velocities.to(torch.float64)
    steps = num_knots - 1
    out_count = steps * substeps + 1

    q0, v0, v1 = q64[:, :-1, None, :], v64[:, :-1, None, :], v64[:, 1:, None, :]
    accel = (v1 - v0) / control_dt_s
    tau = (
        torch.arange(substeps, device=q64.device, dtype=torch.float64)[
            None, None, :, None
        ]
        * sample_dt
    )
    out_q = torch.empty((batch, out_count, dof), device=q64.device, dtype=torch.float64)
    out_q[:, :-1] = (q0 + v0 * tau + 0.5 * accel * (tau * tau)).reshape(
        batch, steps * substeps, dof
    )
    out_q[:, -1] = q64[:, -1]

    new_lengths = torch.where(lengths > 0, (lengths - 1) * substeps + 1, lengths)
    valid_mask = (
        torch.arange(out_count, device=q64.device)[None, :] < new_lengths[:, None]
    )
    terminal_q = out_q.gather(
        1, (new_lengths - 1).clamp_min(0)[:, None, None].expand(batch, 1, dof)
    )
    out_q = torch.where(valid_mask[..., None], out_q, terminal_q).to(positions.dtype)
    return (
        out_q,
        new_lengths,
        torch.where(arrivals >= 0, arrivals * substeps, arrivals),
        torch.where(completions >= 0, completions * substeps, completions),
    )


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _runtime_grad(
    method: Callable[Concatenate[OnnxMotionRuntime, _P], _R],
) -> Callable[Concatenate[OnnxMotionRuntime, _P], _R]:
    """Never turn autograd back on inside a caller's no_grad context."""

    @wraps(method)
    def call(self: OnnxMotionRuntime, /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        with torch.set_grad_enabled(self.enable_grad and torch.is_grad_enabled()):
            return method(self, *args, **kwargs)

    return call


def _runtime_format(format: str | None, enable_grad: bool) -> str | None:
    if type(enable_grad) is not bool:
        raise TypeError("enable_grad must be a bool")
    if enable_grad:
        if format not in (None, "pt2"):
            raise ValueError("NMG input gradients require format='pt2'")
        return "pt2"
    return format


class OnnxMotionRuntime:
    """Second-order graph runner for online steps and offline rollouts.

    By default execution is inference-only. With ``enable_grad=True`` the PT2
    graph preserves first-order input gradients through continuous steps.
    Discrete decisions (goal selection, arrival, termination) are held fixed.
    """

    def __init__(
        self,
        bundle: OnnxModelBundle,
        *,
        format: str | None = None,
        device: str | torch.device = "cpu",
        task_config: OnnxTaskConfig | None = None,
        enable_grad: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        cfg = OnnxTaskConfig() if task_config is None else task_config
        if bundle.window_capacity > cfg.goal_capacity:
            raise ValueError("model window_capacity exceeds task goal_capacity")
        self.bundle = bundle
        self.task_config = cfg
        self.executor = bundle.load_executor(
            _runtime_format(format, enable_grad), device=device, stream=stream
        )
        self.enable_grad = enable_grad
        self._closed = False
        self._has_stepped = False

    @classmethod
    def from_bundle(
        cls,
        bundle: OnnxModelBundle | str | Path,
        *,
        format: str | None = None,
        device: str | torch.device = "cpu",
        task_config: OnnxTaskConfig | None = None,
        enable_grad: bool = False,
        stream: torch.cuda.Stream | None = None,
    ) -> OnnxMotionRuntime:
        """Load a verified bundle, selecting PT2 when input gradients are requested."""
        resolved = (
            bundle
            if isinstance(bundle, OnnxModelBundle)
            else OnnxModelBundle.load(bundle)
        )
        return cls(
            resolved,
            format=format,
            device=device,
            task_config=task_config,
            enable_grad=enable_grad,
            stream=stream,
        )

    def __enter__(self) -> OnnxMotionRuntime:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def alive(self) -> torch.Tensor:
        return self.termination_reason == 0

    def _goal_window(self, width: int) -> dict[str, torch.Tensor]:
        idx = self.active_goal_index[:, None] + torch.arange(
            width, device=self.active_goal_index.device
        )
        valid = (self.active_goal_index[:, None] >= 0) & (
            idx < self._goal_count[:, None]
        )
        safe = idx.clamp(0, self._goal_pos.shape[1] - 1)
        safe3 = safe[..., None]
        return {
            "target_position": torch.gather(self._goal_pos, 1, safe3.expand(-1, -1, 3)),
            "target_quaternion": torch.gather(
                self._goal_quat, 1, safe3.expand(-1, -1, 4)
            ),
            "target_joint_position": torch.gather(
                self._goal_q, 1, safe3.expand(-1, -1, self.bundle.num_joints)
            ),
            "valid": valid,
            "position_required": torch.gather(self._goal_mask[..., 0], 1, safe) & valid,
            "orientation_required": torch.gather(self._goal_mask[..., 1], 1, safe)
            & valid,
            "joint_required": torch.gather(self._goal_mask[..., 2], 1, safe) & valid,
            "stop_required": valid,
        }

    @_runtime_grad
    def reset(
        self,
        joint_position: torch.Tensor,
        tcp_position: torch.Tensor,
        tcp_quaternion: torch.Tensor,
        goal_position: torch.Tensor,
        goal_quaternion: torch.Tensor,
        goal_joint_position: torch.Tensor,
        goal_mask: torch.Tensor,
        goal_count: torch.Tensor,
        *,
        joint_velocity: torch.Tensor | None = None,
        groups: Sequence[Sequence[int]] | None = None,
    ) -> None:
        """Start a new request with physical inputs and reset recurrent state."""
        if self._closed:
            raise RuntimeError("Motion runtime is closed")
        batch, cap = int(goal_count.shape[0]), int(goal_position.shape[1])
        lo_b, hi_b = self.bundle.batch_size_range
        if not lo_b <= batch <= hi_b:
            raise ValueError("request batch is outside the model's supported range")
        if cap > self.task_config.goal_capacity:
            raise ValueError("request storage exceeds task goal_capacity")

        extra = max(0, self.bundle.window_capacity - cap)
        if extra:
            pad_quat = goal_quaternion.new_zeros((batch, extra, 4))
            pad_quat[..., 3] = 1.0
            goal_position = torch.cat(
                (goal_position, goal_position.new_zeros((batch, extra, 3))), 1
            )
            goal_quaternion = torch.cat((goal_quaternion, pad_quat), 1)
            goal_joint_position = torch.cat(
                (
                    goal_joint_position,
                    goal_joint_position.new_zeros(
                        (batch, extra, self.bundle.num_joints)
                    ),
                ),
                1,
            )
            goal_mask = torch.cat(
                (goal_mask, goal_mask.new_zeros((batch, extra, 3))), 1
            )

        dev = goal_position.device
        self._goal_pos = goal_position
        self._goal_quat = goal_quaternion
        self._goal_q = goal_joint_position
        self._goal_mask = goal_mask
        self._goal_count = goal_count.clone()
        self._v_lim = (
            torch.tensor(
                self.bundle.velocity_limit_rad_s, device=dev, dtype=torch.float32
            )
            .expand(batch, -1)
            .clone()
        )
        self._a_lim = (
            torch.tensor(
                self.bundle.acceleration_limit_rad_s2, device=dev, dtype=torch.float32
            )
            .expand(batch, -1)
            .clone()
        )
        self._lower = torch.tensor(self.bundle.lower, device=dev, dtype=torch.float32)
        self._upper = torch.tensor(self.bundle.upper, device=dev, dtype=torch.float32)

        if groups is not None:
            width = max(len(g) for g in groups)
            members, valid, row_to_group = [], [], [0] * batch
            for gid, g in enumerate(groups):
                rows = list(g)
                members.append(rows + [rows[0]] * (width - len(rows)))
                valid.append([True] * len(rows) + [False] * (width - len(rows)))
                for r in rows:
                    row_to_group[r] = gid
            self._group_members: torch.Tensor | None = torch.tensor(
                members, dtype=torch.int64, device=dev
            )
            self._group_valid: torch.Tensor | None = torch.tensor(
                valid, dtype=torch.bool, device=dev
            )
            self._row_to_group: torch.Tensor | None = torch.tensor(
                row_to_group, dtype=torch.int64, device=dev
            )
        else:
            self._group_members = self._group_valid = self._row_to_group = None

        self.active_goal_index = torch.zeros(batch, dtype=torch.int64, device=dev)
        self.reached_count = torch.zeros(batch, dtype=torch.int64, device=dev)
        self.steps = torch.zeros(batch, dtype=torch.int64, device=dev)
        self.deadline = (
            goal_count * self.task_config.steps_per_goal
            + self.task_config.terminal_settle_steps
        )
        self.termination_reason = torch.zeros(batch, dtype=torch.int64, device=dev)
        self.waiting = torch.zeros(batch, dtype=torch.bool, device=dev)
        self._prev_action = torch.zeros(
            (batch, self.bundle.num_joints), dtype=torch.float32, device=dev
        )
        self._q = joint_position.clone()
        self._v = (
            joint_velocity.clone()
            if joint_velocity is not None
            else torch.zeros_like(joint_position)
        )
        self._tcp_pos = tcp_position.clone()
        self._tcp_quat = tcp_quaternion.clone()
        self._pending_action: torch.Tensor | None = None
        self._pending_velocity: torch.Tensor | None = None
        self._has_stepped = False

    @_runtime_grad
    def step(
        self,
        joint_position: torch.Tensor,
        tcp_position: torch.Tensor,
        tcp_quaternion: torch.Tensor,
        joint_velocity: torch.Tensor | None = None,
        *,
        hold_only: bool = False,
    ) -> OnnxStepResult:
        """Update progress from an observation, then issue the next joint targets."""
        if self._closed:
            raise RuntimeError("Motion runtime is closed")
        alive = self.alive
        alive_col = alive[:, None]
        obs_vel = (
            joint_velocity
            if joint_velocity is not None
            else (
                self._pending_velocity
                if self._pending_velocity is not None
                else torch.zeros_like(joint_position)
            )
        )
        self._q = torch.where(alive_col, joint_position, self._q)
        self._tcp_pos = torch.where(alive_col, tcp_position, self._tcp_pos)
        self._tcp_quat = torch.where(alive_col, tcp_quaternion, self._tcp_quat)
        self._v = torch.where(alive_col, obs_vel, torch.zeros_like(self._v))

        goal_index_before = self.active_goal_index
        arrived = torch.zeros_like(self.steps, dtype=torch.bool)
        advanced = arrived
        if self._has_stepped:
            assert self._pending_action is not None
            reached_now = _goal_reached(
                self._q,
                self._v,
                self._tcp_pos,
                self._tcp_quat,
                self._goal_window(1),
                self.task_config,
            )
            arrived = alive & ~self.waiting & reached_now
            latched = self.waiting | arrived
            if (
                self._group_members is not None
                and self._group_valid is not None
                and self._row_to_group is not None
            ):
                all_done = (latched[self._group_members] | ~self._group_valid).all(
                    dim=-1
                )[self._row_to_group]
                advanced = alive & all_done
            else:
                advanced = alive & arrived
            self.reached_count = self.reached_count + advanced.to(torch.int64)
            self.steps = self.steps + alive.to(torch.int64)
            success = alive & (self.reached_count == self._goal_count)
            timeout = alive & ~success & (self.steps >= self.deadline)
            if (
                self._group_members is not None
                and self._group_valid is not None
                and self._row_to_group is not None
            ):
                any_to = (timeout[self._group_members] & self._group_valid).any(dim=-1)[
                    self._row_to_group
                ]
                timeout = any_to & alive & ~success
            ended = success | timeout
            self.termination_reason = torch.where(
                timeout, 2, torch.where(success, 1, self.termination_reason)
            )
            self.active_goal_index = torch.where(
                ended, -1, self.active_goal_index + advanced.to(torch.int64)
            )
            self._prev_action = torch.where(
                alive_col, self._pending_action, self._prev_action
            )
            self.waiting = latched & ~advanced & ~ended

        self._has_stepped = True
        payload = {
            "joint_position": self._q,
            "joint_velocity": self._v,
            "tcp_position": self._tcp_pos,
            "tcp_quaternion": self._tcp_quat,
            "previous_action": self._prev_action,
            "velocity_limit": self._v_lim,
            "acceleration_limit": self._a_lim,
            **self._goal_window(self.bundle.window_capacity),
        }
        raw_out = (
            torch.zeros_like(self._q)
            if hold_only
            else self.executor(payload)["normalized_action"]
        )
        action = torch.where((self.alive & ~self.waiting)[:, None], raw_out, 0.0).clamp(
            -1.0, 1.0
        )
        target_q, target_v = _integrate_joints(
            self._q,
            self._v,
            action,
            alive=self.alive,
            waiting=self.waiting,
            steps=self.steps,
            deadline=self.deadline,
            v_limit=self._v_lim,
            a_limit=self._a_lim,
            lower=self._lower,
            upper=self._upper,
            dt=self.bundle.control_dt_s,
        )
        self._pending_action = action.clone()
        self._pending_velocity = target_v.clone()
        return OnnxStepResult(
            joint_target=target_q,
            joint_velocity_target=target_v,
            arrived=arrived,
            reached=advanced,
            goal_index_before=goal_index_before,
            alive=self.alive,
        )

    @_runtime_grad
    def rollout(
        self,
        initial_q: torch.Tensor,
        goal_position: torch.Tensor,
        goal_quaternion: torch.Tensor,
        goal_joint_position: torch.Tensor,
        goal_mask: torch.Tensor,
        goal_count: torch.Tensor,
        forward_kinematics: Callable[[torch.Tensor], torch.Tensor],
        *,
        sample_dt: float,
        groups: Sequence[Sequence[int]] | None = None,
    ) -> NeuralPlanOutput:
        """Roll out a packed request on the policy clock, before trajectory retiming."""
        q0 = initial_q.clone()
        pose0 = forward_kinematics(q0)
        self.reset(
            q0,
            pose0[:, :3, 3],
            quat_from_matrix(pose0[:, :3, :3]),
            goal_position,
            goal_quaternion,
            goal_joint_position,
            goal_mask,
            goal_count,
            groups=groups,
        )
        horizon = int(self.deadline.max().item())
        batch, capacity = goal_position.shape[:2]
        goal_indices = torch.arange(capacity, device=q0.device)[None, :]
        arrivals = torch.full(
            (batch, capacity), -1, dtype=torch.int64, device=q0.device
        )
        completions = arrivals.clone()
        # Stack once for autograd. Repeated slice writes into a full trajectory
        # otherwise copy its entire gradient once per tick during backward.
        samples = [self._q]
        upsample = sample_dt < self.bundle.control_dt_s - 1e-9
        speeds = [self._v] if upsample else []

        cmd = self.step(self._q, self._tcp_pos, self._tcp_quat, self._v)
        forward_calls = 1
        for idx in range(1, horizon + 1):
            pose = forward_kinematics(cmd.joint_target)
            all_done_next = idx == horizon
            cmd = self.step(
                cmd.joint_target,
                pose[:, :3, 3],
                quat_from_matrix(pose[:, :3, :3]),
                cmd.joint_velocity_target,
                hold_only=all_done_next,
            )
            if not all_done_next:
                forward_calls += 1
            samples.append(self._q)
            if upsample:
                speeds.append(self._v)
            match = goal_indices == cmd.goal_index_before[:, None]
            arrivals = torch.where(match & cmd.arrived[:, None], idx, arrivals)
            completions = torch.where(match & cmd.reached[:, None], idx, completions)
            if not bool(cmd.alive.any()) and idx < horizon:
                samples.extend([self._q] * (horizon - idx))
                if upsample:
                    speeds.extend([torch.zeros_like(self._v)] * (horizon - idx))
                break

        positions = torch.stack(samples, dim=1)
        lengths = self.steps + 1
        if upsample:
            velocities = torch.stack(speeds, dim=1)
            positions, lengths, arrivals, completions = _upsample_positions(
                positions,
                velocities,
                lengths,
                arrivals,
                completions,
                self.bundle.control_dt_s,
                sample_dt,
            )
        return NeuralPlanOutput(
            positions=positions,
            lengths=lengths,
            arrival_indices=arrivals,
            completion_indices=completions,
            success=self.termination_reason == 1,
            steps=self.steps,
            forward_calls=forward_calls,
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.executor.close()


class _OnnxNmgProvider:
    """Built-in ``NeuralPlanner`` provider backed by ``OnnxMotionRuntime``."""

    def __init__(
        self, config: Mapping[str, object], *, device: str | torch.device
    ) -> None:
        if not isinstance(config, Mapping) or set(config) - _ALLOWED_PROVIDER_FIELDS:
            raise ValueError(
                f"NMG provider fields must be within {sorted(_ALLOWED_PROVIDER_FIELDS)}"
            )
        has_path = config.get("bundle_path") is not None
        has_pretrained = config.get("pretrained") is not None
        if has_path == has_pretrained:
            raise ValueError(
                "NMG provider requires exactly one of 'bundle_path' or 'pretrained'"
            )
        fmt = config.get("format")
        if fmt not in (None, "onnx", "pt2"):
            raise ValueError(
                f"Built-in NMG provider supports format='onnx' or 'pt2' (received {fmt!r})"
            )
        enable_grad = cast(bool, config.get("enable_grad", False))
        selected_fmt = _runtime_format(cast(str | None, fmt), enable_grad)
        digest = config.get("expected_manifest_sha256")
        if digest is not None and not isinstance(digest, str):
            raise TypeError("expected_manifest_sha256 must be a string")

        if has_path:
            path = config["bundle_path"]
            if not isinstance(path, (str, Path)):
                raise TypeError("bundle_path must be a path")
            bundle = OnnxModelBundle.load(path, expected_manifest_sha256=digest)
        else:
            name = config["pretrained"]
            if not isinstance(name, str) or not name:
                raise TypeError("pretrained must be a nonempty bundle identifier")
            bundle = OnnxModelBundle.from_pretrained(
                name,
                format=selected_fmt or "onnx",
                cache_dir=cast(str | Path | None, config.get("cache_dir")),
                endpoint=cast(str | None, config.get("endpoint")),
                token=cast(str | None, config.get("token")),
                local_files_only=bool(config.get("local_files_only", False)),
            )
            if digest is not None and bundle.manifest_sha256 != digest.lower():
                raise ValueError("Manifest SHA256 mismatch")

        task_values = config.get("task_config", {})
        if not isinstance(task_values, Mapping):
            raise TypeError("task_config must be a mapping")
        task = OnnxTaskConfig(**cast(Mapping[str, Any], task_values))

        bindings = config.get("bindings", {})
        if not isinstance(bindings, Mapping):
            raise TypeError("bindings must map control part names to scene bindings")
        self.scene_bindings = {
            part: NeuralSceneBinding(**cast(Mapping[str, Any], val))
            for part, val in bindings.items()
        }

        raw_traj = config.get("trajectory", {})
        if not isinstance(raw_traj, Mapping):
            raise TypeError("trajectory must be a mapping")
        traj_dict = dict(cast(Mapping[str, Any], raw_traj))
        traj_dict.setdefault("dt", bundle.control_dt_s)
        # Empty constraints select model defaults in the scene planner.
        # An explicit None requests nominal policy timing instead.
        traj_dict.setdefault("constraints", {})
        self.trajectory_options = NeuralTrajectoryOptions(**traj_dict)
        self.model_spec = bundle.to_model_spec(goal_capacity=task.goal_capacity)
        self.runtime = OnnxMotionRuntime(
            bundle,
            format=selected_fmt,
            device=device,
            task_config=task,
            enable_grad=enable_grad,
        )

    def plan(self, request: NeuralPlanRequest) -> NeuralPlanOutput:
        return self.runtime.rollout(
            request.initial_q,
            request.goal_position,
            request.goal_quaternion,
            request.goal_joint_position,
            request.goal_mask,
            request.goal_count,
            request.forward_kinematics,
            sample_dt=float(self.trajectory_options.dt),
            groups=request.groups,
        )

    def close(self) -> None:
        self.runtime.close()


def create_onnx_provider(
    config: Mapping[str, object], *, device: Any
) -> _OnnxNmgProvider:
    return _OnnxNmgProvider(config, device=device)
