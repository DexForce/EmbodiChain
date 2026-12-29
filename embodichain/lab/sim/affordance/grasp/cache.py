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

"""Preparation and read-only lookup of physical labels for a mounted parallel-jaw hand."""

from __future__ import annotations

import fcntl
import hashlib
from typing import TYPE_CHECKING, Generic, TypeVar
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, field
from functools import cache, partial
import xml.etree.ElementTree as ET
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from embodichain.compute.geometry.rigid import validate_rigid_pose_batch
from embodichain.data import get_data_path
from embodichain.toolkits.graspkit.pg_grasp import (
    AntipodalGraspPoseGeneratorCfg,
    ParallelJawGraspCollisionCfg,
)
from embodichain.toolkits.graspkit.pg_grasp._ranking import (
    _closing_axis_deviation,
    _grasp_costs,
    _normalized_ranking_weights,
)
from embodichain.toolkits.graspkit.pg_grasp.fixed_geometry import (
    FixedGripperCollisionGeometry,
)
from .config import DEFAULT_PRELOAD_RATIO, _closing_policy, _tcp_approach_min_cosine

if TYPE_CHECKING:
    from embodichain.toolkits.graspkit.pg_grasp import GraspPoseGenerator

__all__ = ["ValidatedGraspCache"]

_LABEL_CACHE_DIR = Path.home() / ".cache/embodichain/grasp_annotator_cache/validated"
_FROZEN_VALIDATOR = {"schema": 12, "engine": "0.7.0"}
_LabelResult = TypeVar("_LabelResult")


@dataclass(frozen=True)
class _ExternalLabels(Generic[_LabelResult]):
    """Keep explicit frozen inputs scoped to the resolver that verified them."""

    resolve: Callable[[str], _LabelResult]
    frozen: dict[str, str]

    def __call__(self, key: str) -> _LabelResult:
        return self.resolve(key)


_EXTERNAL_LABELS: ContextVar[_ExternalLabels[dict[str, object]] | None] = ContextVar(
    "external_grasp_labels", default=None
)


def _validated_grasp_poses(data: object, path: Path) -> torch.Tensor:
    """Return the object-local TCP tensor or identify the malformed label file."""
    poses = _validate_pose_field(data, "grasp_pose", path)
    if "contact_pose" in data:
        contact = _validate_pose_field(data, "contact_pose", path)
        if contact.shape != poses.shape or data.get("closing_mode") != "open_length":
            raise ValueError(
                f"{path}: expected one contact_pose per width-aware grasp."
            )
    return poses


def _validate_pose_field(data: object, name: str, path: Path) -> torch.Tensor:
    poses = data.get(name) if isinstance(data, dict) else None
    if (
        not isinstance(poses, torch.Tensor)
        or not poses.is_floating_point()
        or poses.ndim != 3
        or poses.shape[1:] != (4, 4)
    ):
        raise ValueError(
            f"{path}: expected a dictionary with finite floating {name} [N, 4, 4]."
        )
    if len(poses):
        dtype = torch.float64 if poses.dtype == torch.float64 else torch.float32
        try:
            validate_rigid_pose_batch(poses.to(device="cpu", dtype=dtype), len(poses))
        except ValueError as error:
            raise ValueError(
                f"{path}: {name} must contain finite SE(3) transforms."
            ) from error
    return poses


def _authored_label_mask(labels: dict) -> torch.Tensor:
    """Recover authored eligibility from paired trials, or an older compact table."""
    count = len(labels["grasp_pose"])
    if "authored_mask" in labels:
        mask = labels["authored_mask"]
        if (
            not isinstance(mask, torch.Tensor)
            or mask.dtype != torch.bool
            or mask.shape != (count,)
        ):
            raise ValueError(
                "Expected boolean authored_mask with one entry per grasp_pose."
            )
        return mask
    trials = labels.get("trials")
    if trials is not None and "tcp_variant" in trials:
        ids = trials["label_index"][trials["tcp_variant"] == 0]
    else:
        # Older compact files retained only the representative's authored side.
        ids = labels["variant_pairs"][:, 0]
    mask = torch.zeros(count, dtype=torch.bool, device=ids.device)
    mask[ids[ids >= 0]] = True
    return mask


def _compact_fields(mode: str, data: dict | None = None) -> set[str]:
    """The fields required to execute a retained physical label without trial logs."""
    fields = {
        "grasp_pose",
        "variant_pairs",
        "authored_mask",
        "open_length",
        "joint_names",
        "close_qpos",
        "closing_mode",
        "preload_ratio",
    }
    if mode == "open_length":
        if data is not None and "contact_pose" in data:
            fields.add("contact_pose")
        fields.update(
            {
                "target_gap",
                "saturated",
                "gap_range",
                "calibration_fingerprint",
                "target_digest",
            }
        )
    return fields


def _target_digest(key: str, labels: dict) -> str:
    """Bind the ordered, physically tested command rows to their validation job."""
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            [key, labels["joint_names"], labels["calibration_fingerprint"]]
        ).encode()
    )
    names = ["grasp_pose", "open_length", "target_gap", "close_qpos"]
    if "contact_pose" in labels:
        names.append("contact_pose")
    for name in names:
        rows = labels[name].detach().cpu().contiguous()
        digest.update(f"{name}:{rows.dtype}:{tuple(rows.shape)}".encode())
        digest.update(rows.view(torch.uint8).reshape(-1).numpy())
    return digest.hexdigest()


def _validate_targets(
    data: dict, path: Path, config: dict, urdf: Path, *, subtree_root: str | None = None
) -> None:
    """Check an execution table against the mounted job before exposing any row."""
    from embodichain.lab.sim.utility.gripper_geometry import _native_joint_limits

    mode = config.get("closing_mode")
    if mode is None:
        return
    missing = _compact_fields(mode) - data.keys()
    if missing:
        raise ValueError(
            f"{path}: missing {sorted(missing)}. Regenerate the grasp labels. {_LABEL_KEY_NOTE}"
        )
    if data["closing_mode"] != mode or data["preload_ratio"] != config["preload_ratio"]:
        raise ValueError(f"{path}: incompatible grasp closing policy.")
    hand = config["gripper"]
    names = list(hand["open_qpos"])
    if data["joint_names"] != names:
        raise ValueError(f"{path}: expected native joint_names in order {names}.")
    count = len(data["grasp_pose"])

    def finite(name, shape):
        value = data[name]
        if (
            not isinstance(value, torch.Tensor)
            or not value.is_floating_point()
            or value.shape != shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"{path}: expected finite {name} of shape {shape}.")
        return value

    widths = finite("open_length", (count,))
    if (widths <= 0).any():
        raise ValueError(f"{path}: nonpositive open_length.")
    commands = finite("close_qpos", (count, len(names)))
    if mode == "fixed":
        fixed = commands.new_tensor([hand["close_qpos"][name] for name in names])
        if not torch.equal(commands, fixed.expand_as(commands)):
            raise ValueError(f"{path}: unexpected fixed closing command.")
        return
    gaps = finite("target_gap", (count,))
    bounds = data["gap_range"]
    saturated = data["saturated"]
    if (
        not isinstance(data["calibration_fingerprint"], str)
        or not data["calibration_fingerprint"]
        or not isinstance(bounds, (tuple, list))
        or len(bounds) != 2
        or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in bounds)
        or not 0 <= bounds[0] < bounds[1]
        or not isinstance(saturated, torch.Tensor)
        or saturated.shape != (count,)
        or saturated.dtype != torch.bool
    ):
        raise ValueError(f"{path}: invalid opening calibration.")
    minimum, maximum = bounds
    requested = widths - config["preload_ratio"] * maximum
    if (
        (widths > maximum).any()
        or (widths < minimum).any()
        or (config["preload_ratio"] > 0 and (widths <= minimum).any())
        or not torch.equal(saturated, requested < minimum)
        or not torch.allclose(
            gaps.to(widths), requested.clamp_min(minimum), atol=1e-7, rtol=0
        )
    ):
        raise ValueError(
            f"{path}: target_gap disagrees with the calibrated open_length."
        )
    # Match the rig's movable hand order even if serialization sorted the commands.
    document = ET.parse(urdf).getroot()
    if subtree_root is None:
        joints = document.findall("joint")
    else:
        from embodichain.data.urdf import _subtree

        _, joints = _subtree(document, subtree_root)
    native = {j.attrib["name"]: j for j in joints if j.get("type") != "fixed"}
    limits = _native_joint_limits(hand["description"].get("qpos_limits"), list(native))
    for i, name in enumerate(names):
        if name not in native:
            raise ValueError(f"{path}: unknown native joint {name!r}.")
        joint = native[name]
        if (
            name not in limits
            and (limit := joint.find("limit")) is not None
            and joint.get("type") != "continuous"
        ):
            limits[name] = (float(limit.get("lower")), float(limit.get("upper")))
        if name in limits:
            lo, hi = limits[name]
            if ((commands[:, i] < lo - 1e-7) | (commands[:, i] > hi + 1e-7)).any():
                raise ValueError(f"{path}: close_qpos exceeds travel of {name!r}.")
        if (mimic := joint.find("mimic")) is not None:
            leader = commands[:, names.index(mimic.get("joint"))]
            expected = leader * float(mimic.get("multiplier", "1")) + float(
                mimic.get("offset", "0")
            )
            if not torch.allclose(commands[:, i], expected, atol=1e-7, rtol=1e-6):
                raise ValueError(f"{path}: close_qpos violates mimic of {name!r}.")
    if data["target_digest"] != _target_digest(path.stem, data):
        raise ValueError(
            f"{path}: closing commands do not match the exported grasp rows or job. "
            "Regenerate the grasp labels."
        )


def _read_external_labels(path: Path, sha256: str | None = None) -> dict[str, object]:
    """Read poses, paired indices and the tested commands available for planning."""
    if sha256 is None:
        data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    else:
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha256:
                raise ValueError(
                    f"External grasp labels changed after preflight: {path}"
                )
            stream.seek(0)
            data = torch.load(stream, weights_only=True, map_location="cpu")
    poses = _validated_grasp_poses(data, path)
    labels: dict[str, object] = {"grasp_pose": poses}
    if "variant_pairs" in data:
        labels["variant_pairs"] = _validated_variant_pairs(
            data["variant_pairs"], data.get("contact_pose", poses), path
        )
        labels["authored_mask"] = _authored_label_mask(data)
    if "open_length" in data:
        widths = data["open_length"]
        if (
            not isinstance(widths, torch.Tensor)
            or not widths.is_floating_point()
            or widths.shape != (len(poses),)
            or not torch.isfinite(widths).all()
            or not (widths > 0).all()
        ):
            raise ValueError(f"{path}: expected finite positive open_length [N].")
        labels["open_length"] = widths
    if "closing_mode" in data:
        labels.update(
            {
                key: data[key]
                for key in _compact_fields(data["closing_mode"], data)
                if key in data
            }
        )
    print(f"Loaded {len(poses)} validated grasps from {path}", flush=True)
    return labels


def _validated_variant_pairs(
    pairs: torch.Tensor, poses: torch.Tensor, path: Path
) -> torch.Tensor:
    """Require one ordered original/half-turn group for every successful TCP."""
    if (
        not isinstance(pairs, torch.Tensor)
        or pairs.dtype != torch.long
        or pairs.ndim != 2
        or pairs.shape[1] != 2
    ):
        raise ValueError(f"{path}: expected int64 variant_pairs [G, 2].")
    ids = pairs[pairs >= 0]
    if (
        (pairs < -1).any()
        or (pairs < 0).all(dim=1).any()
        or not torch.equal(ids.sort().values, torch.arange(len(poses)))
    ):
        raise ValueError(
            f"{path}: variant_pairs must cover each grasp_pose once, using -1 for an absent side."
        )
    complete = pairs[(pairs >= 0).all(dim=1)]
    mirrored = poses[complete[:, 0]].clone()
    mirrored[:, :3, :2] *= -1
    if not torch.allclose(mirrored, poses[complete[:, 1]], rtol=1e-6, atol=1e-6):
        raise ValueError(f"{path}: paired TCPs must differ by a local-Z half-turn.")
    return pairs


_LABEL_FILENAME = re.compile(r"[0-9a-f]{32}-[0-9a-f]{32}\.pt")
# Grasps were validated on this collision shape before a target's
# ``validation_attrs`` carried the one its simulation uses.
_DEFAULT_VALIDATION_COLLISION = {
    "approximation": "convex_decomposition",
    "max_hulls": 12,
    "acd_method": "visacd",
}


def _validation_collision(collision: dict | None) -> dict:
    """Return the collision shape a grasp is validated on.

    Args:
        collision: The target's simulated collision representation, as a
            :class:`~embodichain.lab.sim.shapes.MeshCollisionCfg` dictionary, or
            None when the caller does not know it.

    Returns:
        The canonical representation the validation scene builds; an unset
        decomposition method is the one the simulation selects.
    """
    if collision is None:
        return dict(_DEFAULT_VALIDATION_COLLISION)
    normalized = {key: value for key, value in collision.items() if value is not None}
    normalized.setdefault("approximation", "convex_hull")
    if normalized["approximation"] == "convex_decomposition":
        normalized["max_hulls"] = int(normalized["max_hulls"])
        normalized.setdefault("acd_method", "visacd")
    return normalized


class _MissingLabelKey(FileNotFoundError):
    """A key was absent from the selected source of physical labels."""


# Why a label prepared earlier can stop matching, and how to prepare it again.
_LABEL_KEY_NOTE = (
    "Labels are keyed on the hand, the target mesh, and the physics and "
    "collision shape the target is simulated with, which for an env_variants "
    "replacement are its own; labels prepared for other values do not match. "
    "Prepare them with 'embodichain affordance precompute-grasp-cache "
    "--gym-config <deployment.yaml>', which prints their paths."
)


def _external_sources(paths: Sequence[Path]) -> tuple[dict[str, Path], set[Path]]:
    files: dict[str, Path] = {}
    directories: set[Path] = set()
    for value in paths:
        path = value.expanduser().resolve()
        if path.is_dir():
            directories.add(path)
            continue
        if not path.is_file():
            raise FileNotFoundError(
                f"--grasp-labels path is not a file or directory: {path}"
            )
        key = value.stem
        if not _LABEL_FILENAME.fullmatch(value.name):
            raise ValueError(
                f"--grasp-labels expects an output directory or the original "
                f"<cache-key>.pt filename: {value}"
            )
        if key in files and files[key] != path:
            raise ValueError(f"--grasp-labels provided different files for {key}")
        files[key] = path
    return files, directories


def _grasp_label_manifest(paths: Sequence[Path]) -> dict[str, dict[str, str]]:
    """Snapshot the keyed files available to a resumable cohort."""
    files, directories = _external_sources(paths)
    for directory in directories:
        for candidate in directory.glob("*.pt"):
            if _LABEL_FILENAME.fullmatch(candidate.name) and candidate.is_file():
                resolved = candidate.resolve()
                if files.setdefault(candidate.stem, resolved) != resolved:
                    raise ValueError(
                        f"--grasp-labels found different files for {candidate.stem}"
                    )
    manifest = {}
    for key, path in sorted(files.items()):
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest[key] = {"path": str(path), "sha256": digest}
    return manifest


def _internal_label_path(key: str) -> Path:
    path = _LABEL_CACHE_DIR / f"{key}.pt"
    if not path.is_file():
        raise _MissingLabelKey(
            f"Missing prepared grasp cache {path}. {_LABEL_KEY_NOTE}"
        )
    return path


def _frozen_label_digests(directories: set[Path]) -> dict[str, str]:
    """Accept only explicitly staged files from the supported historical validator."""
    frozen = {}
    for directory in directories:
        manifest = directory / "frozen_labels.json"
        if not manifest.is_file():
            continue
        source = json.loads(manifest.read_bytes())
        if (
            not isinstance(source, dict)
            or not isinstance(source.get("files"), dict)
            or any(source.get(k) != v for k, v in _FROZEN_VALIDATOR.items())
        ):
            raise ValueError(f"Unsupported frozen label provenance: {manifest}")
        for name, digest in source["files"].items():
            if not _LABEL_FILENAME.fullmatch(name) or not (directory / name).is_file():
                raise ValueError(f"Invalid frozen label file in {manifest}: {name}")
            if frozen.setdefault(Path(name).stem, digest) != digest:
                raise ValueError(f"Conflicting frozen label digests for {name}")
    return frozen


def _external_label_resolver(paths: Sequence[Path]) -> _ExternalLabels[Path]:
    """Resolve a physical cache key from the same files and directories as run-task."""
    files, directories = _external_sources(paths)
    frozen = _frozen_label_digests(directories)

    def resolve(key: str) -> Path:
        matches = {
            candidate.resolve()
            for directory in directories
            if (candidate := directory / f"{key}.pt").is_file()
        }
        if key in files:
            matches.add(files[key])
        if not matches:
            raise _MissingLabelKey(
                f"No --grasp-labels file matches the requested grasp cache key {key}.pt. "
                f"Supplied paths: {', '.join(map(str, paths))}. {_LABEL_KEY_NOTE}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"--grasp-labels found different files for {key}: "
                f"{', '.join(map(str, sorted(matches)))}"
            )
        path = matches.pop()
        if key in frozen:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != frozen[key]:
                    raise ValueError(f"Frozen grasp label SHA-256 mismatch: {path}")
        return path

    return _ExternalLabels(resolve, frozen)


@contextmanager
def _external_grasp_label_files(
    paths: Sequence[Path] = (), *, manifest: dict[str, dict[str, str]] | None = None
) -> Iterator[None]:
    """Resolve requested physical keys from the files and directories for one run."""
    resolve = _external_label_resolver(paths) if manifest is None else None

    @cache
    def load(key: str) -> dict[str, object]:
        if manifest is not None:
            if key not in manifest:
                raise _MissingLabelKey(
                    f"No --grasp-labels file was pinned for {key}.pt"
                )
            entry = manifest[key]
            return _read_external_labels(Path(entry["path"]), entry["sha256"])
        assert resolve is not None
        return _read_external_labels(resolve(key))

    token = _EXTERNAL_LABELS.set(
        _ExternalLabels(load, resolve.frozen if resolve is not None else {})
    )
    try:
        yield
    finally:
        _EXTERNAL_LABELS.reset(token)


@dataclass(frozen=True, slots=True, eq=False)
class RankedGrasps:
    """Label-indexed commands, with row-local ranking and file provenance.

    Iteration preserves the existing pose/order/key protocol. Only the pool is
    concatenated across distinct bindings. Negative order entries are padding.
    """

    poses: torch.Tensor
    order: torch.Tensor
    key: str
    open_length: torch.Tensor
    target_gap: torch.Tensor | None
    """Physical target in metres, absent for explicitly fixed joint commands."""
    close_qpos: torch.Tensor
    label_ids: torch.Tensor
    key_indices: torch.Tensor
    keys: tuple[str, ...]

    def __iter__(self) -> Iterator[torch.Tensor | str]:
        yield self.poses
        yield self.order
        yield self.key


def _is_grasp_cache(provider: Callable | None) -> bool:
    while isinstance(provider, partial):
        provider = provider.func
    return isinstance(provider, ValidatedGraspCache)


def validated_label_provider(
    generator: GraspPoseGenerator | None,
    hand_commands: tuple[torch.Tensor, torch.Tensor] | None = None,
    *,
    fixed_grasp: bool = False,
    group_variants: bool = False,
    tcp_tolerance_deg: float | None = None,
) -> Callable | None:
    """Require a physical label source whenever an atomic skill uses Antipodal."""
    from embodichain.toolkits.graspkit.pg_grasp import AntipodalGraspPoseGenerator

    provider = getattr(generator, "validated_labels", None)
    if isinstance(generator, AntipodalGraspPoseGenerator) and not callable(provider):
        raise ValueError(
            "Antipodal atomic skills require a GraspValidator label cache."
        )
    options = {}
    is_cache = _is_grasp_cache(provider)
    if is_cache:
        if fixed_grasp:
            # Explicit invocation commands must be tested as supplied, even
            # when numerically equal to a profile default. As in with_commands,
            # keep refresh bookkeeping shared without mutating the service.
            bound = copy(provider.func if isinstance(provider, partial) else provider)
            bound.closing_mode = "fixed"
            provider = (
                partial(bound, *provider.args, **provider.keywords)
                if isinstance(provider, partial)
                else bound
            )
        if hand_commands is not None:
            options["with_targets"] = True
        if group_variants:
            options["group_variants"] = True
        if tcp_tolerance_deg is not None:
            options["tcp_tolerance_deg"] = tcp_tolerance_deg
    if hand_commands is not None and (
        isinstance(generator, AntipodalGraspPoseGenerator) or is_cache
    ):
        options["hand_commands"] = hand_commands
    if provider is not None and options:
        return partial(provider, **options)
    return provider


def _cache_key(
    urdf: Path, vertices: torch.Tensor, triangles: torch.Tensor, signature: dict
) -> str:
    """Hash canonical little-endian float32 vertices, int32 indices and policy JSON."""
    config = signature.get("config", {})
    directions = config.get("validation_approach_directions")
    if directions is not None:
        from .config import _normalize_validation_directions

        signature = {
            **signature,
            "config": {
                **config,
                "validation_approach_directions": _normalize_validation_directions(
                    directions
                ).tolist(),
            },
        }
    with urdf.open("rb") as stream:
        hand = hashlib.file_digest(stream, "md5").hexdigest()
    mesh = hashlib.md5()
    for value, dtype in ((vertices, "<f4"), (triangles, "<i4")):
        mesh.update(value.detach().cpu().numpy().astype(dtype, copy=False).tobytes())
    mesh.update(
        json.dumps(
            signature, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )
    return f"{hand}-{mesh.hexdigest()}"


def _resolve_label_key(
    key: str,
    resolve: Callable[[str], _LabelResult],
    urdf: Path,
    vertices: torch.Tensor,
    triangles: torch.Tensor,
    signature: dict,
    pose_adjustment: dict | None,
) -> tuple[str, _LabelResult]:
    """Resolve labels or their path, using a compatible key only after a genuine miss.

    Labels prepared before a target carried its simulated collision shape were
    validated on the default one; they remain usable until labels for the
    target's own shape are prepared.
    """
    try:
        return key, resolve(key)
    except _MissingLabelKey as missing:
        # An explicitly frozen deployment selects rows from its original job.
        # Keep every physical input and the original key bound to those rows.
        if (
            isinstance(resolve, _ExternalLabels)
            and resolve.frozen
            and signature.get("schema") == 13
            and signature.get("engine", "").partition("+")[0] in {"0.7.0", "0.7.1rc1"}
            and signature.get("config", {}).get("physics") == "default"
        ):
            original = signature | _FROZEN_VALIDATOR
            archived = _cache_key(urdf, vertices, triangles, original)
            if archived in resolve.frozen:
                return archived, resolve(archived)
        if "closing_mode" in signature.get("config", {}):
            # Width-aware labels and their fixed-mode counterparts must have
            # been tested on the exact configured physical collision shape.
            raise
        candidates = []
        for base in (signature, _with_default_collision(signature)):
            if base is None:
                continue
            if base is not signature:
                candidates.append(base)
            legacy = base.copy()
            if "tcp_symmetry" in legacy:
                del legacy["tcp_symmetry"], legacy["group_nms"]
                candidates.append(legacy)
            if (pose_adjustment or {}).get("mirrored") is False:
                # Direct callers historically hashed an explicit False, while
                # PickUp's original-side labels omitted this no-op adjustment.
                candidates.append(dict(legacy, pose_adjustment=pose_adjustment))
        for legacy in candidates:
            legacy_key = _cache_key(urdf, vertices, triangles, legacy)
            try:
                return legacy_key, resolve(legacy_key)
            except _MissingLabelKey:
                continue
        raise missing from None


def _with_default_collision(signature: dict) -> dict | None:
    """Return the signature validated on the default collision shape, if different."""
    rigid = signature.get("config", {}).get("rigid", {})
    collision = rigid.get("shape", {}).get("collision")
    if collision is None or collision == _DEFAULT_VALIDATION_COLLISION:
        return None
    config = dict(signature["config"])
    config["rigid"] = dict(
        rigid, shape=dict(rigid["shape"], collision=dict(_DEFAULT_VALIDATION_COLLISION))
    )
    return dict(signature, config=config)


def _rank_labels(
    tcp: torch.Tensor,
    vertices: torch.Tensor,
    object_poses: torch.Tensor,
    directions: torch.Tensor,
    geometry: FixedGripperCollisionGeometry,
    algorithm: AntipodalGraspPoseGeneratorCfg,
    collision: ParallelJawGraspCollisionCfg,
    part: str = "center",
    *,
    axis: torch.Tensor | None = None,
    positive: bool | torch.Tensor = True,
    middle_gap: float | None = None,
    middle_only: bool = False,
    on_support: bool = True,
    qualify: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    allowed_labels: torch.Tensor | None = None,
    contact_pose: torch.Tensor | None = None,
    alignment_angle: float | None = None,
    tcp_tolerance_deg: float | None = None,
) -> torch.Tensor:
    """Filter by final TCP +Z and rank eligible labels by contact-frame cost."""
    contact = tcp @ torch.linalg.inv(
        tcp.new_tensor(geometry.provenance["grasp_from_tcp"])
    )
    tcp_z = torch.nn.functional.normalize(tcp[:, :3, 2], dim=-1)
    min_cosine = _tcp_approach_min_cosine(tcp_tolerance_deg)
    points = geometry.points.to(tcp)
    weights = _normalized_ranking_weights(
        algorithm.angle_weight, algorithm.center_weight
    )
    orders = []
    batch = len(object_poses)
    if part in ("top", "bottom"):
        axis = tcp.new_tensor([0.0, 0.0, 1.0])
        positive = part == "top"
    if axis is not None:
        axis = torch.nn.functional.normalize(axis.to(tcp).expand(batch, 3), dim=-1)
    signs = torch.as_tensor(positive, device=tcp.device).expand(batch)
    directions = torch.nn.functional.normalize(
        directions.to(tcp).expand(batch, 3), dim=-1
    )
    for row, (pose, approach) in enumerate(zip(object_poses, directions, strict=True)):
        alignment = tcp_z @ (pose[:3, :3].T @ approach)
        aligned = alignment >= min_cosine
        if allowed_labels is not None:
            aligned &= allowed_labels
        label_ids = torch.where(aligned)[0]
        if not len(label_ids):
            orders.append(label_ids)
            continue
        # Rank object regions and approach relative to the sampled contact,
        # but test support clearance with the hand at its actual validated TCP.
        placed = pose @ contact[label_ids]
        world = placed if contact_pose is None else pose @ contact_pose[label_ids]
        mesh = vertices @ pose[:3, :3].T + pose[:3, 3]
        lo, hi = mesh.amin(0), mesh.amax(0)
        center = (lo + hi) / 2 if algorithm.center_mode == "bounds" else mesh.mean(0)
        centers = world[:, :3, 3]
        closing = torch.nn.functional.normalize(world[:, :3, 0], dim=-1)
        valid = (
            _closing_axis_deviation(closing, approach)
            <= algorithm.approach_deviation_angle
        )
        if axis is not None:
            projected = mesh @ axis[row]
            low, high = projected.amin(), projected.amax()
            span = high - low
            positions = centers @ axis[row]
            if middle_only:
                valid &= (positions >= low + span / 3) & (positions <= high - span / 3)
            else:
                # Signed coordinates put the requested object end on the positive side.
                sign = torch.where(signs[row], 1.0, -1.0)
                fraction = (
                    (1 + middle_gap) / 2
                    if middle_gap is not None
                    else (0.5 if algorithm.center_mode == "bounds" else 0.65)
                )
                cut = (low + high) * sign / 2 + (fraction - 0.5) * span
                valid &= positions * sign > cut
                if algorithm.center_mode == "bounds":
                    center = center + sign * axis[row] * span / 4
                else:
                    center = mesh[projected * sign > cut].mean(0)
        if collision.filter_ground_collision and on_support:
            # A label can come from a different resting orientation. Recheck
            # the open hand against the current support, in bounded tiles.
            for begin in range(0, len(world), 256):
                block = placed[begin : begin + 256, 2]
                clearance = (block[:, :3] @ points.T).amin(1) + block[:, 3] - lo[2]
                valid[begin : begin + 256] &= clearance >= collision.collision_threshold
        if alignment_angle is not None:
            valid &= (world[:, :3, 2] @ approach) >= math.cos(alignment_angle)
        if qualify is not None:
            valid &= qualify(placed, label_ids)
        ids = torch.where(valid)[0]
        if len(ids):
            costs = _grasp_costs(world[ids], centers[ids], approach, center, weights)
            ids = ids[costs.argsort(stable=True)]
        orders.append(label_ids[ids])
    return torch.nn.utils.rnn.pad_sequence(orders, batch_first=True, padding_value=-1)


def _group_ranked_variants(
    order: torch.Tensor, pairs: torch.Tensor, label_count: int
) -> torch.Tensor:
    """Rank each group by its first eligible member and mask each ineligible side."""
    rows, count = order.shape
    if count == 0:
        return order.new_empty((rows, 0, 2))
    ranks = order.new_full((rows, label_count + 1), count)
    ranks.scatter_(
        1,
        order.masked_fill(order < 0, label_count),
        torch.arange(count, device=order.device).expand_as(order),
    )
    # Padded label ranks target a spare column; missing sides never become eligible.
    member_ranks = ranks[:, pairs.clamp_min(0)].masked_fill(pairs < 0, count)
    first = member_ranks.amin(dim=2)
    eligible = pairs.expand(rows, -1, -1).masked_fill(member_ranks == count, -1)
    sorted_groups = first.argsort(stable=True)
    result = [
        members[ids[row_ranks[ids] < count]]
        for members, ids, row_ranks in zip(eligible, sorted_groups, first, strict=True)
    ]
    return torch.nn.utils.rnn.pad_sequence(result, batch_first=True, padding_value=-1)


def _world_pose_rows(
    local: torch.Tensor, order: torch.Tensor, object_poses: torch.Tensor
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Express valid labels in each live object's world frame, preserving rank."""
    rows = []
    for pose, ids in zip(object_poses, order, strict=True):
        candidates = pose @ local[ids[ids >= 0]]
        rows.append(
            (
                candidates,
                torch.arange(len(candidates), device=pose.device, dtype=pose.dtype),
            )
        )
    return rows


@dataclass
class ValidatedGraspCache:
    """Resolve object-local labels for one configured parallel-jaw hand."""

    hand: dict
    algorithm: dict
    collision_cfg: ParallelJawGraspCollisionCfg
    geometry: FixedGripperCollisionGeometry
    qualify: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None

    force_refresh: bool = False
    physics: str = "default"
    # Planning policy for the physically tested sides in the label file.
    tcp_symmetry: str = "z_roll_180"
    validation_approach_directions: tuple[tuple[float, ...], ...] | None = None
    validation_physics_config: dict[str, object] | None = None
    closing_mode: str = "open_length"
    preload_ratio: float = DEFAULT_PRELOAD_RATIO
    export_dir: Path | None = None
    validation_support_up_axis: tuple[float, float, float] | None = None
    """Object-local up axis for sampling stable validation placements."""
    _refreshed: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        _closing_policy(self.closing_mode, self.preload_ratio)
        if self.tcp_symmetry not in ("none", "z_roll_180"):
            raise ValueError("tcp_symmetry must be 'none' or 'z_roll_180'.")

    @classmethod
    def from_geometry(
        cls,
        hand: dict,
        algorithm: dict,
        collision: ParallelJawGraspCollisionCfg,
        geometry: FixedGripperCollisionGeometry,
        *,
        force_refresh: bool = False,
        physics: str = "default",
        tcp_symmetry: str = "z_roll_180",
        qualify: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        closing_mode: str = "open_length",
        preload_ratio: float = DEFAULT_PRELOAD_RATIO,
        export_dir: Path | None = None,
    ) -> ValidatedGraspCache:
        """Use mounted geometry for validation and the run policy for planning."""
        source = geometry.provenance
        tcp = np.asarray(source["root_from_tcp"])
        description = dict(
            hand,
            fpath=source["urdf_path"],
            root_link=source["root_link"],
            default_root_from_tcp=tcp.tolist(),
            root_from_contact_frame=(
                tcp @ np.linalg.inv(source["grasp_from_tcp"])
            ).tolist(),
            collision_links=list(dict.fromkeys(p["link"] for p in source["parts"])),
            mesh_paths=source["mesh_paths"],
        )
        if any(
            np.float32(source["joint_positions"][name]) != np.float32(value)
            for name, value in description["joint_commands"]["open"].items()
        ):
            from embodichain.lab.sim.utility.gripper_geometry import (
                build_gripper_collision_geometry,
            )

            geometry = build_gripper_collision_geometry(
                description, point_spacing=source["point_spacing_m"]
            )
        return cls(
            description,
            algorithm,
            collision,
            geometry,
            qualify=qualify,
            physics=physics,
            tcp_symmetry=tcp_symmetry,
            force_refresh=force_refresh,
            closing_mode=closing_mode,
            preload_ratio=preload_ratio,
            export_dir=export_dir,
        )

    def with_commands(self, values: torch.Tensor) -> ValidatedGraspCache:
        """Bind open and grasp rows in mounted joint order to the full native hand.

        The returned cache shares refresh bookkeeping and expands commands for
        mimic joints that the mounted robot does not command independently.
        """
        defaults = self.hand["joint_commands"]
        names = (
            self.hand.get("binding", {}).get("control_joint_names")
            or self.hand["control_parts"]["eef"]
        )
        if values.shape != (2, len(names)):
            raise ValueError(
                "Invocation command width disagrees with the native hand binding."
            )
        commands = {}
        for command, row in zip(("open", "grasp"), values, strict=True):
            native = defaults[command]
            if torch.equal(row, row.new_tensor([native[name] for name in names])):
                commands[command] = native
                continue
            # Runtime buffers round URDF endpoints to float32. Retain the native
            # value when an override reuses either calibrated endpoint.
            effective = {}
            for name, value in zip(names, row.tolist(), strict=True):
                effective[name] = next(
                    (
                        target[name]
                        for target in defaults.values()
                        if row.new_tensor(target[name]).item() == value
                    ),
                    value,
                )
            if native.keys() - effective.keys():
                # Bindings can command only the leader of a coupled pair.
                xml = ET.parse(get_data_path(self.hand["fpath"]))
                mimics = {
                    j.attrib["name"]: j.find("mimic") for j in xml.findall("joint")
                }

                def resolve(name: str) -> float:
                    if name not in effective:
                        mimic = mimics[name]
                        effective[name] = (
                            native[name]
                            if mimic is None
                            else (
                                resolve(mimic.attrib["joint"])
                                * float(mimic.get("multiplier", "1"))
                                + float(mimic.get("offset", "0"))
                            )
                        )
                    return effective[name]

                effective = {name: resolve(name) for name in native}
            commands[command] = effective
        if commands == defaults:
            return self
        # Bound views share the per-key force-refresh bookkeeping.
        bound = copy(self)
        bound.hand = dict(self.hand, joint_commands=commands)
        if commands["open"] != defaults["open"]:
            from embodichain.lab.sim.utility.gripper_geometry import (
                build_gripper_collision_geometry,
            )

            bound.geometry = build_gripper_collision_geometry(
                bound.hand, point_spacing=self.geometry.provenance["point_spacing_m"]
            )
        return bound

    def __call__(
        self,
        vertices: torch.Tensor,
        triangles: torch.Tensor,
        attrs: dict | None,
        object_poses: torch.Tensor,
        directions: torch.Tensor,
        part: str = "center",
        *,
        hand_commands: tuple[torch.Tensor, torch.Tensor] | None = None,
        group_variants: bool = False,
        **options,
    ) -> tuple[torch.Tensor, torch.Tensor, str] | RankedGrasps:
        """Rank labels per row using the executed commands and current object pose.

        With ``z_roll_180``, a ``group_variants`` query returns
        ``(B, N, 2)`` ordered label indices for the original and half-turn TCP.
        Each -1 denotes an unavailable side. With ``none``, the query returns
        only eligible original labels in a ``(B, N)`` table. Forced variants
        select the authored side of their adjusted TCP in either mode.
        """
        if group_variants:
            options["group_variants"] = True
        if hand_commands is None:
            return self._rank(
                vertices, triangles, attrs, object_poses, directions, part, **options
            )
        pairs = torch.stack(hand_commands, dim=1).detach().cpu()
        unique, groups = pairs.unique(dim=0, return_inverse=True)
        if len(unique) == 1:
            return self.with_commands(unique[0])._rank(
                vertices, triangles, attrs, object_poses, directions, part, **options
            )
        pools, keys, targets = [], [], []
        orders = [None] * len(pairs)
        offset = 0
        for index, pair in enumerate(unique):
            rows = (groups == index).nonzero().flatten().tolist()
            row_options = options.copy()
            for name, shape in (("axis", (len(pairs), 3)), ("positive", (len(pairs),))):
                value = options.get(name)
                if isinstance(value, torch.Tensor):
                    row_options[name] = value.expand(shape)[rows]
            pool = self.with_commands(pair)._rank(
                vertices,
                triangles,
                attrs,
                object_poses[rows],
                directions.expand(len(pairs), 3)[rows],
                part,
                **row_options,
            )
            local, order, key = pool
            if isinstance(pool, RankedGrasps):
                targets.append(pool)
            pools.append(local)
            keys.append(key)
            for row, ids in zip(rows, order, strict=True):
                orders[row] = torch.where(ids >= 0, ids + offset, -1)
            offset += len(local)
        order = torch.nn.utils.rnn.pad_sequence(
            orders, batch_first=True, padding_value=-1
        )
        poses, key = torch.cat(pools), "+".join(keys)
        if not targets:
            return poses, order, key
        if len(targets) != len(pools):
            raise ValueError("Cannot mix command and pose-only label pools.")
        return RankedGrasps(
            poses,
            order,
            key,
            torch.cat([pool.open_length for pool in targets]),
            (
                torch.cat([pool.target_gap for pool in targets])
                if self.closing_mode == "open_length"
                else None
            ),
            torch.cat([pool.close_qpos for pool in targets]),
            torch.cat([pool.label_ids for pool in targets]),
            torch.cat(
                [torch.full_like(pool.label_ids, i) for i, pool in enumerate(targets)]
            ),
            tuple(keys),
        )

    def ranked_world_poses(
        self,
        *,
        mesh_vertices: torch.Tensor,
        mesh_triangles: torch.Tensor,
        obj_poses: torch.Tensor,
        approach_direction: torch.Tensor,
        attrs: dict | None = None,
        on_support: bool = True,
        tcp_tolerance_deg: float | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return validated world-frame candidates and their row-local rank costs."""
        local, order, _ = self(
            mesh_vertices,
            mesh_triangles,
            attrs,
            obj_poses,
            approach_direction,
            on_support=on_support,
            tcp_tolerance_deg=tcp_tolerance_deg,
        )
        return _world_pose_rows(local, order, obj_poses)

    def _prepare_labels(
        self,
        key: str,
        urdf: Path,
        vertices: torch.Tensor,
        triangles: torch.Tensor,
        signature: dict,
        output_dir: Path | None,
        *,
        prepared_mesh: Path | None = None,
    ) -> Path:
        """Run one isolated validator under the per-key preparation lock."""
        directory = (
            _LABEL_CACHE_DIR
            if output_dir is None
            else output_dir.expanduser().resolve()
        )
        if output_dir is not None and directory == _LABEL_CACHE_DIR.resolve():
            raise ValueError(
                "Choose an external --output-dir distinct from the built-in validated cache directory."
            )
        refresh = self.force_refresh and output_dir is None
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{key}.pt"
        if not path.exists() or (refresh and key not in self._refreshed):
            with (directory / f"{key}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.exists() or (refresh and key not in self._refreshed):
                    print(f"Validating antipodal grasps for {path.name}", flush=True)
                    with TemporaryDirectory(dir=directory) as temp:
                        work = Path(temp)
                        if prepared_mesh is None:
                            native_urdf = self._write_validation_assets(
                                work, urdf, vertices, triangles
                            )
                            mesh = work / "target.obj"
                        else:
                            mesh = prepared_mesh
                            native_urdf = urdf
                        (work / "job.json").write_text(
                            json.dumps(
                                signature
                                | {
                                    "label_key": key,
                                    "mesh": str(mesh),
                                    "urdf": str(native_urdf),
                                    "save_evidence": output_dir is None,
                                }
                            )
                        )
                        subprocess.run(
                            [sys.executable, "-m", __name__, str(work)], check=True
                        )
                        (work / "labels.pt").replace(path)
                    if refresh:
                        self._refreshed.add(key)
        if output_dir is not None:
            data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            poses = _validated_grasp_poses(data, path)
            config = signature["config"]
            fields = _compact_fields(config["closing_mode"], data)
            _validate_targets(data, path, config, urdf, subtree_root=self._subtree_root)
            if data.keys() != fields:
                raise ValueError(
                    f"{path} must contain only {sorted(fields)}. Choose an output directory for compact labels."
                )
            _validated_variant_pairs(
                data["variant_pairs"], data.get("contact_pose", poses), path
            )
            _authored_label_mask(data)
        if self.export_dir is not None:
            # A preview is a local handoff, including cache hits. References
            # must survive teardown of both the host scene and the worker.
            preview = Path(self.export_dir).expanduser().resolve() / key
            preview.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=preview) as temp:
                work = Path(temp)
                standalone = self._write_validation_assets(
                    work, Path(get_data_path(self.hand["fpath"])), vertices, triangles
                )
                payload = signature["config"] | {
                    "mesh": str(preview / "target.obj"),
                    "gripper_urdf": str(standalone.resolve()),
                    "labels": str(path.resolve()),
                }
                (work / "hand.json").write_text(json.dumps(payload, indent=2))
                for name in ("target.obj", "hand.json"):
                    (work / name).replace(preview / name)
            print(f"Grasp preview: {preview / 'hand.json'}", flush=True)
        return path

    @property
    def _subtree_root(self) -> str | None:
        if self.hand.get("extract_subtree") or self.hand.get("mesh_paths"):
            return self.hand["root_link"]
        return None

    def _write_validation_assets(
        self, work: Path, urdf: Path, vertices: torch.Tensor, triangles: torch.Tensor
    ) -> Path:
        """Export the scaled target to target.obj and return the standalone hand URDF."""
        import trimesh

        # Text OBJ preserves float32 coordinates in the native mesh importer.
        trimesh.Trimesh(
            vertices=vertices.detach().cpu().numpy(),
            faces=triangles.detach().cpu().numpy(),
            process=False,
        ).export(work / "target.obj", digits=17)
        native_urdf = urdf
        if (root := self._subtree_root) is not None:
            from embodichain.data.urdf import materialize_urdf_subtree

            native_urdf = materialize_urdf_subtree(
                urdf,
                root,
                mesh_paths={
                    k: get_data_path(v)
                    for k, v in self.hand.get("mesh_paths", {}).items()
                },
            )
        return native_urdf

    def precompute(
        self,
        vertices: torch.Tensor,
        triangles: torch.Tensor,
        attrs: dict | None = None,
        *,
        hand_commands: tuple[torch.Tensor, torch.Tensor] | None = None,
        pose_adjustment: dict | None = None,
        output_dir: Path | None = None,
    ) -> Path:
        """Populate the planning cache for one mesh and one execution command pair.

        Args:
            vertices: Scaled object-local vertices from the live antipodal affordance.
            triangles: Face indices referencing those vertices in their original order.
            attrs: Physics attributes from the same affordance.
            hand_commands: Optional open and grasp vectors in control-part joint order.
            pose_adjustment: Final TCP adjustments applied by the consuming invocation.
            output_dir: External directory for compact labels named by the same
                planning key. Paired labels include variant indices. The default
                prepares the full internal cache.

        Returns:
            Path to the physically tested label file used by the planner.
        """
        cache = (
            self
            if hand_commands is None
            else self.with_commands(torch.stack(hand_commands).detach().cpu())
        )
        key, urdf, signature, _ = cache._label_job(
            vertices, triangles, attrs, pose_adjustment
        )
        return cache._prepare_labels(
            key, urdf, vertices, triangles, signature, output_dir
        )

    def _label_job(
        self,
        vertices: torch.Tensor,
        triangles: torch.Tensor,
        attrs: dict | None,
        pose_adjustment: dict | None,
    ) -> tuple[str, Path, dict, AntipodalGraspPoseGeneratorCfg]:
        from .config import (
            DEFAULT_NUM_ENVS,
            GraspSamplingCfg,
            VALIDATION_REVISION,
            _normalize_validation_directions,
        )

        hand = self.hand
        urdf = Path(get_data_path(hand["fpath"]))
        description = {
            k: hand[k]
            for k in (
                "model_id",
                "root_link",
                "pad_links",
                "collision_links",
                "root_from_contact_frame",
                "min_opening_width",
                "max_opening_width",
                "qpos_limits",
                "joint_drive_props",
                "attrs",
                "link_attrs",
            )
            if k in hand
        }
        if self.physics == "newton" and "root_props" in hand:
            description["root_props"] = hand["root_props"]
        defaults = GraspSamplingCfg()
        up = self.validation_support_up_axis
        sampling = GraspSamplingCfg(
            support_up_axis=(
                _normalize_validation_directions([up])[0].tolist()
                if up is not None
                else None
            ),
            sample_count=self.algorithm.get("sample_count", defaults.sample_count),
            candidates_per_direction=self.algorithm.get(
                "max_candidates", defaults.candidates_per_direction
            ),
        )
        algorithm = AntipodalGraspPoseGeneratorCfg(
            **(
                dict(
                    approach_direction_samples=1,
                    approach_alignment_angle=math.radians(
                        sampling.approach_tolerance_deg
                    ),
                    sample_count=sampling.sample_count,
                    max_candidates=sampling.candidates_per_direction,
                )
                | self.algorithm
            )
        )
        config = {
            "physics": self.physics,
            **_closing_policy(self.closing_mode, self.preload_ratio),
            "gripper": dict(
                description=description,
                root_from_tcp=hand["default_root_from_tcp"],
                open_qpos=hand["joint_commands"]["open"],
                close_qpos=hand["joint_commands"]["grasp"],
            ),
            "rigid": {
                "attrs": {
                    group: {
                        k: (v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in props.items()
                    }
                    for group, props in (attrs or {}).items()
                    if props is not None and group != "collision"
                },
                "shape": {
                    "collision": _validation_collision((attrs or {}).get("collision"))
                },
            },
            "collision_threshold": self.collision_cfg.collision_threshold,
            "close_wait_steps": 60,
            "enable_disturbance": True,
        }
        if self.validation_approach_directions is not None:
            config["validation_approach_directions"] = (
                self.validation_approach_directions
            )
        if self.validation_physics_config is not None:
            config["validation_physics_config"] = self.validation_physics_config
        settings = dict(
            algorithm=algorithm.to_dict(),
            collision=self.collision_cfg.to_dict(),
            point_spacing=self.geometry.provenance["point_spacing_m"],
        )
        signature = dict(
            schema=VALIDATION_REVISION,
            joint_names=list(hand["joint_commands"]["open"]),
            target_mesh_format="obj",
            config=config,
            sampling=sampling.to_dict(),
            generator=settings,
            num_envs=DEFAULT_NUM_ENVS,
            engine=version("dexsim-engine"),
            hand_geometry=self.geometry.provenance["points_sha256"],
            hand_files=sorted(self.geometry.provenance["files_sha256"].values()),
            mesh_shape=[list(vertices.shape), list(triangles.shape)],
        )
        adjustment = dict(pose_adjustment or {})
        # These fields identify the physical trials and preserve existing paired keys.
        # The planner's choice of allowed sides does not change those trials.
        signature["tcp_symmetry"] = "z_roll_180"
        signature["group_nms"] = "modulo_half_turn"
        if adjustment.get("mirrored") is False:
            del adjustment["mirrored"]
        if adjustment:
            signature["pose_adjustment"] = adjustment
        key = _cache_key(urdf, vertices, triangles, signature)
        return key, urdf, signature, algorithm

    def _lookup(
        self,
        vertices: torch.Tensor,
        triangles: torch.Tensor,
        attrs: dict | None,
        pose_adjustment: dict | None,
    ) -> tuple[dict, str, AntipodalGraspPoseGeneratorCfg]:
        """Map completed labels without acquiring a preparation lock or starting physics."""
        key, urdf, signature, algorithm = self._label_job(
            vertices, triangles, attrs, pose_adjustment
        )
        external = _EXTERNAL_LABELS.get()

        def load(candidate_key: str) -> dict:
            return torch.load(
                _internal_label_path(candidate_key),
                weights_only=True,
                map_location="cpu",
                mmap=True,
            )

        resolved_key, labels = _resolve_label_key(
            key, external or load, urdf, vertices, triangles, signature, pose_adjustment
        )
        if (
            (resolved_key == key or "closing_mode" in signature.get("config", {}))
            and "tcp_symmetry" in signature
            and "variant_pairs" not in labels
        ):
            raise ValueError(
                f"{resolved_key}.pt: paired grasp labels must contain variant_pairs."
            )
        if self.qualify is not None and "open_length" not in labels:
            raise ValueError(
                f"{resolved_key}.pt: this grasp qualifier requires open_length. "
                "Supply a label file containing opening widths."
            )
        _validate_targets(
            labels,
            Path(f"{resolved_key}.pt"),
            signature.get("config", {}),
            urdf,
            subtree_root=self._subtree_root,
        )
        return labels, resolved_key, algorithm

    def _rank(
        self,
        vertices: torch.Tensor,
        triangles: torch.Tensor,
        attrs: dict | None,
        object_poses: torch.Tensor,
        directions: torch.Tensor,
        part: str = "center",
        *,
        axis: torch.Tensor | None = None,
        positive: bool | torch.Tensor = True,
        middle_gap: float | None = None,
        middle_only: bool = False,
        on_support: bool = True,
        pose_adjustment: dict | None = None,
        tcp_tolerance_deg: float | None = None,
        group_variants: bool = False,
        with_targets: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, str] | RankedGrasps:
        """Return object-frame TCPs, ordered label indices per scene and the cache key.

        The host must prepare labels for the effective hand, mesh and sampling
        configuration before planning. For each live placement only TCPs within
        ``tcp_tolerance_deg`` (default 20 degrees) of the requested approach enter
        contact-frame filtering. Eligible labels are ordered by contact-frame cost,
        with file order breaking ties. A padding index of -1
        marks the end of a scene's eligible candidates.
        """
        labels, key, algorithm = self._lookup(
            vertices, triangles, attrs, pose_adjustment
        )
        poses = labels["grasp_pose"].to(object_poses)
        check = None
        if self.qualify is not None:
            widths = labels["open_length"].to(poses)

            def check(world: torch.Tensor, label_ids: torch.Tensor) -> torch.Tensor:
                return self.qualify(world, widths[label_ids])

        pairs = labels.get("variant_pairs")
        allow_half_turn = self.tcp_symmetry == "z_roll_180" and "mirrored" not in (
            pose_adjustment or {}
        )
        allowed_labels = None
        if pairs is not None and not allow_half_turn:
            allowed_labels = _authored_label_mask(labels).to(poses.device)
        order = _rank_labels(
            poses,
            vertices.to(poses),
            object_poses,
            directions,
            self.geometry,
            algorithm,
            self.collision_cfg,
            part,
            axis=axis,
            positive=positive,
            middle_gap=middle_gap,
            middle_only=middle_only,
            on_support=on_support,
            qualify=check,
            allowed_labels=allowed_labels,
            contact_pose=(
                labels["contact_pose"].to(poses) if "contact_pose" in labels else None
            ),
            alignment_angle=self.algorithm.get("approach_alignment_angle"),
            tcp_tolerance_deg=tcp_tolerance_deg,
        )
        if group_variants and allow_half_turn:
            if pairs is None:
                order = torch.stack((order, torch.full_like(order, -1)), dim=-1)
            else:
                order = _group_ranked_variants(
                    order, pairs.to(order.device), len(poses)
                )
        print(
            f"Ranked {len(poses)} validated grasps from {key}.pt"
            + (" (no eligible candidates before IK)" if order.shape[1] == 0 else ""),
            flush=True,
        )
        if with_targets:
            names = (
                self.hand.get("binding", {}).get("control_joint_names")
                or self.hand["control_parts"]["eef"]
            )
            native = labels["joint_names"]
            columns = [native.index(name) for name in names]
            ids = torch.arange(len(poses), device=poses.device)
            return RankedGrasps(
                poses,
                order,
                key,
                labels["open_length"].to(poses),
                (
                    labels["target_gap"].to(poses)
                    if self.closing_mode == "open_length"
                    else None
                ),
                labels["close_qpos"][:, columns].to(poses),
                ids,
                torch.zeros_like(ids),
                (key,),
            )
        return poses, order, key


def _adjust_candidates(poses: torch.Tensor, settings: dict) -> torch.Tensor:
    """Apply PickUp adjustments before pairing the candidate orientations."""
    poses = poses.clone()
    if settings.get("mirrored"):
        poses[:, :3, :2] *= -1
    if settings.get("rotate_upright"):
        axis = poses.new_tensor(settings["upright_axis"])
        angle = (
            torch.where(poses[:, :3, 1] @ axis < 0, -1.0, 1.0)
            * settings["rotate_upright"]
        )
        y, z = poses[:, :3, 1].clone(), poses[:, :3, 2].clone()
        cos, sin = angle.cos()[:, None], angle.sin()[:, None]
        poses[:, :3, 1] = cos * y + sin * z
        poses[:, :3, 2] = cos * z - sin * y
    if "grasp_frame_to_eef" in settings:
        poses = poses @ poses.new_tensor(settings["grasp_frame_to_eef"])
    return poses


def _generate(work: Path) -> None:
    from .config import GraspSamplingCfg
    from .labeling import label_grasps

    job = json.loads((work / "job.json").read_text())
    adjustment = job.get("pose_adjustment", {})
    config = job["config"] | {"label_key": job["label_key"]}
    if "retract" in adjustment:
        config["grasp_retract_distance"] = adjustment.pop("retract")
    label_grasps(
        config,
        GraspSamplingCfg(**job["sampling"]),
        Path(job["mesh"]),
        Path(job["urdf"]),
        work / "labels.pt",
        work,
        job["num_envs"],
        False,
        save_evidence=job.get("save_evidence", True),
        generator_settings=job["generator"],
        candidate_transform=(
            (lambda poses: _adjust_candidates(poses, adjustment))
            if adjustment
            else None
        ),
    )


if __name__ == "__main__":
    _generate(Path(sys.argv[1]))
