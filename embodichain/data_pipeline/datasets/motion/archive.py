# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""One NPZ contract for resident training and memory-mapped conversion."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import math
from pathlib import Path
import shutil
from typing import Literal
from zipfile import BadZipFile, ZIP_STORED
import zlib

import numpy as np

__all__ = [
    "read_archive",
    "write_archive",
    "packed_digest",
    "pose_digest",
    "validate_states",
]


_MMAP_THRESHOLD = 64 << 20


def validate_states(pos: np.ndarray, vel: np.ndarray) -> None:
    """Check float32 representability and rotation validity in bounded blocks."""
    for start in range(0, len(pos), 65536):
        block = pos[start : start + 65536].astype(np.float32, copy=False)
        speeds = vel[start : start + 65536].astype(np.float32, copy=False)
        if not np.isfinite(block).all() or not np.isfinite(speeds).all():
            raise ValueError("Motion states must be finite")
        if np.any(np.linalg.norm(block[:, 3:7], axis=-1) < 1e-8):
            raise ValueError("Motion quaternions must be nonzero")


def pose_digest(poses: np.ndarray) -> str:
    """Identify XYZW poses modulo quaternion sign, independent of archive identity."""
    canonical = np.array(poses, dtype="<f4", order="C", copy=True)
    q = canonical[:, 3:7]
    # The largest component also works at half turns (w == 0).
    pivot = np.take_along_axis(q, np.abs(q).argmax(1)[:, None], axis=1)
    q *= np.where(pivot < 0, -1.0, 1.0).astype(np.float32)
    canonical[canonical == 0] = 0.0
    return hashlib.sha256(canonical).hexdigest()


def _read_states(data: np.lib.npyio.NpzFile, key: str) -> np.ndarray:
    """Map large stored NPY members without allocating a second host bank."""
    archive = data.zip
    info = archive.getinfo(key + ".npy")
    if info.compress_type != ZIP_STORED or info.file_size < _MMAP_THRESHOLD:
        return data[key]

    # ZipFile.open validates the local header and positions the shared handle
    # after its variable-length name and ZIP64 extras. Keep that same handle
    # across metadata, data and integrity checks, even on atomic replacement.
    with archive.open(info) as member:
        offset = archive.fp.tell()
        if np.lib.format.read_magic(member) != (1, 0):
            return data[key]
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
        header = member.tell()
    if (
        len(shape) != 2
        or min(shape) < 0
        or dtype.kind not in "iuf"
        or info.file_size != header + math.prod(shape) * dtype.itemsize
        or info.compress_size != info.file_size
    ):
        raise ValueError(f"Invalid source {key} shape or dtype")
    raw = np.memmap(
        archive.fp, dtype=np.uint8, mode="c", offset=offset, shape=info.file_size
    )
    if zlib.crc32(raw) != info.CRC:
        raise BadZipFile(f"Bad CRC-32 for {info.filename!r}")
    return raw[header:].view(dtype).reshape(shape, order="F" if fortran else "C")


def read_archive(
    path: str | Path,
    joints: Sequence[str],
    *,
    quaternion_order: Literal["xyzw", "wxyz"],
    work: Path | None = None,
    clips: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], float]:
    """Read packed states in the declared order, optionally staging NPY files in a private scratch directory.

    This validates layout. Call validate_states before using the arrays numerically.
    Missing joint and quaternion metadata use the explicit caller declarations.
    Clip boundaries are always derived from lengths and checked against stored starts.
    """
    if quaternion_order not in ("xyzw", "wxyz"):
        raise ValueError("Quaternion order must be xyzw or wxyz")
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        if (
            "quaternion_order" in data
            and str(data["quaternion_order"]) != quaternion_order
        ):
            raise ValueError(
                "Motion archive quaternion convention differs from the requested order"
            )
        if "joint_names" in data and tuple(data["joint_names"].astype(str)) != tuple(
            joints
        ):
            raise ValueError("Motion archive joint order does not match the robot")
        lengths = data["lengths"]
        raw_names = data["names"]
        if (
            raw_names.ndim != 1
            or not len(raw_names)
            or lengths.shape != raw_names.shape
            or lengths.dtype.kind not in "iu"
            or (lengths < 2).any()
        ):
            raise ValueError("Invalid source clip boundaries")
        names = raw_names.astype(str).tolist()
        if len(set(names)) != len(names):
            raise ValueError("Expected unique motion names")
        lengths = lengths.astype(np.int64, copy=False)
        starts = lengths.cumsum() - lengths
        if "starts" in data and not np.array_equal(data["starts"], starts):
            raise ValueError("Motion archive must contain consecutive clips")
        fps = float(data["fps"])
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Motion fps must be finite and positive")
        arrays = []
        for key, width in (("qpos", 7), ("qvel", 6)):
            if work is None:
                a = _read_states(data, key)
            else:
                # Conversion can request a private scratch copy, including for compressed data.
                with data.zip.open(key + ".npy") as src, (work / key).open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                a = np.load(work / key, mmap_mode="r", allow_pickle=False)
            if (
                a.shape != (int(lengths.sum()), width + len(joints))
                or a.dtype.kind not in "iuf"
            ):
                raise ValueError(f"Invalid source {key} shape or dtype")
            arrays.append(a)
    pos, vel = arrays
    if clips is not None:
        index = {name: i for i, name in enumerate(names)}
        if (
            not len(clips)
            or any(name not in index for name in clips)
            or len(set(clips)) != len(clips)
        ):
            raise ValueError("Expected a nonempty selection from unique motion names")
        selected = [index[name] for name in clips]
        rows = np.concatenate(
            [np.arange(starts[i], starts[i] + lengths[i]) for i in selected]
        )
        pos, vel = pos[rows], vel[rows]
        lengths, names = lengths[selected], list(clips)
    return pos, vel, lengths, names, fps


def _motion_columns(
    qpos: np.ndarray, qvel: np.ndarray, quaternion: np.ndarray
) -> dict[str, np.ndarray]:
    return {
        "pos": qpos[:, :3],
        "quat": quaternion,
        "q": qpos[:, 7:],
        "v": qvel[:, :3],
        "w": qvel[:, 3:6],
        "qd": qvel[:, 6:],
    }


def _motion_digest(
    columns: dict[str, np.ndarray],
    names: Sequence[str],
    joint_names: Sequence[str],
    lengths: Sequence[int],
    fps: float,
) -> str:
    """Stream the same content identity for disk-backed and resident archives."""
    # Hash selected float32 source states once on the CPU, before device
    # upload. Lengths and joint order give the byte stream its interpretation.
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                "version": 1,
                "dtype": "<f4",
                "names": names,
                "joint_names": joint_names,
                "lengths": list(lengths),
                "fps": float(fps),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    for name, values in columns.items():
        digest.update(name.encode("ascii"))
        for i in range(0, len(values), 262144):
            digest.update(
                memoryview(np.ascontiguousarray(values[i : i + 262144], dtype="<f4"))
            )
    return "motion-v1:" + digest.hexdigest()


def packed_digest(
    pos: np.ndarray,
    vel: np.ndarray,
    names: list[str],
    lengths: list[int],
    joints: tuple[str, ...],
) -> str:
    """Hash a 50 Hz XYZW bank using the training library identity."""
    return _motion_digest(
        _motion_columns(pos, vel, pos[:, 3:7]), names, joints, lengths, 50
    )


def write_archive(
    path: Path,
    pos: np.ndarray,
    vel: np.ndarray,
    lengths: Sequence[int] | np.ndarray,
    names: Sequence[str],
    joints: Sequence[str],
    fps: float = 50.0,
    *,
    compressed: bool = False,
) -> None:
    """Write validated XYZW arrays directly, including memory-mapped splits."""
    save = np.savez_compressed if compressed else np.savez
    save(
        path.expanduser(),
        qpos=pos,
        qvel=vel,
        lengths=lengths,
        starts=np.cumsum(lengths) - lengths,
        names=names,
        joint_names=joints,
        fps=fps,
        quaternion_order="xyzw",
    )
