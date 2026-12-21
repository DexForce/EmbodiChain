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

"""Read prepared G1 clips and write a portable H1 library plus its MuJoCo cache."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation

from .._tracking import DT, FPS, NQ, ROOT_Q

__all__: list[str] = []


def load_clips(
    path: Path, names: tuple[str, ...], selection: Sequence[str] | None
) -> dict[str, np.ndarray]:
    """Read original XYZW samples without re-normalizing before the IK solve."""
    with np.load(path, allow_pickle=False) as data:
        if float(data["fps"]) != FPS or str(data["quaternion_order"]) != "xyzw":
            raise ValueError("Expected a 50 Hz XYZW archive from prepare_lafan1.py")
        if tuple(data["joint_names"]) != names:
            raise ValueError("G1 joint order does not match the UnitreeG1 profile")
        q = data["qpos"]
        if data["names"].ndim != 1:
            raise ValueError("Expected one G1 name per clip")
        labels = data["names"].astype(str).tolist()
        starts, lengths = data["starts"], data["lengths"]
        if (
            not labels
            or len(set(labels)) != len(labels)
            or lengths.shape != (len(labels),)
            or not np.issubdtype(starts.dtype, np.integer)
            or not np.issubdtype(lengths.dtype, np.integer)
            or (lengths < 2).any()
            or not np.array_equal(starts, np.r_[0, lengths.cumsum()[:-1]])
            or q.shape != (int(lengths.sum()), ROOT_Q + len(names))
            or not np.isfinite(q).all()
            or (np.linalg.norm(q[:, 3:7], axis=1) < 1e-8).any()
        ):
            raise ValueError("Invalid G1 poses or clip boundaries")
        if selection is not None and (
            not selection
            or set(selection) - set(labels)
            or len(selection) != len(set(selection))
        ):
            raise ValueError(
                "Requested clips must be unique and present in the archive"
            )
        return {
            label: q[s : s + n]
            for label, s, n in zip(labels, starts, lengths, strict=True)
            if selection is None or label in selection
        }


def differentiate(x: np.ndarray) -> np.ndarray:
    """Differentiate within a clip, using the MuJoCo local angular convention."""
    rot = Rotation.from_quat(x[:, [4, 5, 6, 3]])
    omega = (rot[:-1].inv() * rot[1:]).as_rotvec() / DT
    local = np.vstack((omega[0], 0.5 * (omega[:-1] + omega[1:]), omega[-1]))
    return np.column_stack(
        (
            x,
            np.gradient(x[:, :3], DT, axis=0),
            local,
            np.gradient(x[:, ROOT_Q:], DT, axis=0),
        )
    ).astype(np.float32)


def signed_turn_windows(x: np.ndarray) -> list[tuple[int, int, float]]:
    """Find upright turns of more than 270 degrees in 2.2 second windows.

    Args:
        x: One 50 Hz clip of MuJoCo states or poses. Columns 3 through 6
            contain the torso quaternion in WXYZ order.

    Returns:
        Non-overlapping (first frame, last frame, signed yaw in degrees)
        tuples in time order. Frame indices are local to the clip.
    """
    width = round(2.2 * FPS)
    if len(x) <= width:
        return []
    rot = Rotation.from_quat(x[:, [4, 5, 6, 3]]).as_matrix()
    yaw = np.degrees(np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0])))
    diff = yaw[width:] - yaw[:-width]
    upright = np.convolve(rot[:, 2, 2] > 0.45, np.ones(width + 1), "valid") == width + 1
    ids = np.flatnonzero((abs(diff) > 270) & upright)
    events = []
    for i in ids[np.argsort(-abs(diff[ids]))]:
        if all(abs(i - lo) > width for lo, _, _ in events):
            events.append((int(i), int(i + width), float(diff[i])))
    return sorted(events)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_library(
    directory: Path,
    source: Path,
    clips: dict[str, np.ndarray],
    stats: dict[str, dict[str, float]],
    joints: tuple[str, ...],
) -> str:
    """Stage the library, verify its layout and return the conversion summary."""
    from embodichain.data_pipeline.datasets import MotionLibrary

    x = np.concatenate(list(clips.values()))
    lengths = list(map(len, clips.values()))
    qpos = x[:, :NQ].copy()
    qpos[:, 3:7] = x[:, [4, 5, 6, 3]]
    qvel = x[:, NQ:].copy()
    qvel[:, 3:6] = Rotation.from_quat(qpos[:, 3:7]).apply(qvel[:, 3:6])
    library = MotionLibrary(
        qpos, qvel, lengths, list(clips), joints, FPS, quaternion_order="xyzw"
    )
    path = directory / "motion.npz"
    library.save_npz(path)
    loaded = MotionLibrary.from_npz(path, joints, quaternion_order="xyzw")
    if loaded.names != tuple(clips) or loaded.lengths.tolist() != lengths:
        raise ValueError("H1 clip boundaries changed on archive round-trip")
    cache = directory / "sim_states.npy"
    np.save(cache, x, allow_pickle=False)
    meta = dict(
        model="DexforceH1",
        root="torso_link",
        foot_collision="spheres",
        format="MotionLibrary",
        quaternion_order="xyzw",
        angular_velocity="world",
        joints=joints,
        clips=list(clips),
        starts=loaded.starts.tolist(),
        lengths=lengths,
        fps=FPS,
        frames=len(x),
        digest=loaded.content_digest,
        mujoco_state=cache.name,
        sim_order="root_xyz wxyz joint_q world_v local_w joint_qd",
        source_sha256=_digest(source / "motion.npz"),
    )
    for item in (path, cache):
        meta[item.name + "_sha256"] = _digest(item)
    turns = {name: signed_turn_windows(states) for name, states in clips.items()}
    for name, data in (("library", meta), ("turns", turns), ("quality", stats)):
        (directory / f"{name}.json").write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    # Keep G1 metadata separate from the H1 library and preserve upstream notices.
    for notice in ("SOURCES.md", "preparation.json"):
        src = source / notice
        if src.is_file():
            shutil.copy2(
                src,
                directory
                / ("g1_preparation.json" if notice == "preparation.json" else notice),
            )
    notices = source / "sources" / "retargeting"
    if notices.is_dir():
        shutil.copytree(notices, directory / "sources" / "retargeting")
    return (
        f"{len(clips)} clips, {len(x)} frames, "
        f"{sum(map(len, turns.values()))} turns, {loaded.content_digest}"
    )
