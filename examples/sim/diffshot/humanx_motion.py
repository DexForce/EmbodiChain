# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers.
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

"""Convert HumanX basketball PKL demonstrations to EmbodiChain MotionLibrary NPZ."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import pickle
import urllib.request

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from embodichain.compute.trajectory.floating import resample_floating_trajectory
from embodichain.data_pipeline.datasets.motion import MotionLibrary

from .scene import resolve_unitree_g1_source
from .scoring import HoopGeometryCfg

__all__ = [
    "HUMANX_BASKETBALL_URLS",
    "HumanXClipBundle",
    "convert_humanx_basketball_clips",
    "ensure_humanx_basketball_pkls",
]

HUMANX_BASKETBALL_URLS: dict[str, str] = {
    "basketball_pumpfake_shot": (
        "https://raw.githubusercontent.com/wyhuai/HumanX/main/"
        "xmimic/data/motions/example/basketball_pumpfake_shot.pkl"
    ),
    "basketball_catch_throw": (
        "https://raw.githubusercontent.com/wyhuai/HumanX/main/"
        "xmimic/data/motions/example/basketball_catch_throw.pkl"
    ),
}

DEFAULT_MOTION_CACHE_DIR = Path.home() / ".cache" / "embodichain" / "diffshot_motions"


@dataclass
class HumanXClipBundle:
    """Converted 50 Hz MotionLibrary plus court-aligned reference ball trajectories."""

    motion_npz_path: Path
    object_npz_path: Path
    library: MotionLibrary
    obj_pos: dict[str, np.ndarray]
    obj_vel: dict[str, np.ndarray]
    contact: dict[str, np.ndarray]


def ensure_humanx_basketball_pkls(
    cache_dir: Path = DEFAULT_MOTION_CACHE_DIR,
) -> dict[str, Path]:
    """Download the two public HumanX Unitree G1 basketball PKLs if not cached."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for clip_key, url in HUMANX_BASKETBALL_URLS.items():
        dst = cache_dir / f"{clip_key}.pkl"
        if not dst.exists() or dst.stat().st_size == 0:
            urllib.request.urlretrieve(url, dst)
        paths[clip_key] = dst
    return paths


def _load_pkl(path: Path) -> dict:
    try:
        import joblib

        return joblib.load(path)
    except Exception:
        with path.open("rb") as f:
            return pickle.load(f)


def _resample_linear(
    arr: np.ndarray, source_fps: float, target_fps: float
) -> np.ndarray:
    """Linearly resample ``(T, ...)`` array onto the same 50 Hz grid as floating trajectory."""
    dt = 1.0 / target_fps
    intervals = (arr.shape[0] - 1) * target_fps / source_fps
    count = math.floor(math.nextafter(intervals, math.inf)) + 1
    t = np.arange(count, dtype=np.float64) * dt * source_fps
    lower = np.clip(np.floor(t).astype(np.int64), 0, arr.shape[0] - 2)
    alpha = np.clip(t - lower, 0.0, 1.0).reshape((-1,) + (1,) * (arr.ndim - 1))
    return ((1.0 - alpha) * arr[lower] + alpha * arr[lower + 1]).astype(np.float32)


def _align_clip_to_court(
    root_pos: np.ndarray,
    root_quat_xyzw: np.ndarray,
    obj_pos: np.ndarray,
    contact: np.ndarray,
    *,
    spot_xy: tuple[float, float],
    hoop: HoopGeometryCfg,
    align_by_throw: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate & translate a HumanX clip in SE(2) so the shooter faces the hoop."""
    # Compute source facing/throw direction in XY.
    rot0 = Rotation.from_quat(root_quat_xyzw[0]).as_matrix()
    src_fwd = rot0[:2, 0].copy()

    if align_by_throw:
        in_contact = np.where(contact.reshape(-1) > 0.5)[0]
        if len(in_contact) > 0:
            rel = min(len(obj_pos) - 2, int(in_contact[-1]) + 1)
            rel_end = min(len(obj_pos) - 1, rel + 5)
            dxy = obj_pos[rel_end, :2] - obj_pos[rel, :2]
            if np.linalg.norm(dxy) > 0.05:
                src_fwd = dxy

    src_yaw = math.atan2(float(src_fwd[1]), float(src_fwd[0]))
    dst_yaw = math.atan2(
        hoop.rim_center[1] - spot_xy[1], hoop.rim_center[0] - spot_xy[0]
    )
    delta_yaw = dst_yaw - src_yaw
    rot_z = Rotation.from_euler("z", delta_yaw)
    r_mat = rot_z.as_matrix()

    anchor = np.array([root_pos[0, 0], root_pos[0, 1], 0.0], dtype=np.float64)
    target_anchor = np.array([spot_xy[0], spot_xy[1], 0.0], dtype=np.float64)

    aligned_root_pos = ((root_pos - anchor) @ r_mat.T + target_anchor).astype(
        np.float32
    )
    aligned_obj_pos = ((obj_pos - anchor) @ r_mat.T + target_anchor).astype(np.float32)

    aligned_rot = rot_z * Rotation.from_quat(root_quat_xyzw)
    aligned_quat = aligned_rot.as_quat().astype(np.float32)
    # Enforce hemisphere continuity across frames before SLERP resampling.
    for i in range(1, len(aligned_quat)):
        if float(np.dot(aligned_quat[i - 1], aligned_quat[i])) < 0.0:
            aligned_quat[i] = -aligned_quat[i]

    return aligned_root_pos, aligned_quat, aligned_obj_pos


def convert_humanx_basketball_clips(
    *,
    cache_dir: Path = DEFAULT_MOTION_CACHE_DIR,
    hoop: HoopGeometryCfg | None = None,
    target_fps: float = 50.0,
    spots_xy: Sequence[tuple[float, float]] = ((-2.75, 0.0), (-3.15, 0.0)),
    device: str | torch.device = "cpu",
) -> HumanXClipBundle:
    """Download, align to court, resample to 50 Hz, and package as MotionLibrary."""
    hoop_cfg = hoop or HoopGeometryCfg()
    _, profile = resolve_unitree_g1_source()
    joint_names = tuple(profile["robot"]["joint_names"])

    pkl_paths = ensure_humanx_basketball_pkls(cache_dir)
    qpos_list: list[np.ndarray] = []
    qvel_list: list[np.ndarray] = []
    lengths: list[int] = []
    names: list[str] = []
    obj_pos_map: dict[str, np.ndarray] = {}
    obj_vel_map: dict[str, np.ndarray] = {}
    contact_map: dict[str, np.ndarray] = {}

    clip_order = (
        ("basketball_pumpfake_shot", spots_xy[0], True),
        ("basketball_catch_throw", spots_xy[min(1, len(spots_xy) - 1)], False),
    )

    for clip_key, spot_xy, align_by_throw in clip_order:
        raw_dict = _load_pkl(pkl_paths[clip_key])
        _, clip = next(iter(raw_dict.items()))
        src_fps = float(clip["fps"])
        root_pos = np.asarray(clip["root_trans_offset"], dtype=np.float64)
        root_quat = np.asarray(clip["root_rot"], dtype=np.float64)
        dof = np.asarray(clip["dof"], dtype=np.float32).reshape(len(root_pos), 29)
        obj_pos = np.asarray(clip["obj_pos"], dtype=np.float64)
        contact = np.asarray(clip["contact"], dtype=np.float32).reshape(len(root_pos))

        aligned_pos, aligned_quat, aligned_obj = _align_clip_to_court(
            root_pos,
            root_quat,
            obj_pos,
            contact,
            spot_xy=spot_xy,
            hoop=hoop_cfg,
            align_by_throw=align_by_throw,
        )

        packed = np.concatenate((aligned_pos, aligned_quat, dof), axis=-1).astype(
            np.float32
        )
        qpos_50, qvel_50 = resample_floating_trajectory(
            torch.from_numpy(packed), src_fps, target_fps
        )
        obj_50 = _resample_linear(aligned_obj, src_fps, target_fps)
        contact_50 = (_resample_linear(contact, src_fps, target_fps) > 0.5).astype(
            np.float32
        )
        obj_vel_50 = np.gradient(obj_50, 1.0 / target_fps, axis=0).astype(np.float32)

        qpos_list.append(qpos_50.numpy())
        qvel_list.append(qvel_50.numpy())
        lengths.append(len(qpos_50))
        names.append(clip_key)
        obj_pos_map[clip_key] = obj_50
        obj_vel_map[clip_key] = obj_vel_50
        contact_map[clip_key] = contact_50

    library = MotionLibrary(
        np.concatenate(qpos_list, axis=0),
        np.concatenate(qvel_list, axis=0),
        lengths,
        names,
        joint_names,
        target_fps,
        quaternion_order="xyzw",
        device=device,
    )

    motion_npz = cache_dir / "humanx_basketball_50hz.npz"
    obj_npz = cache_dir / "humanx_basketball_obj_50hz.npz"
    library.save_npz(motion_npz)
    np.savez_compressed(
        obj_npz,
        **{f"{k}__pos": v for k, v in obj_pos_map.items()},
        **{f"{k}__vel": v for k, v in obj_vel_map.items()},
        **{f"{k}__contact": v for k, v in contact_map.items()},
    )
    return HumanXClipBundle(
        motion_npz_path=motion_npz,
        object_npz_path=obj_npz,
        library=library,
        obj_pos=obj_pos_map,
        obj_vel=obj_vel_map,
        contact=contact_map,
    )
