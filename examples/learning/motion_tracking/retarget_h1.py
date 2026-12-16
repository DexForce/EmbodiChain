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

"""Retarget prepared 50 Hz LAFAN1 G1 clips to the floating-base DexForce H1."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import partial
import hashlib
import json
import multiprocessing
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from ._h1_contacts import Projector, refine
    from ._h1_kinematics import transfer
else:
    from _h1_contacts import Projector, refine
    from _h1_kinematics import transfer

__all__: list[str] = []

_FPS = 50


def _h1_model(urdf: Path | None) -> tuple[mj.MjModel, tuple[str, ...]]:
    """Compile the same spherical soles and self-contact filters as training."""
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend
    from embodichain.extensions.robots.dexforce.h1.motion import h1_motion_robot_cfg
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import RenderCfg, NewtonPhysicsCfg

    robot = h1_motion_robot_cfg(
        foot_collision="spheres",
        fpath=str(urdf.expanduser().resolve()) if urdf else None,
    )
    groups = ("head", "left_arm", "right_arm", "waist", "left_leg", "right_leg")
    names = tuple(joint for group in groups for joint in robot.control_parts[group])
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=1,
            enable_ground_plane=True,
            startup_summary="off",
            render_cfg=RenderCfg(renderer="no-render"),
            physics_cfg=NewtonPhysicsCfg(
                physics_dt=0.005,
                num_substeps=1,
                use_cuda_graph=False,
                solver_cfg={"solver_type": "dexuni"},
            ),
        )
    )
    try:
        sim.add_robot(cfg=robot)
        sim.prepare()
        backend = get_newton_backend(sim.get_world())
        model = copy(backend.mujoco_solver.mj_model)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()
    actual = tuple(
        model.joint(i).name.removeprefix("arena_0_") for i in range(1, model.njnt)
    )
    shapes = Counter(mj.mjtGeom(int(kind)) for kind in model.geom_type)
    expected = {
        mj.mjtGeom.mjGEOM_PLANE: 1,
        mj.mjtGeom.mjGEOM_CAPSULE: 17,
        mj.mjtGeom.mjGEOM_SPHERE: 20,
    }
    if actual != names or shapes != expected:
        raise ValueError("Unexpected H1 joint order or collision geometry")
    return model, names


def _states(x: np.ndarray) -> np.ndarray:
    """Differentiate within a clip, using the MuJoCo local angular convention."""
    rot = Rotation.from_quat(x[:, [4, 5, 6, 3]])
    omega = (rot[:-1].inv() * rot[1:]).as_rotvec() / (1 / _FPS)
    local = np.vstack((omega[0], 0.5 * (omega[:-1] + omega[1:]), omega[-1]))
    return np.column_stack(
        (
            x,
            np.gradient(x[:, :3], 1 / _FPS, axis=0),
            local,
            np.gradient(x[:, 7:], 1 / _FPS, axis=0),
        )
    ).astype(np.float32)


def _turns(x: np.ndarray) -> list[tuple[int, int, float]]:
    """Find non-overlapping upright turns over 2.2 seconds, retaining winding."""
    width = 110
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


def _convert(
    clip: tuple[str, np.ndarray],
    *,
    model: mj.MjModel,
    g1: ET.Element,
    names: tuple[str, ...],
) -> tuple[np.ndarray, dict]:
    """Solve each clip independently so derivative stencils stop at the clip edges."""
    name, qpos = clip
    solver = Projector(model)
    goals = transfer(g1, qpos, names, solver.bounds, solver.pads)
    try:
        x, stats = refine(goals, solver)
    except ValueError as exc:
        raise ValueError(f"Failed to retarget {name}: {exc}") from exc
    states = _states(x)
    if not np.isfinite(states).all() or abs(states[:, 44:]).max() > 20:
        raise ValueError(f"Invalid H1 state or excessive joint velocity in {name}")
    return states, stats


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save(
    directory: Path,
    source: Path,
    clips: dict[str, np.ndarray],
    stats: dict,
    joints: tuple[str, ...],
) -> None:
    from embodichain.data_pipeline.datasets import MotionLibrary

    x = np.concatenate(list(clips.values()))
    lengths = list(map(len, clips.values()))
    qpos = x[:, :38].copy()
    qpos[:, 3:7] = x[:, [4, 5, 6, 3]]
    qvel = x[:, 38:].copy()
    qvel[:, 3:6] = Rotation.from_quat(qpos[:, 3:7]).apply(qvel[:, 3:6])
    library = MotionLibrary(
        qpos, qvel, lengths, list(clips), joints, _FPS, quaternion_order="xyzw"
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
        fps=_FPS,
        frames=len(x),
        digest=loaded.content_digest,
        mujoco_state=cache.name,
        sim_order="root_xyz wxyz joint_q world_v local_w joint_qd",
        source_sha256=_digest(source / "motion.npz"),
    )
    for item in (path, cache):
        meta[item.name + "_sha256"] = _digest(item)
    turns = {name: _turns(states) for name, states in clips.items()}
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
    print(
        f"{len(clips)} clips, {len(x)} frames, {sum(map(len,turns.values()))} turns, {loaded.content_digest}",
        flush=True,
    )


def _load_clips(
    path: Path, names: tuple[str, ...], selection: list[str] | None
) -> dict[str, np.ndarray]:
    """Read original XYZW samples without re-normalizing before the IK solve."""
    with np.load(path, allow_pickle=False) as data:
        if float(data["fps"]) != _FPS or str(data["quaternion_order"]) != "xyzw":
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
            or q.shape != (int(lengths.sum()), 7 + len(names))
            or not np.isfinite(q).all()
            or (np.linalg.norm(q[:, 3:7], axis=1) < 1e-8).any()
        ):
            raise ValueError("Invalid G1 poses or clip boundaries")
        if selection and (
            set(selection) - set(labels) or len(selection) != len(set(selection))
        ):
            raise ValueError(
                "Requested clips must be unique and present in the archive"
            )
        return {
            label: q[s : s + n]
            for label, s, n in zip(labels, starts, lengths, strict=True)
            if not selection or label in selection
        }


def main() -> None:
    """Convert clips in source order and publish a validated local motion library."""
    from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT

    root = Path(EMBODICHAIN_DEFAULT_DATA_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=root / "LAFAN1G1",
        help="Directory produced by prepare_lafan1.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "LAFAN1H1",
        help="New or empty output directory",
    )
    parser.add_argument(
        "--h1-urdf",
        type=Path,
        help="Optional prepared H1 URDF next to its glb directory",
    )
    parser.add_argument(
        "--clips", nargs="+", help="Only convert the specified clips, in source order"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of CPU processes for independent clips",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.is_relative_to(source / "sources"):
        parser.error("Choose an output outside the G1 source notices")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Output must be empty: {output}")
    from embodichain.extensions.robots.locomotion_profiles import (
        load_locomotion_robot_profile,
    )

    names = tuple(load_locomotion_robot_profile("UnitreeG1")["robot"]["joint_names"])
    try:
        clips = _load_clips(source / "motion.npz", names, args.clips)
    except (KeyError, ValueError, OSError) as error:
        parser.error(f"Invalid prepared G1 archive: {error}")
    g1 = ET.parse(source / "robot/g1_29dof_rev_1_0.urdf").getroot()
    model, joints = _h1_model(args.h1_urdf)
    convert = partial(_convert, model=model, g1=g1, names=names)
    states = {}
    quality = {}
    workers = min(args.workers, len(clips))
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for name, (x, stats) in zip(
            clips, pool.map(convert, clips.items()), strict=True
        ):
            states[name] = x
            quality[name] = stats
            print(
                f"[{len(states)}/{len(clips)}] {name} profile={stats['profile']} penetration={stats['penetration_m']*1000:.4f} mm",
                flush=True,
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "library"
        stage.mkdir()
        _save(stage, source, states, quality, joints)
        stage.rename(output)


if __name__ == "__main__":
    main()
