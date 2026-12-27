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

"""Compare selected robot trajectories with independent MuJoCo forward kinematics.

Run: python -m scripts.benchmark.robotics.motion_retargeting --help
"""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from embodichain.data_pipeline.datasets.motion import MotionLibrary
from embodichain.data_pipeline.retargeting import load_bvh, retarget
from embodichain.compute.motion import RetargetRig, ANKLES, FRAMES, HIPS
from embodichain.extensions.robots._motion import load_retarget_rig
from embodichain.lab.sim.motion.solvers.retargeting import RetargetSolver

__all__: list[str] = []


def _landmarks(
    names: tuple[str, ...],
    lengths: list[int],
    positions: np.ndarray,
    chest: Rotation,
    rest: np.ndarray,
) -> dict:
    """Use the source and target neutral leg reach for each paired clip."""
    reach = np.linalg.norm(rest[:, HIPS] - rest[:, ANKLES], axis=2).mean(1)
    center = positions[:, HIPS].mean(1)
    starts = np.cumsum(lengths) - lengths
    return dict(
        names=names,
        lengths=lengths,
        reach=np.repeat(np.broadcast_to(reach, len(names)), lengths)[:, None],
        relative=positions - center[:, None],
        height=center[:, 2],
        xy=center[:, :2],
        travel=center[:, :2] - np.repeat(center[starts, :2], lengths, axis=0),
        chest=chest,
        ankles=positions[:, ANKLES],
    )


def _human(source: Path, mapping: Path) -> dict:
    """Score against the decoded human motion before constructing IK targets."""
    files = sorted(source.glob("*.bvh")) if source.is_dir() else [source]
    if not files:
        raise ValueError("No BVH clips found")
    clips = [load_bvh(f, mapping, torch.device("cpu")) for f in files]
    chest = FRAMES.index("chest")
    return _landmarks(
        tuple(f.stem for f in files),
        [len(c.positions) for c in clips],
        torch.cat([c.positions for c in clips]).numpy().astype(float),
        Rotation.from_matrix(torch.cat([c.rotations[:, chest] for c in clips]).numpy()),
        torch.stack([c.reference for c in clips]).numpy().astype(float),
    )


def _sole(
    model: mj.MjModel, link: int, rotation: np.ndarray, position: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Track the lowest pad material point for one interval, including foot roll."""
    down = -rotation[:, 2]
    pads = []
    for i in np.flatnonzero(model.geom_bodyid == link):
        radius, half = model.geom_size[i, :2]
        if model.geom_type[i] == mj.mjtGeom.mjGEOM_SPHERE:
            offset = radius * down
        elif model.geom_type[i] == mj.mjtGeom.mjGEOM_CYLINDER:
            axis = Rotation.from_quat(model.geom_quat[i, [1, 2, 3, 0]]).as_matrix()[
                :, 2
            ]
            dot = (down @ axis)[:, None]
            radial = down - dot * axis
            offset = half * np.sign(dot) * axis + radius * radial / np.linalg.norm(
                radial, axis=1, keepdims=True
            ).clip(min=1e-12)
        else:
            raise ValueError("Expected sphere or cylinder foot pads")
        pads.append(model.geom_pos[i] + offset)
    local = np.stack(pads, axis=1)
    z = position[:, 2:3] - np.einsum("nij,nj->ni", local, down)
    height = z.min(1)
    # Treat coplanar contacts as one patch. Hold its local coordinates
    # fixed when measuring displacement to the following sample.
    mask = z < height[:, None] + 0.001
    point = np.einsum("ni,nij->nj", mask, local) / mask.sum(1, keepdims=True)
    delta = np.diff(position, axis=0) + np.einsum(
        "nij,nj->ni", np.diff(rotation, axis=0), point[:-1]
    )
    return height, np.linalg.norm(delta[:, :2], axis=1) * 50000


def _measure(rig: RetargetRig, path: Path, check: bool) -> dict:
    """Recompute link positions, chest rotation and swept contact depths from disk."""
    library = MotionLibrary.from_npz(path, rig.joints, quaternion_order="xyzw")
    if library.fps != 50:
        raise ValueError("Expected 50 Hz references")
    model = RetargetSolver.collision_model(rig)
    data = mj.MjData(model)
    links = [model.body(rig.frames[k]).id for k in FRAMES]
    order = [model.joint(i).name for i in range(1, model.njnt)]
    poses = library.positions()
    states = poses[
        :, [0, 1, 2, 6, 3, 4, 5, *[7 + rig.joints.index(n) for n in order]]
    ].astype(float)
    mj.mj_kinematics(model, data)
    rest = data.xpos[links]
    pos = np.empty((len(states), len(links), 3))
    chest = np.empty((len(states), 4))
    floor = penetration = 0.0
    ends = set(library.ends.tolist())
    if check:
        # Reconstruct deployment geometry from MuJoCo. Do not consume the
        # solver's support probabilities or use them to choose scored frames.
        feet = np.empty((len(states), 2, 3, 3))
        ankles = [links[k] for k in ANKLES]
    for i, x in enumerate(states):
        data.qpos[:] = x
        mj.mj_kinematics(model, data)
        pos[i] = data.xpos[links]
        chest[i] = data.xquat[links[FRAMES.index("chest")]]
        for sub in range(1 if not check or i + 1 in ends else 4):
            if sub:
                y = states[i + 1].copy()
                if x[3:7] @ y[3:7] < 0:
                    y[3:7] *= -1
                data.qpos[:] = x + sub * 0.25 * (y - x)
                mj.mj_normalizeQuat(model, data.qpos)
            mj.mj_fwdPosition(model, data)
            if check and not sub:
                feet[i] = data.xmat[ankles].reshape(2, 3, 3)
            # Avoid a binding exception at the end of each contact list.
            records = data.contact
            for index in range(data.ncon):
                contact = records[index]
                if 0 in model.geom_bodyid[contact.geom]:
                    floor = max(floor, -contact.dist)
                else:
                    penetration = max(penetration, -contact.dist)
    metrics = _landmarks(
        library.names,
        library.lengths.tolist(),
        pos,
        Rotation.from_quat(chest[:, [1, 2, 3, 0]]),
        rest[None],
    )
    if check:
        heights, slip = zip(
            *(
                _sole(model, link, feet[:, i], metrics["ankles"][:, i])
                for i, link in enumerate(ankles)
            )
        )
        metrics["clearance"] = np.column_stack(heights)
        metrics["slip"] = np.column_stack(slip)
    return dict(metrics, floor=floor, self_depth=penetration)


def _stance(source: dict, candidate: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure only within clips and include airborne target feet in coverage."""
    ankle = source["ankles"]
    stance = (ankle[:-1, :, 2] < 0.12) & (
        np.linalg.norm(np.diff(ankle, axis=0), axis=2) < 0.002
    )
    stance[np.cumsum(source["lengths"])[:-1] - 1] = False
    speed = (
        np.linalg.norm(np.diff(candidate["ankles"][:, :, :2], axis=0), axis=2) * 50000
    )
    height = abs(candidate["clearance"])
    near = np.maximum(height[:-1], height[1:]) <= 0.01
    return stance, speed, near


def _compare(source: dict, candidate: dict, per_clip: bool) -> tuple[str, list[str]]:
    """Compare hip-centered landmarks at source time without phase alignment."""
    if any(candidate[k] != source[k] for k in ("names", "lengths")):
        raise ValueError("Mismatched clip names, order or lengths")
    scale = candidate["reach"] / source["reach"]
    # Pelvis and chest link origins can be on different sides of the waist.
    # Score the twelve bilateral landmarks and chest angle independently.
    error = (
        np.linalg.norm(
            candidate["relative"][:, 2:] - scale[:, None] * source["relative"][:, 2:],
            axis=-1,
        )
        * 1000
    )
    travel = np.linalg.norm(candidate["travel"] - scale * source["travel"], axis=-1)
    absolute = np.linalg.norm(candidate["xy"] - scale * source["xy"], axis=1) * 1000
    angle = np.rad2deg((candidate["chest"] * source["chest"].inv()).magnitude())
    z = abs(candidate["height"] - source["height"] * scale[:, 0]) * 1000
    stance, speed, near = _stance(source, candidate)

    def contact(span: slice) -> str:
        mask = stance[span]
        if not mask.any():
            return "n/a | n/a | n/a"
        return f"{speed[span][mask].mean():.2f} | {near[span][mask].mean()*100:.2f} | {candidate['slip'][span][mask].mean():.2f}"

    details = []
    if per_clip:
        start = 0
        for name, length in zip(source["names"], source["lengths"], strict=True):
            span = slice(start, start + length)
            details.append(
                f"{name} | {length} | {error[span].mean():.2f} | {travel[span].mean()*1000:.2f} | "
                f"{angle[span].mean():.2f} | {z[span].mean():.2f} | {z[span].max():.2f} | {z[span].argmax()} | {contact(span)} | {absolute[span].mean():.2f}"
            )
            start += length
    summary = (
        f"{error.mean():.2f} | {np.percentile(error,95):.2f} | {travel.mean()*1000:.2f} | "
        f"{angle.mean():.2f} | {z.mean():.2f} | {np.percentile(z,95):.2f} | {z.max():.2f} | "
        f"{candidate['floor']*1000:.3f} | {candidate['self_depth']*1000:.3f} | {contact(slice(None))} | {absolute.mean():.2f} | {(z > 100).sum()}"
    )
    return summary, details


def main() -> None:
    """Measure archive-to-archive calls and compare named external results."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Directory with motion.npz or BVH source",
    )
    origin = p.add_mutually_exclusive_group(required=True)
    origin.add_argument("--source-profile")
    origin.add_argument("--bvh-map", type=Path)
    p.add_argument("--target-profile", required=True)
    p.add_argument("--source-urdf", type=Path)
    p.add_argument("--target-urdf", type=Path)
    p.add_argument(
        "--candidate",
        action="append",
        default=[],
        type=Path,
        help="Extra directory containing a paired motion.npz",
    )
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--per-clip",
        action="store_true",
        help="Include clip-local height peaks and zero-based frame indices",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timed conversions after warmup. Use 0 to score candidates only.",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.repeats < 0 or (args.repeats == 0 and not args.candidate):
        p.error("Expected positive repeats or at least one candidate with --repeats 0")
    dev = torch.device(args.device)
    if args.bvh_map and args.source_urdf:
        p.error("--source-urdf requires --source-profile")
    a = args.bvh_map or load_retarget_rig(
        args.source_profile, source=args.source, asset=args.source_urdf
    )
    b = load_retarget_rig(args.target_profile, asset=args.target_urdf)
    source = (
        _human(args.source, a)
        if isinstance(a, Path)
        else _measure(a, args.source / "motion.npz", False)
    )
    n = sum(source["lengths"])
    lines = [
        f"# {args.source_profile or 'BVH'} to {args.target_profile}",
        "",
        f"{len(source['names'])} clips, {n} reference frames at 50 Hz. Torch {torch.__version__}, MuJoCo {mj.__version__}, {torch.get_num_threads()} Torch threads.",
    ]
    if "floor" in source:
        lines.append(
            f"Source geometry at 50 Hz. Peak floor penetration {1000*source['floor']:.3f} mm, self penetration {1000*source['self_depth']:.3f} mm."
        )
    with TemporaryDirectory() as tmp:
        candidates = [(folder.name, folder) for folder in args.candidate]
        if args.repeats:
            times = []
            for i in range(args.repeats + 1):
                output = Path(tmp) / str(i)
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                start = time.perf_counter()
                retarget(
                    args.source,
                    output,
                    source_profile=a,
                    target_profile=b,
                    device=args.device,
                    workers=args.workers,
                )
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                times.append(time.perf_counter() - start)
            name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
            elapsed = statistics.median(times[1:])
            lines += [
                f"{name}, {args.workers} workers. Warmup {times[0]:.3f} s. Calls {', '.join(f'{t:.3f}' for t in times[1:])} s. Median {elapsed:.3f} s ({n/elapsed:.1f} frames/s).",
                "Each call includes model setup, data loading, IK, swept projection and archive writing. External conversion times and process memory are unmeasured by this script.",
            ]
            candidates.insert(0, ("EmbodiChain", output))
        lines += [
            "",
            "Hip-centered 12-point error after scaling by neutral leg reach. XY measures travel from each clip start. Z measures absolute world hip height error at the same scale. Contact maxima include 200 Hz interpolated poses.",
            "",
            "Stance intervals start with the source ankle below 120 mm and move less than 2 mm in 20 ms. Report target ankle horizontal speed in mm/s and the percentage with the sole within 10 mm of ground at both ends. Slip follows the same sole material point over each of these intervals. Absolute XY keeps the initial world offset. No contact forces are inferred.",
            "",
            "| Archive | Mean mm | P95 mm | XY mm | Chest deg | Z mean mm | Z P95 mm | Z peak mm | Floor mm | Self mm | Stance mm/s | Near % | Slip mm/s | Absolute XY mm | Z > 100 mm (frames) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        details = []
        for name, folder in candidates:
            metrics = _measure(b, folder / "motion.npz", True)
            summary, rows = _compare(source, metrics, args.per_clip)
            lines.append(f"| {name} | {summary} |")
            details.extend(f"| {name} | {row} |" for row in rows)
        if details:
            lines += [
                "",
                "| Archive | Clip | Frames | Mean mm | XY mm | Chest deg | Z mean mm | Z peak mm | Peak frame | Stance mm/s | Near % | Slip mm/s | Absolute XY mm |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *details,
            ]
    args.output.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
