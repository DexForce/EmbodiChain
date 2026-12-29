# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compare selected robot trajectories with independent MuJoCo forward kinematics.

Run: python -m scripts.benchmark.robotics.motion_retargeting --help
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path
import shutil
import statistics
from tempfile import TemporaryDirectory
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from embodichain.data_pipeline.datasets.motion import MotionLibrary
from embodichain.data_pipeline.datasets.motion.archive import read_archive
from embodichain.data_pipeline.retargeting import load_bvh, retarget
from embodichain.compute.motion import RetargetRig, ANKLES, FRAMES, HIPS
from embodichain.extensions.robots.motion import load_retarget_rig
from embodichain.lab.sim.motion.solvers.retargeting import RetargetSolver

__all__: list[str] = []

# Keep whole clips together for travel, interpolation and stance intervals.
_BATCH_FRAMES = 16384
_SUMMARY_COLUMNS = "Mean mm | P95 mm | XY mm | Chest deg | Z mean mm | Z P95 mm | Z peak mm | Floor mm | Self mm | Stance mm/s | Near % | Slip mm/s | Absolute XY mm | Z > 100 mm (frames)"
_CLIP_COLUMNS = "Clip | Frames | Mean mm | XY mm | Chest deg | Z mean mm | Z peak mm | Peak frame | Stance mm/s | Near % | Slip mm/s | Absolute XY mm | P95 mm | Floor mm | Self mm"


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


def _human(files: list[Path], mapping: Path) -> dict:
    """Score against the decoded human motion before constructing IK targets."""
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


class _Archive:
    """Stage a packed archive once, reading only paired, whole-clip batches."""

    def __init__(
        self,
        rig: RetargetRig,
        path: Path,
        work: Path,
        *,
        clips: list[str] | None = None,
    ) -> None:
        work.mkdir()
        self.pos, self.vel, self.lengths, self.names, fps = read_archive(
            path, rig.joints, quaternion_order="xyzw", work=work, clips=clips
        )
        if fps != 50:
            raise ValueError("Expected 50 Hz references")
        self.rig = rig
        self.model = RetargetSolver.collision_model(rig)
        self.offsets = np.r_[0, self.lengths.cumsum()]

    def batches(self) -> Iterator[slice]:
        first = 0
        while first < len(self.names):
            limit = self.offsets[first] + _BATCH_FRAMES
            stop = max(
                first + 1, int(self.offsets.searchsorted(limit, side="right")) - 1
            )
            yield slice(first, stop)
            first = stop

    def measure(self, clips: slice, check: bool) -> dict:
        frames = slice(self.offsets[clips.start], self.offsets[clips.stop])
        library = MotionLibrary(
            self.pos[frames],
            self.vel[frames],
            self.lengths[clips],
            self.names[clips],
            self.rig.joints,
            50,
        )
        return _measure(self.rig, self.model, library, check)


def _measure(
    rig: RetargetRig, model: mj.MjModel, library: MotionLibrary, check: bool
) -> dict:
    """Recompute link positions, calibrated chest rotation and swept contacts."""
    data = mj.MjData(model)
    links = [model.body(rig.frames[k]).id for k in FRAMES]
    order = [model.joint(i).name for i in range(1, model.njnt)]
    poses = library.positions()
    states = poses[
        :, [0, 1, 2, 6, 3, 4, 5, *[7 + rig.joints.index(n) for n in order]]
    ].astype(float)
    mj.mj_kinematics(model, data)
    rest = data.xpos[links]
    chest_link = links[FRAMES.index("chest")]
    neutral = Rotation.from_quat(data.xquat[chest_link, [1, 2, 3, 0]])
    pos = np.empty((len(states), len(links), 3))
    chest = np.empty((len(states), 4))
    floor = penetration = 0.0
    peaks = []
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
        chest[i] = data.xquat[chest_link]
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
        if i + 1 in ends:
            peaks.append((floor, penetration))
            floor = penetration = 0.0
    metrics = _landmarks(
        library.names,
        library.lengths.tolist(),
        pos,
        Rotation.from_quat(chest[:, [1, 2, 3, 0]]) * neutral.inv(),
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
    floor, penetration = np.max(peaks, axis=0)
    return dict(metrics, floor=floor, self_depth=penetration, peaks=peaks)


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


def _contact(count: int, speed: float, near: int, slip: float) -> str:
    if not count:
        return "n/a | n/a | n/a"
    return f"{speed/count:.2f} | {near/count*100:.2f} | {slip/count:.2f}"


def _compare(
    reference: _Archive | list[Path],
    archive: _Archive,
    mapping: Path | None,
    per_clip: bool,
    work: Path,
) -> tuple[str, list[str], float, float]:
    """Pool frame and stance sums across clips. Partition disk arrays for exact P95."""
    if isinstance(reference, _Archive):
        if reference.names != archive.names or not np.array_equal(
            reference.lengths, archive.lengths
        ):
            raise ValueError("Mismatched clip names, order or lengths")
    elif len(reference) != len(archive.names):
        raise ValueError("Mismatched clip counts")
    n = len(archive.pos)
    errors = np.memmap(
        work / "errors", mode="w+", dtype=float, shape=(n, len(FRAMES) - 2)
    )
    heights = np.memmap(work / "heights", mode="w+", dtype=float, shape=(n,))
    source_floor = source_self = floor = penetration = peak = 0.0
    xy_sum = absolute_sum = angle_sum = error_sum = height_sum = 0.0
    count = near_count = high = 0
    speed_sum = slip_sum = 0.0
    details = []
    for clips in archive.batches():
        if isinstance(reference, _Archive):
            source = reference.measure(clips, False)
            source_floor = max(source_floor, source["floor"])
            source_self = max(source_self, source["self_depth"])
        else:
            source = _human(reference[clips], mapping)
            if (
                list(source["names"]) != archive.names[clips]
                or source["lengths"] != archive.lengths[clips].tolist()
            ):
                raise ValueError("Mismatched clip names, order or lengths")
        candidate = archive.measure(clips, True)
        scale = candidate["reach"] / source["reach"]
        # Pelvis and chest link origins can be on different sides of the waist.
        # Score the twelve bilateral landmarks and chest angle independently.
        error = (
            np.linalg.norm(
                candidate["relative"][:, 2:]
                - scale[:, None] * source["relative"][:, 2:],
                axis=-1,
            )
            * 1000
        )
        travel = np.linalg.norm(candidate["travel"] - scale * source["travel"], axis=-1)
        absolute = np.linalg.norm(candidate["xy"] - scale * source["xy"], axis=1) * 1000
        angle = np.rad2deg((candidate["chest"] * source["chest"].inv()).magnitude())
        z = abs(candidate["height"] - source["height"] * scale[:, 0]) * 1000
        stance, speed, near = _stance(source, candidate)

        frames = slice(archive.offsets[clips.start], archive.offsets[clips.stop])
        errors[frames] = error
        heights[frames] = z
        error_sum += error.sum()
        xy_sum += travel.sum()
        angle_sum += angle.sum()
        absolute_sum += absolute.sum()
        height_sum += z.sum()
        peak = max(peak, z.max())
        floor = max(floor, candidate["floor"])
        penetration = max(penetration, candidate["self_depth"])
        high += (z > 100).sum()
        count += stance.sum()
        speed_sum += speed[stance].sum()
        near_count += near[stance].sum()
        slip_sum += candidate["slip"][stance].sum()
        if per_clip:
            start = 0
            for name, length, (clip_floor, clip_self) in zip(
                source["names"], source["lengths"], candidate["peaks"], strict=True
            ):
                span = slice(start, start + length)
                mask = stance[span]
                contact = _contact(
                    mask.sum(),
                    speed[span][mask].sum(),
                    near[span][mask].sum(),
                    candidate["slip"][span][mask].sum(),
                )
                details.append(
                    f"{name} | {length} | {error[span].mean():.2f} | {travel[span].mean()*1000:.2f} | "
                    f"{angle[span].mean():.2f} | {z[span].mean():.2f} | {z[span].max():.2f} | {z[span].argmax()} | {contact} | {absolute[span].mean():.2f} | "
                    f"{np.percentile(error[span], 95):.2f} | {clip_floor*1000:.3f} | {clip_self*1000:.3f}"
                )
                start += length
    p95 = np.percentile(errors, 95, overwrite_input=True)
    z95 = np.percentile(heights, 95, overwrite_input=True)
    contact = _contact(count, speed_sum, near_count, slip_sum)
    summary = (
        f"{error_sum/errors.size:.2f} | {p95:.2f} | {xy_sum/n*1000:.2f} | "
        f"{angle_sum/n:.2f} | {height_sum/n:.2f} | {z95:.2f} | {peak:.2f} | "
        f"{floor*1000:.3f} | {penetration*1000:.3f} | {contact} | {absolute_sum/n:.2f} | {high}"
    )
    return summary, details, source_floor, source_self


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
    a = args.bvh_map or load_retarget_rig(args.source_profile, asset=args.source_urdf)
    b = load_retarget_rig(args.target_profile, asset=args.target_urdf)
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
                if i < args.repeats:
                    shutil.rmtree(output)
            candidates.insert(0, ("EmbodiChain", output))
        if args.bvh_map:
            reference = (
                sorted(args.source.glob("*.bvh"))
                if args.source.is_dir()
                else [args.source]
            )
            if not reference:
                raise ValueError("No BVH clips found")
        else:
            reference = _Archive(a, args.source / "motion.npz", Path(tmp) / "source")
        summaries, details = [], []
        for name, folder in candidates:
            with TemporaryDirectory(dir=tmp) as stage:
                archive = _Archive(b, folder / "motion.npz", Path(stage) / "target")
                summary, rows, floor, depth = _compare(
                    reference, archive, args.bvh_map, args.per_clip, Path(stage)
                )
                n = len(archive.pos)
                clips = len(archive.names)
                del archive
            summaries.append(f"| {name} | {summary} |")
            details.extend(f"| {name} | {row} |" for row in rows)
        lines = [
            f"# {args.source_profile or 'BVH'} to {args.target_profile}",
            "",
            f"{clips} clips, {n} reference frames at 50 Hz. Torch {torch.__version__}, MuJoCo {mj.__version__}, {torch.get_num_threads()} Torch threads.",
        ]
        if not args.bvh_map:
            lines.append(
                f"Source geometry at 50 Hz. Peak floor penetration {1000*floor:.3f} mm, self penetration {1000*depth:.3f} mm."
            )
        del reference
        if args.repeats:
            name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
            elapsed = statistics.median(times[1:])
            lines += [
                f"{name}, {args.workers} workers. Warmup {times[0]:.3f} s. Calls {', '.join(f'{t:.3f}' for t in times[1:])} s. Median {elapsed:.3f} s ({n/elapsed:.1f} frames/s).",
                "Each call includes model setup, data loading, IK, swept projection and archive writing. External conversion times and process memory are unmeasured by this script.",
            ]
        lines += [
            "",
            "Hip-centered 12-point error after scaling by neutral leg reach. XY measures travel from each clip start. Z measures absolute world hip height error at the same scale. Chest rotation is relative to each rig’s zero pose. Contact maxima include 200 Hz interpolated poses.",
            "",
            "Stance intervals start with the source ankle below 120 mm and move less than 2 mm in 20 ms. Report target ankle horizontal speed in mm/s and the percentage with the sole within 10 mm of ground at both ends. Slip follows the same sole material point over each of these intervals. Absolute XY keeps the initial world offset. No contact forces are inferred.",
            "",
            f"| Archive | {_SUMMARY_COLUMNS} |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        lines.extend(summaries)
        if details:
            lines += [
                "",
                f"| Archive | {_CLIP_COLUMNS} |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *details,
            ]
    args.output.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
