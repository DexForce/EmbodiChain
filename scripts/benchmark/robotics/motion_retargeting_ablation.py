# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compare two initial fits before and after the same contact repair on a small paired selection.

Run: python -m scripts.benchmark.robotics.motion_retargeting_ablation --help
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import mujoco as mj
import numpy as np
import torch

from embodichain.compute.motion import LandmarkMotion, RetargetRig
from embodichain.compute.trajectory import (
    limit_joint_increments,
    resample_floating_trajectory,
)
from embodichain.data_pipeline.datasets.motion.archive import (
    read_archive,
    validate_states,
    write_archive,
)
from embodichain.data_pipeline.retargeting import load_bvh
from embodichain.extensions.robots.motion import load_retarget_rig
from embodichain.lab.sim.motion.solvers.retargeting import RetargetSolver
from embodichain.lab.sim.motion.solvers.retargeting.solver import _ClipTargets
from .motion_retargeting import _Archive, _CLIP_COLUMNS, _SUMMARY_COLUMNS, _compare

__all__: list[str] = []

_STAGES = ("embodi_initial", "embodi_full", "external_initial", "external_repaired")
_States = tuple[np.ndarray, np.ndarray]


def _read(path: Path, rig: RetargetRig) -> dict[str, _States]:
    """Keep source order and match external states by unique clip name."""
    pos, vel, lengths, names, fps = read_archive(
        path, rig.joints, quaternion_order="xyzw"
    )
    if fps != 50:
        raise ValueError("Expected a 50 Hz archive")
    ends = lengths.cumsum()
    return {
        name: (pos[end - n : end], vel[end - n : end])
        for name, n, end in zip(names, lengths, ends, strict=True)
    }


def _stages(
    solver: RetargetSolver,
    source: np.ndarray | LandmarkMotion,
    inputs: _ClipTargets,
    external: _States | None,
) -> Iterator[_States]:
    """Export world poses before the repair consumes its local working copy."""
    if external is None:
        nominal, candidate = solver._initial(inputs)
        raw = candidate[0].astype(np.float32)
        raw[:, :2] += inputs.travel.cpu().numpy()
        _, velocities = resample_floating_trajectory(torch.from_numpy(raw), 50, 50)
        yield raw, velocities.numpy()
    else:
        if len(external[0]) != len(inputs.travel):
            raise ValueError("Candidate length differs from the source")
        yield external
        # Preserve external articulation and root motion. Move into the same
        # source-relative frame as IK before fitting the calibrated sole pads.
        local = external[0].astype(np.float64)
        local[:, :2] -= inputs.travel.cpu().numpy()
        local[:, 3:7] /= np.linalg.norm(local[:, 3:7], axis=1, keepdims=True)
        local[:, 7:] = limit_joint_increments(
            local[:, 7:].clip(*solver.projection.bounds), solver.projection.rates
        )
        candidate = solver._align(local, inputs.height)
        # No external first IK pass is available for a retry. Never substitute
        # an EmbodiChain fit when the external solution is infeasible.
        nominal = local.copy()
    fitted = solver._repair(source, inputs, nominal, candidate)
    yield fitted.poses, fitted.velocities


def _report(
    args: argparse.Namespace,
    a: RetargetRig | Path,
    b: RetargetRig,
    names: list[str],
    results: dict[str, dict[str, _States]],
    failures: dict[str, dict[str, str]],
    times: dict[str, dict[str, float]],
) -> None:
    """Score each available clip and pool comparable results on the common subset."""
    out = args.output
    common = [n for n in names if all(n in results[k] for k in _STAGES)]
    (out / "failures.json").write_text(
        json.dumps(
            dict(
                clips=names,
                common=common,
                failures=failures,
                stage_ms=times,
            ),
            indent=2,
        )
        + "\n"
    )
    details, summary, costs = [], [], []
    for label in sorted(_STAGES, key=lambda k: -len(results[k])):
        bank = results[label]
        success = f"{len(bank)}/{len(names)}"
        cost = f"{sum(times[label].values()):.1f}" if times[label] else "n/a"
        costs.append(f"{label} | {cost} | n/a | n/a | n/a")
        if not bank:
            missing = " | ".join("n/a" for _ in _SUMMARY_COLUMNS.split("|"))
            summary.append(f"{label} | {success} | none | {missing}")
            continue
        folder = out / label
        folder.mkdir()
        pos, vel = zip(*bank.values())
        path = folder / "motion.npz"
        write_archive(
            path,
            np.concatenate(pos),
            np.concatenate(vel),
            list(map(len, pos)),
            list(bank),
            b.joints,
        )
        selections = [list(bank)]
        if common and len(common) < len(bank):
            selections.append(common)
        for selected in selections:
            scope = "common" if selected == common else "available"
            all_results = len(selected) == len(bank)
            with TemporaryDirectory() as tmp:
                work = Path(tmp)
                if isinstance(a, Path):
                    reference = (
                        [args.source / f"{n}.bvh" for n in selected]
                        if args.source.is_dir()
                        else [args.source]
                    )
                else:
                    reference = _Archive(
                        a,
                        args.source / "motion.npz",
                        work / "source",
                        clips=None if selected == names else selected,
                    )
                target = _Archive(
                    b, path, work / "target", clips=None if all_results else selected
                )
                pooled, rows, *_ = _compare(
                    reference, target, args.bvh_map, all_results, work
                )
                summary.append(
                    f"{label} | {success} | {scope} ({len(selected)}) | {pooled}"
                )
                details.extend(f"{label} | {row}" for row in rows)

    def table(title: str, header: str, rows: list[str]) -> list[str]:
        """Render one table with an explicit schema even if no clips succeeded."""
        return [
            f"## {title}",
            "",
            f"| {header} |",
            "|---" * (header.count("|") + 1) + "|",
            *(f"| {row} |" for row in rows),
            "",
        ]

    device = torch.device(args.device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    lines = [
        f"# {args.source_profile or 'BVH'} to {args.target_profile}",
        "",
        f"{len(names)} attempted clips, {len(common)} shared successes. 50 Hz poses, 200 Hz swept contacts. "
        f"{hardware}, Torch {torch.__version__}, MuJoCo {mj.__version__}, {torch.get_num_threads()} Torch threads, IK batch {args.batch_frames}.",
        "",
        "Times are synchronized single-pass stage totals including failed attempts and first calls. "
        "The full and repaired rows time only incremental repair. Source preparation, setup, archive I/O, "
        "external conversion and independent scoring are excluded. Memory was not measured.",
        "",
        *table(
            "Time & Memory",
            "Stage | cost_time_ms | cpu_delta_mb | gpu_delta_mb | peak_gpu_mb",
            costs,
        ),
        *table("Success & Other Metrics", f"Stage | {_CLIP_COLUMNS}", details),
        "Success means a valid result for that stage. Initial poses have no swept feasibility guarantee. "
        "Compare common rows across methods. Available rows include all successes of one method. "
        "See failures.json for omitted clips and reasons.",
        "",
        *table(
            "Leaderboard", f"Stage | Success rate | Pool | {_SUMMARY_COLUMNS}", summary
        ),
    ]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


def run_all_benchmarks(args: argparse.Namespace) -> None:
    """Run both branches independently for each source clip and preserve failures."""
    a = args.bvh_map or load_retarget_rig(args.source_profile, asset=args.source_urdf)
    b = load_retarget_rig(args.target_profile, asset=args.target_urdf)
    if isinstance(a, Path):
        files = (
            sorted(args.source.glob("*.bvh")) if args.source.is_dir() else [args.source]
        )
        sources = {p.stem: p for p in files}
        if not sources:
            raise ValueError("No BVH clips found")
    else:
        sources = _read(args.source / "motion.npz", a)
    path = args.candidate
    external = _read(path / "motion.npz" if path.is_dir() else path, b)
    args.output.mkdir(parents=True)
    solver = RetargetSolver(
        None if isinstance(a, Path) else a, b, args.device, args.batch_frames
    )
    results = {label: {} for label in _STAGES}
    failures = {label: {} for label in _STAGES}
    times = {label: {} for label in _STAGES}

    def clock() -> float:
        """Wait for all work on the requested device before reading the clock."""
        if solver.device.type == "cuda":
            torch.cuda.synchronize(solver.device)
        return time.perf_counter()

    for name, item in sources.items():
        try:
            if isinstance(item, Path):
                source = load_bvh(item, a, solver.device)
            else:
                validate_states(*item)
                source = item[0].astype(np.float32, copy=False)
            inputs = solver._prepare(source)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            for label in _STAGES:
                failures[label][name] = f"Source preparation failed: {exc}"
            continue
        for first, last in (_STAGES[:2], _STAGES[2:]):
            label = first
            try:
                candidate = None
                if first == "external_initial":
                    if name not in external:
                        raise ValueError("Missing candidate clip")
                    candidate = external[name]
                stages = _stages(solver, source, inputs, candidate)
                for label in (first, last):
                    start = clock()
                    try:
                        states = next(stages)
                    finally:
                        if label != "external_initial":
                            times[label][name] = (clock() - start) * 1000
                    validate_states(*states)
                    results[label][name] = states
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                failures[label][name] = f"{type(exc).__name__}: {exc}"
                if label == first:
                    failures[last][name] = f"Unavailable after {first} failed"
                print(f"{name} {label} failed: {exc}", flush=True)
    _report(args, a, b, list(sources), results, failures, times)


def main() -> None:
    """Select a paired source and an external 50 Hz target archive."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    origin = p.add_mutually_exclusive_group(required=True)
    origin.add_argument("--source-profile")
    origin.add_argument("--bvh-map", type=Path)
    p.add_argument("--target-profile", required=True)
    p.add_argument("--source-urdf", type=Path)
    p.add_argument("--target-urdf", type=Path)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-frames", type=int, default=1024)
    p.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for archives and report",
    )
    args = p.parse_args()
    if args.bvh_map and args.source_urdf:
        p.error("--source-urdf requires --source-profile")
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        print("Skipped: CUDA unavailable. Supply --device cpu for a CPU comparison.")
        return
    run_all_benchmarks(args)


if __name__ == "__main__":
    main()
