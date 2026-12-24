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

"""Compare fixed DexUni inputs, then resample grasps for affordance-based tasks."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

# Allow float32 pose noise at surfaces. The ratio screens for possible model errors.
_COM_TOLERANCE_M = 1e-6
_HULL_BLOCK_RATIO = 0.10
_RESERVED_METRICS = {
    "trial",
    "case",
    "name",
    "overrides",
    "wall_s",
    "trial_error",
    "grasp",
    "fingerprint",
    "parameters",
}


def _finite_number(value: object) -> bool:
    """JSON booleans are not numeric solver or geometry evidence."""
    return type(value) in (int, float) and math.isfinite(value)


def _solver_ownership(path: str, feedback: bool) -> tuple[str, bool]:
    if (
        path not in ("pure_mujoco", "coupled", "pure_vbd")
        or type(feedback) is not bool
        or (feedback and path != "coupled")
    ):
        raise ValueError("Unknown solver path or invalid two-way coupling flag")
    return path, feedback


def _solver_path(diagnostics: dict) -> tuple[str, bool]:
    features = (diagnostics or {}).get("features") or {}
    path = features.get("backend")
    feedback = features.get("two_way_coupling_enabled")
    if (
        not diagnostics
        or diagnostics.get("solver_type") != "dexuni"
        or diagnostics.get("kernel") != "composed"
        or diagnostics.get("dexuni_solver") == "mjmpm"
        or diagnostics.get("sph")
        or features.get("particle_solve_enabled")
        or features.get("particle_count", 0)
        or (diagnostics.get("model") or {}).get("particle_count", 0)
    ):
        raise ValueError("Expected a prepared rigid DexUni scene with known ownership")
    return _solver_ownership(path, feedback)


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _validated_grasp(sample: dict) -> dict:
    """Recover the actual physical label, side and target in the object's frame."""
    import torch
    from examples.sim.atomic_skill.host import _sample_geometry

    if (
        sample["success"] is not True
        or sample["reused"] is not False
        or not sample["label_keys"]
        or sample["label_ids"] < 0
        or sample["reference_poses"] is None
        or not sample["close_qpos"]
    ):
        raise ValueError("Expected an independently selected physical grasp")
    pose = _sample_geometry(sample)["pose"]
    if not torch.isfinite(pose).all() or not all(
        map(math.isfinite, sample["close_qpos"])
    ):
        raise ValueError("Nonfinite grasp pose or closing target")
    return {
        "label": f"{sample['label_keys']}:{sample['label_ids']}:{sample.get('candidate_sides')}",
        "pose": pose.tolist(),
        "close_qpos": sample["close_qpos"],
    }


def _same_poses(first: list[dict], second: list[dict]) -> bool:
    """Use the Atomic host's pose tolerances, including for closed-loop replanning."""
    import numpy as np

    if not first or len(first) != len(second):
        return False
    a, b = (np.asarray([g["pose"] for g in items]) for items in (first, second))
    return np.allclose(a[:, :3, 3], b[:, :3, 3], atol=1e-4, rtol=0) and np.allclose(
        a[:, :3, :3], b[:, :3, :3], atol=1e-3, rtol=0
    )


def _grasp_scope(grasp: dict) -> tuple:
    return grasp.get("entity_id"), grasp.get("hand", grasp["endpoint"])


def _program_calls(grasps: list[dict]) -> list[tuple]:
    return [(g["skill"], g["endpoint"], _grasp_scope(g)) for g in grasps]


def _check_distinct(
    result: dict, previous: list[dict], program: list[dict] | None
) -> None:
    """Check used inputs independently of the sampled label file and seed."""
    poses = result.get("program_grasps")
    if program and (not poses or _program_calls(poses) != _program_calls(program)):
        raise ValueError("Missing or changed sequence of sampled grasp calls")
    if program and result.get("recorded_picks") != previous[0].get("recorded_picks"):
        raise ValueError("Recorded Pick inputs changed across sampling branches")
    for other in previous:
        if result["fingerprint"] == other["fingerprint"] or (
            result.get("grasp") is not None and result["grasp"] == other.get("grasp")
        ):
            raise ValueError("Repeated holdout inputs or grasp")
        if (
            result.get("affordance")
            and other.get("affordance")
            and _same_poses([result["affordance"]], [other["affordance"]])
        ):
            raise ValueError("Repeated object-relative holdout grasp")
        # Repeated picks can move an old grasp to a different call in the program.
        if poses and any(
            _grasp_scope(new) == _grasp_scope(old)
            and (new["label"] == old["label"] or _same_poses([new], [old]))
            for new in poses
            for old in other.get("program_grasps") or ()
        ):
            raise ValueError("Repeated Task Program grasp label or geometry")


def _matches_readback(params: dict, expected: dict) -> bool:
    """Match the requested keys at the precision accepted for solver readback."""
    return all(math.isclose(params[k], v, rel_tol=1e-5) for k, v in expected.items())


def _validate(
    result: dict,
    reference: dict | None,
    overrides: dict,
    inspected: tuple[str, bool, str],
) -> None:
    diag = result["solver_diagnostics"]
    path = _solver_path(diag)
    if (*path, result.get("dexsim")) != inspected:
        raise ValueError(
            "Solver path, coupling or DexSim version differs from preflight"
        )
    if (
        type(diag["num_substeps"]) is not int
        or diag["num_substeps"] <= 0
        or not _finite_number(diag["dt"])
        or not _finite_number(diag["last_substep_dt"])
        or diag["dt"] <= 0
        or diag["last_substep_dt"] <= 0
        or not math.isclose(
            diag["last_substep_dt"] * diag["num_substeps"], diag["dt"], rel_tol=1e-5
        )
    ):
        raise ValueError("Native timestep disagrees with the reported outer interval")
    metrics = result["metrics"]
    if not isinstance(metrics, dict):
        raise ValueError("Expected a metrics object")
    if reserved := _RESERVED_METRICS.intersection(metrics):
        raise ValueError(f"Reserved trial fields in metrics: {sorted(reserved)}")
    if (
        type(metrics["success"]) is not bool
        or not _finite_number(metrics["loss"])
        or metrics["loss"] < 0
    ):
        raise ValueError("Missing physical verdict or invalid loss")
    if not isinstance(result["fingerprint"], str) or not result["fingerprint"]:
        raise ValueError("Missing input fingerprint")
    params = result["parameters"]
    if not isinstance(params, dict) or not all(map(_finite_number, params.values())):
        raise ValueError("Invalid effective parameter readback")
    if params.get("num_substeps", diag["num_substeps"]) != diag["num_substeps"]:
        raise ValueError("Substeps disagree with solver diagnostics")
    if reference is None:
        return
    base = reference["solver_diagnostics"]
    if (
        path != _solver_path(base)
        or diag["dt"] != base["dt"]
        or diag.get("device") != base.get("device")
        or result.get("dexsim") != reference.get("dexsim")
        or result.get("carry_tick") != reference.get("carry_tick")
        or result.get("grasp") != reference.get("grasp")
        or result.get("affordance") != reference.get("affordance")
        or result.get("recording_grasps") != reference.get("recording_grasps")
        or result.get("recorded_picks") != reference.get("recorded_picks")
        or result["fingerprint"] != reference["fingerprint"]
    ):
        raise ValueError("Solver path, control clock or frozen inputs changed")
    planned, frozen = result.get("program_grasps"), reference.get("program_grasps")
    if planned or frozen:
        if (
            not planned
            or not frozen
            or _program_calls(planned) != _program_calls(frozen)
            or not _same_poses(planned, frozen)
            or any(
                new["label"] != old["label"]
                or new.get("candidate_index") != old.get("candidate_index")
                or new["close_qpos"] != old["close_qpos"]
                for new, old in zip(planned, frozen, strict=True)
            )
        ):
            raise ValueError(
                "Task Program grasp identity, pose or closing command changed"
            )
    expected = {**reference["parameters"], **overrides}
    if expected.keys() != params.keys():
        raise ValueError("Parameter set changed")
    if not _matches_readback(params, expected):
        raise ValueError(f"Unexpected effective parameters: {params} vs {expected}")


def _candidate(raw: str) -> dict:
    value = json.loads(raw)
    if (
        not isinstance(value, dict)
        or not value
        or not all(map(_finite_number, value.values()))
    ):
        raise argparse.ArgumentTypeError(
            "Expected a flat JSON object of finite numeric overrides"
        )
    return value


def _table(path: Path, rows: list[dict]) -> None:
    keys = dict.fromkeys(key for row in rows for key in row)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows(rows)


def _qualified(metrics: dict) -> bool:
    return metrics["success"] and not metrics.get("severe_overlap", False)


def _check_change(params: dict, overrides: dict) -> None:
    unknown = overrides.keys() - params.keys()
    if unknown:
        raise ValueError(
            f"Unsupported parameters for this adapter and solver path: {sorted(unknown)}"
        )
    if _matches_readback(params, overrides):
        raise ValueError("Overrides repeat the baseline")


def _collision_severity(row: dict) -> str:
    """Keep cavities visible and grade exterior COMs by the body's own size."""
    if row["status"] not in ("gap", "outside_hull"):
        return "block"
    tolerance_mm = 1000 * _COM_TOLERANCE_M
    if not (
        row["nearest_shape"]
        and _finite_number(row["distance_mm"])
        and row["distance_mm"] > tolerance_mm
    ):
        raise ValueError("Missing nearest collision surface or distance.")
    offset = row["hull_distance_mm"]
    if not _finite_number(offset):
        raise ValueError("Expected a finite hull distance.")
    if row["status"] == "gap":
        if not 0 <= offset <= tolerance_mm:
            raise ValueError(
                "Gap COM lies outside the combined hull or lacks a finite distance."
            )
        return "warning"
    diagonal = row["bbox_diagonal_mm"]
    ratio = row["hull_offset_ratio"]
    if not (
        tolerance_mm < offset
        and _finite_number(diagonal)
        and diagonal > 0
        and _finite_number(ratio)
        and ratio > 0
        and math.isclose(ratio, offset / diagonal)
    ):
        raise ValueError("Invalid COM offset or collision bounding box.")
    # Subtracting the nearest point can round an exact boundary just below 10%.
    if ratio >= _HULL_BLOCK_RATIO or math.isclose(ratio, _HULL_BLOCK_RATIO):
        return "block"
    return "warning"


def _collision_findings(issues: list[dict]) -> list[str]:
    lines = [
        "A cavity or deliberate opening can be physically valid. A COM finding alone does not establish the cause of a slip.",
        "",
    ]
    assets = {}
    for row in issues:
        name = "/".join(filter(None, [row["uid"], row.get("link")]))
        lines += [f"### `{name}` · {row['status']} · {row['severity']}", ""]
        if row["status"] in ("gap", "outside_hull"):
            detail = (
                "inside the combined hull but outside every piece"
                if row["status"] == "gap"
                else "outside the combined convex hull"
            )
            xyz = ", ".join(f"{v:.4f}" for v in row["com_mm"])
            lines += [
                f"Local COM `[{xyz}]` mm is {detail}. "
                f"Nearest collision surface is `{row['nearest_shape']}` "
                f"at {row['distance_mm']:.3f} mm ({row['pieces']} pieces).",
                "",
            ]
            if row["status"] == "outside_hull":
                lines += [
                    f"Hull offset {row['hull_distance_mm']:.3f} mm / local bounding box diagonal "
                    f"{row['bbox_diagonal_mm']:.3f} mm = {row['hull_offset_ratio']:.2%}. "
                    f"Tuning stops at {_HULL_BLOCK_RATIO:.0%} or above.",
                    "",
                ]
        else:
            lines += [str(row.get("error", "Unresolved collision geometry.")), ""]
        if row.get("source_error"):
            lines += [f"Verify source paths manually. {row['source_error']}", ""]
        for file in row.get("files", []):
            path = Path(file)
            folders = path.parts
            label = (
                "Generated file"
                if {"assembled", "derived"}.intersection(folders)
                or path.parent.name.startswith("embodichain-urdf-")
                else "Extracted asset" if "extract" in folders else "Input"
            )
            lines.append(f"- {label} `{file}`")
        lines.append("")
        for asset in row.get("assets", []):
            assets[asset["asset_id"]] = asset
    lines += [
        "Check units, scale, collision transforms and the inertial origin against the real part. "
        "Review missing or separated solids in a working copy of the source model. "
        "For a solid finger, test one closed convex proxy per physical link. "
        "Preserve joints and functional openings. After any model change, rebuild and rerun preflight. "
        "Leave generated files and shared caches intact.",
        "",
    ]
    for key, asset in assets.items():
        lines += [
            f"### EmbodiChain asset `{key}`",
            "",
            f"Asset definition in `{asset['definition']}`.",
            "",
        ]
        if asset.get("upload") and asset.get("archive"):
            lines += [
                f"An authorized maintainer can submit `{asset['archive']}` in "
                f"[the dataset repository]({asset['upload']}). Preserve the file layout, "
                "update the descriptor checksum and provenance record, then verify from a clean cache.",
                "",
            ]
        else:
            lines += [
                "Confirm the release path with the asset maintainer before submitting changes.",
                "",
            ]
    return lines


def _run_script(log_path: Path, *args: str | Path) -> None:
    repo = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo), str(Path(__file__).parent.resolve()), env.get("PYTHONPATH", "")]
    )
    with log_path.open("w") as log:
        subprocess.run(
            [sys.executable, *args],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=repo,
            env=env,
            check=True,
        )
    # Newton and VBD can drop contacts before the query's own drop counter.
    capacity_warnings = (
        "overflow - please increase",
        "buffer overflowed",
        "cache overflowed",
        "hashtable insert failures",
    )
    with log_path.open(errors="replace") as output:
        for line in output:
            message = line.lower()
            if any(marker in message for marker in capacity_warnings):
                raise ValueError(
                    f"Solver capacity overflow in {log_path}: {line.strip()}"
                )


def _run_adapter(adapter: Path, directory: Path) -> None:
    _run_script(directory / "run.log", adapter, directory)


def _pickup_history(results: list[dict]) -> list[dict]:
    """Count each executed row once when several cases use the same batch."""
    used = []
    for result in results:
        for grasp in result.get("recording_grasps") or [result["affordance"]]:
            if grasp not in used:
                used.append(grasp)
    return used


def _resample_pickup(
    root: Path, ref: dict, best: dict, used: list[dict]
) -> dict[str, dict]:
    """Plan only after selection, keeping the search case and settings fixed."""
    request = root / "resample.json"
    output = root / "resampled"
    _write(
        request,
        dict(recording=str(Path(ref["source"]).parent), overrides=best, used=used),
    )
    print("Resampling PickUp grasps with the selected settings", best, flush=True)
    _run_script(
        root / "resample.log",
        Path(__file__).resolve().with_name("prepare_pickup.py"),
        "--output",
        output,
        "--recheck",
        request,
    )
    fresh = json.loads((output / "fresh_grasps.json").read_text())
    if len(fresh) < 2:
        raise ValueError("Need at least two fresh grasps after tuning")
    return {f"{output}#{int(index)}": item for index, item in fresh.items()}


def _preflight(
    root: Path, cases: list[str], adapter: Path
) -> dict[str, tuple[str, bool, str]]:
    """Inspect each actual scene, including holdouts, before scheduling any trial."""
    report = root / "preflight.md"
    lines = ["# DexUni collision preflight", ""]
    warnings = 0
    inspected = {}
    for index, case in enumerate(cases):
        directory = root / f"preflight-{index:03d}"
        directory.mkdir()
        _write(
            directory / "request.json",
            dict(case=case, overrides={}, reference=None, preflight=True),
        )
        evidence = directory / "collision.json"
        log = directory / "run.log"
        lines += [
            f"## `{case}`",
            "",
            f"[Scene evidence]({directory.name}/collision.json) · [Setup log]({directory.name}/run.log)",
            "",
        ]
        print("Collision preflight", case, flush=True)
        try:
            _run_adapter(adapter, directory)
            if not evidence.is_file() or (directory / "result.json").exists():
                raise ValueError(
                    "Adapter must inspect the prepared scene and write collision.json without replay."
                )
            data = json.loads(evidence.read_text())
            ownership = _solver_ownership(data["solver"], data["two_way"])
            version = data["dexsim"]
            if not isinstance(version, str) or version.strip().lower() in (
                "",
                "unknown",
            ):
                raise ValueError("Missing DexSim version")
            inspected[case] = (*ownership, version)
            bodies = data["bodies"]
            if not isinstance(bodies, list) or not any(
                row["status"] != "helper_frame" for row in bodies
            ):
                raise ValueError("No physical bodies were checked.")
            if any(
                row["status"] in ("inside", "gap", "outside_hull")
                and not (
                    type(row["pieces"]) is int
                    and row["pieces"] > 0
                    and isinstance(row["com_mm"], list)
                    and len(row["com_mm"]) == 3
                    and all(map(_finite_number, row["com_mm"]))
                )
                for row in bodies
            ):
                raise ValueError("Missing finite COM or physical collision evidence.")
            issues = [
                row for row in bodies if row["status"] not in ("inside", "helper_frame")
            ]
            for row in issues:
                # Recheck the evidence even for custom adapters.
                row["severity"] = _collision_severity(row)
            findings = _collision_findings(issues) if issues else []
        except (
            subprocess.CalledProcessError,
            OSError,
            OverflowError,
            KeyError,
            TypeError,
            ValueError,
        ) as exc:
            lines += [
                f"**Stopped before tuning.** Incomplete collision inspection. {exc} See {log}."
            ]
            report.write_text("\n".join(lines) + "\n")
            raise SystemExit(f"{lines[-1]} See {report}") from exc
        checked = sum(b["status"] != "helper_frame" for b in bodies)
        blocked = sum(row["severity"] == "block" for row in issues)
        warned = len(issues) - blocked
        warnings += warned
        lines += [
            f"Checked {checked} bodies (warnings {warned}, blockers {blocked}).",
            "",
        ]
        lines.extend(findings)
        if warned:
            print(f"Collision warnings for {case} ({warned}). See {report}", flush=True)
        if blocked:
            lines += [
                "**Stopped before tuning.** Resolve blocking findings and rerun preflight."
            ]
            report.write_text("\n".join(lines) + "\n")
            raise SystemExit(
                f"Stopped before tuning. Review blocking collision findings in {report}"
            )
    suffix = f" (warnings {warnings})" if warnings else ""
    lines.append(f"Collision preflight passed{suffix}.")
    report.write_text("\n".join(lines) + "\n")
    print(lines[-1], report, flush=True)
    return inspected


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New experiment directory"
    )
    parser.add_argument(
        "--adapter", type=Path, default=Path(__file__).with_name("pickup_trial.py")
    )
    parser.add_argument(
        "--case",
        required=True,
        help="Prepared PickUp directory or adapter case. For a fresh PickUp check use --preflight-only with pickup:so101, pickup:default or pickup:ur10.",
    )
    parser.add_argument("--candidate", type=_candidate, action="append", default=[])
    parser.add_argument(
        "--holdout",
        action="append",
        default=[],
        help="Additional verification case after selection. Sampled grasps also receive automatic checks.",
    )
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.0,
        help="Minimum meaningful loss difference",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Inspect collision models without running any trial",
    )
    args = parser.parse_args()
    if args.repeats < 1 or args.tolerance < 0 or not math.isfinite(args.tolerance):
        parser.error("Use positive repeats and a finite nonnegative tolerance")
    if args.case in args.holdout or len(set(args.holdout)) != len(args.holdout):
        parser.error(
            "Holdout cases must be distinct from each other and the search case"
        )
    if not args.adapter.is_file():
        parser.error("Adapter not found")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    adapter = args.adapter.resolve()
    inspected = _preflight(root, [args.case, *args.holdout], adapter)
    if args.preflight_only:
        return
    rows = []
    references = {}
    fresh = {}
    branches = {}

    def evaluate(case: str, name: str, overrides: dict) -> list[dict]:
        samples = []
        for _ in range(args.repeats):
            directory = root / f"{len(rows):03d}"
            directory.mkdir()
            ref = references.get(case)
            request = {
                "case": case,
                "overrides": overrides,
                "reference": ref and ref[0],
            }
            if case in branches:
                request.update(case=args.case, affordance_branch=branches[case])
            _write(directory / "request.json", request)
            print(directory.name, case, name, overrides, flush=True)
            row = {
                "trial": directory.name,
                "case": case,
                "name": name,
                "overrides": json.dumps(overrides),
            }
            start = time.monotonic()
            try:
                if overrides:
                    _check_change(ref[1]["parameters"], overrides)
                _run_adapter(adapter, directory)
                result = json.loads((directory / "result.json").read_text())
                _validate(result, ref and ref[1], overrides, inspected[request["case"]])
                if case in fresh and result.get("affordance") != fresh[case]:
                    raise ValueError("Replay disagrees with the freshly sampled grasp")
                if result.get("grasp") is not None:
                    row.update(grasp=result["grasp"], fingerprint=result["fingerprint"])
                if not ref:
                    _check_distinct(
                        result,
                        [r for _, r in references.values()],
                        (
                            references[args.case][1]["program_grasps"]
                            if case in branches
                            else None
                        ),
                    )
                    references[case] = (str(directory), result)
                metrics = result["metrics"]
                row.update(metrics)
                samples.append({**metrics, "parameters": result["parameters"]})
            except (
                subprocess.CalledProcessError,
                OSError,
                OverflowError,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                row["trial_error"] = str(exc)
                with (directory / "run.log").open("a") as log:
                    print(f"\nTrial rejected: {exc}", file=log)
                print(
                    f"Invalid trial {directory.name}: {exc}. See {directory}/run.log",
                    file=sys.stderr,
                )
            row["wall_s"] = round(time.monotonic() - start, 3)
            rows.append(row)
            _table(root / "trials.csv", rows)
            if "trial_error" in row:
                break
        return samples

    baseline = evaluate(args.case, "baseline", {})
    if len(baseline) != args.repeats:
        raise SystemExit(
            "Incomplete baseline. Inspect trials.csv and run.log before tuning."
        )
    ref = references[args.case][1]
    _write(root / "baseline.json", ref)
    _write(root / "solver_diagnostics.json", ref["solver_diagnostics"])
    _write(root / "effective_parameters.json", ref["parameters"])
    best = {}
    bound = (
        min(m["loss"] for m in baseline) - args.tolerance
        if all(_qualified(m) for m in baseline)
        else math.inf
    )
    batches = []
    for i, candidate in enumerate(args.candidate, 1):
        samples = evaluate(args.case, f"candidate-{i}", candidate)
        if len(samples) != args.repeats:
            continue
        worst = math.inf
        if all(_qualified(m) for m in samples):
            worst = max(m["loss"] for m in samples)
        batches.append((samples[0]["parameters"], candidate, worst))

    # An invalid run may have no readback and alias a successful setting after
    # solver rounding. Keep diagnostics, but never validate or export a winner.
    if len(batches) != len(args.candidate):
        _report(root, ref, rows, {}, "Invalid trials", args.repeats, args.tolerance, [])
        raise SystemExit("Invalid trials. Inspect trials.csv and the numbered logs.")

    for params, candidate, _ in batches:
        worst = max(
            loss for other, _, loss in batches if _matches_readback(params, other)
        )
        if worst < bound:
            bound, best = worst, candidate
    verdict = "Baseline only" if not args.candidate else "No qualifying improvement"

    rejected = []

    def check_holdout(case: str) -> None:
        name = Path(case).name
        base = evaluate(case, "holdout-baseline", {})
        if len(base) != args.repeats:
            rejected.append(f"`{name}` has an incomplete baseline.")
            return
        test = evaluate(case, "holdout-candidate", best)
        if len(test) != args.repeats or not all(_qualified(m) for m in test):
            rejected.append(
                f"`{name}` failed its physical checks or has incomplete trials."
            )
            return
        initial = max(m["loss"] for m in base)
        final = max(m["loss"] for m in test)
        if all(_qualified(m) for m in base) and final > initial + args.tolerance:
            rejected.append(
                f"`{name}` worst loss rose from {initial:.6g} to {final:.6g}, "
                f"exceeding the allowed increase of {args.tolerance:g}."
            )

    if best:
        verdict = "Candidate only, no holdout"
        before = len(rows)
        for case in args.holdout:
            check_holdout(case)
        if ref.get("affordance"):
            try:
                used = _pickup_history([r for _, r in references.values()])
                planned = _resample_pickup(root, ref, best, used)
                fresh_root = root / "fresh-preflight"
                fresh_root.mkdir()
                inspected.update(_preflight(fresh_root, list(planned), adapter))
                fresh = planned
            except (
                SystemExit,
                subprocess.CalledProcessError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                rejected.append(
                    "Fresh planning or grasp validation failed. See [resampling log](resample.log)."
                )
                with (root / "resample.log").open("a") as log:
                    print(f"Rejected resampling: {exc}", file=log)
            for case in fresh:
                check_holdout(case)
        if ref.get("program_grasps"):
            branches = {f"{args.case}#branch-{i}": i for i in (1, 2)}
            for case in branches:
                check_holdout(case)
        if args.holdout or ref.get("affordance") or branches:
            _table(root / "regression.csv", rows[before:])
            verdict = "Holdout failed or incomplete" if rejected else "Holdout passed"
    _report(root, ref, rows, best, verdict, args.repeats, args.tolerance, rejected)
    if verdict.startswith("Holdout failed"):
        raise SystemExit(
            "Holdout failed or incomplete. No overrides retained. See report.md."
        )


def _report(
    root: Path,
    ref: dict,
    rows: list[dict],
    best: dict,
    verdict: str,
    repeats: int,
    tolerance: float,
    rejected: list[str],
) -> None:
    diff = {
        key: {"baseline": ref["parameters"][key], "candidate": v}
        for key, v in best.items()
    }
    _write(root / "parameter_diff.json", diff)
    (root / "best_config.yaml").write_text(
        yaml.safe_dump(
            {
                "verdict": verdict,
                "overrides": {} if verdict.startswith("Holdout failed") else best,
            }
        )
    )
    pickup = "peak_ground_overlap_m" in ref["metrics"]
    transport = {
        "carry_frames",
        "contact_frames",
        "lift_m",
        "drift_060_m",
        "peak_rotation_rad",
    } <= ref["metrics"].keys()
    lines = [
        "# DexUni tuning",
        "",
        f"**{verdict}**",
        *rejected,
        "",
        f"Search case `{rows[0]['case']}` on `{_solver_path(ref['solver_diagnostics'])[0]}`. "
        f"The requested repeat count per setting was {repeats}. Loss tolerance is {tolerance:g}.",
        "",
        f"Search selection `{json.dumps(diff)}`. No files in the target were updated.",
        "",
    ]
    if ref.get("program_grasps"):
        lines += [
            "See [the fixed Task Program grasp sequence](baseline.json). After selection, branches 1 and 2 each require distinct poses and paired replays.",
            "",
        ]
    if ref.get("affordance"):
        lines += [
            f"Frozen grasp `{ref['grasp']}`. See [pose, closing targets and command fingerprint](baseline.json).",
            "",
        ]
        if (root / "resample.log").is_file():
            lines += [
                "See [post-selection planning](resample.log) and [paired replays](regression.csv).",
                "",
            ]
            with (root / "resample.log").open(errors="replace") as log:
                if any("solver iterations limit reached" in line for line in log):
                    lines += [
                        "The solver reached its iteration limit during resampling. Check [the log](resample.log) separately from the individual replays.",
                        "",
                    ]
            if (root / "resampled/fresh_grasps.json").is_file():
                lines += [
                    "[Fresh object-relative grasps](resampled/fresh_grasps.json) exclude all rows of the search and manual holdout recordings.",
                    "",
                ]
    if pickup:
        lines += [
            "Loss is peak wrist-relative displacement after closure. Success requires final lift above 100 mm and robot contact.",
            "",
            "| Trial | Case | Setting | Success | Slip (mm) | Final lift (mm) | Rotation (rad) | Ground overlap (mm) | Replay (s) |",
            "|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
    elif transport:
        lines += [
            "The supplied qpos recording fixes the grasp. Affordance resampling was skipped.",
            "",
            "Success requires lift above 50 mm, a robot–object signed distance at or below zero at the lift boundary and every carry sample, and peak palm-relative drift below 50 mm until release. Loss is peak drift in metres.",
            "",
            "| Trial | Case | Setting | Result | Lift (mm) | Drift at 0.60 s (mm) | Peak drift (mm) | Rotation (deg) | Contact frames | Wall (s) |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        lines += [
            "| Trial | Case | Setting | Success | Loss | Wall (s) |",
            "|---|---|---|---|---:|---:|",
        ]
    if any(row.get("severe_overlap") for row in rows):
        lines[4:4] = [
            "**Ground overlap detected.** Runs with overlap greater than a quarter of the cube edge are excluded from candidate selection even when lift succeeds.",
            "",
        ]
    for row in rows:
        trial = row["trial"]
        case = Path(row["case"]).name
        result = row.get("failure") or row.get("success", "invalid")
        line = f"| [{trial}]({trial}/run.log) | {case} | {row['name']} `{row['overrides']}` | {result} |"
        if "trial_error" in row:
            line += " — |" * (6 if transport else 5 if pickup else 2)
        elif pickup:
            line += f" {1000*row['loss']:.3f} | {1000*row['final_lift_m']:.2f} | {row['max_rotation_rad']:.4f} | {1000*row['peak_ground_overlap_m']:.2f} | {row['replay_s']:.2f} |"
        elif transport:
            angle = math.degrees(row["peak_rotation_rad"])
            line += f" {1000*row['lift_m']:.2f} | {1000*row['drift_060_m']:.2f} | {1000*row['loss']:.2f} | {angle:.1f} | {row['contact_frames']}/{row['carry_frames']} | {row['wall_s']} |"
        else:
            line += f" {row['loss']:.6g} | {row['wall_s']} |"
        lines.append(line)
    lines += [
        "",
        "See [all metrics](trials.csv) and [baseline diagnostics](solver_diagnostics.json). Replay time includes observation. Wall time includes process startup and any planning.",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    print(verdict, root / "report.md")


if __name__ == "__main__":
    _main()
