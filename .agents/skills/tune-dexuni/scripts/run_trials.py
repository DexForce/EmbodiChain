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

"""Compare repeated, process-isolated DexUni trials and optional held-out cases."""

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
        or path not in ("pure_mujoco", "coupled", "pure_vbd")
        or type(feedback) is not bool
        or (feedback and path != "coupled")
    ):
        raise ValueError("Expected a prepared rigid DexUni scene with known ownership")
    return path, feedback


def _write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _validate(result: dict, reference: dict | None, overrides: dict) -> None:
    diag = result["solver_diagnostics"]
    path = _solver_path(diag)
    if (
        diag["num_substeps"] <= 0
        or diag["dt"] <= 0
        or not math.isclose(
            diag["last_substep_dt"] * diag["num_substeps"], diag["dt"], rel_tol=1e-5
        )
    ):
        raise ValueError("Native timestep disagrees with the reported outer interval")
    metrics = result["metrics"]
    if (
        type(metrics["success"]) is not bool
        or type(metrics["loss"]) not in (float, int)
        or metrics["loss"] < 0
        or not math.isfinite(metrics["loss"])
    ):
        raise ValueError("Missing physical verdict or invalid loss")
    if not isinstance(result["fingerprint"], str) or not result["fingerprint"]:
        raise ValueError("Missing input fingerprint")
    params = result["parameters"]
    if not isinstance(params, dict) or not all(
        type(v) in (int, float) and math.isfinite(v) for v in params.values()
    ):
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
        or result.get("grasp") != reference.get("grasp")
        or result["fingerprint"] != reference["fingerprint"]
    ):
        raise ValueError("Solver path, control clock or frozen inputs changed")
    expected = {**reference["parameters"], **overrides}
    if expected.keys() != params.keys():
        raise ValueError("Parameter set changed")
    for key, value in expected.items():
        if not math.isclose(params[key], value, rel_tol=1e-5):
            raise ValueError(f"Unexpected effective {key}: {params[key]} vs {value}")


def _candidate(raw: str) -> dict:
    value = json.loads(raw)
    if (
        not isinstance(value, dict)
        or not value
        or not all(type(v) in (int, float) and math.isfinite(v) for v in value.values())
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
    if all(math.isclose(v, params[k], rel_tol=1e-5) for k, v in overrides.items()):
        raise ValueError("Overrides repeat the baseline")


def _collision_findings(issues: list[dict]) -> list[str]:
    lines = [
        "**Stopped before tuning.** A cavity or deliberate opening can be physically valid. This finding alone does not establish the cause of a slip.",
        "",
    ]
    assets = {}
    for row in issues:
        name = "/".join(filter(None, [row["uid"], row.get("link")]))
        lines += [f"### `{name}` · {row['status']}", ""]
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
        else:
            lines += [row.get("error", "Unresolved collision geometry."), ""]
        if row.get("source_error"):
            lines += [f"Verify source paths manually. {row['source_error']}", ""]
        for file in row.get("files", []):
            folders = Path(file).parts
            label = (
                "Generated file"
                if {"assembled", "derived"}.intersection(folders)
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
        "Preserve joints and functional openings. Rebuild and rerun preflight before tuning. "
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


def _run_adapter(adapter: Path, directory: Path) -> None:
    repo = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo), str(Path(__file__).parent.resolve()), env.get("PYTHONPATH", "")]
    )
    with (directory / "run.log").open("w") as log:
        subprocess.run(
            [sys.executable, str(adapter), str(directory)],
            stdout=log,
            stderr=subprocess.STDOUT,
            cwd=repo,
            env=env,
            check=True,
        )
    with (directory / "run.log").open(errors="replace") as output:
        if any("overflow - please increase" in line for line in output):
            raise ValueError("Solver capacity overflow. Inspect run.log")


def _preflight(root: Path, cases: list[str], adapter: Path) -> None:
    """Inspect each actual scene, including holdouts, before scheduling any trial."""
    report = root / "preflight.md"
    lines = ["# DexUni collision preflight", ""]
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
            bodies = data["bodies"]
            if not isinstance(bodies, list) or not any(
                row["status"] != "helper_frame" for row in bodies
            ):
                raise ValueError("No physical bodies were checked.")
            if any(
                row["status"] == "inside"
                and not (
                    row["pieces"] > 0
                    and len(row["com_mm"]) == 3
                    and all(map(math.isfinite, row["com_mm"]))
                )
                for row in bodies
            ):
                raise ValueError("Missing finite COM or physical collision evidence.")
            issues = [
                row for row in bodies if row["status"] not in ("inside", "helper_frame")
            ]
        except (
            subprocess.CalledProcessError,
            OSError,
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
        lines += [
            f"Checked {checked} bodies. Found {len(issues)} requiring review.",
            "",
        ]
        if issues:
            lines.extend(_collision_findings(issues))
            report.write_text("\n".join(lines) + "\n")
            raise SystemExit(
                f"Stopped before tuning. Review {len(issues)} collision findings in {report}"
            )
    lines += ["Collision preflight passed."]
    report.write_text("\n".join(lines) + "\n")
    print(lines[-1], report, flush=True)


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
        help="Prepared PickUp directory or adapter case. For a fresh PickUp check use --preflight-only with pickup:so101 or pickup:default.",
    )
    parser.add_argument("--candidate", type=_candidate, action="append", default=[])
    parser.add_argument("--holdout", action="append", default=[])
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
    _preflight(root, [args.case, *args.holdout], adapter)
    if args.preflight_only:
        return
    rows = []
    references = {}
    fingerprints = set()
    grasps = set()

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
                _validate(result, ref and ref[1], overrides)
                if not ref:
                    grasp = result.get("grasp")
                    if result["fingerprint"] in fingerprints or (
                        grasp and grasp in grasps
                    ):
                        raise ValueError("Repeated holdout inputs or grasp")
                    fingerprints.add(result["fingerprint"])
                    if grasp:
                        grasps.add(grasp)
                    references[case] = (str(directory), result)
                metrics = result["metrics"]
                row.update(metrics)
                samples.append({**metrics, "parameters": result["parameters"]})
            except (
                subprocess.CalledProcessError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                row["error"] = str(exc)
                with (directory / "run.log").open("a") as log:
                    print(f"\nTrial rejected: {exc}", file=log)
                print(
                    f"Invalid trial {directory.name}: {exc}. See {directory}/run.log",
                    file=sys.stderr,
                )
            row["wall_s"] = round(time.monotonic() - start, 3)
            rows.append(row)
            _table(root / "trials.csv", rows)
            if "error" in row:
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
        if all(m["success"] for m in baseline)
        else math.inf
    )
    # A failed batch may have no readback. Match it to other runs of the
    # same request before grouping aliases that produce identical physics.
    batches = []
    readbacks = {}
    for i, candidate in enumerate(args.candidate, 1):
        samples = evaluate(args.case, f"candidate-{i}", candidate)
        requested = frozenset((ref["parameters"] | candidate).items())
        if samples:
            readbacks[requested] = frozenset(samples[0]["parameters"].items())
        worst = math.inf
        if len(samples) == args.repeats and all(_qualified(m) for m in samples):
            worst = max(m["loss"] for m in samples)
        batches.append((requested, candidate, worst))

    scores = {}
    for requested, candidate, worst in batches:
        key = readbacks.get(requested, requested)
        first, previous = scores.get(key, (candidate, 0.0))
        scores[key] = first, max(previous, worst)
    for candidate, worst in scores.values():
        if worst < bound:
            bound, best = worst, candidate
    verdict = "Baseline only" if not args.candidate else "No qualifying improvement"
    if best:
        verdict = "Candidate only, no holdout"
        if args.holdout:
            before = len(rows)
            passed = True
            for case in args.holdout:
                base = evaluate(case, "holdout-baseline", {})
                if len(base) != args.repeats:
                    passed = False
                    continue
                test = evaluate(case, "holdout-candidate", best)
                passed &= (
                    len(test) == args.repeats
                    and all(_qualified(m) for m in test)
                    and (
                        not all(m["success"] for m in base)
                        or max(m["loss"] for m in test)
                        <= max(m["loss"] for m in base) + args.tolerance
                    )
                )
            _table(root / "regression.csv", rows[before:])
            verdict = "Holdout passed" if passed else "Holdout failed or incomplete"
    _report(root, ref, rows, best, verdict, args.repeats, args.tolerance)
    if any("error" in row for row in rows):
        raise SystemExit("Invalid trials. Inspect trials.csv and the numbered logs.")


def _report(
    root: Path,
    ref: dict,
    rows: list[dict],
    best: dict,
    verdict: str,
    repeats: int,
    tolerance: float,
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
        "",
        f"Search case `{rows[0]['case']}` on `{_solver_path(ref['solver_diagnostics'])[0]}`. "
        f"The requested repeat count per setting was {repeats}. Loss tolerance is {tolerance:g}.",
        "",
        f"Search selection `{json.dumps(diff)}`. No files in the target were updated.",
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
            "Success requires lift above 50 mm, continuous robot contact from the end of lift and peak palm-relative drift below 50 mm until release. Loss is peak drift in metres.",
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
        if "error" in row:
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
