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

"""Compare fixed DexUni inputs and verify selected settings on adapter-defined cases."""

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

from _grasp_evidence import _check_distinct, _check_frozen_grasps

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
    "report_columns",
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


def _write(path: Path, data: dict | list) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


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
    if type(result.get("resample", False)) is not bool:
        raise ValueError("Expected a boolean resample flag")
    if not isinstance(result.get("frozen_inputs", {}), dict):
        raise ValueError("Expected an object of frozen inputs")
    report = result.get("report", {})
    if not isinstance(report, dict) or not isinstance(
        report.get("description", ""), str
    ):
        raise ValueError("Expected a report with an optional description")
    columns = report.get("columns", {})
    if not isinstance(columns, dict) or not all(
        isinstance(value, str) and not {"|", "\n", "\r"}.intersection(value)
        for pair in columns.items()
        for value in pair
    ):
        raise ValueError("Report column names and values must be single Markdown cells")
    if reference is None:
        return
    base = reference["solver_diagnostics"]
    if (
        path != _solver_path(base)
        or diag["dt"] != base["dt"]
        or diag.get("device") != base.get("device")
        or result.get("dexsim") != reference.get("dexsim")
        or result.get("frozen_inputs") != reference.get("frozen_inputs")
        or result.get("resample", False) != reference.get("resample", False)
        or result["fingerprint"] != reference["fingerprint"]
    ):
        raise ValueError("Solver path, control clock or frozen inputs changed")
    _check_frozen_grasps(result, reference)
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
    keys = dict.fromkeys(key for row in rows for key in row if key != "report_columns")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(keys), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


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


def _resample(
    root: Path,
    adapter: Path,
    case: str,
    overrides: dict,
    references: dict[str, tuple[str, dict]],
) -> dict[str, dict]:
    """Ask the same adapter for fresh cases only after locking the settings."""
    directory = root / "resample"
    directory.mkdir()
    _write(
        directory / "request.json",
        dict(
            resample=True,
            case=case,
            overrides=overrides,
            reference=references[case][0],
            history=[path for path, _ in references.values()],
        ),
    )
    _run_adapter(adapter, directory)
    entries = json.loads((directory / "holdouts.json").read_text())
    if not isinstance(entries, list) or len(entries) < 2:
        raise ValueError("Expected at least two fresh cases after selection")
    planned = {}
    for entry in entries:
        if not isinstance(entry, dict) or entry.keys() - {"case", "expected"}:
            raise ValueError("Expected a case and optional expected evidence")
        key = entry["case"]
        expected = entry.get("expected", {})
        if (
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(expected, dict)
        ):
            raise ValueError("Invalid case or expected evidence")
        if key in references or key in planned:
            raise ValueError(f"Repeated resampled case {key!r}")
        planned[key] = expected
    return planned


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
        "--adapter", type=Path, required=True, help="Trial adapter script"
    )
    parser.add_argument(
        "--case", required=True, help="Input path or case identifier for the adapter"
    )
    parser.add_argument("--candidate", type=_candidate, action="append", default=[])
    parser.add_argument(
        "--holdout",
        action="append",
        default=[],
        help="Additional verification case after selection, alongside any adapter-generated cases.",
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
                _validate(result, ref and ref[1], overrides, inspected[case])
                if any(
                    result[key] != value for key, value in fresh.get(case, {}).items()
                ):
                    raise ValueError(
                        "Replay disagrees with the planned holdout evidence"
                    )
                columns = result.get("report", {}).get("columns", {})
                if references:
                    original = references[args.case][1].get("report", {})
                    if columns.keys() != original.get("columns", {}).keys():
                        raise ValueError("Report columns changed during the experiment")
                if columns:
                    row["report_columns"] = columns
                if result.get("grasp") is not None:
                    row.update(grasp=result["grasp"], fingerprint=result["fingerprint"])
                if not ref:
                    _check_distinct(
                        result,
                        [r for _, r in references.values()],
                        resampled=case in fresh,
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
        if all(m["success"] for m in baseline)
        else math.inf
    )
    batches = []
    for i, candidate in enumerate(args.candidate, 1):
        samples = evaluate(args.case, f"candidate-{i}", candidate)
        if len(samples) != args.repeats:
            continue
        worst = math.inf
        if all(m["success"] for m in samples):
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
        if len(test) != args.repeats or not all(m["success"] for m in test):
            rejected.append(
                f"`{name}` failed its physical checks or has incomplete trials."
            )
            return
        initial = max(m["loss"] for m in base)
        final = max(m["loss"] for m in test)
        if all(m["success"] for m in base) and final > initial + args.tolerance:
            rejected.append(
                f"`{name}` worst loss rose from {initial:.6g} to {final:.6g}, "
                f"exceeding the allowed increase of {args.tolerance:g}."
            )

    if best:
        verdict = "Candidate only, no holdout"
        before = len(rows)
        for case in args.holdout:
            check_holdout(case)
        if ref.get("resample") and not rejected:
            try:
                planned = _resample(root, adapter, args.case, best, references)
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
                    f"Fresh case preparation failed. {exc} See [resampling log](resample/run.log)."
                )
            for case in fresh:
                check_holdout(case)
        if args.holdout or ref.get("resample"):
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
    report = ref.get("report", {})
    headers = list(report.get("columns", {})) or ["Loss"]
    lines = [
        "# DexUni tuning",
        "",
        f"**{verdict}**",
        *rejected,
        "",
        f"Search case `{rows[0]['case']}` on `{_solver_path(ref['solver_diagnostics'])[0]}`. "
        f"The requested repeat count per setting was {repeats}. Loss tolerance is {tolerance:g}.",
        "",
        f"Search selection `{json.dumps(diff)}`. See [baseline inputs and measurements](baseline.json).",
        "",
    ]
    if report.get("description"):
        lines += [report["description"], ""]
    if (root / "resample/run.log").is_file():
        lines += [
            "See [post-selection planning](resample/run.log) and [paired trials](regression.csv).",
            "",
        ]
        if (root / "resample/holdouts.json").is_file():
            lines += [
                "[Planned holdouts and expected evidence](resample/holdouts.json)",
                "",
            ]
        with (root / "resample/run.log").open(errors="replace") as log:
            if any("solver iterations limit reached" in line for line in log):
                lines += [
                    "The solver reached its iteration limit during resampling. Review the planning log.",
                    "",
                ]
    lines += [
        "| Trial | Case | Setting | Result | " + " | ".join(headers) + " | Wall (s) |",
        "|---|---|---|---|" + "---:|" * (len(headers) + 1),
    ]
    for row in rows:
        trial = row["trial"]
        case = Path(row["case"]).name
        result = row.get("failure") or row.get("success", "invalid")
        if "trial_error" in row:
            cells = ["—"] * len(headers)
        elif "report_columns" in row:
            cells = [row["report_columns"][header] for header in headers]
        else:
            cells = [f"{row['loss']:.6g}"]
        lines.append(
            f"| [{trial}]({trial}/run.log) | {case} | {row['name']} `{row['overrides']}` | "
            f"{result} | {' | '.join(cells)} | {row['wall_s']} |"
        )
    lines += [
        "",
        "See [all metrics](trials.csv) and [baseline diagnostics](solver_diagnostics.json). Replay time includes observation. Wall time includes process startup and any planning.",
    ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    print(verdict, root / "report.md")


if __name__ == "__main__":
    _main()
