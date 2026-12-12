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
"""Independently audit native physical scores and exact paired initial inputs.

Only NumPy and the standard library are used. This verifier imports neither the
simulator nor the collection/evaluation implementation. A successful audit does
not certify an expert's coverage or a learning improvement.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["verify", "main"]

_CAMERAS = {"stack": ("front", "wrist"), "push": ("cam_high",)}
_HORIZON = 300
_WINDOW = 20


def _json(path: Path) -> Any:
    def reject_nonfinite(value: str) -> Any:
        raise ValueError(f"Nonfinite JSON constant {value}")

    return json.loads(path.read_bytes(), parse_constant=reject_nonfinite)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _array_digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _issue(category: str, message: str, *, severity: str = "error") -> dict[str, str]:
    return {"category": category, "severity": severity, "message": message}


def _physical(task: str, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Apply the pinned predicates directly to raw physical measurements."""
    position = data["object_poses"][..., :3, 3]
    if task == "push":
        height = position[:, 0, 2]
        delta = position[:, 0, :2] - data["goal_pose"][:, :2, 3]
        distance = np.sqrt(np.sum(delta * delta, axis=-1))
        return {
            "metric_baseline_success": (distance < 0.1)
            & (height >= 0.0)
            & (height <= 0.08),
            "metric_failure": height < -0.05,
        }
    relative = position[:, 1:] - position[:, :-1]
    xy = np.sqrt(np.sum(relative[..., :2] ** 2, axis=-1))
    height = relative[..., 2]
    # Reference height is deliberately one-sided. Strict acceptance below adds
    # the missing absolute-height requirement; the two metrics stay separate.
    layers = (xy < 0.04) & (height > 0.0) & ((height - 0.0468) < 0.005)
    fingers = data["fingers"]
    released = np.isclose(
        fingers, np.asarray(0.04, dtype=fingers.dtype), rtol=1e-4, atol=1e-4
    ).all(axis=-1)
    baseline = layers.all(axis=-1) & released
    linear = np.sqrt(np.sum(data["object_linear_velocity"] ** 2, axis=-1))
    angular = np.sqrt(np.sum(data["object_angular_velocity"] ** 2, axis=-1))
    strict = (
        baseline
        & (np.abs(height - 0.0468) < 0.005).all(axis=-1)
        & (linear <= 0.02).all(axis=-1)
        & (angular <= 0.5).all(axis=-1)
    )
    return {
        "metric_layers": layers,
        "metric_released": released,
        "metric_baseline_success": baseline,
        "metric_stable_frame": strict,
        "metric_failure": (position[..., 2] < -0.05).any(axis=-1),
    }


def _shape_checks(
    task: str, data: dict[str, np.ndarray]
) -> tuple[int, bool, list[dict[str, str]]]:
    n, dof = data["qpos"].shape
    objects = 2 if task == "stack" else 1
    expected = {
        "qvel": (n, dof),
        "object_poses": (n, objects, 4, 4),
        "object_linear_velocity": (n, objects, 3),
        "object_angular_velocity": (n, objects, 3),
        "tcp": (n, 4, 4),
        "fingers": (n, 2),
        "elapsed": (n,),
    }
    if task == "push":
        expected["goal_pose"] = (n, 4, 4)
    failures = []
    for key, shape in expected.items():
        if data[key].shape != shape:
            failures.append(
                _issue("trace", f"{key} shape {data[key].shape} differs from {shape}")
            )
    if failures:
        return n, False, failures
    complete = n == _HORIZON + 1 and data["actions"].shape == (_HORIZON, dof)
    if not complete:
        failures.append(
            _issue(
                "trace",
                f"Expected 301 states / 300 actions, found {n} / {len(data['actions'])}",
                severity="incomplete",
            )
        )
    if not np.array_equal(data["elapsed"], np.arange(n)):
        failures.append(
            _issue(
                "trace", "Elapsed controls are not the exact reset-to-terminal sequence"
            )
        )
    if complete:
        committed = data.get("controller_step_committed")
        if (
            committed is None
            or committed.dtype != np.bool_
            or committed.shape != (_HORIZON,)
            or not committed.all()
        ):
            failures.append(
                _issue(
                    "trace",
                    "Missing or unsuccessful actual-controller-step commitments",
                )
            )
    return n, complete, failures


def _initial_audit(
    task: str, directory: Path, result: dict[str, Any], data: dict[str, np.ndarray]
) -> dict[str, Any]:
    failures = []
    path = directory / "initial.json"
    initial = _json(path)
    request, declared = initial["request"], initial["digests"]
    if (
        request["request_id"] != result["request_id"]
        or request["seed"] != result["scene_seed"]
    ):
        failures.append(
            _issue(
                "inputs", "Initial request identity/seed disagrees with scene result"
            )
        )
    if result.get("initial_digests") != declared:
        failures.append(
            _issue("inputs", "Result initial digests disagree with initial.json")
        )
    actual = {
        "qpos": _array_digest(data["qpos"][:1]),
        "objects": _array_digest(data["object_poses"][:1]),
        "goal": _array_digest(data["goal_pose"][:1]) if task == "push" else None,
    }
    for key, value in actual.items():
        if declared.get(key) != value:
            failures.append(
                _issue(
                    "inputs", f"Initial trace {key} SHA disagrees with declared input"
                )
            )
    archive_path = directory / "initial.npz"
    archive_status, image_keys = "NOT_AVAILABLE", []
    if archive_path.exists():
        with np.load(archive_path, allow_pickle=False) as archive:
            for key, expected in (
                ("qpos", data["qpos"][:1]),
                ("objects", data["object_poses"][:1]),
            ):
                if (
                    key not in archive
                    or not np.array_equal(archive[key], expected)
                    or _array_digest(archive[key]) != actual[key]
                ):
                    failures.append(
                        _issue(
                            "inputs",
                            f"Initial archive {key} differs from trace/declared SHA",
                        )
                    )
            if (
                "goal" in archive
                and task == "push"
                and _array_digest(archive["goal"]) != actual["goal"]
            ):
                failures.append(
                    _issue("inputs", "Initial archive goal differs from trace")
                )
            missing = []
            for camera in _CAMERAS[task]:
                key = "rgb_" + camera
                if key not in archive:
                    missing.append(key)
                    continue
                rgb = archive[key]
                if (
                    rgb.dtype != np.uint8
                    or rgb.ndim != 4
                    or rgb.shape[0] != 1
                    or rgb.shape[-1] != 3
                ):
                    failures.append(
                        _issue(
                            "inputs",
                            f"Unsupported initial RGB shape/dtype for {camera}",
                        )
                    )
                    continue
                image_keys.append(camera)
                if declared.get("rgb", {}).get(camera) != _array_digest(rgb):
                    failures.append(
                        _issue(
                            "inputs",
                            f"Original {camera} RGB bytes disagree with declared SHA",
                        )
                    )
            if missing:
                failures.append(
                    _issue(
                        "inputs",
                        "Initial RGB arrays unavailable: " + ", ".join(missing),
                        severity="unavailable",
                    )
                )
            archive_status = (
                "PASS"
                if len(image_keys) == len(_CAMERAS[task]) and not failures
                else (
                    "FAIL"
                    if any(f["severity"] == "error" for f in failures)
                    else "NOT_AVAILABLE"
                )
            )
    else:
        failures.append(
            _issue(
                "inputs",
                "initial.npz is unavailable; declared RGB hashes were not independently verified",
                severity="unavailable",
            )
        )
    if any(f["severity"] == "error" for f in failures):
        archive_status = "FAIL"
    return {
        "status": archive_status,
        "archive_path": str(archive_path),
        "request": request,
        "declared_digests": declared,
        "trace_initial_digests": actual,
        "raw_rgb_verified": image_keys if archive_status == "PASS" else [],
        "failures": failures,
    }


def _scene(
    task: str, receipt: dict[str, Any], path: Path, index: int, result: dict[str, Any]
) -> dict[str, Any]:
    directory = path.parent / f"scene_{index:03d}"
    row: dict[str, Any] = {
        "receipt_path": str(path),
        "scene_index": index,
        "request_id": result.get("request_id"),
        "failures": [],
        "primary_verified": False,
        "primary_complete": False,
        "recomputed_success": None,
    }
    try:
        trace = directory / "trace.npz"
        row["trace_sha256"] = _digest(trace)
        if result.get("trace_sha256") != row["trace_sha256"]:
            row["failures"].append(
                _issue("trace", "Trace SHA disagrees with scene result")
            )
        with np.load(trace, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        n, complete, failures = _shape_checks(task, data)
        row["failures"].extend(failures)
        row.update(
            state_count=n, action_count=len(data["actions"]), primary_complete=complete
        )
        if any(f["severity"] == "error" for f in failures):
            return row
        finite_keys = (
            "qpos",
            "qvel",
            "object_poses",
            "object_linear_velocity",
            "object_angular_velocity",
            "tcp",
            "fingers",
            "actions",
            "expert_labels",
        )
        if task == "push":
            finite_keys += ("goal_pose",)
        finite = all(bool(np.isfinite(data[key]).all()) for key in finite_keys)
        row["finite_motion"] = finite
        if not finite:
            row["failures"].append(
                _issue("trace", "Nonfinite raw native state or command")
            )
        masks = _physical(task, data)
        row["mask_mismatches"] = {}
        for key, expected in masks.items():
            stored = data.get(key)
            if (
                stored is None
                or stored.dtype != np.bool_
                or stored.shape != expected.shape
            ):
                count = int(expected.size)
            else:
                count = int(np.count_nonzero(stored != expected))
            row["mask_mismatches"][key] = count
            if count:
                row["failures"].append(
                    _issue("metric", f"{key}: {count} independent predicate mismatches")
                )
        post = masks["metric_baseline_success"][1:]
        baseline = bool(post[-1]) if len(post) else False
        if task == "stack":
            strict = masks["metric_stable_frame"][1:]
            physical_success = (
                complete and len(strict) >= _WINDOW and bool(strict[-_WINDOW:].all())
            )
        else:
            physical_success = complete and baseline
        expected_success = bool(physical_success and finite and not result.get("error"))
        dropped = bool(masks["metric_failure"][1:].any())
        row.update(
            physical_success=bool(physical_success),
            recomputed_success=expected_success,
            recomputed_baseline_success=baseline,
            dropped=dropped,
            first_reference_success_control=(
                int(np.flatnonzero(post)[0]) + 1 if post.any() else None
            ),
        )
        comparisons = {
            "success": expected_success,
            "baseline_success": baseline,
            "dropped": dropped,
            "controls": n - 1,
            "finite_motion": finite,
        }
        summary = _json(directory / "summary.json")
        for key, expected in comparisons.items():
            if result.get(key) != expected or summary.get(key) != expected:
                row["failures"].append(
                    _issue(
                        "metric",
                        f"Recorded result/summary {key} disagrees with independent value {expected}",
                    )
                )
        if result.get("error"):
            row["failures"].append(
                _issue(
                    "receipt",
                    "Native scene recorded an error: " + str(result["error"]),
                    severity="incomplete",
                )
            )
        if receipt["mode"] == "evaluate":
            if data["expert_labels"].size != 0:
                row["failures"].append(
                    _issue("control", "Autonomous evaluation contains expert labels")
                )
            source = data.get("control_source")
            if (
                source is None
                or source.shape != (len(data["actions"]),)
                or not np.all(source == "student")
            ):
                row["failures"].append(
                    _issue(
                        "control",
                        "Autonomous actions are not exclusively student controlled",
                    )
                )
        row["initial"] = _initial_audit(task, directory, result, data)
        row["failures"].extend(
            failure
            for failure in row["initial"]["failures"]
            if failure["severity"] == "error"
        )
        row["primary_verified"] = complete and not row["failures"]
    except Exception as problem:
        row["failures"].append(
            _issue("artifact", f"{type(problem).__name__}: {problem}")
        )
    return row


def _pixels(left: Path, right: Path, camera: str) -> dict[str, Any]:
    with (
        np.load(left, allow_pickle=False) as a,
        np.load(right, allow_pickle=False) as b,
    ):
        x, y = a["rgb_" + camera], b["rgb_" + camera]
        if x.shape != y.shape or x.dtype != y.dtype:
            return {
                "status": "MISMATCH",
                "shape_dtype_equal": False,
                "mae": None,
                "max": None,
                "differing_fraction": None,
            }
        difference = np.abs(x.astype(np.int16) - y.astype(np.int16))
        return {
            "status": "EXACT" if not difference.any() else "MISMATCH",
            "shape_dtype_equal": True,
            "mae": float(difference.mean()),
            "max": int(difference.max()),
            "differing_fraction": float(np.count_nonzero(difference) / difference.size),
            "differing_pixel_fraction": float(np.any(difference, axis=-1).mean()),
        }


def _pair_inputs(
    evaluations: list[dict[str, Any]], scenes: list[dict[str, Any]]
) -> dict[str, Any]:
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scenes:
        by_path[row["receipt_path"]].append(row)
    pairs, paired_paths = [], set()
    for left, right in combinations(evaluations, 2):
        if left.get("task") != right.get("task"):
            continue
        a, b = by_path[left["receipt_path"]], by_path[right["receipt_path"]]
        ai, bi = [s["request_id"] for s in a], [s["request_id"] for s in b]
        if not set(ai).intersection(bi):
            continue
        paired_paths.update((left["receipt_path"], right["receipt_path"]))
        pair: dict[str, Any] = {
            "left": left["receipt_path"],
            "right": right["receipt_path"],
            "task": left["task"],
            "status": "PASS",
            "failures": [],
            "scenes": [],
        }
        if ai != bi or not left["primary_complete"] or not right["primary_complete"]:
            pair["failures"].append("Scene order or complete scene denominator differs")
        gpu_a, gpu_b = left.get("gpu", {}).get("uuid"), right.get("gpu", {}).get("uuid")
        if not gpu_a or not gpu_b:
            pair["failures"].append("Physical GPU UUID unavailable")
        elif gpu_a != gpu_b:
            pair["failures"].append("Physical GPU differs")
        if ai == bi:
            for x, y in zip(a, b, strict=True):
                entry: dict[str, Any] = {
                    "request_id": x["request_id"],
                    "status": "PASS",
                    "failures": [],
                    "pixels": {},
                    "mismatches": [],
                }
                ix, iy = x.get("initial"), y.get("initial")
                if ix is None or iy is None:
                    entry["status"] = "NOT_AVAILABLE"
                    entry["failures"].append("Initial evidence unavailable")
                else:
                    if ix["request"] != iy["request"]:
                        entry["mismatches"].append("Frozen request declarations differ")
                    if ix["status"] == "FAIL" or iy["status"] == "FAIL":
                        entry["mismatches"].append(
                            "Initial archive failed its own SHA/trace check"
                        )
                    for key in ("qpos", "objects", "goal", "rgb"):
                        if ix["declared_digests"].get(key) != iy[
                            "declared_digests"
                        ].get(key):
                            entry["mismatches"].append(
                                "Declared " + key + " SHA differs"
                            )
                    if ix["status"] != "PASS" or iy["status"] != "PASS":
                        entry["status"] = "NOT_AVAILABLE"
                        entry["failures"].append(
                            "Original initial NPZ evidence is not fully available/verified"
                        )
                    else:
                        for camera in _CAMERAS[left["task"]]:
                            try:
                                pixel = _pixels(
                                    Path(ix["archive_path"]),
                                    Path(iy["archive_path"]),
                                    camera,
                                )
                            except Exception as problem:
                                pixel = {
                                    "status": "NOT_AVAILABLE",
                                    "error": f"{type(problem).__name__}: {problem}",
                                }
                                entry["status"] = "NOT_AVAILABLE"
                            entry["pixels"][camera] = pixel
                            if pixel["status"] == "MISMATCH":
                                entry["mismatches"].append(
                                    camera + " original RGB is not exactly equal"
                                )
                    if entry["mismatches"]:
                        entry["status"] = "BLOCKED"
                        entry["failures"].extend(entry["mismatches"])
                pair["scenes"].append(entry)
        if pair["failures"] or any(s["status"] == "BLOCKED" for s in pair["scenes"]):
            pair["status"] = "BLOCKED"
        elif any(s["status"] == "NOT_AVAILABLE" for s in pair["scenes"]):
            pair["status"] = "NOT_AVAILABLE"
        pairs.append(pair)
    for evaluation in evaluations:
        involved = [
            p for p in pairs if evaluation["receipt_path"] in (p["left"], p["right"])
        ]
        evaluation["initial_pair_verified"] = (
            all(p["status"] == "PASS" for p in involved) if involved else None
        )
    status = (
        "NOT_REQUESTED"
        if not pairs
        else (
            "BLOCKED"
            if any(p["status"] == "BLOCKED" for p in pairs)
            else (
                "NOT_AVAILABLE"
                if any(p["status"] == "NOT_AVAILABLE" for p in pairs)
                else "PASS"
            )
        )
    )
    return {
        "status": status,
        "paired_conclusions_blocked": status != "PASS" if pairs else None,
        "pairs": pairs,
        "paired_receipt_count": len(paired_paths),
        "unpaired_receipts": [
            e["receipt_path"]
            for e in evaluations
            if e["receipt_path"] not in paired_paths
        ],
        "rule": "Exact state/RGB bytes and physical GPU equality; no tolerance relaxations. Disjoint scene batches are not paired.",
    }


def verify(receipts: list[Path]) -> dict[str, Any]:
    """Audit complete or partial run artifacts without trusting saved score masks."""
    paths = [path.resolve() for path in receipts]
    if not paths:
        raise ValueError("At least one receipt is required")
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate receipt paths")
    evaluations, rows, failures = [], [], []
    for path in paths:
        evaluation: dict[str, Any] = {
            "receipt_path": str(path),
            "primary_verified": False,
            "primary_complete": False,
            "initial_archive_verified": False,
            "initial_pair_verified": None,
            "initial_failures": [],
            "failures": [],
        }
        evaluations.append(evaluation)
        try:
            payload = _json(path)
            task, mode = payload["task"], payload["mode"]
            if task not in _CAMERAS or mode not in ("expert", "evaluate"):
                raise ValueError("Unknown task/mode contract")
            results, requested = payload["results"], payload["scenes"]
            if type(requested) is not int or requested < 1:
                raise ValueError("Scene denominator must be a positive integer")
            if len({r["request_id"] for r in results}) != len(results):
                raise ValueError("Duplicate scene request identity in receipt")
            evaluation.update(
                receipt_sha256=_digest(path),
                task=task,
                mode=mode,
                gpu=payload.get("gpu", {}),
                requested_scenes=requested,
                audited_scenes=len(results),
                native_status=payload["status"],
                reported_success=payload.get("success"),
            )
            if payload["status"] != "complete" or len(results) != requested:
                evaluation["failures"].append(
                    _issue(
                        "receipt",
                        "Receipt is failed/partial or scene denominator is incomplete",
                        severity="incomplete",
                    )
                )
            if (
                payload.get("horizon") != _HORIZON
                or payload.get("stable_window") != _WINDOW
            ):
                evaluation["failures"].append(
                    _issue(
                        "receipt",
                        "Receipt horizon/window differs from the pinned protocol",
                    )
                )
            if mode == "evaluate":
                for key in (
                    "attempted_queries",
                    "valid_labels",
                    "query_purity_checks",
                    "actual_substitutions",
                ):
                    if payload.get(key) != 0:
                        evaluation["failures"].append(
                            _issue(
                                "control", f"Autonomous evaluation {key} is not zero"
                            )
                        )
                if payload.get("disturbance") != "none":
                    evaluation["failures"].append(
                        _issue(
                            "control", "Autonomous evaluation has external disturbances"
                        )
                    )
            selected = [
                _scene(task, payload, path, index, result)
                for index, result in enumerate(results)
            ]
            rows.extend(selected)
            evaluation["primary_complete"] = (
                payload["status"] == "complete"
                and len(results) == requested
                and bool(selected)
                and all(s["primary_complete"] for s in selected)
            )
            observed = sum(bool(s.get("recomputed_success")) for s in selected)
            baseline = sum(bool(s.get("recomputed_baseline_success")) for s in selected)
            evaluation.update(
                observed_successes=observed,
                observed_baseline_successes=baseline,
                recomputed_success=observed if evaluation["primary_complete"] else None,
            )
            if payload["status"] == "complete":
                if (
                    payload.get("success") != observed
                    or payload.get("baseline_success") != baseline
                ):
                    evaluation["failures"].append(
                        _issue(
                            "metric",
                            "Receipt aggregate success counts disagree with independent scene counts",
                        )
                    )
            for row in selected:
                evaluation["failures"].extend(
                    {**f, "request_id": row["request_id"]} for f in row["failures"]
                )
            evaluation["initial_archive_verified"] = bool(selected) and all(
                s.get("initial", {}).get("status") == "PASS" for s in selected
            )
            evaluation["initial_failures"] = [
                {**f, "request_id": s["request_id"]}
                for s in selected
                for f in s.get("initial", {}).get("failures", [])
            ]
            if _digest(path) != evaluation["receipt_sha256"]:
                evaluation["failures"].append(
                    _issue(
                        "receipt",
                        "Receipt changed while it was being audited",
                        severity="incomplete",
                    )
                )
            evaluation["primary_verified"] = (
                evaluation["primary_complete"] and not evaluation["failures"]
            )
        except Exception as problem:
            evaluation["failures"].append(
                _issue("artifact", f"{type(problem).__name__}: {problem}")
            )
        failures.extend(
            {**f, "receipt_path": str(path)} for f in evaluation["failures"]
        )
    pairing = _pair_inputs(evaluations, rows)
    initial_failures = [
        {**f, "receipt_path": e["receipt_path"]}
        for e in evaluations
        for f in e["initial_failures"]
    ]
    primary_status = (
        "FAIL"
        if any(f["severity"] == "error" for f in failures)
        else (
            "INCOMPLETE"
            if any(not e["primary_verified"] for e in evaluations)
            else "PASS"
        )
    )
    status = (
        "FAIL"
        if primary_status == "FAIL"
        or pairing["status"] == "BLOCKED"
        or any(f["severity"] == "error" for f in initial_failures)
        else (
            "INCOMPLETE"
            if primary_status != "PASS"
            or pairing["status"] == "NOT_AVAILABLE"
            or not all(e["initial_archive_verified"] for e in evaluations)
            else "PASS"
        )
    )
    return {
        "schema_version": 1,
        "status": status,
        "input_evaluation_index_sha256": None,
        "scope": {
            "predicates": "Pinned StackCube reference plus strict final20; original visual PushCube distance/height/fall",
            "execution": "CPU NumPy/stdlib; no simulator, GPU, torch or native evaluator imported",
            "expert_coverage_certified": False,
            "training_seed_uncertainty_assessed": False,
            "image_hash_only_is_not_raw_verification": True,
        },
        "primaryAudit": {
            "status": primary_status,
            "receipt_count": len(evaluations),
            "verified_receipts": sum(e["primary_verified"] for e in evaluations),
            "requested_scenes": sum(e.get("requested_scenes", 0) for e in evaluations),
            "audited_scenes": len(rows),
            "complete_scene_traces": sum(s["primary_complete"] for s in rows),
            "verified_scene_scores": sum(s["primary_verified"] for s in rows),
            "eligible_for_primary_reporting": bool(evaluations)
            and all(e["primary_verified"] for e in evaluations),
        },
        "evaluations": evaluations,
        "perScene": rows,
        "inputPairing": pairing,
        "failures": failures + initial_failures,
    }


def main() -> None:
    """Write a new machine-readable audit; reject output overwrites."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(
            "Output already exists; preserve prior audits and choose a new path"
        )
    result = verify(args.receipts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output.resolve()),
                "primaryAudit": result["primaryAudit"],
            }
        )
    )
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
