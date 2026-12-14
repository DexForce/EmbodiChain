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
"""Produce an auditable two-task technical report without running a policy.

Run: python -m scripts.benchmark.learning.ods_dagger.report --root RUN \
    --output-dir NEW_REPORT_DIRECTORY

``evaluation_index.json`` contains a list of entries with task, training seed,
arm, update, output (native receipt path or directory), checkpoint, normalizer
(or norm), and panel. Independent ``verification/*.json`` and ``audits/*.json``
are joined by receipt identity and task/training-seed/arm respectively. Partial,
failed or unverified evidence remains visible and cannot produce a recommendation.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["generate_report", "main"]

ARMS = ("A", "B", "C", "D", "E")
TASKS = ("push", "stack")
NAMES = {
    "A": "离线 BC",
    "B": "ODS 在线 BC",
    "C": "本地标准 DAgger",
    "D": "ODS 标准 DAgger",
    "E": "ODS 流式 DAgger",
    "COMMON": "共同 BC warm-up",
}
CI_SCOPE = "按共享场景ID整块重采样，保留每个已训练seed的策略结果；区间条件于这些固定策略，不代表训练seed不确定性。"


def _read(path: Path) -> Any:
    def invalid(token: str) -> Any:
        raise ValueError(f"Nonfinite JSON token:{token}")

    return json.loads(path.read_bytes(), parse_constant=invalid)


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def _number(value: Any) -> float | None:
    return (
        float(value)
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        else None
    )


def _bool(value: Any) -> bool | None:
    return value if type(value) is bool else None


def _issue(issues: list[dict[str, Any]], code: str, **details: Any) -> None:
    issues.append({"code": code, **details})


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys or ["status"])
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        json.dumps(value, ensure_ascii=False, allow_nan=False)
                        if isinstance(value, (dict, list, tuple))
                        else value
                    )
                    for key, value in row.items()
                }
            )


def _mean(values: list[float | int | bool]) -> float | None:
    return float(np.mean(values)) if values else None


def _percent(values: list[bool]) -> float | None:
    value = _mean(values)
    return None if value is None else 100 * value


def _panel(root: Path, task: str, supplied: Any, ids: list[str]) -> str:
    if supplied is not None:
        return str(supplied)
    for name in ("test", "development", "calibration", "confirmation_reserved"):
        path = root / "manifests" / task / f"{name}.json"
        if path.is_file():
            allowed = {row["request_id"] for row in _read(path)["requests"]}
            if ids and set(ids).issubset(allowed):
                return name
    return "unknown"


def _push_height(receipt: Path, index: int, row: dict[str, Any]) -> float | None:
    for name in ("final_cube_height", "final_height"):
        value = _number(row.get(name))
        if value is not None:
            return value
    trace = receipt.parent / f"scene_{index:03d}" / "trace.npz"
    if not trace.is_file():
        return None
    try:
        with np.load(trace, allow_pickle=False) as arrays:
            if "metric_cube_height" in arrays:
                return _number(float(np.asarray(arrays["metric_cube_height"])[-1]))
            if "object_poses" in arrays:
                return _number(float(arrays["object_poses"][-1, 0, 2, 3]))
    except (OSError, ValueError, KeyError, IndexError):
        return None
    return None


def _evaluations(
    root: Path, issues: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    index = root / "evaluation_index.json"
    if not index.is_file():
        _issue(issues, "evaluation_index_missing", path=str(index))
        return [], [], None
    entries = _read(index)
    if not isinstance(entries, list):
        raise ValueError("evaluation_index.json must be a list of evaluation entries")
    batches, episodes = [], []
    seen_receipts: set[str] = set()
    artifact_hashes: dict[str, str] = {}
    for ordinal, entry in enumerate(entries):
        try:
            task, seed, arm, update = (
                entry["task"],
                entry["seed"],
                entry["arm"],
                entry["update"],
            )
            arm = "COMMON" if arm in ("common", "bootstrap", "COMMON") else arm
            if (
                task not in TASKS
                or arm not in (*ARMS, "COMMON")
                or type(seed) is not int
                or type(update) is not int
            ):
                raise ValueError("Invalid task/training-seed/arm/update")
            receipt = _path(root, entry["output"])
            if receipt.is_dir() or receipt.suffix != ".json":
                receipt = receipt / "receipt.json"
            identity = str(receipt)
            if identity in seen_receipts:
                raise ValueError("Duplicate receipt in evaluation index")
            seen_receipts.add(identity)
            batch = dict(
                task=task,
                seed=seed,
                arm=arm,
                update=update,
                receipt_path=identity,
                checkpoint=entry.get("checkpoint"),
                normalizer=entry.get("normalizer", entry.get("norm")),
                index_ordinal=ordinal,
                eligible=False,
                errors=[],
            )
            batches.append(batch)
            if not receipt.is_file():
                batch.update(
                    status="MISSING",
                    panel=str(entry.get("panel", entry.get("split", "unknown"))),
                )
                batch["errors"].append("receipt_missing")
                continue
            payload = _read(receipt)
            rows = payload.get("results", [])
            ids = [row.get("request_id") for row in rows]
            panel = _panel(root, task, entry.get("panel", entry.get("split")), ids)
            batch.update(
                status=payload.get("status", "unknown"),
                panel=panel,
                receipt_sha256=_sha(receipt),
                evaluation_initialization_seed=payload.get("seed"),
                gpu=payload.get("gpu"),
                mode=payload.get("mode"),
                attempted_queries=payload.get("attempted_queries"),
                valid_labels=payload.get("valid_labels"),
                checkpoint_sha256=payload.get("checkpoint_sha256"),
                normalizer_sha256=payload.get("normalizer_sha256"),
                requested_scenes=payload.get("scenes"),
                observed_scenes=len(rows),
                request_ids=ids,
            )
            if payload.get("status") != "complete":
                batch["errors"].append("native_receipt_not_complete")
            if (
                payload.get("mode") != "evaluate"
                or payload.get("attempted_queries") != 0
                or payload.get("valid_labels") != 0
            ):
                batch["errors"].append("evaluation_not_proven_student_only")
            if payload.get("task") != task:
                batch["errors"].append("task_mismatch")
            if len(ids) != len(set(ids)) or any(
                not isinstance(key, str) or not key for key in ids
            ):
                batch["errors"].append("duplicate_or_missing_scene_id")
            for declared_key, digest_key in (
                ("checkpoint", "checkpoint_sha256"),
                ("normalizer", "normalizer_sha256"),
            ):
                declared = batch.get(declared_key)
                if declared:
                    artifact = _path(root, declared)
                    if artifact.is_file():
                        if str(artifact) not in artifact_hashes:
                            artifact_hashes[str(artifact)] = _sha(artifact)
                        if artifact_hashes[str(artifact)] != payload.get(digest_key):
                            batch["errors"].append(declared_key + "_content_mismatch")
            if len(rows) != payload.get("scenes"):
                batch["errors"].append("native_scene_budget_mismatch")
            for row_index, row in enumerate(rows):
                errors = []
                if (
                    row.get("controls") != 300
                    or row.get("error")
                    or _bool(row.get("success")) is None
                    or row.get("finite_motion") is not True
                ):
                    errors.append("incomplete_or_invalid_physical_episode")
                episode = dict(
                    task=task,
                    seed=seed,
                    arm=arm,
                    update=update,
                    panel=panel,
                    request_id=row.get("request_id"),
                    receipt_path=identity,
                    scene_index=row_index,
                    success=_bool(row.get("success")),
                    baseline_success=_bool(row.get("baseline_success")),
                    pickup=_bool(row.get("pickup")) if task == "stack" else None,
                    place=_bool(row.get("place")) if task == "stack" else None,
                    release=_bool(row.get("release")) if task == "stack" else None,
                    stable=_bool(row.get("success")) if task == "stack" else None,
                    dropped=_bool(row.get("dropped")),
                    final_distance=(
                        _number(row.get("final_distance")) if task == "push" else None
                    ),
                    final_cube_height=(
                        _push_height(receipt, row_index, row)
                        if task == "push"
                        else None
                    ),
                    time_to_success_control=(
                        row.get("time_to_success_control") if task == "push" else None
                    ),
                    controls=row.get("controls"),
                    error=row.get("error"),
                    failure_category=row.get("failure_category"),
                    initial_digests=row.get("initial_digests"),
                    valid=not errors,
                )
                if errors:
                    batch["errors"].extend(errors)
                episodes.append(episode)
            batch["eligible"] = not batch["errors"]
        except (KeyError, TypeError, ValueError, OSError, AttributeError) as error:
            _issue(
                issues,
                "evaluation_entry_error",
                index_ordinal=ordinal,
                error=f"{type(error).__name__}: {error}",
                entry=entry,
            )
    return batches, episodes, _sha(index)


def _verification(
    root: Path,
    batches: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    directory: Path | None = None,
) -> list[dict[str, Any]]:
    documents, joined = [], defaultdict(list)
    peers: dict[str, set[str]] = defaultdict(set)
    current = {batch["receipt_path"]: batch.get("receipt_sha256") for batch in batches}
    for path in sorted((directory or root / "verification").glob("*.json")):
        try:
            payload = _read(path)
            documents.append(
                dict(
                    path=str(path),
                    sha256=_sha(path),
                    status=payload.get("status"),
                    primaryAudit=payload.get("primaryAudit"),
                    inputPairing=payload.get("inputPairing"),
                )
            )
            audit_identities = {
                str(_path(root, row["receipt_path"])): row.get("receipt_sha256")
                for row in payload.get("evaluations", [])
                if "receipt_path" in row
            }
            for pair in payload.get("inputPairing", {}).get("pairs", []):
                left, right = str(_path(root, pair["left"])), str(
                    _path(root, pair["right"])
                )
                if pair.get("status") == "PASS" and all(
                    current.get(key) is not None
                    and current[key] == audit_identities.get(key)
                    for key in (left, right)
                ):
                    peers[left].add(right)
                    peers[right].add(left)
            for evaluation in payload.get("evaluations", []):
                if "receipt_path" in evaluation:
                    joined[str(_path(root, evaluation["receipt_path"]))].append(
                        evaluation
                    )
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
            _issue(
                issues, "verification_document_error", path=str(path), error=str(error)
            )
    for batch in batches:
        records = [
            record
            for record in joined[batch["receipt_path"]]
            if record.get("receipt_sha256") == batch.get("receipt_sha256")
        ]
        primary = any(
            record.get("primary_verified") is True
            and record.get("primary_complete") is True
            for record in records
        )
        pairing = any(
            record.get("initial_archive_verified") is True
            and record.get("initial_pair_verified") is True
            for record in records
        )
        # A contradictory independent audit must remain visible rather than picking PASS.
        contradictory = any(
            record.get("primary_verified") is False
            or record.get("primary_complete") is False
            or record.get("initial_pair_verified") is False
            or record.get("failures")
            for record in records
        )
        batch["verified_pair_receipts"] = sorted(peers[batch["receipt_path"]])
        batch.update(
            independent_primary_verified=primary and not contradictory,
            independent_pair_verified=pairing and not contradictory,
            verification_status=(
                "FAIL"
                if contradictory
                else "PASS" if primary and pairing else "PENDING"
            ),
        )
    return documents


def _audits(
    root: Path, issues: list[dict[str, Any]], directory: Path | None = None
) -> list[dict[str, Any]]:
    results = []
    for path in sorted((directory or root / "audits").glob("*.json")):
        try:
            data = _read(path)
            if data.get("kind") != "ods-dagger-data-sampling-audit-v1":
                continue
            results.append(dict(path=str(path), sha256=_sha(path), **data))
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
            _issue(issues, "sampling_audit_error", path=str(path), error=str(error))
    return results


def _diagnostics(
    root: Path, issues: list[dict[str, Any]], directory: Path | None = None
) -> list[dict[str, Any]]:
    documents = []
    for path in sorted((directory or root / "diagnostics").rglob("*.json")):
        if path.name not in ("diagnostic.json", "first_release_boundary.json"):
            continue
        try:
            data = _read(path)
            if data.get("kind") not in (
                "bootstrap-conditional-gripper-fit-diagnostic-v1",
                "bootstrap-first-release-boundary-fit-v1",
            ):
                continue
            documents.append(
                dict(
                    path=str(path),
                    sha256=_sha(path),
                    role="training-conditional diagnostic appendix; excluded from learned-policy success",
                    **data,
                )
            )
        except (OSError, ValueError, TypeError, AttributeError) as error:
            _issue(
                issues, "diagnostic_document_error", path=str(path), error=str(error)
            )
    return documents


def _argument(command: list[str], name: str) -> str | None:
    try:
        return command[command.index(name) + 1]
    except (ValueError, IndexError):
        return None


def _resource_owner(
    root: Path,
    directory: Path,
    safe: dict[str, Any],
    by_output: dict[str, dict[str, Any]],
    formal_seeds: list[int],
) -> dict[str, Any]:
    """Resolve outer-job ownership without treating the fixed evaluation seed as training."""
    command = safe.get("command", [])
    task, raw_seed, arm = (
        _argument(command, key) for key in ("--task", "--seed", "--arm")
    )
    try:
        seed = int(raw_seed) if raw_seed is not None else None
    except ValueError:
        seed = None
    kind, update, match, resolution = "other", None, None, "command"
    isolated = any(str(arg).endswith("ods_dagger.isolated_eval") for arg in command)
    native = any(str(arg).endswith("ods_dagger._native") for arg in command)
    if any(str(arg).endswith("ods_dagger._train") for arg in command):
        kind = "training_and_collection" if arm else "common_bootstrap_warmup"
    elif native or isolated:
        mode = _argument(command, "--mode") or ("evaluate" if isolated else None)
        kind = "autonomous_evaluation" if mode == "evaluate" else "expert_qualification"
        output = _argument(command, "--output")
        output_path = _path(root, output) if output else None
        output_directory = (
            output_path.parent
            if output_path is not None and output_path.name == "receipt.json"
            else output_path
        )
        match = (
            by_output.get(str(output_directory))
            if output_directory is not None
            else None
        )
        # Initialization seed615601 is never a learning seed, including failed
        # formal evaluations which exited before evaluation_index publication.
        seed = None
        if match is not None:
            task, seed, arm, update = (
                match[key] for key in ("task", "seed", "arm", "update")
            )
            resolution = "evaluation_index_output"
        else:
            label = re.fullmatch(
                r"eval-(test|development|calibration)-(push|stack)-(\d+)-(\d+)-(A|B|C|D|E|COMMON)",
                directory.name,
            )
            if label and (task is None or task == label.group(2)):
                task, seed, update, arm = (
                    label.group(2),
                    int(label.group(3)),
                    int(label.group(4)),
                    label.group(5),
                )
                resolution = "canonical_study_job_label"
            else:
                resolution = "unknown_evaluation_training_owner"
    if kind == "other" and seed == 615601:
        seed, resolution = None, "unknown_module_fixed_evaluation_seed"
    parts = directory.relative_to(root).parts[:-1]
    command_root = _argument(command, "--root")
    source_receipt = root / "source_receipt.json"
    current_source = _sha(source_receipt) if source_receipt.is_file() else None
    recorded_source = safe.get("source_receipt_sha256")
    known_earlier_scope = (
        any(
            part.startswith(("preflight", "pilot", "development", "qualification"))
            for part in parts
        )
        or (command_root is not None and _path(root, command_root) != root)
        or (
            recorded_source is not None
            and current_source is not None
            and recorded_source != current_source
        )
    )
    if (
        known_earlier_scope
        or kind == "expert_qualification"
        or (seed is not None and seed not in formal_seeds)
    ):
        scope = "development_or_pilot"
    elif seed in formal_seeds:
        scope = "primary"
    else:
        scope = "primary_unknown_owner"
    return dict(
        task=task,
        seed=seed,
        arm=arm,
        update=update,
        kind=kind,
        scope=scope,
        owner_resolution=resolution,
        evaluation_initialization_seed=raw_seed if native or isolated else None,
        evaluation_receipt_path=(
            match["receipt_path"]
            if match is not None and kind == "autonomous_evaluation"
            else None
        ),
        source_receipt_sha256=recorded_source,
    )


def _resources(
    root: Path,
    batches: list[dict[str, Any]],
    formal_seeds: list[int],
    issues: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows, allocations, known_exit_dirs = [], {}, set()
    by_output = {str(Path(batch["receipt_path"]).parent): batch for batch in batches}
    for receipt in sorted(root.rglob("worker_exit.json")):
        if "src" in receipt.relative_to(root).parts:
            continue
        if "children" in receipt.relative_to(root).parts:
            _issue(
                issues,
                "isolated_child_wall_not_charged",
                path=str(receipt),
                blocking=False,
            )
            continue
        known_exit_dirs.add(str(receipt.parent))
        owner: dict[str, Any] = {}
        try:
            safe_path = receipt.parent / "safe_start.json"
            safe = _read(safe_path) if safe_path.is_file() else {}
            owner = _resource_owner(root, receipt.parent, safe, by_output, formal_seeds)
            data = _read(receipt)
            start, end = _number(data.get("start")), _number(data.get("end"))
            if (
                start is None
                or end is None
                or end < start
                or not isinstance(data.get("uuid"), str)
            ):
                raise ValueError("Missing actual GPU reservation wall-time identity")
            allocation = (data["uuid"], start, end)
            if allocation in allocations:
                if allocations[allocation] != _sha(receipt):
                    _issue(
                        issues,
                        "conflicting_resource_receipts",
                        path=str(receipt),
                        allocation=allocation,
                        scope=owner.get("scope", "unknown"),
                        blocking=owner.get("scope") != "development_or_pilot",
                    )
                _issue(
                    issues,
                    "resource_receipt_duplicate_collapsed",
                    path=str(receipt),
                    allocation=allocation,
                )
                continue
            allocations[allocation] = _sha(receipt)
            if owner["scope"] == "primary_unknown_owner":
                _issue(
                    issues,
                    "formal_resource_owner_unknown",
                    path=str(receipt),
                    **owner,
                    blocking=True,
                )
            failed = (
                data.get("worker_exit_code", data.get("exit_code")) != 0
                or bool(data.get("error"))
                or bool(data.get("cleanup_error"))
                or (receipt.parent / "failure.json").is_file()
            )
            rows.append(
                dict(
                    **owner,
                    failed=failed,
                    gpu_index=data.get("index"),
                    gpu_uuid=data["uuid"],
                    reserved_gpu_hours=(
                        _number(data.get("gpu_hours"))
                        if _number(data.get("gpu_hours")) is not None
                        else (end - start) / 3600
                    ),
                    reservation_time_source=(
                        "recorded_monotonic_gpu_hours"
                        if _number(data.get("gpu_hours")) is not None
                        else "wall_end_minus_start"
                    ),
                    start=start,
                    end=end,
                    peak_process_tree_rss_bytes=data.get("peak_process_tree_rss_bytes"),
                    peak_device_memory_mib=data.get("peak_device_memory_mib"),
                    receipt_path=str(receipt),
                    receipt_sha256=_sha(receipt),
                    error=data.get("error"),
                    cleanup_error=data.get("cleanup_error"),
                )
            )
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
            if not owner:
                owner = _resource_owner(
                    root, receipt.parent, {}, by_output, formal_seeds
                )
            _issue(
                issues,
                "resource_receipt_error",
                path=str(receipt),
                error=str(error),
                scope=owner.get("scope", "unknown"),
                blocking=owner.get("scope") != "development_or_pilot",
            )
    # A job that never reached worker_exit is not silently absent from failure accounting.
    accounted = known_exit_dirs
    for safe in sorted(root.rglob("safe_start.json")):
        if (
            "src" in safe.relative_to(root).parts
            or "children" in safe.relative_to(root).parts
            or str(safe.parent) in accounted
        ):
            continue
        try:
            owner = _resource_owner(
                root, safe.parent, _read(safe), by_output, formal_seeds
            )
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            owner = {
                "scope": (
                    "development_or_pilot"
                    if any(
                        part.startswith("preflight")
                        for part in safe.relative_to(root).parts[:-2]
                    )
                    else "primary_unknown_owner"
                )
            }
        _issue(
            issues,
            "worker_exit_pending_or_missing",
            path=str(safe.parent),
            **owner,
            unmeasured_reserved_gpu_hours=True,
            blocking=owner["scope"] != "development_or_pilot",
        )
    return rows


def _split_audit(root: Path, issues: list[dict[str, Any]]) -> dict[str, Any]:
    receipt = root / "manifests" / "receipt.json"
    if not receipt.is_file():
        _issue(issues, "frozen_split_receipt_missing", path=str(receipt))
        return {"status": "PENDING"}
    result: dict[str, Any] = {
        "status": "PASS",
        "receipt_sha256": _sha(receipt),
        "tasks": {},
    }
    try:
        seal = _read(receipt)
        for task in TASKS:
            seen: set[str] = set()
            panels = {}
            for name in (
                "calibration",
                "development",
                "test",
                "confirmation_reserved",
                "train",
            ):
                path = root / "manifests" / task / f"{name}.json"
                expected = seal["tasks"][task][name]
                if _sha(path) != expected["sha256"]:
                    raise ValueError(f"Frozen manifest content changed:{task}/{name}")
                rows = _read(path)["requests"]
                ids = [row["request_id"] for row in rows]
                if (
                    len(rows) != expected["count"]
                    or len(ids) != len(set(ids))
                    or seen.intersection(ids)
                ):
                    raise ValueError(
                        f"Frozen manifest count/scene disjointness failed:{task}/{name}"
                    )
                seen.update(ids)
                panels[name] = {"count": len(rows), "sha256": expected["sha256"]}
            result["tasks"][task] = panels
    except (OSError, ValueError, TypeError, KeyError) as error:
        result.update(status="FAIL", error=str(error))
        _issue(issues, "frozen_split_audit_failed", error=str(error))
    return result


def _rate(rows: list[dict[str, Any]], field: str) -> tuple[float | None, int]:
    values = [row[field] for row in rows if type(row.get(field)) is bool]
    return _percent(values), len(values)


def _seed_results(
    root: Path,
    protocol: dict[str, Any],
    batches: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    audits: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    seeds = protocol.get("formal_primary_seeds", [615202, 615203, 615204])
    updates = protocol.get("formal_primary_test_updates", [24000])
    count = int(protocol.get("formal_primary_test_scenes", 100))
    results = []
    for task, seed, arm, update in itertools.product(TASKS, seeds, ARMS, updates):
        records = [
            row
            for row in episodes
            if (row["task"], row["seed"], row["arm"], row["update"], row["panel"])
            == (task, seed, arm, update, "test")
        ]
        sources = [
            batch
            for batch in batches
            if (
                batch["task"],
                batch["seed"],
                batch["arm"],
                batch["update"],
                batch.get("panel"),
            )
            == (task, seed, arm, update, "test")
        ]
        ids = [row["request_id"] for row in records]
        problems = []
        if len(records) != count or len(set(ids)) != count:
            problems.append("missing_or_duplicate_test_scenes")
        expected = root / "manifests" / task / "test.json"
        if not expected.is_file():
            problems.append("frozen_test_manifest_missing")
        elif set(ids) != {row["request_id"] for row in _read(expected)["requests"]}:
            problems.append("test_scene_ids_differ_from_frozen_panel")
        if not sources or any(not batch["eligible"] for batch in sources):
            problems.append("native_evaluation_incomplete_or_invalid")
        if not sources or any(
            batch["verification_status"] != "PASS" for batch in sources
        ):
            problems.append(
                "independent_primary_or_pair_verification_pending_or_failed"
            )
        for batch in sources:
            for other_arm in ARMS:
                if other_arm == arm:
                    continue
                peers = [
                    other
                    for other in batches
                    if (
                        other["task"],
                        other["seed"],
                        other["arm"],
                        other["update"],
                        other.get("panel"),
                    )
                    == (task, seed, other_arm, update, "test")
                    and other.get("request_ids") == batch.get("request_ids")
                ]
                if not any(
                    other["receipt_path"] in batch["verified_pair_receipts"]
                    for other in peers
                ):
                    problems.append("cross_method_initial_pair_verification_missing")
                    break
        if task == "stack" and any(
            any(
                type(row.get(field)) is not bool
                for field in ("pickup", "place", "release", "stable", "dropped")
            )
            for row in records
        ):
            problems.append("stage_measurements_missing")
        if task == "push" and any(
            row.get("final_distance") is None
            or row.get("final_cube_height") is None
            or type(row.get("dropped")) is not bool
            for row in records
        ):
            problems.append("push_physical_measurements_missing")
        for field in ("checkpoint_sha256", "normalizer_sha256"):
            identities = {batch.get(field) for batch in sources}
            if len(identities) != 1 or None in identities:
                problems.append(field + "_inconsistent_or_unknown")
        matching_audits = [
            item
            for item in audits
            if (item.get("task"), item.get("seed"), item.get("arm"))
            == (task, seed, arm)
        ]
        if not matching_audits:
            audit_status = "PENDING"
        elif any(
            item.get("provenance", {}).get("protocol", {}).get("sha256")
            != _sha(root / "protocol.json")
            or item.get("provenance", {}).get("normalizer", {}).get("sha256")
            not in {batch.get("normalizer_sha256") for batch in sources}
            or item.get("status") != "complete"
            or item.get("protocol_budget_met") is not True
            or item.get("successful_updates") != protocol.get("total_updates", 24000)
            for item in matching_audits
        ):
            audit_status = "FAIL_OR_PARTIAL"
        else:
            audit_status = "PASS"
        if audit_status != "PASS":
            problems.append("training_sampling_audit_" + audit_status.lower())
        success, known = _rate(records, "success")
        result = dict(
            task=task,
            seed=seed,
            arm=arm,
            method=NAMES[arm],
            update=update,
            panel="test",
            expected_scenes=count,
            observed_scenes=len(records),
            known_success_scenes=known,
            successes=sum(row["success"] is True for row in records),
            success_percent=success,
            complete=not problems,
            problems=problems,
            sampling_audit_status=audit_status,
        )
        for field in (
            "baseline_success",
            "pickup",
            "place",
            "release",
            "stable",
            "dropped",
        ):
            result[field + "_percent"], result[field + "_known"] = _rate(records, field)
            result[field + "_count"] = sum(row.get(field) is True for row in records)
        if task == "stack":
            for prerequisite, next_stage in (
                ("pickup", "place"),
                ("place", "release"),
                ("release", "stable"),
            ):
                eligible = [
                    row
                    for row in records
                    if row.get(prerequisite) is True
                    and type(row.get(next_stage)) is bool
                ]
                result[next_stage + "_given_" + prerequisite + "_percent"] = _percent(
                    [row[next_stage] for row in eligible]
                )
                result[next_stage + "_given_" + prerequisite + "_denominator"] = len(
                    eligible
                )
                result[next_stage + "_given_" + prerequisite + "_count"] = sum(
                    row[next_stage] for row in eligible
                )
        else:
            for field in (
                "final_distance",
                "final_cube_height",
                "time_to_success_control",
            ):
                values = [
                    row[field] for row in records if _number(row.get(field)) is not None
                ]
                result[field + "_mean"], result[field + "_known"] = _mean(values), len(
                    values
                )
            heights = [
                row["final_cube_height"]
                for row in records
                if row.get("final_cube_height") is not None
            ]
            result["final_height_in_range_percent"] = _percent(
                [0 <= height <= 0.08 for height in heights]
            )
        results.append(result)
    return results


def _interval(values: np.ndarray, repeats: int, seed: int) -> list[float]:
    generator = np.random.default_rng(seed)
    # One index is one shared scene across every fixed training seed.
    per_scene = values.mean(0)
    indices = generator.integers(0, len(per_scene), (repeats, len(per_scene)))
    distribution = per_scene[indices].mean(1) * 100
    return [float(value) for value in np.percentile(distribution, [2.5, 97.5])]


def _statistics(
    protocol: dict[str, Any],
    seed_rows: list[dict[str, Any]],
    episodes: list[dict[str, Any]],
    repeats: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    overall, paired = [], []
    seeds = protocol.get("formal_primary_seeds", [615202, 615203, 615204])
    final = int(protocol.get("total_updates", 24000))
    primary = {
        (row["task"], row["seed"], row["arm"]): row
        for row in seed_rows
        if row["update"] == final
    }
    lookups: dict[tuple[str, int, str], dict[str, bool]] = {}
    for task, seed, arm in itertools.product(TASKS, seeds, ARMS):
        lookups[(task, seed, arm)] = {
            row["request_id"]: row["success"]
            for row in episodes
            if (row["task"], row["seed"], row["arm"], row["update"], row["panel"])
            == (task, seed, arm, final, "test")
            and type(row["success"]) is bool
        }
    for task, arm in itertools.product(TASKS, ARMS):
        rows = [
            primary[(task, seed, arm)] for seed in seeds if (task, seed, arm) in primary
        ]
        values = [
            row["success_percent"] for row in rows if row["success_percent"] is not None
        ]
        complete = len(rows) == len(seeds) and all(row["complete"] for row in rows)
        record = dict(
            task=task,
            arm=arm,
            method=NAMES[arm],
            update=final,
            required_training_seeds=len(seeds),
            observed_training_seeds=len(values),
            complete_training_seeds=sum(row["complete"] for row in rows),
            complete=complete,
            mean_success_percent=_mean(values),
            minimum_seed_percent=min(values) if values else None,
            maximum_seed_percent=max(values) if values else None,
            seed_spread_pp=max(values) - min(values) if values else None,
            conditional_scene_CI95_percent=None,
        )
        if complete:
            identities = set(lookups[(task, seeds[0], arm)])
            if all(set(lookups[(task, seed, arm)]) == identities for seed in seeds):
                ordered = sorted(identities)
                matrix = np.asarray(
                    [
                        [lookups[(task, seed, arm)][scene] for scene in ordered]
                        for seed in seeds
                    ],
                    dtype=float,
                )
                record["conditional_scene_CI95_percent"] = _interval(
                    matrix, repeats, 615901
                )
        for field in (
            "baseline_success_percent",
            "pickup_percent",
            "place_percent",
            "release_percent",
            "stable_percent",
            "dropped_percent",
            "place_given_pickup_percent",
            "release_given_place_percent",
            "stable_given_release_percent",
            "final_distance_mean",
            "final_cube_height_mean",
            "final_height_in_range_percent",
            "time_to_success_control_mean",
        ):
            known = [row[field] for row in rows if row.get(field) is not None]
            record[field] = _mean(known)
        overall.append(record)
    for task, (left, right) in itertools.product(
        TASKS, itertools.combinations(ARMS, 2)
    ):
        record = dict(
            task=task,
            comparison=f"{right}-{left}",
            baseline_arm=left,
            compared_arm=right,
            update=final,
            status="PENDING",
            gain_pp=None,
            per_seed_gains_pp=None,
            conditional_scene_CI95_pp=None,
            interval_scope=CI_SCOPE,
        )
        if all(
            primary.get((task, seed, arm), {}).get("complete")
            for seed, arm in itertools.product(seeds, (left, right))
        ):
            identities = set(lookups[(task, seeds[0], left)])
            if all(
                set(lookups[(task, seed, arm)]) == identities
                for seed, arm in itertools.product(seeds, (left, right))
            ):
                ordered = sorted(identities)
                differences = np.asarray(
                    [
                        [
                            float(lookups[(task, seed, right)][scene])
                            - float(lookups[(task, seed, left)][scene])
                            for scene in ordered
                        ]
                        for seed in seeds
                    ]
                )
                record.update(
                    status="VERIFIED_CONDITIONAL",
                    gain_pp=float(differences.mean() * 100),
                    per_seed_gains_pp={
                        str(seed): float(value)
                        for seed, value in zip(
                            seeds, differences.mean(1) * 100, strict=True
                        )
                    },
                    conditional_scene_CI95_pp=_interval(differences, repeats, 615902),
                )
        paired.append(record)
    return overall, paired


def _resource_summary(
    resources: list[dict[str, Any]], issues: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in resources:
        category = row["arm"] or (
            "COMMON" if row["kind"] == "common_bootstrap_warmup" else row["kind"]
        )
        groups[(row["scope"], row["task"], category)].append(row)
    output = []
    for (scope, task, category), rows in sorted(
        groups.items(), key=lambda item: str(item[0])
    ):
        output.append(
            dict(
                scope=scope,
                task=task,
                arm_or_phase=category,
                jobs=len(rows),
                failed_jobs=sum(row["failed"] for row in rows),
                reserved_gpu_hours=sum(row["reserved_gpu_hours"] for row in rows),
                training_collection_gpu_hours=sum(
                    row["reserved_gpu_hours"]
                    for row in rows
                    if row["kind"] == "training_and_collection"
                ),
                bootstrap_warmup_gpu_hours=sum(
                    row["reserved_gpu_hours"]
                    for row in rows
                    if row["kind"] == "common_bootstrap_warmup"
                ),
                evaluation_gpu_hours=sum(
                    row["reserved_gpu_hours"]
                    for row in rows
                    if row["kind"] == "autonomous_evaluation"
                ),
                peak_process_tree_rss_bytes=max(
                    (
                        row["peak_process_tree_rss_bytes"]
                        for row in rows
                        if row["peak_process_tree_rss_bytes"] is not None
                    ),
                    default=None,
                ),
                peak_device_memory_mib=max(
                    (
                        row["peak_device_memory_mib"]
                        for row in rows
                        if row["peak_device_memory_mib"] is not None
                    ),
                    default=None,
                ),
            )
        )
    unknown: dict[str, int] = defaultdict(int)
    for issue in issues:
        if issue["code"] in (
            "resource_receipt_error",
            "worker_exit_pending_or_missing",
        ):
            unknown[issue.get("scope", "unknown")] += 1
    for scope, count in sorted(unknown.items()):
        output.append(
            dict(
                scope=scope,
                task=None,
                arm_or_phase="缺失/损坏终态收据，成本未知",
                jobs=count,
                failed_jobs=None,
                reserved_gpu_hours=None,
                training_collection_gpu_hours=None,
                bootstrap_warmup_gpu_hours=None,
                evaluation_gpu_hours=None,
                peak_process_tree_rss_bytes=None,
                peak_device_memory_mib=None,
            )
        )
    return output


def _status(
    protocol: dict[str, Any],
    seed_rows: list[dict[str, Any]],
    resources: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    batches: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    blockers = []
    seeds = protocol.get("formal_primary_seeds", [615202, 615203, 615204])
    if (
        len(seeds) != 3
        or len(set(seeds)) != 3
        or protocol.get("total_updates") != 24000
        or protocol.get("formal_primary_test_scenes", 100) != 100
    ):
        blockers.append(
            "当前report主合同为3个独立训练seed、24k更新、100共享test场景；协议不匹配"
        )
    if protocol.get("validation_fixture") is True:
        blockers.append("合成工具验证fixture，非实验结果，不生成研究推荐")
    if not all(row["complete"] for row in seed_rows):
        blockers.append("主矩阵存在缺失、失败、未独立验证或未完成采样审计的运行")
    formal = [row for row in resources if row["scope"].startswith("primary")]
    for task, seed, arm in itertools.product(
        TASKS, protocol.get("formal_primary_seeds", [615202, 615203, 615204]), ARMS
    ):
        if not any(
            (row["task"], row["seed"], row["arm"], row["kind"])
            == (task, seed, arm, "training_and_collection")
            and not row["failed"]
            for row in formal
        ):
            blockers.append(f"缺少完整训练资源收据:{task}/{seed}/{arm}")
    for task, seed in itertools.product(
        TASKS, protocol.get("formal_primary_seeds", [615202, 615203, 615204])
    ):
        if not any(
            (row["task"], row["seed"], row["kind"])
            == (task, seed, "common_bootstrap_warmup")
            and not row["failed"]
            for row in formal
        ):
            blockers.append(f"缺少共同bootstrap/warmup资源收据:{task}/{seed}")
    for batch in batches:
        if (
            batch["seed"]
            in protocol.get("formal_primary_seeds", [615202, 615203, 615204])
            and batch.get("panel") == "test"
            and not any(
                row.get("evaluation_receipt_path") == batch["receipt_path"]
                and not row["failed"]
                for row in formal
            )
        ):
            blockers.append("缺少评估资源收据:" + batch["receipt_path"])
    if any(row["failed"] for row in formal):
        blockers.append("正式运行仍包含失败资源记录，不能用后续成功静默替换")
    if any(
        issue["code"] != "resource_receipt_duplicate_collapsed"
        and issue.get("blocking", True)
        for issue in issues
    ):
        blockers.append("输入/资源审计仍有未解决缺口，详见issues与failures.csv")
    return ("INCOMPLETE" if blockers else "COMPLETE"), blockers


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    def cell(value: Any) -> str:
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "|" + "|".join("---" for _ in headers) + "|",
            *["| " + " | ".join(cell(value) for value in row) + " |" for row in rows],
        ]
    )


def _recommendation(
    status: str, overall: list[dict[str, Any]]
) -> dict[str, Any] | None:
    if status != "COMPLETE":
        return None
    result = {}
    for task in TASKS:
        rows = [row for row in overall if row["task"] == task and row["complete"]]
        best = max(row["mean_success_percent"] for row in rows)
        result[task] = dict(
            best_observed_arms=[
                row["arm"] for row in rows if row["mean_success_percent"] == best
            ],
            mean_success_percent=best,
        )
    return dict(
        kind="descriptive_observed_quality",
        per_task=result,
        qualification="仅描述冻结主比较中的观测最优；结合逐seed差异和资源成本决策，不声称种子总体显著优越或任意状态专家可靠。",
    )


def _supplement(
    episodes: list[dict[str, Any]], seeds: list[int], final: int
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in episodes:
        if (
            row["seed"] in seeds
            and row["arm"] in ARMS
            and row["panel"] == "test"
            and row["update"] == final
        ):
            continue
        groups[
            (row["task"], row["seed"], row["arm"], row["update"], row["panel"])
        ].append(row)
    return [
        dict(
            task=key[0],
            seed=key[1],
            arm=key[2],
            update=key[3],
            panel=key[4],
            observed_scenes=len(rows),
            success_percent=_percent(
                [row["success"] for row in rows if type(row["success"]) is bool]
            ),
            note="附录：不进入主矩阵/晋级/主结果推荐",
        )
        for key, rows in sorted(groups.items(), key=lambda item: str(item[0]))
    ]


def _plots(output: Path, results: dict[str, Any]) -> tuple[list[str], str | None]:
    known = [
        row for row in results["overall"] if row["mean_success_percent"] is not None
    ]
    if not known:
        return [], "尚无主比较数值；未生成空图或填充零值。"
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return [], "Matplotlib不可用；保留CSV和Markdown，不替代生成数值。"
    figures = []
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, task in zip(axes, TASKS, strict=True):
        for row in known:
            if row["task"] != task:
                continue
            position = ARMS.index(row["arm"])
            axis.bar(
                position,
                row["mean_success_percent"],
                width=0.65,
                color="steelblue",
                alpha=0.65,
            )
            for seed_row in results["per_seed"]:
                if (seed_row["task"], seed_row["arm"], seed_row["update"]) == (
                    task,
                    row["arm"],
                    row["update"],
                ) and seed_row["success_percent"] is not None:
                    axis.scatter(
                        position,
                        seed_row["success_percent"],
                        color="black",
                        s=20,
                        zorder=3,
                    )
        axis.set_xticks(range(len(ARMS)), ARMS)
        axis.set_title(task + " / " + results["status"])
        axis.set_ylim(0, 105)
        axis.set_xlabel("Method")
    axes[0].set_ylabel("Observed success (%)")
    figure.tight_layout()
    for suffix in ("png", "svg"):
        path = output / f"primary_success.{suffix}"
        figure.savefig(path, dpi=180)
        figures.append(str(path))
    plt.close(figure)
    return (
        figures,
        "柱为观测均值，黑点为独立训练seed；不完整/未验证结果以INCOMPLETE标记，不据此推荐。",
    )


def _markdown(results: dict[str, Any]) -> str:
    protocol = results["protocol"]
    lines = [
        "# GPU10 Task Program 专家与 ODS/DAgger 两任务实验报告",
        "",
        f"**状态：{results['status']}**。生成时间：{results['generated_utc']}。",
    ]
    if protocol.get("validation_fixture") is True:
        lines += ["", "**仅为合成工具输入验证；下列fixture数值不是机器人实验测量。**"]
    if results["status"] != "COMPLETE":
        lines += [
            "",
            "本报告仅汇总当前可见证据；主矩阵或独立审计未完成，**不推荐任何配方，不发布未经验证的配对结论**。",
            "",
            *[f"- {item}" for item in results["blockers"]],
        ]
    else:
        lines += [
            "",
            "冻结主矩阵及独立物理、初态配对、采样和资源证据齐备。观测最优方法须结合逐seed差异及成本判断。",
        ]

    def table(
        title: str, headers: list[str], rows: list[list[Any]], prose: str = ""
    ) -> None:
        lines.extend(["", "## " + title, ""])
        if prose:
            lines.extend([prose, ""])
        lines.append(_table(headers, rows))

    overall = results["overall"]
    table(
        "主要结果：总体成功率",
        [
            "任务",
            "方法",
            "完整seed/要求",
            "观测均值%",
            "seed最小–最大%",
            "场景条件95%区间%",
            "状态",
        ],
        [
            [
                row["task"],
                row["arm"] + " " + row["method"],
                f"{row['complete_training_seeds']}/{row['required_training_seeds']}",
                row["mean_success_percent"],
                (
                    None
                    if row["minimum_seed_percent"] is None
                    else f"{row['minimum_seed_percent']:.2f}–{row['maximum_seed_percent']:.2f}"
                ),
                row["conditional_scene_CI95_percent"],
                "完整" if row["complete"] else "不完整",
            ]
            for row in overall
        ],
        "主结果固定24k成功更新、每task/训练seed/方法100个共享test场景。训练seed来自evaluation_index；native初始化seed不充当训练seed。缺失项记为未知，不填零。",
    )
    table(
        "主要结果：阶段指标",
        [
            "任务",
            "方法",
            "抓起%",
            "放置%",
            "释放%",
            "严格稳定%",
            "参考成功%",
            "跌落%",
            "Push末距离m",
            "Push末高度m",
        ],
        [
            [
                row["task"],
                row["arm"],
                row["pickup_percent"],
                row["place_percent"],
                row["release_percent"],
                row["stable_percent"],
                row["baseline_success_percent"],
                row["dropped_percent"],
                row["final_distance_mean"],
                row["final_cube_height_mean"],
            ]
            for row in overall
        ],
        "StackCube阶段率按回合统计，并另报放置|抓起、释放|放置、稳定|释放。PushCube按原参考目标距离/高度/跌落规则报告，抓取阶段不适用。分子、已知分母和条件分母见per_seed.csv；未知不当作失败或成功。",
    )
    table(
        "主要结果：资源成本",
        [
            "范围",
            "任务",
            "方法/阶段",
            "作业",
            "失败",
            "总GPUh",
            "采集+训练GPUh",
            "共同warmupGPUh",
            "评估GPUh",
            "峰值CPU RSS GiB",
            "设备显存峰值MiB",
        ],
        [
            [
                row["scope"],
                row["task"],
                row["arm_or_phase"],
                row["jobs"],
                row["failed_jobs"],
                row["reserved_gpu_hours"],
                row["training_collection_gpu_hours"],
                row["bootstrap_warmup_gpu_hours"],
                row["evaluation_gpu_hours"],
                (
                    None
                    if row["peak_process_tree_rss_bytes"] is None
                    else row["peak_process_tree_rss_bytes"] / 2**30
                ),
                row["peak_device_memory_mib"],
            ]
            for row in results["resource_summary"]
        ],
        "以实际GPU reservation wall时间计费，包含初始化、等待及清理。共有bootstrap/warmup单列，总量仅计一次；方法行不含共有成本，端到端曲线需把共有耗时作为共同起点。开发/资格/pilot与正式运行分列，失败作业仍计成本。内部complete.seconds起点不统一，未用于该表。",
    )
    lines += [
        "",
        "GPUh是占卡墙钟时间；设备显存为设备全局观测，CPU RSS为进程树采样峰值，不等于内核独占利用率或精确瞬时峰值。只计outer GPU job的完整cold-start/子进程/清理成本，不叠加isolated子场景wall时间。缺失终态收据的作业列入issues和成本未知行，不填零；已证明属旧preflight的缺口不阻断当前主结果，但已测成本合计不代表补齐了这些未知历史成本。",
    ]
    table(
        "方法与原子技能设置",
        ["方法", "数据及执行", "训练调度", "生产/学习重叠"],
        [
            [
                "A 离线BC",
                "共同bootstrap后完整名义语料先收齐；全部H1标签",
                "完整历史均匀帧采样",
                "否",
            ],
            [
                "B ODS在线BC",
                "与A相同名义请求顺序，始终β=1",
                "分组增量发布，完整归档后采样",
                "是",
            ],
            [
                "C 本地标准DAgger",
                "每轮冻结学生；每个到达状态查询专家并混合执行",
                "先collect、aggregate、再fit",
                "否",
            ],
            [
                "D ODS标准DAgger",
                "与C相同轮计划；ODS传输完整合法记录",
                "持久归档后ack；相同round fit",
                "否",
            ],
            [
                "E ODS流式DAgger",
                "组内冻结snapshot，组间刷新并限制policy age",
                "异步完整历史训练；末尾已请求组drain",
                "是",
            ],
        ],
    )
    lines += [
        "",
        _table(
            ["层次", "本轮设置", "结论边界"],
            [
                [
                    "Task Program",
                    "两个150-control的task-specific registered calls，总计300控制步",
                    "不是现成Pick/Place程序效果验证",
                ],
                [
                    "Atomic执行",
                    "observed Cartesian反馈原语；测量状态、完整关节目标、实际命令receipt",
                    "不是任意学生状态均可恢复的保证",
                ],
                [
                    "StackCube专家",
                    "当前方块/TCP/夹爪反馈，夹持变换补偿、对齐下降、支撑后开夹、退让保持",
                    "资格与失败按真实物理状态审计",
                ],
                [
                    "PushCube专家",
                    "当前cube/goal/TCP反馈，接近/再接触/推送、目标后清场保持",
                    "接受仍用参考距离/高度/跌落谓词",
                ],
                [
                    "学生",
                    "ACT模型族，统一H1/q1；RGB/关节/声明时间输入，共同bootstrap归一化",
                    "不伪造未来chunk；不输入专家phase或物体位姿",
                ],
                [
                    "预算",
                    f"updates={protocol.get('total_updates')}；warmup={protocol.get('warmup_updates')}；batch={protocol.get('batch_size')}；seed={protocol.get('formal_primary_seeds', [615202,615203,615204])}",
                    "固定成功更新；实际查询、标签、复用和耗时另报",
                ],
            ],
        ),
        "",
        "完整protocol、source/asset与数据摘要保留在results.json和运行目录。主比较的stage/coverage等可选实验按冻结protocol关闭。",
    ]
    table(
        "逐训练seed结果",
        ["任务", "seed", "方法", "更新", "观测/要求场景", "成功数", "成功率%", "状态"],
        [
            [
                row["task"],
                row["seed"],
                row["arm"],
                row["update"],
                f"{row['observed_scenes']}/{row['expected_scenes']}",
                row["successes"],
                row["success_percent"],
                "完整" if row["complete"] else ";".join(row["problems"]),
            ]
            for row in results["per_seed"]
        ],
    )
    table(
        "配对差异与不确定性",
        ["任务", "差异", "平均增益pp", "逐seed增益pp", "场景条件95%区间pp", "状态"],
        [
            [
                row["task"],
                row["comparison"],
                row["gain_pp"],
                row["per_seed_gains_pp"],
                row["conditional_scene_CI95_pp"],
                row["status"],
            ]
            for row in results["paired_comparisons"]
        ],
        CI_SCOPE,
    )
    lines += [
        "",
        "独立轨迹核验不构成运行时attestation；模型/输入隔离依赖冻结源码审查与配置约束。",
        "",
        "独立验证按原始initial NPZ、完整scene顺序及物理GPU核对。仅有reported hash时保持PENDING；即使场景条件区间不跨零，也不解释为训练seed总体显著性。",
    ]
    table(
        "采样、纠正覆盖与失败审计",
        [
            "任务",
            "seed",
            "方法",
            "审计状态",
            "成功更新",
            "有效标签",
            "专家/学生执行步",
            "总anchors",
            "S闭夹专家开夹标签",
            "对应draws",
        ],
        [
            [
                item.get("task"),
                item.get("seed"),
                item.get("arm"),
                item.get("status"),
                item.get("successful_updates"),
                item.get("data", {}).get("valid_target_actions"),
                item.get("data", {}).get("control_source_steps"),
                item.get("sampling", {}).get("total_exposure", {}).get("anchors"),
                item.get("data", {})
                .get("stack_corrections", {})
                .get("recorded_S_closed_actual_teacher_open"),
                item.get("sampling", {})
                .get("total_exposure", {})
                .get("recorded_S_closed_actual_teacher_open_draws"),
            ]
            for item in results["sampling_audits"]
        ],
        "闭夹/开夹覆盖来自已记录phase、qpos及专家标签，不等于从图像独立重算支撑关系，也不从动作相等反推控制来源。失败/缺失见failures.csv，审计原路径及SHA见results.json。",
    )
    table(
        "Pilot与开发附录",
        ["任务", "seed", "方法", "更新", "panel", "观测场景", "观测成功率%"],
        [
            [
                row["task"],
                row["seed"],
                row["arm"],
                row["update"],
                row["panel"],
                row["observed_scenes"],
                row["success_percent"],
            ]
            for row in results["supplemental_evaluations"]
        ],
        "615201及development/calibration结果不进入正式test主矩阵。",
    )
    lines += ["", "## 解释、历史参考与下一步", ""]
    if results["recommendation"] is None:
        lines.append(
            "证据未齐备，当前不推荐。优先补齐blockers中的独立物理/配对、采样或运行记录，再按冻结预算完成主比较。"
        )
    else:
        for task, item in results["recommendation"]["per_task"].items():
            lines.append(
                f"{task}观测最优候选为{','.join(item['best_observed_arms'])}，均值{item['mean_success_percent']:.2f}%；该排序须结合逐seed差异与资源成本。"
            )
    lines += [
        "",
        "历史v4仅作背景：原相对EEF合同下，ODS+dense DAgger97.73%，本地roundwise DAgger94.67%，名义ODS1.00%，名义语料离线BC0.40%。该轮使用不同动作、H20名义/H1纠正监督和阶段加权等组合，不能并入本轮full-joint/H1配对统计，也不能把收益单独归因于Task Program语法。",
        "",
        "DAgger对学习策略访问状态持续获得专家监督并聚合历史；具体部署仍须验证专家覆盖和标签有效性。[Ross、Gordon与Bagnell，2011](https://proceedings.mlr.press/v15/ross11a.html)。本轮采用ACT模型族，统一H1主比较不复现原论文动作分块收益。[Zhao等，2023](https://arxiv.org/abs/2304.13705)。",
        "",
        "若DAgger扩大闭夹停滞等纠正状态覆盖，且释放/稳定阶段相应改善，与分布覆盖解释一致；未做单因素消融时不宣称因果分解。更广状态恢复、跨物体/任务泛化、种子层稳定性及成本平衡仍需独立证据。",
    ]
    if results.get("training_conditional_diagnostics"):
        lines += [
            "",
            "## 训练集条件拟合诊断附录",
            "",
            "以下是固定训练panel上的动作分类/边界拟合，时序帧不视为独立trial；不并入机器人成功率，也不证明特征依赖因果。",
        ]
        for document in results["training_conditional_diagnostics"]:
            lines += [
                "",
                f"[{document.get('kind')}]({document['path']})；scope：{document.get('scope')}；SHA256：{document['sha256']}",
            ]
    if results.get("figures"):
        lines += [
            "",
            "## 图",
            "",
            f"![主比较观测结果]({results['figures'][0]})",
            "",
            results["figure_note"],
        ]
    return "\n".join(lines) + "\n"


def generate_report(
    root: Path,
    output_dir: Path,
    *,
    bootstrap_repeats: int = 5000,
    audit_dir: Path | None = None,
    verification_dir: Path | None = None,
    diagnostic_dir: Path | None = None,
) -> dict[str, Any]:
    """Summarize immutable run evidence, retaining incomplete and failed attempts.

    Args:
        root: Run directory with protocol, evaluation index and external artifacts.
        output_dir: Fresh output directory outside the source repository.
        bootstrap_repeats: Shared-scene resamples for conditional intervals.
        audit_dir: Optional external sampling-audit directory.
        verification_dir: Optional external independent-evaluation-audit directory.
        diagnostic_dir: Optional training-conditional diagnostics for the appendix.

    Returns:
        Machine-readable results also saved as results.json.
    """
    root, output_dir = root.resolve(), output_dir.resolve()
    source_root = Path(__file__).resolve().parents[4]
    if output_dir.is_relative_to(source_root) or output_dir.is_relative_to(
        root / "src"
    ):
        raise ValueError("Result artifacts must remain outside the source repository")
    if bootstrap_repeats < 100:
        raise ValueError("Use at least100 resamples for a reported interval")
    protocol = _read(root / "protocol.json")
    seeds_declared = protocol.get("formal_primary_seeds", [615202, 615203, 615204])
    updates_declared = protocol.get("formal_primary_test_updates", [24000])
    if (
        not isinstance(seeds_declared, list)
        or not seeds_declared
        or any(type(seed) is not int for seed in seeds_declared)
        or len(set(seeds_declared)) != len(seeds_declared)
    ):
        raise ValueError("Declare a nonempty unique integer formal_primary_seeds list")
    if (
        not isinstance(updates_declared, list)
        or not updates_declared
        or any(type(update) is not int for update in updates_declared)
    ):
        raise ValueError("Declare a nonempty integer formal_primary_test_updates list")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Use a fresh output directory; previous reports are retained"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    issues: list[dict[str, Any]] = []
    split_audit = _split_audit(root, issues)
    batches, episodes, index_sha = _evaluations(root, issues)
    verification = _verification(root, batches, issues, verification_dir)
    audits = _audits(root, issues, audit_dir)
    diagnostics = _diagnostics(root, issues, diagnostic_dir)
    seeds = protocol.get("formal_primary_seeds", [615202, 615203, 615204])
    resources = _resources(root, batches, seeds, issues)
    seed_rows = _seed_results(root, protocol, batches, episodes, audits)
    overall, paired = _statistics(protocol, seed_rows, episodes, bootstrap_repeats)
    status, blockers = _status(protocol, seed_rows, resources, issues, batches)
    supplemental = _supplement(
        episodes, seeds, int(protocol.get("total_updates", 24000))
    )
    failures = [
        {"failure_type": "evaluation", **batch}
        for batch in batches
        if not batch["eligible"]
    ]
    failures += [
        {"failure_type": "resource", **row} for row in resources if row["failed"]
    ]
    failures += [{"failure_type": "issue", **issue} for issue in issues]
    failures += [
        {"failure_type": "incomplete_primary_slot", **row}
        for row in seed_rows
        if not row["complete"]
    ]
    result = dict(
        schema="ods-dagger-two-task-report-v1",
        report_generator={
            "path": str(Path(__file__).resolve()),
            "sha256": _sha(Path(__file__)),
            "numpy_version": np.__version__,
        },
        interval_method={
            "resampling_unit": "shared_scene_id_block_across_all_fixed_training_seeds",
            "arm_rng_seed": 615901,
            "paired_rng_seed": 615902,
            "percentiles": [2.5, 97.5],
            "training_seed_resampling": False,
        },
        generated_utc=datetime.now(timezone.utc).isoformat(),
        root=str(root),
        status=status,
        blockers=blockers,
        recommendation=_recommendation(status, overall),
        protocol=protocol,
        protocol_sha256=_sha(root / "protocol.json"),
        evaluation_index_sha256=index_sha,
        frozen_split_audit=split_audit,
        required_tasks=list(TASKS),
        required_arms=list(ARMS),
        required_training_seeds=seeds,
        per_seed=seed_rows,
        overall=overall,
        paired_comparisons=paired,
        interval_scope=CI_SCOPE,
        bootstrap_repeats=bootstrap_repeats,
        batches=batches,
        episodes=episodes,
        resources=resources,
        resource_summary=_resource_summary(resources, issues),
        measured_total_reserved_gpu_hours=(
            sum(row["reserved_gpu_hours"] for row in resources) if resources else None
        ),
        failures=failures,
        issues=issues,
        independent_verification=verification,
        sampling_audits=audits,
        training_conditional_diagnostics=diagnostics,
        supplemental_evaluations=supplemental,
        historical_v4_context=dict(
            scope="Different action/supervision/recipe contract; excluded from all paired comparisons",
            mean_success_percent=dict(
                nominal_ods=1.0,
                ods_dense_dagger=97.73333333333333,
                local_roundwise_dagger=94.66666666666667,
                offline_nominal=0.4,
            ),
        ),
    )
    result["figures"], result["figure_note"] = _plots(output_dir, result)
    _write_json(output_dir / "results.json", result)
    for name, rows in (
        ("episodes", episodes),
        ("per_seed", seed_rows),
        ("overall", overall),
        ("stages", overall),
        ("paired_ci", paired),
        ("resource_jobs", resources),
        ("resources", result["resource_summary"]),
        ("failures", failures),
        ("supplemental", supplemental),
    ):
        _csv(output_dir / f"{name}.csv", rows)
    (output_dir / "report.md").write_text(_markdown(result))
    return result


def main() -> None:
    """Generate one report without loading policies, running a simulator or using GPUs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--verification-dir", type=Path)
    parser.add_argument("--diagnostic-dir", type=Path)
    parser.add_argument("--bootstrap-repeats", type=int, default=5000)
    args = parser.parse_args()
    result = generate_report(
        args.root,
        args.output_dir,
        bootstrap_repeats=args.bootstrap_repeats,
        audit_dir=args.audit_dir,
        verification_dir=args.verification_dir,
        diagnostic_dir=args.diagnostic_dir,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "recommendation": result["recommendation"],
                "output_dir": str(args.output_dir.resolve()),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
