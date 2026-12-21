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

"""Execute the resource-aware pytest lanes described by ``test-plan.json``."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from itertools import groupby
from pathlib import Path
from typing import Any, Sequence

__all__ = ["build_commands", "main", "run_plan"]

# Run GPU-backed lanes before the long simulation lane.  DexSim owns native
# Vulkan/CUDA resources that can outlive a pytest process briefly; keeping the
# GPU process ahead of that teardown avoids starting it against a fragmented
# device heap.  The workflow passes an explicit order as well, while this
# default keeps local plan execution safe.
_LANE_ORDER = ("docs", "fast", "distributed", "gpu", "sim")
_SLOW_LANE_PREFIX = "slow-"
_DISTRIBUTED_TEST = "tests/learning/test_rl_distributed.py"
_GPU_NODES_PER_PROCESS = 150
_PLAN_MODES = {"partial", "docs-only", "full-pr", "full"}
_CPU_THREAD_ENVIRONMENTS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _load_plan(path: Path) -> dict[str, Any]:
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot read test plan {path}: {error}") from error
    if not isinstance(plan, dict) or plan.get("version") != 1:
        raise RuntimeError("unsupported or malformed test plan")
    if not isinstance(plan.get("mode"), str) or plan.get("mode") not in _PLAN_MODES:
        raise RuntimeError(f"unsupported test plan mode: {plan.get('mode')!r}")
    if not isinstance(plan.get("lanes"), dict):
        raise RuntimeError("test plan is missing lane selectors")
    return plan


def _safe_selector(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"invalid pytest selector: {value!r}")
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") or ".." in Path(normalized).parts:
        raise RuntimeError(f"unsafe pytest selector: {value!r}")
    if not (normalized == "tests" or normalized.startswith("tests/")):
        raise RuntimeError(f"pytest selector outside tests/: {value!r}")
    if any(char in normalized for char in "*?["):
        raise RuntimeError(f"unexpanded pytest selector glob: {value!r}")
    return normalized


def _lane_expression(lane: str, include_slow: bool) -> str:
    is_slow_lane = lane.startswith(_SLOW_LANE_PREFIX)
    base_lane = lane.removeprefix(_SLOW_LANE_PREFIX) if is_slow_lane else lane
    if is_slow_lane:
        slow = "slow and "
    else:
        slow = "" if include_slow else "not slow and "
    if base_lane == "fast":
        return f"{slow}not requires_sim and not gpu"
    if base_lane == "sim":
        return f"{slow}requires_sim and not gpu"
    if base_lane in {"distributed", "gpu"}:
        return f"{slow}gpu"
    raise ValueError(f"unknown pytest lane: {lane}")


def build_commands(
    plan: dict[str, Any],
    *,
    python_executable: str | None = None,
    lanes: Sequence[str] | None = None,
    cpu_workers: int = 4,
    metrics_dir: Path | None = None,
    cpu_duration_history: Path | None = None,
) -> list[tuple[str, list[str]]]:
    """Build shell-free pytest commands for a serialized test plan.

    Args:
        plan: Parsed output from :mod:`select_tests`.
        python_executable: Python executable used to invoke pytest.
        lanes: Optional lane subset for local debugging.
        cpu_workers: Positive worker budget for CPU lanes.
        metrics_dir: Optional directory for per-lane phase metrics.
        cpu_duration_history: Prior CPU metrics used to prioritize whole groups.

    Returns:
        Ordered ``(lane, argv)`` pairs. Empty lanes are omitted.
    """
    if (
        isinstance(cpu_workers, bool)
        or not isinstance(cpu_workers, int)
        or cpu_workers < 1
    ):
        raise ValueError("cpu_workers must be a positive integer")
    selected_lanes = tuple(lanes) if lanes else _LANE_ORDER
    mode = str(plan.get("mode", "partial"))
    if mode not in _PLAN_MODES:
        raise RuntimeError(f"unsupported test plan mode: {mode!r}")
    include_slow = mode == "full"
    executable = python_executable or sys.executable
    raw_lane_map = plan.get("lanes", {})
    if not isinstance(raw_lane_map, dict):
        raise RuntimeError("test plan is missing lane selectors")
    raw_slow_lane_map = plan.get("slow_lanes", {})
    if not isinstance(raw_slow_lane_map, dict):
        raise RuntimeError("test plan slow lane selectors must be a mapping")
    unknown_lanes = set(raw_lane_map) - set(_LANE_ORDER)
    if unknown_lanes:
        raise RuntimeError(
            f"unsupported test plan lanes: {sorted(str(lane) for lane in unknown_lanes)!r}"
        )
    unknown_slow_lanes = set(raw_slow_lane_map) - {
        f"{_SLOW_LANE_PREFIX}{lane}" for lane in _LANE_ORDER
    }
    if unknown_slow_lanes:
        raise RuntimeError(
            "unsupported slow test plan lanes: "
            f"{sorted(str(lane) for lane in unknown_slow_lanes)!r}"
        )
    commands: list[tuple[str, list[str]]] = []
    slow_commands: list[tuple[str, list[str]]] = []
    for lane in selected_lanes:
        if lane not in _LANE_ORDER:
            raise ValueError(f"unknown pytest lane: {lane}")
        raw_selectors = raw_lane_map.get(lane, [])
        if not isinstance(raw_selectors, list):
            raise RuntimeError(f"lane {lane!r} selectors must be a list")
        selectors = [_safe_selector(value) for value in raw_selectors]
        if selectors:
            base = [executable, "-m", "pytest", "--durations=20"]
            if lane == "docs":
                command = [
                    *base,
                    *selectors,
                    "-q",
                    "--confcutdir=tests/docs",
                    "-m",
                    "slow or not slow" if include_slow else "not slow",
                ]
                commands.append((lane, command))
            else:
                marker = _lane_expression(lane, include_slow)
                command = [*base, *selectors, "-m", marker]
                if lane == "fast":
                    # ``loadfile`` keeps module-scoped fixtures on one worker across
                    # pytest 8/9+ (avoiding pytest 9.2 + xdist 3.8 ``loadgroup``
                    # nodeid mismatch where ``item._nodeid`` is ignored).
                    command.extend(
                        (
                            "--ignore=tests/docs",
                            "-n",
                            str(cpu_workers),
                            "--dist",
                            "loadfile",
                        )
                    )
                elif lane == "sim":
                    command.append("--ignore=tests/docs")
                elif lane == "distributed":
                    command.extend(("--run-gpu", "--ignore=tests/docs"))
                elif lane == "gpu":
                    if not include_slow:
                        command.extend(
                            f"--ignore={_safe_selector(path)}"
                            for path in plan.get("deferred_gpu", [])
                        )
                    command.extend(
                        (
                            "--run-gpu",
                            "--ignore=tests/docs",
                            f"--ignore={_DISTRIBUTED_TEST}",
                        )
                    )
                commands.append((lane, command))

        if include_slow:
            continue
        slow_lane = f"{_SLOW_LANE_PREFIX}{lane}"
        raw_slow_selectors = raw_slow_lane_map.get(slow_lane, [])
        if not isinstance(raw_slow_selectors, list):
            raise RuntimeError(f"lane {slow_lane!r} selectors must be a list")
        slow_selectors = [_safe_selector(value) for value in raw_slow_selectors]
        if not slow_selectors:
            continue
        slow_base = [executable, "-m", "pytest", "--durations=20", *slow_selectors]
        if lane == "docs":
            slow_command = [*slow_base, "-q", "--confcutdir=tests/docs", "-m", "slow"]
        else:
            slow_command = [
                *slow_base,
                "-m",
                _lane_expression(slow_lane, include_slow),
            ]
            if lane == "fast":
                # Slow CPU selectors are independent by contract.  ``load``
                # distributes parametrized nodes from one module as well;
                # ``loadgroup`` would put the whole module on one worker and
                # leave a large reference matrix effectively serial.
                slow_command.extend(
                    ("--ignore=tests/docs", "-n", str(cpu_workers), "--dist", "load")
                )
            elif lane == "sim":
                slow_command.append("--ignore=tests/docs")
            elif lane == "distributed":
                slow_command.extend(("--run-gpu", "--ignore=tests/docs"))
            elif lane == "gpu":
                slow_command.extend(
                    (
                        "--run-gpu",
                        "--ignore=tests/docs",
                        f"--ignore={_DISTRIBUTED_TEST}",
                    )
                )
        slow_commands.append((slow_lane, slow_command))

    # Keep all regular resource lanes together.  An impacted CPU slow test may
    # import a CUDA-backed package even when its marker is CPU-only; running it
    # between the GPU and simulation lanes can retain a native context long
    # enough to make the next lane fail during allocation.  Slow lanes are
    # independent coverage and can safely run after the regular lanes, when no
    # later resource lane needs a clean device.
    ordered = [*commands, *slow_commands]
    for lane, command in ordered:
        order_cpu = cpu_duration_history is not None and lane in {"fast", "slow-fast"}
        if metrics_dir is not None or order_cpu:
            command.extend(("-p", "scripts.ci.pytest_metrics"))
        if metrics_dir is not None:
            command.extend(("--ci-metrics-dir", str((metrics_dir / lane).resolve())))
        if order_cpu:
            command.extend(
                (
                    "--ci-duration-history",
                    str(cpu_duration_history.resolve()),
                    "--no-loadscope-reorder",
                )
            )
    return ordered


def _resource_collection_nodes(manifest: Path) -> list[str]:
    """Validate the actual ordered collection before selecting its exact nodes."""
    try:
        selected = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"cannot read resource collection {manifest}: {error}"
        ) from error
    if not isinstance(selected, dict) or selected.get("version") != 1:
        raise RuntimeError("unsupported resource collection manifest")
    files = selected.get("files")
    nodes = selected.get("nodeids")
    markers = selected.get("markers")
    if (
        not isinstance(files, list)
        or not all(isinstance(path, str) for path in files)
        or not isinstance(nodes, list)
        or not all(isinstance(node, str) and "::" in node for node in nodes)
        or len(nodes) != len(set(nodes))
        or not isinstance(markers, dict)
        or set(markers) != set(nodes)
        or not all(
            isinstance(values, list)
            and all(isinstance(value, str) for value in values)
            and values == sorted(set(values))
            for values in markers.values()
        )
    ):
        raise RuntimeError("malformed resource collection manifest")
    for path in files:
        if _safe_selector(path) != path or "::" in path:
            raise RuntimeError(f"invalid resource collection file: {path!r}")
    if files != list(dict.fromkeys(node.split("::", 1)[0] for node in nodes)):
        raise RuntimeError("resource collection files do not match ordered nodes")
    return nodes


def _resource_command_for_nodes(command: list[str], nodes: list[str]) -> list[str]:
    """Keep the original pytest options and select only discovered ordered nodes."""
    marker_index = command.index("-m", 3)
    return [*command[:4], *nodes, *command[marker_index:]]


def _frozen_weights(plan: dict[str, Any]) -> dict[str, float]:
    """Only the shared plan may supply weights. Worker-local caches can diverge."""
    weights = plan.get("gpu_file_durations", {})
    if not isinstance(weights, dict) or any(
        not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0
        for t in weights.values()
    ):
        raise ValueError("invalid GPU duration snapshot")
    return weights


def _discover_inventory(
    plan: dict[str, Any], root: Path, executable: str
) -> dict[str, list[str]]:
    """Collect the candidate union once, before applying any resource filters."""
    paths = {
        _safe_selector(path)
        for field in ("lanes", "slow_lanes")
        for lane, selectors in plan.get(field, {}).items()
        if lane not in {"docs", "slow-docs"}
        for path in selectors
    }
    if not paths:
        raise RuntimeError("Expected non-documentation test selectors")
    with tempfile.TemporaryDirectory(prefix="embodichain-inventory-") as directory:
        manifest = Path(directory) / "all.json"
        command = [
            executable,
            "-m",
            "pytest",
            *(["tests"] if "tests" in paths else sorted(paths)),
            "--ignore=tests/docs",
            "--run-gpu",
            "-m",
            "slow or not slow",
            "--collect-only",
            "-q",
            f"--ci-collect-manifest={manifest}",
        ]
        if subprocess.run(command, cwd=root, check=False).returncode:
            raise RuntimeError("Cannot establish the CI test inventory")
        nodes = _resource_collection_nodes(manifest)
        markers = json.loads(manifest.read_text(encoding="utf-8"))["markers"]
        return {n: markers[n] for n in nodes}


def _select_shard_nodes(
    nodes: list[str],
    shard_index: int,
    shard_total: int,
    file_durations: dict[str, float] | None = None,
) -> list[str]:
    """Assign whole test modules to balanced shards while preserving module order."""
    if shard_total <= 1:
        return nodes
    if shard_index < 1 or shard_index > shard_total:
        raise ValueError(
            f"shard_index ({shard_index}) must be between 1 and shard_total ({shard_total})"
        )
    grouped: list[tuple[str, list[str]]] = [
        (file_path, list(group))
        for file_path, group in groupby(nodes, key=lambda node: node.split("::", 1)[0])
    ]
    durations = file_durations or {}
    # Longest-processing-time-first (LPT) bin packing by observed file duration
    # (falling back to node count when no history exists for a file).
    weighted = sorted(
        enumerate(grouped),
        key=lambda item: (
            -(durations.get(item[1][0], float(len(item[1][1])))),
            item[0],
        ),
    )
    shard_loads = [0.0] * shard_total
    assigned_order: dict[int, int] = {}
    for orig_index, (file_path, module_nodes) in weighted:
        target_shard = min(range(shard_total), key=lambda idx: (shard_loads[idx], idx))
        assigned_order[orig_index] = target_shard
        shard_loads[target_shard] += durations.get(file_path, float(len(module_nodes)))
    selected: list[str] = []
    for orig_index, (_, module_nodes) in enumerate(grouped):
        if assigned_order[orig_index] == shard_index - 1:
            selected.extend(module_nodes)
    return selected


def _resource_chunks(nodes: list[str], max_nodes: int) -> list[list[str]]:
    """Bound native process lifetime without splitting a test module."""
    chunks: list[list[str]] = []
    current: list[str] = []
    for _, group in groupby(nodes, key=lambda node: node.split("::", 1)[0]):
        module_nodes = list(group)
        if current and len(current) + len(module_nodes) > max_nodes:
            chunks.append(current)
            current = []
        current.extend(module_nodes)
    if current:
        chunks.append(current)
    return chunks


def _run_resource_lane(
    lane: str,
    command: list[str],
    repository_root: Path,
    *,
    no_finalize_resource_lanes: bool = False,
    freeze_native_imports: bool = False,
    shard_index: int = 1,
    shard_total: int = 1,
    file_durations: dict[str, float] | None = None,
    inventory: dict[str, list[str]] | None = None,
    selected_nodes: list[str] | None = None,
) -> int:
    """Discover ordered nodes, then run bounded native process segments."""
    with tempfile.TemporaryDirectory(prefix="embodichain-test-selection-") as directory:
        manifest = Path(directory) / "selection.json"
        if inventory is None:
            discovery = [
                *command,
                "--collect-only",
                "-q",
                f"--ci-collect-manifest={manifest}",
            ]
            print(
                f"[CI] {lane}: discover selected nodes: {shlex.join(discovery)}",
                flush=True,
            )
            result = subprocess.run(
                discovery, cwd=repository_root, check=False, env=None
            )
            if result.returncode not in (0, 5):
                return result.returncode
            nodes = _resource_collection_nodes(manifest)
            if not nodes:
                return 5
            if result.returncode == 5:
                raise RuntimeError(
                    "nonempty resource collection returned pytest exit code 5"
                )
            inventory = json.loads(manifest.read_text(encoding="utf-8"))["markers"]
            nodes = _select_shard_nodes(nodes, shard_index, shard_total, file_durations)
        else:
            nodes = selected_nodes or []
        if not nodes:
            return 5
        chunks = (
            _resource_chunks(nodes, _GPU_NODES_PER_PROCESS)
            if lane == "gpu" and no_finalize_resource_lanes
            else [nodes]
        )
        for index, selected in enumerate(chunks):
            expected = manifest.with_name(f"selection-{index}.json")
            expected.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "files": list(
                            dict.fromkeys(node.split("::", 1)[0] for node in selected)
                        ),
                        "nodeids": selected,
                        "markers": {node: inventory[node] for node in selected},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            narrowed = _resource_command_for_nodes(command, selected)
            # Keep the same failure and collection checks for every native process.
            narrowed.extend(
                (
                    "--exitfirst",
                    "--verbose",
                    "--tb=short",
                    "-o",
                    "faulthandler_timeout=120",
                )
            )
            narrowed.append(f"--ci-expected-collection={expected}")
            if no_finalize_resource_lanes:
                narrowed[2] = "scripts.ci.pytest_no_finalize"
                if freeze_native_imports:
                    narrowed.insert(3, "--freeze-native-imports")
            print(f"[CI] {lane}: selected nodes: {shlex.join(narrowed)}", flush=True)
            result = subprocess.run(
                narrowed, cwd=repository_root, check=False, env=None
            )
            if result.returncode:
                return result.returncode
        return 0


def run_plan(
    plan: dict[str, Any],
    *,
    root: str | Path,
    python_executable: str | None = None,
    lanes: Sequence[str] | None = None,
    dry_run: bool = False,
    no_finalize_resource_lanes: bool = False,
    freeze_native_imports: bool = False,
    cpu_workers: int = 4,
    metrics_dir: Path | None = None,
    cpu_duration_history: Path | None = None,
    shard_index: int = 1,
    shard_total: int = 1,
    coverage_output: Path | None = None,
) -> int:
    """Execute all selected lanes and return the first failing exit code.

    Pytest exit code 5 means that a marker-filtered lane had no matching tests;
    an empty optional lane is reported and treated as successful. Collection
    errors and test failures retain their non-zero exit code.

    Parallel CPU lanes default native thread pools to one thread per worker,
    preserving caller overrides and the parent process environment.

    Serial GPU and simulation lanes discover their selected nodes in a fresh
    collection-only process before execution. Discovery and execution are both
    included in the reported lane time; ordered nodes and markers must match.
    ``no_finalize_resource_lanes`` returns after pytest hooks without unloading
    native libraries in GPU and simulation processes.
    ``freeze_native_imports`` additionally excludes static dependency imports
    from repeated cyclic GC in those owned processes. Domain/test objects stay
    collectible; successful exits require zero native Worlds/managers/queue.
    With coverage_output, use one unfiltered inventory for all non-doc lanes
    and require per-node results before emitting evidence for the test gate.
    """
    if freeze_native_imports and not no_finalize_resource_lanes:
        raise ValueError("freeze_native_imports requires no_finalize_resource_lanes")
    if (
        isinstance(shard_total, bool)
        or not isinstance(shard_total, int)
        or shard_total < 1
    ):
        raise ValueError("shard_total must be a positive integer")
    if (
        isinstance(shard_index, bool)
        or not isinstance(shard_index, int)
        or shard_index < 1
        or shard_index > shard_total
    ):
        raise ValueError("shard_index must be between 1 and shard_total")
    repository_root = Path(root).resolve()
    weights = _frozen_weights(plan)
    inventory = None
    assigned: dict[str, list[str]] = {}
    completed: dict[str, float] = {}
    execution_plan = plan
    if coverage_output is not None and not dry_run:
        # The benchmark also imports this file standalone, without the CI package.
        if __package__:
            from . import coverage_audit
        else:
            import coverage_audit

        if "docs" in (lanes or _LANE_ORDER) and (
            plan["lanes"].get("docs") or plan.get("slow_lanes", {}).get("slow-docs")
        ):
            raise ValueError("run the separate docs lane without --coverage-output")
        if lanes and len(lanes) != len(set(lanes)):
            raise ValueError("duplicate CI lanes")
        if metrics_dir is None or (metrics_dir.exists() and any(metrics_dir.iterdir())):
            raise ValueError("coverage requires a fresh --metrics-dir")
        coverage_output.unlink(missing_ok=True)
        inventory = _discover_inventory(
            plan, repository_root, python_executable or sys.executable
        )
        groups = coverage_audit.partition(plan, inventory, _DISTRIBUTED_TEST)
        execution_plan = {**plan, "lanes": {}, "slow_lanes": {}}
        for lane, nodes in groups.items():
            if lane.removeprefix("slow-") == "gpu":
                nodes = _select_shard_nodes(nodes, shard_index, shard_total, weights)
            if not nodes:
                continue
            assigned[lane] = nodes
            mapping = "slow_lanes" if lane.startswith("slow-") else "lanes"
            # Preserve the original suite import order in xdist workers.
            # Resource-only modules can register plugins during collection.
            if lane == "fast" and plan["lanes"].get("fast") == ["tests"]:
                execution_plan[mapping][lane] = ["tests"]
            else:
                execution_plan[mapping][lane] = list(
                    dict.fromkeys(n.split("::", 1)[0] for n in nodes)
                )
    commands = build_commands(
        execution_plan,
        python_executable=python_executable,
        lanes=lanes,
        cpu_workers=cpu_workers,
        metrics_dir=metrics_dir,
        cpu_duration_history=cpu_duration_history,
    )
    if not commands and inventory is None:
        if plan.get("selectors") and not lanes:
            raise RuntimeError("test plan contains selectors but no runnable lanes")
        print("No pytest lanes selected by test plan.")
        return 0
    for lane, command in commands:
        print(f"\n[CI] {lane}: {shlex.join(command)}", flush=True)
        if dry_run:
            continue
        environment = None
        if lane in {"fast", "slow-fast"}:
            environment = os.environ.copy()
            for variable in _CPU_THREAD_ENVIRONMENTS:
                environment.setdefault(variable, "1")
        started = time.monotonic()
        if lane.removeprefix(_SLOW_LANE_PREFIX) in {"gpu", "sim"}:
            returncode = _run_resource_lane(
                lane,
                command,
                repository_root,
                no_finalize_resource_lanes=no_finalize_resource_lanes,
                freeze_native_imports=freeze_native_imports,
                shard_index=shard_index,
                shard_total=shard_total,
                file_durations=weights,
                inventory=inventory,
                selected_nodes=assigned.get(lane),
            )
        else:
            returncode = subprocess.run(
                command, cwd=repository_root, check=False, env=environment
            ).returncode
        elapsed = time.monotonic() - started
        print(
            f"[CI] {lane}: completed in {elapsed:.1f}s (exit {returncode}).",
            flush=True,
        )
        if inventory is not None:
            if returncode:
                return returncode
            completed.update(
                coverage_audit.audit_lane(metrics_dir / lane, assigned[lane])
            )
        if returncode == 5:
            if lane in {"docs", "slow-docs"}:
                print("[CI] docs: no documentation tests were collected.")
                return returncode
            print(f"[CI] {lane}: no tests matched its marker expression; continuing.")
            continue
        if returncode:
            return returncode
    if inventory is not None:
        coverage_audit.write_report(
            coverage_output,
            plan,
            groups,
            completed,
            os.environ.get("GITHUB_SHA", "local"),
            inventory,
        )
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--python", dest="python_executable")
    parser.add_argument("--lane", action="append", dest="lanes")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cpu-workers", type=int, default=4)
    parser.add_argument("--metrics-dir", type=Path)
    parser.add_argument("--cpu-duration-history", type=Path)
    parser.add_argument(
        "--coverage-output",
        type=Path,
        help="Audit non-doc lanes against a common pytest inventory",
    )
    parser.add_argument("--shard-index", type=int, default=1)
    parser.add_argument("--shard-total", type=int, default=1)
    parser.add_argument(
        "--freeze-native-imports",
        action="store_true",
        help="Freeze static imports only in owned --no-finalize-resource-lanes workers.",
    )
    parser.add_argument(
        "--no-finalize-resource-lanes",
        action="store_true",
        help="Return GPU and simulation pytest results without native teardown.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for CI and local plan inspection."""
    args = _parser().parse_args(argv)
    try:
        plan = _load_plan(args.plan)
        return run_plan(
            plan,
            root=args.repo_root,
            python_executable=args.python_executable,
            lanes=args.lanes,
            dry_run=args.dry_run,
            cpu_workers=args.cpu_workers,
            metrics_dir=args.metrics_dir,
            cpu_duration_history=args.cpu_duration_history,
            no_finalize_resource_lanes=args.no_finalize_resource_lanes,
            freeze_native_imports=args.freeze_native_imports,
            shard_index=args.shard_index,
            shard_total=args.shard_total,
            coverage_output=args.coverage_output,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"test plan execution failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
