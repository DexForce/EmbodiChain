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
"""Run frozen A–E training and independent paired policy evaluation cohorts.

Run: python -m scripts.benchmark.learning.ods_dagger.study --root RUN --phase train
The run's protocol, source inventory, scenes and expert qualification precede
training. This module owns scheduling; existing shared trainers own fitting.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from typing import Any

from ._gpu import job, reserve
from ._protocol import digest, read, verify_source, write

__all__ = ["train", "evaluate", "main"]

ARMS = ("A", "B", "C", "D", "E")
TASKS = ("push", "stack")


def _job_done(root: Path, label: str) -> bool:
    """Skip only a successfully closed job from the identical frozen source."""
    directory = root / "jobs" / label
    if not directory.exists():
        return False
    complete, start = directory / "complete.json", directory / "safe_start.json"
    if not complete.exists() or not start.exists():
        raise RuntimeError(
            f"Incomplete or failed job requires explicit recovery: {directory}"
        )
    receipt, admission = read(complete), read(start)
    if receipt["exit_code"] != 0 or admission["source_receipt_sha256"] != digest(
        root / "source_receipt.json"
    ):
        raise ValueError(
            f"Job cannot be reused under this source inventory: {directory}"
        )
    if not receipt.get("worker_cleanup", {}).get("complete", True):
        raise RuntimeError(
            f"The preceding worker cleanup was not verified: {directory}"
        )
    return True


def _gates(root: Path, task: str) -> None:
    protocol = read(root / "protocol.json")
    path = Path(protocol["expert_gate_receipts"][task])
    gate = read(path)
    if gate["status"] not in ("qualified", "pilot_complete"):
        raise ValueError(f"The full-task feedback expert is not qualified: {path}")
    if "bc_student_shadow" not in gate["stages"]:
        raise ValueError("The BC-student-state expert gate is missing")
    if gate["stages"]["bc_student_shadow"]["valid_labels"] != 15000:
        raise ValueError("The BC-student-state expert gate has unavailable labels")
    qualified = protocol["qualified_expert_ids"][task]
    reference = read(Path(gate["stages"]["none"]["receipt"]))
    if reference.get("expert_id") != qualified:
        raise ValueError("Qualification refers to a different Task Program oracle")


def train(
    root: Path, tasks: tuple[str, ...], seeds: tuple[int, ...], arms: tuple[str, ...]
) -> None:
    """Run independent cold seeds with one shared fresh BC prefix per task/seed."""
    protocol = read(root / "protocol.json")
    if protocol.get("status") != "formal-frozen":
        raise ValueError("Freeze the formal protocol before expanding training seeds")
    for task in tasks:
        _gates(root, task)

    def run_cell(cell: tuple[str, int]) -> dict[str, Any]:
        task, seed = cell
        base = [
            "-m",
            "scripts.benchmark.learning.ods_dagger._train",
            "--root",
            str(root),
            "--task",
            task,
            "--seed",
            str(seed),
        ]
        label = f"bootstrap-{task}-{seed}"
        if not _job_done(root, label):
            job(root, label, base)
        common = root / task / str(seed) / "bootstrap" / "complete.json"
        if read(common)["updates"] != protocol["warmup_updates"]:
            raise AssertionError("The common BC warm-up budget differs")
        results = {}
        for arm in arms:
            label = f"train-{task}-{seed}-{arm}"
            if not _job_done(root, label):
                job(root, label, [*base, "--arm", arm])
            complete = read(root / task / str(seed) / arm / "complete.json")
            if complete["phase"]["successful_updates"] != protocol["total_updates"]:
                raise AssertionError(
                    "A formal arm did not finish its exact update budget"
                )
            results[arm] = complete
        return dict(task=task, seed=seed, results=results)

    cells = [(task, seed) for seed in seeds for task in tasks]
    with ThreadPoolExecutor(max_workers=2) as pool:
        completed = list(pool.map(run_cell, cells))
    write(root / "formal-training-complete.json", completed)


def _checkpoint(root: Path, task: str, seed: int, arm: str, update: int) -> Path:
    if update == read(root / "protocol.json")["warmup_updates"]:
        return root / task / str(seed) / "bootstrap" / "warmup.pt"
    path = root / task / str(seed) / arm / "checkpoints" / f"update-{update:05d}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def evaluate(
    root: Path,
    tasks: tuple[str, ...],
    seeds: tuple[int, ...],
    arms: tuple[str, ...],
    *,
    panel: str,
    update: int,
    backend: str,
) -> None:
    """Keep every paired model cohort on one GPU with fresh scene processes."""
    index_path = root / "evaluation_index.json"
    previous = read(index_path) if index_path.exists() else []
    index_lock = threading.Lock()

    def commit_entries(entries: list[dict[str, Any]]) -> None:
        with index_lock:
            old = {
                (
                    entry["task"],
                    entry["seed"],
                    entry["arm"],
                    entry["update"],
                    entry["panel"],
                ): entry
                for entry in previous
            }
            for entry in entries:
                key = (
                    entry["task"],
                    entry["seed"],
                    entry["arm"],
                    entry["update"],
                    entry["panel"],
                )
                if key in old:
                    if old[key]["checkpoint_sha256"] != entry["checkpoint_sha256"]:
                        raise ValueError(
                            "An existing evaluation index binds different weights"
                        )
                else:
                    previous.append(entry)
                    old[key] = entry
            write(index_path, previous)

    def run_cohort(cell: tuple[str, int]) -> list[dict[str, Any]]:
        task, seed = cell
        cohort = f"eval-{panel}-{task}-{seed}-{update}"
        rows = read(root / "manifests" / task / f"{panel}.json")["requests"]
        if len(rows) != 100:
            raise ValueError("The primary and curve panels require 100 shared scenes")
        normalizer = root / task / str(seed) / "bootstrap" / "normalizer.json"
        entries = []
        earlier = []
        for arm in ARMS:
            path = root / "jobs" / f"{cohort}-{arm}" / "worker_exit.json"
            if path.exists():
                value = read(path)
                if value["exit_code"] == 0:
                    earlier.append(value["uuid"])
        if len(set(earlier)) > 1:
            raise RuntimeError(
                "The preceding paired cohort already spans different GPUs"
            )
        with reserve(
            root, cohort, preferred_uuid=earlier[0] if earlier else None
        ) as uuid:
            common = update == read(root / "protocol.json")["warmup_updates"]
            actual_arms = (arms[0],) if common else arms
            for arm in actual_arms:
                checkpoint = _checkpoint(root, task, seed, arm, update)
                label = f"{cohort}-{arm}"
                output = root / "evaluations" / label
                if not _job_done(root, label):
                    command = [
                        "-m",
                        "scripts.benchmark.learning.ods_dagger.isolated_eval",
                        "--root",
                        str(root),
                        "--task",
                        task,
                        "--checkpoint",
                        str(checkpoint),
                        "--normalizer",
                        str(normalizer),
                        "--manifest",
                        str(root / "manifests" / task / f"{panel}.json"),
                        "--seed",
                        "615601",
                        "--output",
                        str(output),
                        "--scenes",
                        "100",
                        "--backend",
                        backend,
                        "--videos",
                        "3",
                    ]
                    job(root, label, command, uuid=uuid)
                receipt = read(output / "receipt.json")
                if (
                    receipt["status"] != "complete"
                    or receipt["attempted_queries"]
                    or receipt["valid_labels"]
                ):
                    raise AssertionError(
                        "Primary evaluation was incomplete or queried an expert"
                    )
                if [row["request_id"] for row in receipt["results"]] != [
                    row["request_id"] for row in rows
                ]:
                    raise AssertionError(
                        "Evaluation scene order differs from the frozen panel"
                    )
                for output_arm in ("COMMON",) if common else (arm,):
                    entries.append(
                        dict(
                            task=task,
                            seed=seed,
                            arm=output_arm,
                            update=update,
                            panel=panel,
                            output=str(output / "receipt.json"),
                            checkpoint=str(checkpoint),
                            checkpoint_sha256=digest(checkpoint),
                            normalizer=str(normalizer),
                            shared_common_evaluation=common,
                            backend=backend,
                            source_receipt_sha256=digest(root / "source_receipt.json"),
                        )
                    )
                commit_entries(entries)
        return entries

    cells = [(task, seed) for seed in seeds for task in tasks]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_cohort, cells))
    commit_entries([entry for group in results for entry in group])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "evaluate"), required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--panel", choices=("test", "development"), default="test")
    parser.add_argument("--update", type=int, default=24000)
    parser.add_argument("--backend", choices=("spawn", "forkserver"), default="spawn")
    args = parser.parse_args()
    verify_source(args.root)
    protocol = read(args.root / "protocol.json")
    seeds = tuple(args.seeds or protocol["formal_primary_seeds"])
    if args.phase == "train":
        train(args.root, tuple(args.tasks), seeds, tuple(args.arms))
    else:
        evaluate(
            args.root,
            tuple(args.tasks),
            seeds,
            tuple(args.arms),
            panel=args.panel,
            update=args.update,
            backend=args.backend,
        )


if __name__ == "__main__":
    main()
