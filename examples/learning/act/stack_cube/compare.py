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
"""Five-way matched StackCube comparison with physical, paired confirmation.

Run: python -m examples.learning.act.stack_cube.compare --help
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import shutil
import threading
import time
import traceback
from typing import Any

from ._study_gpu import job, reserve, _smi
from ._study_protocol import ARMS, digest, read, write

__all__ = ["main"]
MODULE = "examples.learning.act.stack_cube"
BASE_COMMIT = "bea2e621e8a8f65945738dda563a72dab65261b7"


def freeze_source(root: Path) -> None:
    """Bind the complete executable snapshot, without generated Python caches."""
    inventory = {
        str(path.relative_to(root / "src")): digest(path)
        for path in sorted((root / "src").rglob("*"))
        if path.is_file()
        and not {"__pycache__", ".pytest_cache", ".git"}.intersection(path.parts)
    }
    write(root / "source_receipt.json", inventory)


def manifests(root: Path, training: list[dict[str, Any]], seeds: list[int]) -> None:
    """Freeze separate nominal/corrective candidate orders within each seed."""
    for seed in seeds:
        rows = list(training)
        random.Random(seed + 614001).shuffle(rows)
        for name, part in [("nominal", rows[:1000]), ("corrective", rows[1000:2000])]:
            write(
                root / "manifests" / f"{seed}_{name}.json",
                {"requests": part, "seed": seed, "role": name},
            )


def prepare(root: Path, previous: Path, history: list[Path]) -> None:
    """Reserve a new unseen panel before any new formal policy is trained."""
    if (root / "protocol.json").exists():
        raise FileExistsError("Prepare requires a fresh experiment directory")
    source = read(previous / "protocol.json")
    pool = read(previous / "manifests/train.json")["requests"]
    used = set()
    for earlier in history:
        for path in earlier.rglob("attempts.jsonl"):
            if "src" in path.relative_to(earlier).parts:
                continue
            for line in path.read_text().splitlines():
                used.update(json.loads(line)["requests"])
        for path in earlier.rglob("correction_probe_*24000.json"):
            used.update(row["request_id"] for row in read(path).get("records", []))
    candidates = [row for row in pool if row["request_id"] not in used]
    random.Random(614001).shuffle(candidates)
    confirmation = candidates[:500]
    assert len(confirmation) == 500
    held = {row["request_id"] for row in confirmation}
    training = [row for row in pool if row["request_id"] not in held]
    assert not held & used
    for panel in ["calibration", "development"]:
        shutil.copy2(
            previous / f"manifests/{panel}.json", root / f"manifests/{panel}.json"
        )
    write(root / "manifests/train.json", {"requests": training})
    write(root / "manifests/confirmation.json", {"requests": confirmation})
    write(root / "manifests/previously_used_ids.json", sorted(used))
    seeds = [614202, 614203, 614204]
    manifests(root, training, seeds)
    gpu_rows = [line.split(",") for line in _smi("--query-gpu=index,uuid").splitlines()]
    excluded = [uuid.strip() for index, uuid in gpu_rows if int(index) in (6, 7)]
    protocol = {
        "name": "StackCube matched offline, batch DAgger and ODS comparison",
        "base_commit": BASE_COMMIT,
        "previous_study": str(previous),
        "seeds": seeds,
        "arms": list(ARMS),
        "updates": 24000,
        "batch_size": 32,
        "nominal_episodes": 300,
        "corrective_episodes": 240,
        "collection_cutoff_update": 22000,
        "snapshot_every": 1000,
        "beta_end_update": 6000,
        "query_period": 1,
        "model_horizon": 20,
        "episode_controls": 300,
        "producer_envs": 10,
        "live_slots": 20,
        "live_draw_floor": 192,
        "live_draws": 8,
        "history_draws": 24,
        "replay_tensor_limit_GiB": 64,
        "phase_weights": [0.5, 0.375, 0.125],
        "archive_codec": "zstandard-level1-lossless",
        "zero_representation": "Floating training inputs/labels canonicalize numerically equal signed zeros to +0 before archive; buffer copies are bytewise; native physical traces remain raw.",
        "action_mean": [0] * 7,
        "action_std": [0.048] * 3 + [0.24] * 3 + [1],
        "panda_urdf": source["panda_urdf"],
        "excluded_gpu_indices": [6, 7],
        "excluded_gpu_uuids": excluded,
        "gpu_concurrency": 2,
        "gpu_lease_directory": "/workspace/exp_data/act-push-gen-expanded-FMKynR",
        "runtime_python_path": "/workspace/ods-act-ddp-runtime/python",
        "initialization": "fresh ACT, ImageNet ResNet18 V1 only; identical weights, normalizer and bootstrap corpus within each seed",
        "inputs": "unchanged original dual RGB and RGB-derived descriptors, proprioception, absolute control step; no privileged geometry/phase",
        "loss": "per-anchor per-phase L1; H20 nominal, H1 expert query on real student states",
        "roles": {
            "N": "nominal ODS",
            "D": "streaming ODS plus dense DAgger",
            "B": "roundwise disk-backed DAgger without OnlineDataEngine",
            "F": "offline BC on exact N-used corpus",
            "FD": "offline BC on exact D-used corpus; future-data reference",
        },
        "comparison": "fixed24k successful updates, same quotas/recipe for batch versus streaming DAgger; actual collection/supervision/resource costs measured separately",
        "offline_reference_scope": "F/FD see the final source corpus from update1; this tests availability/replay and is not an interactive DAgger algorithm",
        "confirmation": "new500; fresh process per50; sameGPU and exact initial RGB/state across all15 policies; final20 of300 native stable",
        "split_seed": 614001,
        "training_count": len(training),
        "candidate_unseen_count": len(candidates),
        "previously_used_ids_count": len(used),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    protocol["manifests"] = {
        path.name: digest(path) for path in sorted((root / "manifests").glob("*.json"))
    }
    write(root / "protocol.json", protocol)
    freeze_source(root)
    write(
        root / "status.json",
        {"phase": "prepared", "status": "ready", "unix": time.time()},
    )
    print(
        json.dumps(
            {
                "prepared": str(root),
                "training": len(training),
                "confirmation": 500,
                "seeds": seeds,
                "excluded_gpu_indices": [6, 7],
            }
        )
    )


def train(root: Path, seed: int, arm: str) -> None:
    """Require an actual clean worker exit and the exact formal optimizer budget."""
    job(
        root,
        f"train-{seed}-{arm}",
        [
            "-m",
            MODULE + "._study_train",
            "train",
            "--protocol",
            str(root / "protocol.json"),
            "--seed",
            str(seed),
            "--arm",
            arm,
        ],
    )
    receipt = read(root / f"jobs/train-{seed}-{arm}/worker_exit.json")
    done = read(root / f"{seed}/{arm}/done.json")
    assert receipt["worker_exit_code"] == 0
    assert done["updates"] == read(root / "protocol.json")["updates"]
    assert done["anchors"] == done["updates"] * 32


def evaluate(root: Path) -> None:
    """Hold a single allowed GPU through each paired fifteen-policy panel."""
    protocol = read(root / "protocol.json")
    requests = read(root / "manifests/confirmation.json")["requests"]
    failed = threading.Event()

    def panel(offset: int) -> None:
        if failed.is_set():
            raise RuntimeError("A paired evaluation panel failed")
        try:
            with reserve(root, f"confirmation-{offset}") as uuid:
                path = root / "panels" / f"confirmation_{offset}.json"
                write(path, {"requests": requests[offset : offset + 50]})
                reference = None
                for seed in protocol["seeds"]:
                    for arm in protocol["arms"]:
                        if failed.is_set():
                            raise RuntimeError("A paired evaluation panel failed")
                        output = (
                            root / f"{seed}/{arm}/confirmation_24000/batch_{offset}"
                        )
                        job(
                            root,
                            f"eval-{seed}-{arm}-{offset}",
                            [
                                "-m",
                                MODULE + "._study_evaluate",
                                "--protocol",
                                str(root / "protocol.json"),
                                "--checkpoint",
                                str(root / f"{seed}/{arm}/ck24000/weights.pt"),
                                "--stats",
                                str(root / f"{seed}/initial/norm_stats.json"),
                                "--manifest",
                                str(path),
                                "--panda-urdf",
                                protocol["panda_urdf"],
                                "--query-period",
                                "1",
                                "--num-envs",
                                "50",
                                "--output",
                                str(output),
                            ],
                            uuid,
                        )
                        initial = read(output / "initial_0.json")
                        if reference is None:
                            reference = initial
                        elif initial != reference:
                            write(
                                root / "evaluation_mismatch.json",
                                {
                                    "seed": seed,
                                    "arm": arm,
                                    "offset": offset,
                                    "reference": reference,
                                    "actual": initial,
                                },
                            )
                            raise ValueError("Paired initial RGB/state bytes differ")
                write(
                    root / "paired_checks" / f"confirmation_{offset}.json",
                    {
                        "uuid": uuid,
                        "initial": reference,
                        "seeds": protocol["seeds"],
                        "arms": protocol["arms"],
                    },
                )
        except BaseException:
            failed.set()
            raise

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(panel, range(0, 500, 50)))
    for seed in protocol["seeds"]:
        for arm in protocol["arms"]:
            directory = root / f"{seed}/{arm}/confirmation_24000"
            pieces = [
                read(directory / f"batch_{offset}/score.json")
                for offset in range(0, 500, 50)
            ]
            result = {
                "counts": {
                    key: sum(piece["counts"][key] for piece in pieces)
                    for key in pieces[0]["counts"]
                },
                "records": [row for piece in pieces for row in piece["records"]],
                "scenes": 500,
                "initial_digests_matched": True,
                "checkpoint_sha256": pieces[0]["checkpoint_sha256"],
            }
            assert len({piece["checkpoint_sha256"] for piece in pieces}) == 1
            assert [row["request_id"] for row in result["records"]] == [
                row["request_id"] for row in requests
            ]
            write(directory / "score.json", result)


def run(root: Path) -> None:
    """Execute every predeclared arm and seed, without promotion or early stopping."""
    preflight = read(root / "preflight_passed.json")
    fixtures = read(root / "fixtures_passed.json")
    assert preflight["passed"] and fixtures["passed"]
    assert (
        digest(root / "source_receipt.json")
        == preflight["source_receipt_sha256"]
        == fixtures["source_receipt_sha256"]
    )
    if (root / "started.json").exists():
        raise FileExistsError("Formal online studies do not admit silent resume")
    write(
        root / "started.json",
        {
            "unix": time.time(),
            "source_receipt_sha256": digest(root / "source_receipt.json"),
        },
    )
    protocol = read(root / "protocol.json")
    try:
        write(
            root / "status.json",
            {"phase": "bootstrap", "status": "running", "unix": time.time()},
        )
        for seed in protocol["seeds"]:
            job(
                root,
                f"bootstrap-{seed}",
                [
                    "-m",
                    MODULE + "._study_train",
                    "bootstrap",
                    "--protocol",
                    str(root / "protocol.json"),
                    "--seed",
                    str(seed),
                ],
            )
        pending = {
            (seed, arm) for seed in protocol["seeds"] for arm in protocol["arms"]
        }
        done = set()
        priority = {"N": 0, "D": 1, "B": 2, "F": 3, "FD": 4}
        write(
            root / "status.json",
            {"phase": "training", "status": "running", "unix": time.time()},
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            running = {}
            while pending or running:
                for seed, arm in sorted(
                    pending, key=lambda key: (priority[key[1]], key[0])
                ):
                    if len(running) == 2:
                        break
                    dependency = "N" if arm == "F" else "D" if arm == "FD" else None
                    if dependency is not None and (seed, dependency) not in done:
                        continue
                    running[pool.submit(train, root, seed, arm)] = (seed, arm)
                    pending.remove((seed, arm))
                completed, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in completed:
                    future.result()
                    done.add(running.pop(future))
        write(
            root / "status.json",
            {"phase": "evaluation", "status": "running", "unix": time.time()},
        )
        evaluate(root)
        from ._study_report import report

        report(root)
        write(
            root / "status.json",
            {"phase": "report", "status": "complete", "unix": time.time()},
        )
    except BaseException:
        write(
            root / "status.json",
            {
                "phase": "failed",
                "status": "failed",
                "unix": time.time(),
                "traceback": traceback.format_exc(),
            },
        )
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "run", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--history", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "prepare":
        (root / "manifests").mkdir(parents=True, exist_ok=True)
        prepare(root, args.previous.resolve(), args.history)
    elif args.action == "run":
        run(root)
    elif args.action == "preflight":
        from ._study_preflight import run as preflight

        preflight(root)
    else:
        from ._study_report import report

        report(root)


if __name__ == "__main__":
    main()
