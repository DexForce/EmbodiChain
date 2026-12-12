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

"""Freeze disjoint scene IDs and common collection orders before qualification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

from ._protocol import digest, read, write

__all__ = ["prepare", "main"]


def prepare(
    root: Path, pool_paths: list[Path], seeds: list[int], split_seed: int = 615001
) -> dict[str, Any]:
    """Reconstruct the exact source scene pool, then freeze a new declared split."""
    destination = root / "manifests"
    destination.mkdir(parents=True, exist_ok=False)
    canonical: dict[str, dict[str, Any]] = {}
    for path in pool_paths:
        payload = read(path)
        for request in payload["requests"] if isinstance(payload, dict) else payload:
            identity = request["request_id"]
            if identity in canonical and canonical[identity] != request:
                raise ValueError(f"Conflicting definitions of scene {identity}")
            canonical[identity] = request
    if len(canonical) < 1000:
        raise ValueError("A recovered complete StackCube source pool is required")
    stack = [canonical[key] for key in sorted(canonical)]
    push = [
        {"request_id": f"push-scene-{seed}", "seed": seed}
        for seed in range(615000000, 615010000)
    ]
    receipts = {
        "split_seed": split_seed,
        "source_pools": {str(path): digest(path) for path in pool_paths},
        "tasks": {},
    }
    for task, pool in (("stack", stack), ("push", push)):
        rng = random.Random(split_seed)
        rng.shuffle(pool)
        offset = 0
        panels = {}
        for name, count in (
            ("calibration", 50),
            ("development", 100),
            ("test", 100),
            ("confirmation_reserved", 200),
        ):
            panels[name] = pool[offset : offset + count]
            offset += count
        panels["train"] = pool[offset:]
        seen: set[str] = set()
        for name, rows in panels.items():
            ids = {row["request_id"] for row in rows}
            if len(ids) != len(rows) or ids & seen:
                raise AssertionError("Split manifests are not disjoint")
            seen |= ids
            write(destination / task / f"{name}.json", {"requests": rows})
        for seed in seeds:
            rows = list(panels["train"])
            random.Random(seed + 104729).shuffle(rows)
            # Source ordering is independent of publication timing and task outcomes.
            write(
                destination / task / f"collection-{seed}.json",
                {
                    "requests": rows[:230],
                    "seed": seed,
                    "available_training_scenes": len(rows),
                },
            )
        receipts["tasks"][task] = {
            name: {
                "count": len(rows),
                "sha256": digest(destination / task / f"{name}.json"),
            }
            for name, rows in panels.items()
        }
    write(destination / "receipt.json", receipts)
    return receipts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stack-pools", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[615201, 615202, 615203, 615204]
    )
    parser.add_argument("--split-seed", type=int, default=615001)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(args.root, args.stack_pools, args.seeds, args.split_seed),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
