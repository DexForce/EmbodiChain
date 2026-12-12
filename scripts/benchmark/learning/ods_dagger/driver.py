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

"""GPU10 lease-aware admission for explicit, auditable experiment workers."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ._gpu import job
from ._protocol import read, write

__all__ = ["main"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--tasks", nargs="+", choices=("push", "stack"), default=["push", "stack"]
    )
    parser.add_argument(
        "--mode", choices=("expert", "bootstrap", "train"), default="expert"
    )
    parser.add_argument("--seed", type=int, default=615201)
    parser.add_argument("--scenes", type=int, default=1)
    parser.add_argument("--disturbance", default="none")
    parser.add_argument("--arm", choices=list("ABCDE"))
    parser.add_argument("--panel", choices=("development", "calibration", "test"))
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()

    def execute(task: str) -> None:
        label = f"{args.label}-{task}"
        if args.mode == "expert":
            command = [
                "-m",
                "scripts.benchmark.learning.ods_dagger._native",
                "--root",
                str(args.root),
                "--task",
                task,
                "--mode",
                "expert",
                "--seed",
                str(args.seed),
                "--scenes",
                str(args.scenes),
                "--disturbance",
                args.disturbance,
                "--videos",
                "0",
                "--output",
                str(args.root / "native" / label),
            ]
            if args.panel:
                rows = read(args.root / "manifests" / task / f"{args.panel}.json")[
                    "requests"
                ]
                selected = rows[args.offset : args.offset + args.scenes]
                if len(selected) != args.scenes:
                    raise ValueError("Panel slice is outside the frozen scene budget")
                manifest = args.root / "panels" / f"{label}.json"
                write(manifest, {"requests": selected})
                command.extend(["--manifest", str(manifest)])
        else:
            command = [
                "-m",
                "scripts.benchmark.learning.ods_dagger._train",
                "--root",
                str(args.root),
                "--task",
                task,
                "--seed",
                str(args.seed),
            ]
            if args.mode == "train":
                if args.arm is None:
                    raise ValueError("Training requires an explicit A-E arm")
                command.extend(["--arm", args.arm])
        job(args.root, label, command)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(execute, args.tasks))


if __name__ == "__main__":
    main()
