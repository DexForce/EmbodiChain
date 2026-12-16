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

"""Merge successful CPU phase metrics into a scheduling hint cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

__all__ = ["merge_history", "main"]


def merge_history(metrics: Path, history: Path) -> None:
    """Update observed phase and per-file lane timings while retaining unselected cases.

    Args:
        metrics: Runner metrics directory containing per-lane subdirectories.
        history: Destination JSON file, also accepted as duration-history input.
    """
    entries: dict[str, dict] = {}
    file_durations: dict[str, dict[str, float]] = {}
    if history.exists():
        existing = json.loads(history.read_text(encoding="utf-8"))
        entries = {row["nodeid"]: row for row in existing.get("phases", [])}
        raw_files = existing.get("file_durations", {})
        if isinstance(raw_files, dict):
            for lane, mapping in raw_files.items():
                if isinstance(mapping, dict):
                    file_durations[str(lane)] = {
                        str(file_path): float(seconds)
                        for file_path, seconds in mapping.items()
                    }
    observed: dict[str, dict] = {}
    observed_files: dict[str, dict[str, float]] = {}
    for lane in ("fast", "slow-fast", "gpu", "sim"):
        lane_dir = metrics / lane
        if not lane_dir.is_dir():
            continue
        lane_files: dict[str, float] = {}
        for path in sorted(lane_dir.glob("*.json")):
            report = json.loads(path.read_text(encoding="utf-8"))
            if report.get("exitstatus") != 0:
                continue
            for phase in report.get("phases", []):
                group = phase["group"]
                node = phase["nodeid"]
                suffix = "@" + group
                if node.endswith(suffix):
                    node = node[: -len(suffix)]
                file_path = node.split("::", 1)[0]
                seconds = float(phase["seconds"])
                lane_files[file_path] = lane_files.get(file_path, 0.0) + seconds
                if lane in {"fast", "slow-fast"}:
                    row = observed.setdefault(
                        node, {"nodeid": node, "group": group, "seconds": 0.0}
                    )
                    row["seconds"] += seconds
        if lane_files:
            observed_files[lane] = lane_files
    if not observed and not observed_files:
        return
    entries.update(observed)
    for lane, mapping in observed_files.items():
        file_durations.setdefault(lane, {}).update(mapping)
    history.parent.mkdir(parents=True, exist_ok=True)
    temporary = history.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {
                "version": 1,
                "phases": list(entries.values()),
                "file_durations": file_durations,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(history)


def main() -> None:
    """Merge an explicitly selected metrics directory after a successful CI run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args()
    merge_history(args.metrics, args.history)


if __name__ == "__main__":
    main()
