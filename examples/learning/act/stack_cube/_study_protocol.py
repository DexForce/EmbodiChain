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
"""Frozen budgets and receipts for the matched StackCube supply comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

__all__ = [
    "read",
    "write",
    "journal",
    "digest",
    "schedule",
    "allowance",
    "snapshot_step",
]

ARMS = ("N", "D", "B", "F", "FD")
WIDTH = 10
HORIZON = 20
CONTROLS = 300
WEIGHTS = (0.5, 0.375, 0.125)


def read(path: Path) -> Any:
    """Read a complete JSON receipt."""
    return json.loads(path.read_bytes())


def write(path: Path, value: Any) -> None:
    """Publish a complete JSON receipt without exposing a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def journal(path: Path, value: Any) -> None:
    """Append one independently readable successful-update or collection event."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def digest(path: Path) -> str:
    """Hash file contents, including compressed archive bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def schedule(protocol: dict[str, Any], arm: str) -> list[str]:
    """Return the predeclared group kinds, beginning with shared nominal data."""
    nominal = protocol["nominal_episodes"] // WIDTH
    corrective = protocol["corrective_episodes"] // WIDTH if arm in ("D", "B") else 0
    if (
        nominal < 1
        or protocol["nominal_episodes"] % WIDTH
        or protocol["corrective_episodes"] % WIDTH
    ):
        raise ValueError("Collection quotas must be whole groups of ten")
    remaining = nominal + corrective - 1
    result = ["nominal"]
    for index in range(remaining):
        added = (index + 1) * corrective // remaining - index * corrective // remaining
        result.append("student_labels" if added else "nominal")
    assert result.count("nominal") == nominal
    assert result.count("student_labels") == corrective
    return result


def allowance(protocol: dict[str, Any], arm: str, episodes: int) -> int:
    """Require the complete corpus by the fixed collection cutoff."""
    target = len(schedule(protocol, arm)) * WIDTH
    if episodes >= target:
        return protocol["updates"]
    return episodes * protocol["collection_cutoff_update"] // target


def snapshot_step(protocol: dict[str, Any], arm: str, generation: int) -> int:
    """Use the same generation-bound policy epoch in batch and streaming DAgger."""
    available = allowance(protocol, arm, (generation - 1) * WIDTH)
    period = protocol["snapshot_every"]
    return available // period * period
