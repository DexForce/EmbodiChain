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

"""Inert protocol IO and bounded resource checks for the two-task study."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any

__all__ = ["read", "write", "digest", "disk_gate", "journal", "verify_source"]


def read(path: Path) -> Any:
    """Read one run-local JSON document."""
    return json.loads(path.read_bytes())


def write(path: Path, value: Any) -> None:
    """Atomically publish a finite JSON receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def digest(path: Path) -> str:
    """Hash complete file contents with SHA-256."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def disk_gate(path: Path, *, reserve: int = 20 << 30) -> None:
    """Fail before new work can consume the shared experiment disk reserve."""
    free = shutil.disk_usage(path).free
    if free < reserve:
        raise OSError(f"Experiment disk reserve reached: {free} < {reserve} bytes")


def journal(path: Path, value: Any) -> None:
    """Append an auditable finite JSON event without erasing prior failures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def verify_source(root: Path) -> None:
    """Reject a worker when any file in its frozen implementation has changed."""
    source = (root / "src").resolve()
    for relative, expected in read(root / "source_receipt.json").items():
        path = (source / relative).resolve()
        if not path.is_relative_to(source) or digest(path) != expected:
            raise ValueError(f"Frozen source changed: {relative}")
