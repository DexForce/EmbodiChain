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

"""Run render workers without publishing their native diagnostic stream."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, TextIO

__all__ = [
    "temporary_worker_output",
    "worker_failure_summary",
    "write_public_worker_log",
]


def temporary_worker_output(directory: Path) -> TextIO:
    """Create an automatically removed capture, never a retained public log."""
    return tempfile.TemporaryFile(
        mode="w+t", encoding="utf-8", errors="replace", dir=directory
    )


def worker_failure_summary(
    returncode: int | None, *, timed_out: bool = False, launch_error: str | None = None
) -> str:
    """Describe failure without copying the renderer's private diagnostics."""
    if launch_error:
        return launch_error
    if timed_out:
        return "Worker exceeded the configured process timeout."
    if returncode:
        return f"Worker exited with status {returncode}; renderer diagnostic output is omitted."
    return "Worker did not provide a valid benchmark result."


def write_public_worker_log(path: Path, result: dict[str, Any]) -> None:
    """Publish the benchmark result protocol after process validation."""
    path.write_text(
        "RESULT_JSON=" + json.dumps(result, sort_keys=True) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a worker command is required")
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    try:
        with temporary_worker_output(args.scratch_dir) as stream:
            result = subprocess.run(
                command, stdout=stream, stderr=subprocess.STDOUT, check=False
            )
    except OSError as error:
        print(
            worker_failure_summary(
                None,
                launch_error=f"Worker could not be started ({type(error).__name__}).",
            ),
            flush=True,
        )
        return 1
    if result.returncode:
        print(worker_failure_summary(result.returncode), flush=True)
    else:
        print("Render worker completed; outputs saved.", flush=True)
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
