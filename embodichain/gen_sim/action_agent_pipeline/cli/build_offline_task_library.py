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

from __future__ import annotations

import argparse
import json
from pathlib import Path

from embodichain.gen_sim.action_agent_pipeline.generation.offline_task_library import (
    build_offline_task_library,
)

__all__ = ["main"]


def main() -> None:
    """Build a local candidate library without LLM requests or simulation."""
    parser = argparse.ArgumentParser(
        description=__doc__
        or "Extract historical action graphs into an offline candidate library."
    )
    parser.add_argument("--log-root", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument(
        "--task-catalog",
        type=Path,
        required=True,
        help="Python file containing literal TASK_DESCRIPTIONS dictionaries; it is not imported.",
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New or empty output directory."
    )
    args = parser.parse_args()
    manifest = build_offline_task_library(**vars(args))
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    print(f"Report: {args.output_dir.resolve() / 'REPORT.md'}")


if __name__ == "__main__":
    main()
