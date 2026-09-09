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
import os
from pathlib import Path

from embodichain.gen_sim.action_agent_pipeline.generation.offline_task_migration import (
    migrate_offline_task_cache,
)

__all__ = ["main"]


def main() -> None:
    """Rebuild current configs and publish verified offline parsing responses."""
    parser = argparse.ArgumentParser(
        description="Migrate offline history to task parsing cache without LLM calls."
    )
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "EMBODICHAIN_TASK_SPEC_CACHE_DIR", "~/.cache/embodichain/task_specs"
            )
        ).expanduser(),
    )
    args = parser.parse_args()
    report = migrate_offline_task_cache(**vars(args))
    print(f"Config passes: {report['config_passes']}/{len(report['rows'])}")
    print(
        f"Live-cache-only passes: {report['live_cache_only_passes']}/{len(report['rows'])}"
    )
    print(f"Published entries: {len(report['published_entries'])}")
    print(f"Report: {args.output_dir.resolve() / 'REPORT.md'}")
    if report["errors"] or report["live_cache_only_passes"] != len(report["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
