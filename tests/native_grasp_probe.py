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

"""Run a native acceptance probe with test-owned physical grasp labels."""

from __future__ import annotations

from pathlib import Path
import runpy
import sys
from unittest.mock import patch

__all__: list[str] = []


if __name__ == "__main__":
    cache_dir, probe, entry, *args = sys.argv[1:]
    sys.path.insert(0, str(Path.cwd()))
    if entry == "--without-fcl":
        # Trimesh probes FCL when the simulation package is imported.
        # Block it before loading either the cache or the CLI.
        assert "fcl" not in sys.modules
        sys.modules["fcl"] = None
        entry, *args = args
    from embodichain.lab.sim.affordance.grasp import cache

    fixtures = Path(__file__).parent / "lab/expansion/_grasp_fixtures.py"
    use_recorded_grasps = runpy.run_path(str(fixtures))["use_recorded_grasps"]
    with (
        patch.object(cache, "_LABEL_CACHE_DIR", Path(cache_dir)),
        use_recorded_grasps(probe),
    ):
        if entry == "-c":
            source, *script_args = args
            sys.argv = ["-c", *script_args]
            exec(compile(source, "<string>", "exec"), {"__name__": "__main__"})
        elif entry == "-m":
            module, *script_args = args
            sys.argv = [module, *script_args]
            runpy.run_module(module, run_name="__main__")
        else:
            sys.argv = [entry, *args]
            runpy.run_path(entry, run_name="__main__")
