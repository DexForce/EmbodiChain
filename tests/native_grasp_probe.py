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

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
import runpy
import sys
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    import torch

    from embodichain.toolkits.graspkit.pg_grasp import AntipodalGraspPoseGeneratorCfg

__all__: list[str] = []


@contextmanager
def _grasp_labels(cache_dir: Path, mode: str) -> Iterator[None]:
    from embodichain.lab.sim.affordance.grasp import cache, config

    if mode == "recorded" or mode.startswith(("recorded:", "warm:")):
        fixtures = Path(__file__).parent / "lab/expansion/_grasp_fixtures.py"
        use_recorded_grasps = runpy.run_path(str(fixtures))["use_recorded_grasps"]
        seed_dir = cache_dir if mode.startswith("warm:") else None
        with (
            patch.object(cache, "_LABEL_CACHE_DIR", cache_dir),
            use_recorded_grasps(
                mode.partition(":")[2] or "workloads", cache_dir=seed_dir
            ),
        ):
            yield
        return

    if mode != "prepare":
        raise ValueError(f"Unknown native grasp test mode {mode!r}.")
    # Use the same bounded physical label recipe as the native cache reuse test.
    sampling = partial(
        config.GraspSamplingCfg, stable_poses=2, directions=16, max_drops=16
    )
    lookup = cache.ValidatedGraspCache._lookup

    def prepare_missing_labels(
        provider: cache.ValidatedGraspCache,
        vertices: torch.Tensor,
        triangles: torch.Tensor,
        attrs: dict | None,
        pose_adjustment: dict | None,
    ) -> tuple[dict[str, torch.Tensor], str, AntipodalGraspPoseGeneratorCfg]:
        # This opt-in belongs to the test subprocess. Production planning
        # still requires the caller to provide prepared labels.
        try:
            return lookup(provider, vertices, triangles, attrs, pose_adjustment)
        except cache._MissingLabelKey:
            provider.precompute(
                vertices, triangles, attrs, pose_adjustment=pose_adjustment
            )
        return lookup(provider, vertices, triangles, attrs, pose_adjustment)

    with ExitStack() as stack:
        stack.enter_context(patch.object(cache, "_LABEL_CACHE_DIR", cache_dir))
        stack.enter_context(patch.object(config, "GraspSamplingCfg", sampling))
        stack.enter_context(patch.object(config, "DEFAULT_NUM_ENVS", 256))
        stack.enter_context(
            patch.object(cache.ValidatedGraspCache, "_lookup", prepare_missing_labels)
        )
        yield


if __name__ == "__main__":
    cache_dir, mode, entry, *args = sys.argv[1:]
    sys.path.insert(0, str(Path.cwd()))
    with _grasp_labels(Path(cache_dir), mode):
        if entry == "-c":
            source, *script_args = args
            sys.argv = ["-c", *script_args]
            exec(compile(source, "<string>", "exec"), {"__name__": "__main__"})
        else:
            sys.argv = [entry, *args]
            runpy.run_path(entry, run_name="__main__")
