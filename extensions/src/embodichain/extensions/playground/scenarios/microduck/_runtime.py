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

"""Prepare and run a complete MicroDuck release scene."""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ._catalog import (
    REPLAYS,
    SOURCE_BRANCHES,
    Replay,
    actor_path,
    fallback_for,
    fixture_path,
    require_download,
    source_path,
)

__all__: list[str] = []

DEFAULT_CACHE = Path.home() / ".cache/embodichain/examples/microduck_policies"


def source_name(replay: Replay) -> str:
    return {"community": "playground", "hd": "hd"}.get(replay.group, "pollen")


def resolve_inputs(
    name: str, cache: Path, *, seed: int, prepare: bool, checkpoint: Path | None = None
) -> dict[str, Path]:
    """Resolve the release and verify both the primary and fallback graphs."""
    replay = REPLAYS[name]
    source = source_path(cache, source_name(replay), prepare=prepare)
    bam = source_path(cache, "bam", prepare=prepare)
    actor = (
        require_download(checkpoint.expanduser(), replay.sha256)
        if checkpoint is not None
        else (
            None
            if replay.group == "318"
            else actor_path(cache, replay, prepare=prepare)
        )
    )
    fallback = fallback_for(replay)
    standby = None if fallback is None else actor_path(cache, fallback, prepare=prepare)
    fixture = (
        fixture_path(name, source, cache, replay.seconds, seed, prepare=prepare)
        if replay.group == "community"
        else None
    )

    paths = {
        "source": source,
        "bam": bam,
        "actor": actor,
        "fallback": standby,
        "fixture": fixture,
    }
    return {key: path for key, path in paths.items() if path is not None}


def run_scene(
    name: str,
    paths: Mapping[str, Path],
    *,
    seed: int,
    steps: int,
    video: Path | None = None,
    viewer: bool = False,
    trace_factory: Callable | None = None,
    trace_path: Path | None = None,
) -> dict[str, Any]:
    """Drive the original scene using measured state and the Motion Policy evaluator."""
    replay = REPLAYS[name]
    source = paths["source"]
    import torch  # noqa: F401  (load the SDK's CUDA dependencies before DexSim)
    import dexsim
    from dexsim.kit.motion_policy import RunOptions, create_motion_policy_evaluator

    from ._replay import OnnxActor, Rehearsal

    if video is not None:
        os.environ.setdefault("MUJOCO_GL", "egl")

    with ExitStack() as stack:
        for path in (source / "src", paths["bam"]):
            sys.path.insert(0, str(path))
            stack.callback(sys.path.remove, str(path))
        display = None
        if viewer:
            from ...presentations.motion_lab._motion_lab import LiveMotionLab

            display = LiveMotionLab(
                name, paths["venue"], Path(stack.enter_context(TemporaryDirectory()))
            )
        actor = OnnxActor(paths["actor"], paths.get("fallback"))
        fixture = paths.get("fixture")
        try:
            if fixture is not None:
                from ._fixture import NativeFixtureReplay

                host = NativeFixtureReplay(
                    name, replay, fixture, video, seed=seed, display=display
                )
            else:
                host = Rehearsal(
                    replay,
                    source,
                    video,
                    seed,
                    display=display,
                    position_drives=replay.group == "official"
                    and replay.motion == "sit",
                )
        except BaseException:
            actor.close()
            raise
        with (
            create_motion_policy_evaluator(
                options=RunOptions(headless=True),
                adapter=actor,
                environment=host,
            ) as evaluator,
            ExitStack() as display_stack,
        ):
            recorder = trace_factory(host) if trace_factory else None
            if display is not None:
                display_stack.callback(display.close)
            result = evaluator.run(
                steps,
                input_provider=recorder.observe if recorder is not None else None,
            )
            sim = host.native.sim
            if not math.isclose(
                sim.simulation_time, result.simulation_time, abs_tol=1e-7
            ):
                raise RuntimeError(
                    "The DexUni World clock did not match the policy rollout"
                )
            if not math.isclose(
                host.native.data.time, sim.simulation_time, abs_tol=1e-7
            ):
                raise RuntimeError("The DexUni rigid solver reset during the rollout")
            report = {
                "policy": name,
                "backend": result.physics_backend,
                "provenance": {
                    "actor_url": replay.url,
                    "actor_sha256": replay.sha256,
                    "source_revision": SOURCE_BRANCHES[source_name(replay)][1],
                    "seed": seed,
                    "solver": "dexuni",
                    "dispatch": host.native.dispatch,
                    "native_physics_steps": sim.physics_step_index,
                    "dexsim_version": dexsim.__version__,
                },
                "control_steps": result.control_steps,
                "reason": result.reason,
                "seconds": result.simulation_time,
                "metrics": dict(result.metrics),
                "video": None if video is None else str(video),
            }
            if fixture is not None:
                report["provenance"]["scene_fixture"] = str(fixture)

            if recorder is not None:
                recorder.observe(evaluator.current_frame)
                recorder.write(trace_path, name)
                report["scene_trace"] = str(trace_path)
            return report
