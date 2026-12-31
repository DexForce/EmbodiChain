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

"""Live repeated-cube regression coverage for the Task Program benchmark."""

from __future__ import annotations

from functools import partial
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from embodichain.extensions.tasks.configs import get_config_path
from embodichain.utils.utility import load_config, save_config
from scripts.benchmark.task_program.demo_success import (
    aggregate_demo_success_trials,
    load_raw_trials,
)

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
_CUBE_GYM_CONFIG = get_config_path(
    "tasks/manipulation/repeated_pick_place/task.ur5.yaml"
)
_CUBE_TASK_PROGRAM = get_config_path(
    "tasks/manipulation/repeated_pick_place/task_program/program.yaml"
)
_CASE_ID = "repeated_cube_three_cycle_live"
_SEED = 0
_NUM_ENVS = 1
_SUBPROCESS_TIMEOUT_SECONDS = 300


def _cube_benchmark_config(tmp_path: Path) -> Path:
    """Use the same top-down grasp search for cache preparation and execution."""
    task = shutil.copytree(_CUBE_GYM_CONFIG.parent, tmp_path / "repeated_pick_place")
    integration = task / "task_program/integration.yaml"
    config = load_config(integration)
    # All three picks approach the upright cube from above. Testing the whole
    # hemisphere would require several extra batches of physical validation.
    services = config.setdefault("runtime_services", {})
    generators = services.setdefault("grasp_pose_generator_overrides", {})
    generators.setdefault("eef", {}).update(
        validation_support_up_axis=[0.0, 0.0, 1.0],
        validation_approach_directions=[[0.0, 0.0, -1.0]],
    )
    save_config(integration, config)
    return task / _CUBE_GYM_CONFIG.name


def _run_with_measurements() -> None:
    """Read the cube before the benchmark discards the episode and resets."""
    from scripts.benchmark.task_program import demo_success

    positions = []

    def observe_episode(env, **kwargs):
        cube = env.unwrapped.sim.get_rigid_object("cube")

        def measure(segment):
            positions.append(cube.get_local_pose(to_matrix=True)[0, :3, 3].tolist())

        measure(None)
        return demo_success.execute_demo_episode(
            env, on_segment_completed=measure, **kwargs
        )

    demo_success.run_gym_demo_success_benchmark = partial(
        demo_success.run_gym_demo_success_benchmark, episode_executor=observe_episode
    )
    code = demo_success.main(sys.argv[3:])
    Path(sys.argv[2]).write_text(json.dumps(positions))
    # main closes the environment. Bypass native simulator interpreter teardown.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


@pytest.mark.requires_sim
@pytest.mark.subprocess_sim
@pytest.mark.gpu
def test_live_repeated_cube_completes_three_trajectory_cycles(
    tmp_path: Path,
) -> None:
    """Run all three open-loop trajectory segments through the public entry point."""
    from task_program_support import prepare_grasp_cache
    from embodichain.lab.sim.affordance.grasp._video_output import (
        headless_video_environment,
    )

    gym_config = _cube_benchmark_config(tmp_path)
    prepare_grasp_cache(gym_config)
    measurements = tmp_path / "cube_positions.json"
    raw_path = tmp_path / "cube_raw.json"
    report_path = tmp_path / "cube_report.md"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1])['_run_with_measurements']()",
            __file__,
            str(measurements),
            "--run-simulation",
            "--gym_config",
            str(gym_config),
            "--task-program",
            str(_CUBE_TASK_PROGRAM),
            "--case-id",
            _CASE_ID,
            "--seeds",
            str(_SEED),
            "--raw-json",
            str(raw_path),
            "--report",
            str(report_path),
            "--headless",
            "--device",
            "cuda",
            "--num_envs",
            str(_NUM_ENVS),
            "--filter_dataset_saving",
        ],
        cwd=_REPOSITORY_ROOT,
        env=headless_video_environment(),
        capture_output=True,
        text=True,
        timeout=_SUBPROCESS_TIMEOUT_SECONDS,
        check=False,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    decoded_trials = load_raw_trials(raw_path)
    assert len(decoded_trials) == 1
    trial = decoded_trials[0]
    assert trial.case_id == _CASE_ID
    assert trial.seed == _SEED
    assert trial.rows[0].success, trial.episode_result
    assert trial.rows[0].terminal_reason == "success"

    episode = trial.episode_result
    assert episode["completed"] is True
    assert episode["success"] == [True]
    assert episode["terminal_reason"] == "success"
    segments = episode["segments"]
    assert isinstance(segments, list)
    assert [segment["name"] for segment in segments] == ["pick_cube", "place_cube"] * 3

    positions = json.loads(measurements.read_text())
    assert len(positions) == 7
    for index, target in enumerate([(-0.40, 0.48), (-0.42, -0.08), (-0.40, 0.48)]):
        start, lifted, placed = positions[2 * index : 2 * index + 3]
        assert lifted[2] - start[2] == pytest.approx(0.10, abs=0.02)
        assert math.dist(lifted[:2], start[:2]) < 0.02
        assert math.dist(placed[:2], target) < 0.02
        # The program's drop pose is the release point. The 50 mm cube
        # should have settled on the table by the end of the segment.
        assert placed[2] == pytest.approx(0.025, abs=0.005)

    for segment_index, segment in enumerate(segments):
        assert isinstance(segment, dict)
        assert segment["segment_id"] == segment_index
        metadata = segment["metadata"]
        assert isinstance(metadata, dict)
        runtime = metadata["runtime"]
        assert runtime["status"] == "completed"
        assert runtime["masks"]["success"] == [True]
        calls = runtime["calls"]
        assert [call["semantic_id"] for call in calls] == [
            "pick" if segment_index % 2 == 0 else "place"
        ]
        assert all(call["status"] == "completed" for call in calls)

        validation = metadata["validation"]
        assert validation["accepted_mask"] == [True]

    aggregates = aggregate_demo_success_trials(decoded_trials)
    metrics = aggregates.success_and_metrics[0]
    assert metrics["attempted"] == 1
    assert metrics["successes"] == 1
    assert metrics["success_rate"] == 1.0
