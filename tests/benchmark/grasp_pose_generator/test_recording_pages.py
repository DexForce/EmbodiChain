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

"""Failure isolation for synchronized physical grid recordings."""

from __future__ import annotations

import argparse
from concurrent.futures.process import BrokenProcessPool
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest
import torch

from embodichain.extensions.benchmarks.grasp_pose_generator import _grid, _record_grid


def test_recording_skips_unusable_trials_and_retains_their_stations(monkeypatch):
    from embodichain.lab.sim.affordance.grasp import grasp_validation

    commands, recorded = [], []
    sim = SimpleNamespace(update=lambda **_: commands.append("step"))

    def bind(index):
        if index == 1:
            raise ValueError("Unsupported resting pose")
        commands.append(("bound", index))

    def trial(index):
        commands.append(("control", index))
        yield
        if index == 4:
            raise ValueError("Unsupported physical clearance geometry")
        return [{"status": "ok"}]

    def case(index):
        yield
        if index == 2:
            raise ValueError("No semantic mesh")
        result = yield index
        return result

    # Cell 0 never settles, cell 1 lacks support and cell 2 cannot generate a pose.
    stations = {
        i: SimpleNamespace(_bind_trial=lambda _, i=i: bind(i), _trial_steps=trial)
        for i in range(5)
    }
    monkeypatch.setattr(
        grasp_validation,
        "_measure_settling",
        lambda *_: (
            torch.eye(4).repeat(5, 1, 1),
            torch.tensor([False, True, True, True, True]),
        ),
    )
    errors = {}
    _grid._bind_settled_stations(sim, stations, "default", errors)
    pending = {i: (case(i),) for i in stations}
    for (work,) in pending.values():
        next(work)
    cases = {}
    recorder = SimpleNamespace(step=lambda: recorded.append(tuple(commands)))
    _grid._run_candidates(
        sim, stations, pending, cases, SimpleNamespace(headless=True), recorder, errors
    )
    assert set(stations) == set(range(5)) and set(errors) == {0, 1, 2, 4}
    assert (
        errors[0].startswith("Target did not settle")
        and "Unsupported resting pose" in errors[1]
    )
    assert "No semantic mesh" in errors[2]
    assert "Unsupported physical clearance geometry" in errors[4]
    assert set(cases) == {3}
    assert recorded == [
        (
            ("bound", 2),
            ("bound", 3),
            ("bound", 4),
            ("control", 3),
            ("control", 4),
            "step",
        )
    ]


def test_worker_crash_keeps_partial_page_observations_and_later_video(
    tmp_path: Path, monkeypatch
):
    if not all(shutil.which(command) for command in ("ffmpeg", "ffprobe")):
        pytest.skip("MP4 recording requires ffmpeg and ffprobe")
    jobs = [
        (
            dict(
                object=str(i),
                category="block",
                gripper="hand",
                placement="default",
                seed=0,
            ),
            "fixed",
            None,
        )
        for i in range(5)
    ]
    pose = torch.eye(4).tolist()
    observed = dict(
        finished=True,
        trial_id_prefix="grasp",
        poses=[pose],
        candidate_metadata=[{}],
        trials=[dict(rank=1, status="ok", success=False, failure_stage="lift")],
    )
    missing = dict(observed, finished=False, trials=[])
    abstained = dict(
        finished=True,
        trial_id_prefix="empty",
        poses=[],
        candidate_metadata=[],
        trials=[],
    )

    def execute(page, root, args, clip):
        if page[0][0]["object"] == "0":
            _record_grid._save(
                args.output / "grasp.json",
                dict(missing, protocol={"grid": {"index": 0}}),
            )
            raise BrokenProcessPool("native worker stopped")
        if page[0][0]["object"] == "2":
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=size=128x128:rate=25",
                    "-frames:v",
                    "1",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(clip),
                ],
                check=True,
            )
            return [
                observed,
                dict(error="Target did not settle", finished=False, trials=[]),
            ]
        return [abstained]

    monkeypatch.setattr(_record_grid, "_execute", execute)
    args = argparse.Namespace(
        output=tmp_path,
        grid=2,
        grid_side=2,
        grid_pages=None,
        grid_spacing=1.0,
        resume=False,
    )
    report = _record_grid.run_recorded_grid(jobs, tmp_path, args)
    assert not report["complete"] and report["failed_pages"] == [1, 2]
    lost, partial, empty = report["pages"]
    assert lost["cells"][0]["candidate"]["T_object_tcp"] == pose
    assert lost["cells"][1]["status"] == "page_error" and lost["video"] is None
    assert partial["cells"][0]["trial"]["failure_stage"] == "lift"
    assert partial["cells"][1]["error"] == "Target did not settle"
    assert empty["complete"] and empty["video"] is None
    assert report["no_candidate_cases"] == report["physical_trials"] == 1
    assert _record_grid.grid_video_info(tmp_path / report["video"]) == (128, 1)

    def native_failure(*args):
        raise BrokenProcessPool("native worker stopped")

    monkeypatch.setattr(_record_grid, "_execute", native_failure)
    retry = _record_grid.run_recorded_grid(jobs, tmp_path, args)
    assert retry["video"] is None
    assert _record_grid.grid_video_info(tmp_path / retry["previous_video"]) == (128, 1)
    old = json.loads(
        (tmp_path / retry["pages"][1]["previous_attempt_manifest"]).read_text()
    )
    assert old == partial and _record_grid.grid_video_info(tmp_path / old["video"]) == (
        128,
        1,
    )
