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

"""Native joint-layout/installation task acceptance and persistence qualification."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from embodichain.utils.config_paths import resolve_config_path

_WITHOUT_FCL = """
import importlib.abc, runpy, sys
class NoFCL(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'fcl' or fullname.startswith('fcl.'):
            raise ModuleNotFoundError('FCL is deliberately unavailable')
sys.meta_path.insert(0, NoFCL())
use_recorded_grasps = runpy.run_path('tests/lab/expansion/_grasp_fixtures.py')['use_recorded_grasps']
with use_recorded_grasps(sys.argv[1]):
    sys.argv = ['embodichain', *sys.argv[2:]]
    runpy.run_module('embodichain', run_name='__main__')
"""


def _source_environment(root: Path) -> dict[str, str]:
    """Use the tested checkout for core and extension imports."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        (str(root), str(root / "extensions/src"), env.get("PYTHONPATH", ""))
    )
    env["EMBODICHAIN_SIM_EXIT_PROCESS"] = "0"
    return env


def _check_search(result: subprocess.CompletedProcess[str], output: Path) -> None:
    """Include failed runtime calls when the CLI reports only the search budget."""
    if result.returncode == 0:
        return
    details = result.stdout[-6000:] + result.stderr[-6000:]
    atlas = output / "atlas.json"
    if atlas.is_file():
        for observation in json.loads(atlas.read_text())["atlas"]["observations"]:
            evidence = observation["evaluation"]["evidence"]
            for segment in evidence.get("execution", {}).get("segments", []):
                runtime = segment.get("metadata", {}).get("runtime", {})
                for failure in runtime.get("failures", []):
                    details += "\n" + failure["message"]
    pytest.fail(details)


@pytest.mark.requires_sim
@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.slow
def test_native_joint_search_preserves_actual_start_and_measured_receipts(tmp_path):
    root = Path(__file__).resolve().parents[4]
    source = root / "examples/expansion/scene_robot_feasibility/search.ur5.yaml"
    config = yaml.safe_load(source.read_text())
    for key in ("deployment", "program"):
        config["task_program"][key] = str(
            resolve_config_path(
                config["task_program"][key], base_dir=source.parent
            ).resolve()
        )
    config["search"].update(
        max_candidates=1, max_regions=1, validation_samples=1, max_wall_time_s=180.0
    )
    path = tmp_path / "search.yaml"
    path.write_text(yaml.safe_dump(config))
    output = tmp_path / "output"
    env = _source_environment(root)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _WITHOUT_FCL,
            "cube",
            "search-scene-feasibility",
            "--config",
            str(path),
            "--output",
            str(output),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    _check_search(result, output)
    from embodichain.lab.sim.scene.feasibility import load_feasibility_atlas

    atlas = load_feasibility_atlas(output / "atlas.json")
    assert len(atlas.regions) == 1 and atlas.regions[0].validation_complete
    assert len(atlas.observations) == 2
    assert all(
        o.evaluation.accepted and o.evaluation.committed for o in atlas.observations
    )
    files = list((output / "episodes").glob("*.npz"))
    assert len(files) == 2
    for file in files:
        with np.load(file, allow_pickle=False) as episode:
            metadata = json.loads(str(episode["metadata"]))
            physical = metadata["metadata"]["task_program"]["preparation"][
                "initial_state"
            ]
            robot = next(row for row in physical["entities"] if row["kind"] == "robot")
            assert np.allclose(
                episode["observation/joint_positions"][0],
                robot["qpos"],
                atol=1e-5,
                rtol=0,
            )
            assert (
                metadata["identity"]["initial_state_id"]
                == metadata["metadata"]["task_program"]["initial_state_id"]
            )
            assert (
                episode["actions"].shape[0] + 1
                == episode["observation/joint_positions"].shape[0]
            )
            assert "execution_seed" in metadata["metadata"]
            assert (
                metadata["metadata"]["collision_query"]["backend"]
                == "newton.CollisionPipeline"
            )
            assert (
                metadata["metadata"]["collision_query"]["clearance_scope"]
                == "capped_contact_band"
            )
    session = json.loads((output / "session.json").read_text())
    assert session["counts"]["committed"] == 2


@pytest.mark.requires_sim
@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.slow
def test_native_hand_over_example_requires_transfer_place_and_independent_collision_checks(
    tmp_path,
):
    root = Path(__file__).resolve().parents[4]
    source = root / "examples/expansion/scene_robot_feasibility/search.dual_ur5.yaml"
    config = yaml.safe_load(source.read_text())
    config["task_program"]["deployment"] = str(
        resolve_config_path(
            config["task_program"]["deployment"], base_dir=source.parent
        ).resolve()
    )
    config["search"].update(
        max_candidates=8, max_regions=1, validation_samples=1, max_wall_time_s=600.0
    )
    path = tmp_path / "bimanual.yaml"
    path.write_text(yaml.safe_dump(config))
    output = tmp_path / "bimanual"
    env = _source_environment(root)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _WITHOUT_FCL,
            "bar",
            "search-scene-feasibility",
            "--config",
            str(path),
            "--output",
            str(output),
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=750,
    )
    _check_search(result, output)
    from embodichain.lab.sim.scene.feasibility import load_feasibility_atlas

    atlas = load_feasibility_atlas(output / "atlas.json")
    accepted = [o for o in atlas.observations if o.evaluation.accepted]
    assert accepted and all(o.evaluation.committed for o in accepted)
    for row in accepted:
        validation = row.evaluation.evidence["task_program"]["measured_validation"]
        assert validation and all(c["status"] == "passed" for c in validation)
        events = next(c["detail"] for c in validation if c["check_id"] == "task.events")
        assert (
            "lift" in events
            and "right_holds_left_released" in events
            and "placed_and_released" in events
        )
        assert row.evaluation.evidence["first_runtime_collision"] is None
        assert (
            row.evaluation.evidence["collision_query"]["backend"]
            == "newton.CollisionPipeline"
        )
    files = list((output / "episodes").glob("*.npz"))
    assert len(files) == len(accepted)
    with np.load(files[0], allow_pickle=False) as episode:
        metadata = json.loads(str(episode["metadata"]))
        segments = metadata["metadata"]["execution"]["segments"]
        assert segments and all(
            segment["metadata"]["task_program_id"] == "tabletop_hand_over"
            for segment in segments
        )
        assert episode["actions"].shape[1] == 16
        assert (
            episode["actions"].shape[0] + 1
            == episode["observation/entity/bar"].shape[0]
        )
