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

"""Regression coverage for the affordance CLI deployment setup."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from embodichain.cli import affordance
from embodichain.utils.utility import load_config


def test_label_grasps_uses_deployment_settings_for_external_files(
    tmp_path: Path,
) -> None:
    args = [
        "label-grasps",
        "--gym-config",
        "task.yaml",
        "--physics",
        "newton",
        "--output-dir",
        str(tmp_path),
    ]
    with (
        patch(
            "embodichain.lab.gym.envs.task_program._grasp_preparation.prepare_deployment_grasps"
        ) as prepare,
        patch(
            "embodichain.lab.sim.affordance.grasp.visualization._label_and_record_grasps"
        ) as record,
    ):
        affordance.main(args)
        prepare.assert_called_once_with("task.yaml", "newton", output_dir=tmp_path)
        record.assert_not_called()
        affordance.main([*args, "--record-video"])
        record.assert_called_once_with("task.yaml", tmp_path, physics="newton")
        with pytest.raises(SystemExit) as error:
            affordance.main([*args, "--directions", "1"])
        assert error.value.code == 2
        prepare.assert_called_once()

    with pytest.raises(SystemExit) as error:
        affordance.main(
            [
                "label-grasps",
                "--config",
                "hand.yaml",
                "--output",
                "labels.pt",
                "--record-video",
            ]
        )
    assert error.value.code == 2


def test_precompute_disables_the_ur5_recorder_before_world_creation() -> None:
    """Offline labeling must keep the physics reset event and omit the video camera."""
    deployment = (
        Path(__file__).resolve().parents[2]
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.ur5.yaml"
    )
    with (
        patch(
            "gymnasium.make", side_effect=RuntimeError("scene configuration captured")
        ) as make,
        pytest.raises(RuntimeError, match="scene configuration captured"),
    ):
        affordance.main(["precompute-grasp-cache", "--gym-config", str(deployment)])

    cfg = make.call_args.kwargs["cfg"]
    assert cfg.sim_cfg.render_cfg.renderer == "no-render"
    assert cfg.enable_sensor is False
    assert cfg.events.record_camera is None
    assert (
        cfg.events.expansion_profile_reset.func.__name__
        == "apply_expansion_profile_reset"
    )


def test_label_grasps_loads_the_cohort_program_from_its_expansion_preset(
    tmp_path: Path,
) -> None:
    from embodichain.utils.config_paths import (
        resolve_component_path,
        resolve_config_path,
    )

    task_dir = (
        Path(__file__).resolve().parents[2]
        / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place"
    )
    task = load_config(task_dir / "task.franka.yaml")
    task["environment"] = {
        key: str(task_dir / path) for key, path in task["environment"].items()
    }
    task_program = task["task_program"]
    task_program["program"] = str(
        resolve_config_path(task_program["program"], base_dir=task_dir)
    )
    task_program["execution_policy"] = str(
        resolve_component_path(
            task_program["execution_policy"],
            category="execution_policies",
            base_dir=task_dir,
        )
    )
    if isinstance(task["embodiment"], str):
        task["embodiment"] = str(
            resolve_component_path(
                task["embodiment"], category="embodiments", base_dir=task_dir
            )
        )
    else:
        task["embodiment"]["component"] = str(
            resolve_component_path(
                task["embodiment"]["component"],
                category="embodiments",
                base_dir=task_dir,
            )
        )
    if isinstance(task_program["integration"], str):
        task_program["integration"] = str(
            resolve_config_path(task_program["integration"], base_dir=task_dir)
        )
    else:
        task_program["integration"]["component"] = str(
            resolve_config_path(
                task_program["integration"]["component"], base_dir=task_dir
            )
        )
    task["expansion"] = {"config": "presets/cohort.yaml"}
    deployment = tmp_path / "deployment.json"
    deployment.write_text(json.dumps(task))

    presets = tmp_path / "presets"
    presets.mkdir()
    (presets / "cohort.yaml").write_text(
        "execution: {mode: cohort}\ncollection: {output_dir: episodes}\n"
        "trajectory: {program: single-pick.yaml}\n"
    )
    (presets / "single-pick.yaml").write_text(
        "program_id: repeated_cube_pick_place\ntargets: {}\n"
        "program: {segment: single_pick, steps: {pick: {object: cube}}}\n"
    )
    with (
        patch(
            "gymnasium.make", side_effect=RuntimeError("scene configuration captured")
        ) as make,
        pytest.raises(RuntimeError, match="scene configuration captured"),
    ):
        affordance.main(
            [
                "label-grasps",
                "--gym-config",
                str(deployment),
                "--output-dir",
                str(tmp_path),
            ]
        )

    assert make.call_args.kwargs["cfg"].task_program.program.name == "single_pick"
