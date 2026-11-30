# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------


"""Configuration and measured-evidence contracts for the W1 MPM deployments."""

from __future__ import annotations

from pathlib import Path

import pytest

from embodichain.extensions.robots.dexforce.w1 import DexforceW1Cfg
from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import get_env_spec
from embodichain.lab.sim.cfg import NewtonPhysicsCfg
from embodichain.utils.utility import load_config


@pytest.mark.parametrize(
    ("task", "prefix", "steps", "segment_count", "material_uid"),
    [
        ("pour_rice", "PourRice", 990, 4, "rice"),
        ("cut_bread", "CutBread", 1200, 4, "bread"),
        ("scoop_sand", "ScoopSand", 1980, 12, "material"),
        ("roll_dough", "RollDough", 420, 3, "material"),
    ],
)
def test_w1_workbench_task_resolves_and_preflights(
    task: str,
    prefix: str,
    steps: int,
    segment_count: int,
    material_uid: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The packaged task binds the standard host and validates physical outputs."""
    from embodichain.lab.sim import cfg as simulation_cfg

    repository = Path(__file__).resolve().parents[4]
    reference_body = repository / "tests/fixtures/kinematics/w1_v030_body.urdf"

    def resolve_asset(path: str) -> str:
        if path.startswith("CobotMagicArm/"):
            return str(reference_body)
        return path

    monkeypatch.setattr(simulation_cfg, "get_data_path", resolve_asset)
    monkeypatch.setattr(
        "embodichain.data.urdf.materialize_urdf_subtree",
        lambda *args, **kwargs: reference_body,
    )
    monkeypatch.setattr("embodichain.data.get_data_path", lambda path: path)
    monkeypatch.setattr(
        "embodichain.extensions.robots.dexforce.w1.utils.get_data_path",
        lambda _: str(reference_body),
    )
    path = (
        repository
        / f"embodichain/extensions/tasks/configs/tasks/manipulation/{task}/task.w1_v030.yaml"
    )
    declaration = load_config(path)
    env_id = f"{prefix}-DexforceW1V030-DexUni-v1"
    assert declaration["id"] == env_id
    embodiment_path = path.parent / declaration["embodiment"]["component"]
    assert embodiment_path.stem == "dexforce_w1_030_cobotmagic_v100"
    assert load_config(embodiment_path)["embodiment_id"] == embodiment_path.stem
    cfg = config_to_cfg(declaration, source_path=path)
    spec = get_env_spec(env_id)
    assert spec.cls is EmbodiedEnv
    assert isinstance(cfg.sim_cfg.physics_cfg, NewtonPhysicsCfg)
    assert str(cfg.sim_cfg.physics_cfg.device).startswith("cuda")
    assert cfg.sim_cfg.physics_dt == pytest.approx(1 / 60)
    assert cfg.sim_steps_per_control == 1
    assert cfg.max_episode_steps == steps + 1
    assert isinstance(cfg.robot, DexforceW1Cfg)
    assert cfg.robot.version.value == "v030"
    assert cfg.robot.with_default_eef is False
    assert cfg.robot.fpath is None
    assert {"left_arm", "right_arm", "w1_drives"} <= cfg.robot.control_parts.keys()
    assert cfg.robot.uid == "w1"
    assert cfg.robot.interpolate_joint_targets
    for side in ("left", "right"):
        part = f"{side}_eef"
        binding = cfg.robot.gripper_bindings[part]
        assert binding["defaults"]["catalog_id"] == "CobotMagicV100Gripper"
        assert binding["declaration"]["mode"] == "mounted"
        assert binding["root_link"] == f"{side}_gripper_base"
        assert cfg.robot.control_parts[part] == [
            f"{side.upper()}_JOINT7",
            f"{side.upper()}_JOINT8",
        ]
    assert [Path(item["file_path"]).name for item in cfg.robot.urdf_attachments] == (
        [] if task == "pour_rice" else ["tool.urdf"]
    )
    drives = cfg.robot.joint_drive_props
    assert drives.target_mode == (
        {"w1_drives": 3, "dough_roller_axle": 0}
        if task == "roll_dough"
        else {"w1_drives": 3}
    )
    if task == "roll_dough":
        assert drives.passive_damping == {
            "(?:LEFT|RIGHT)_JOINT[78]": 50.0,
            "dough_roller_axle": 0.00015,
        }
    if task == "cut_bread":
        assert set(cfg.robot.link_attrs) == {"knife_handle", "knife_blade"}
        blade = cfg.robot.link_attrs["knife_blade"].attrs
        assert blade.mass_props.mass == pytest.approx(0.17488333110803905)
        assert blade.collision_props.has_particle_collision is True
        assert blade.material_props.dynamic_friction == pytest.approx(0.03)
    else:
        assert not cfg.robot.link_attrs
    assert [volume.uid for volume in cfg.deformable_object] == [material_uid]
    assert (material_uid, "mass") in cfg.mpm_metrics
    registration = spec.task_program_registration
    compiled = registration.catalog.preflight(cfg.task_program)
    assert compiled.segment_count == segment_count
    assert all(
        (uid, name) in cfg.mpm_metrics
        for evidence in registration.evaluation_conditions.values()
        for field in evidence.required_fields
        for root, uid, name in [field.split("/")]
        if root == "material_points"
    )


def test_fixed_cadence_joint_track_validates_and_reorders() -> None:
    """A track with named columns keeps the authored command under native reordering."""
    from types import SimpleNamespace

    import numpy as np

    from embodichain.lab.task_program.integrations._trajectory_phase import (
        _decode_joint_track,
    )

    config = {
        "control_hz": 60,
        "joint_names": ["b", "a"],
        "positions": [[0.1, 0.2], [0.3, 0.4]],
    }
    track = _decode_joint_track(config, path="joint_track")
    assert track.steps == 1
    np.testing.assert_allclose(
        track.for_robot(SimpleNamespace(dof=2, joint_names=("a", "b"))),
        [[0.2, 0.1], [0.4, 0.3]],
    )
    with pytest.raises(ValueError, match="unique"):
        _decode_joint_track({**config, "joint_names": ["a", "a"]}, path="joint_track")
    with pytest.raises(ValueError, match="exactly 2"):
        _decode_joint_track({**config, "positions": [[0.1], [0.2]]}, path="joint_track")
