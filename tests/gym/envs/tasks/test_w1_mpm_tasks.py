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
    ("task", "prefix", "budget", "segment_count", "material_uid"),
    [
        ("pour_rice", "PourRice", 2001, 4, "rice"),
        ("cut_bread", "CutBread", 2401, 4, "bread"),
        ("scoop_sand", "ScoopSand", 4201, 12, "material"),
        ("roll_dough", "RollDough", 1201, 3, "material"),
    ],
)
def test_w1_workbench_task_resolves_and_preflights(
    task: str,
    prefix: str,
    budget: int,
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
        / f"extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/{task}/task.w1_v030.yaml"
    )
    from embodichain.utils.config_paths import resolve_component_path

    declaration = load_config(path)
    env_id = f"{prefix}-DexforceW1V030-DexUni-v1"
    assert declaration["id"] == env_id
    emb_decl = declaration["embodiment"]
    emb_ref = emb_decl if isinstance(emb_decl, str) else emb_decl["component"]
    embodiment_path = resolve_component_path(
        emb_ref, category="embodiments", base_dir=path.parent
    )
    assert embodiment_path.stem == "dexforce_w1_030_cobotmagic_v100"
    assert load_config(embodiment_path)["embodiment_id"] == embodiment_path.stem
    integration = load_config(path.parent / "task_program/integration.yaml")
    lowerers = integration["runtime_services"]["registered_semantic_lowerers"]
    expected = {
        "pour_rice": {"move_held_object", "pour"},
        "cut_bread": {"material_slice"},
    }.get(task, {"move_end_effector"})
    assert {item["kind"] for item in lowerers} == expected
    assert all("joint_track" not in item for item in lowerers)
    cfg = config_to_cfg(declaration, source_path=path)
    spec = get_env_spec(env_id)
    assert spec.cls is EmbodiedEnv
    assert isinstance(cfg.sim_cfg.physics_cfg, NewtonPhysicsCfg)
    assert str(cfg.sim_cfg.physics_cfg.device).startswith("cuda")
    assert cfg.sim_cfg.physics_dt == pytest.approx(1 / 60)
    assert cfg.sim_steps_per_control == 1
    assert cfg.max_episode_steps == budget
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
    assert [item["file_path"] for item in cfg.robot.urdf_attachments] == (
        [] if task == "pour_rice" else [f"DexUniMpmTaskTools/{task}/tool.urdf"]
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
    pads = cfg.robot.link_attrs["v100_pads"]
    assert set(pads.link_names_expr) == {
        "left_link7",
        "left_link8",
        "right_link7",
        "right_link8",
    }
    assert pads.attrs.collision_props.condim == 4
    assert pads.attrs.material_props.torsional_friction == 0.01
    assert pads.attrs.material_props.dynamic_friction is None
    if task == "cut_bread":
        assert set(cfg.robot.link_attrs) == {"knife_handle", "knife_blade", "v100_pads"}
        blade = cfg.robot.link_attrs["knife_blade"].attrs
        assert blade.mass_props.mass == pytest.approx(0.17488333110803905)
        assert blade.collision_props.has_particle_collision is True
        assert blade.material_props.dynamic_friction == pytest.approx(0.03)
    else:
        assert set(cfg.robot.link_attrs) == {"v100_pads"}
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
