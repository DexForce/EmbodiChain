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

"""Tests for atomic-skill tutorial helpers."""

from __future__ import annotations

from contextlib import nullcontext

import importlib
import inspect
import math
import re
import xml.etree.ElementTree as ET
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch

pytestmark = pytest.mark.no_sim

from embodichain.lab.sim.atomic_skills import (
    ArticulationAffordanceGeometry,
    TimedTrajectory,
)
from embodichain.lab.sim.cfg import (
    DefaultPhysicsCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
)
from embodichain.lab.sim.motion.solvers import BaseSolver
from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg
from examples.sim.atomic_skill.dynamic_obstacle_recovery import (
    _animate_obstacle_to_pose,
    _blocking_obstacle_pose,
    _maximum_path_deviation,
    _minimum_cuboid_clearance,
    _obstacle_motion_trigger_command,
)
from examples.sim.atomic_skill.coordinated_pickment import (
    compute_left_to_right_arm_direction,
)
from examples.sim.atomic_skill.scenario import (
    add_dual_tutorial_robot,
    create_dual_tutorial_robot_cfg,
)
from examples.sim.atomic_skill.support import (
    DEFAULT_TUTORIAL_SUN_DIRECTION,
    DEFAULT_TUTORIAL_SUN_INTENSITY,
    NEWTON_GRASP_CONTACT_DAMPING,
    NEWTON_GRASP_CONTACT_STIFFNESS,
    NEWTON_GRASP_ROLLING_FRICTION,
    NEWTON_GRASP_TORSIONAL_FRICTION,
    NEWTON_NATIVE_CONTACT_DIMENSION,
    ROBOTIQ_2F_140_TCP,
    ROBOTIQ_HAND_JOINT_PATTERN,
    TUTORIAL_PLANNERS,
    TUTORIAL_ROBOTS,
    add_tutorial_robot,
    TutorialPlanner,
    broadcast_pose_batch,
    broadcast_waypoint_pose_batch,
    clone_local_pose_from_first_env,
    configure_newton_gripper_contacts,
    configure_newton_link_contacts,
    create_antipodal_semantics,
    create_curobo_motion_generator,
    create_franka_panda_robot_cfg,
    create_tutorial_rigid_body_physics,
    create_parallel_jaw_grasp_pose_generator,
    create_tutorial_argument_parser,
    create_tutorial_motion_generator,
    create_tutorial_simulation,
    create_tutorial_robot_cfg,
    create_ur10_robotiq_robot_cfg,
    create_ur5_gripper_robot_cfg,
    get_hand_open_close_qpos,
    handle_validation_attrs,
    replay_trajectory,
    sample_simulation,
    should_open_tutorial_window,
    should_wait_for_tutorial_input,
)

PHYSICS_DT = 0.1
MOVE_DURATION = 0.25
Y_OFFSET = 0.18
EXPECTED_STEP_COUNT = 3
CUBOID_SIZE = (0.2, 0.2, 0.2)
STRICT_RECOVERY_TRACKING_ERROR = 0.1
STRICT_RECOVERY_SPHERE_DENSITY = 0.3
STRICT_RECOVERY_MINIMUM_CLEARANCE = 0.005
FRANKA_TUTORIAL_BASE_ROTATION = (0.0, 0.0, 180.0)
DUAL_FRANKA_MOUNT_X_AXIS = torch.tensor([0.0, -1.0, 0.0])
UR_RUNTIME_QPOS_LIMITS = torch.tensor([[-2.0 * math.pi, 2.0 * math.pi]] * 6)
PGI_TUTORIAL_TCP = torch.tensor(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.17],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
ATOMIC_ACTION_TUTORIAL_MODULES = (
    "assemble",
    "axis_align",
    "control_dt",
    "coordinated_pickment",
    "coordinated_placement",
    "dynamic_obstacle_recovery",
    "handover",
    "move_end_effector",
    "move_held_object_cup",
    "move_joint",
    "moving_target_recovery",
    "open_door",
    "pickup",
    "place",
    "pour",
    "press",
    "slide",
    "twist",
)
RIGID_SCENE_TUTORIAL_MODULES = (
    "assemble",
    "axis_align",
    "coordinated_placement",
    "handover",
    "move_held_object_cup",
    "pickup",
    "place",
    "pour",
)
STATIC_POSE_TUTORIAL_MODULES = (
    "coordinated_pickment",
    "press",
    "slide",
    "twist",
)
EXPLICIT_SCENE_LIFECYCLE_TUTORIAL_MODULES = (
    "dynamic_obstacle_recovery",
    "moving_target_recovery",
    "open_door",
)
SCENE_FREE_TUTORIAL_MODULES = (
    "control_dt",
    "move_end_effector",
    "move_joint",
)
TUTORIAL_PRISMATIC_JOINT_AXIS = torch.tensor([2.0, 2.0, 1.0])
TUTORIAL_REVOLUTE_JOINT_AXIS = torch.tensor([-1.0, 2.0, 2.0])
TUTORIAL_REVOLUTE_AXIS_ORIGIN = torch.tensor([0.75, -0.5, 0.25])


def _tutorial_axis_geometry(
    neighbor_offset: tuple[float, float, float],
) -> dict[str, torch.Tensor]:
    """Build non-origin target-local geometry for tutorial semantics tests."""
    center = torch.tensor([2.0, -3.0, 4.0])
    target_points = center + torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    non_target_points = (center + torch.tensor(neighbor_offset)).unsqueeze(0)
    return {
        "target_link_point_cloud": target_points,
        "articulation_point_cloud": torch.cat(
            (
                target_points,
                non_target_points,
            )
        ),
        "non_target_articulation_point_cloud": non_target_points,
        "target_link_prismatic_joint_axis": TUTORIAL_PRISMATIC_JOINT_AXIS.clone(),
        "target_link_revolute_joint_axis": TUTORIAL_REVOLUTE_JOINT_AXIS.clone(),
        "target_link_revolute_axis_origin": TUTORIAL_REVOLUTE_AXIS_ORIGIN.clone(),
    }


def _tutorial_articulation_geometry(
    geometry: dict[str, torch.Tensor],
) -> ArticulationAffordanceGeometry:
    """Build the typed adapter result consumed by tutorial semantics."""
    return ArticulationAffordanceGeometry(
        target_link_point_cloud=geometry["target_link_point_cloud"],
        articulation_point_cloud=geometry["articulation_point_cloud"],
        prismatic_joint_axis=geometry["target_link_prismatic_joint_axis"],
        revolute_joint_axis=geometry["target_link_revolute_joint_axis"],
        revolute_axis_origin=geometry["target_link_revolute_axis_origin"],
        non_target_articulation_point_cloud=geometry[
            "non_target_articulation_point_cloud"
        ],
    )


class _TutorialArticulation:
    """Minimal articulation surface used by automatic-axis tutorial tests."""

    def __init__(self, geometry: dict[str, torch.Tensor]) -> None:
        self.device = torch.device("cpu")
        self.geometry = geometry
        self.cfg = SimpleNamespace(
            init_qpos=(0.0,),
            body_scale=(1.0, 1.0, 1.0),
            link_attrs={},
            attrs=RigidBodyPhysicsCfg(
                material_props=RigidBodyMaterialCfg(static_friction=0.9)
            ),
        )
        self.joint_names = ("target_joint",)

    def get_mass(self, link_name: str, *, env_ids: list[int]) -> torch.Tensor:
        assert link_name == "large_handle_bar"
        return torch.full((len(env_ids),), 0.12)

    def get_link_vert_face(self, link_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        del link_name
        return (
            self.geometry["target_link_point_cloud"],
            torch.tensor(
                [
                    [0, 2, 4],
                    [2, 1, 4],
                    [1, 3, 4],
                    [3, 0, 4],
                    [2, 0, 5],
                    [1, 2, 5],
                    [3, 1, 5],
                    [0, 3, 5],
                ]
            ),
        )

    def get_link_pose(self, link_name: str, *, to_matrix: bool) -> torch.Tensor:
        del link_name
        assert to_matrix is True
        return torch.eye(4).unsqueeze(0)


def _run_obstacle_animation(*, pace_wall_time: bool) -> tuple[MagicMock, MagicMock]:
    obstacle = MagicMock()
    adapter = MagicMock()
    adapter.physics_dt = PHYSICS_DT
    start_pose = torch.eye(4).unsqueeze(0)
    start_pose[:, 1, 3] = -0.2
    target_pose = start_pose.clone()
    target_pose[:, 1, 3] += Y_OFFSET

    result = _animate_obstacle_to_pose(
        obstacle,
        adapter,
        start_pose,
        target_pose=target_pose,
        duration=MOVE_DURATION,
        pace_wall_time=pace_wall_time,
    )

    assert torch.equal(result, target_pose)
    assert result.data_ptr() != target_pose.data_ptr()
    return obstacle, adapter


def test_atomic_skill_tutorial_uses_native_dexuni_settings() -> None:
    module = importlib.import_module("examples.sim.atomic_skill.support")

    default_cfg = module._tutorial_physics_cfg("default")
    newton_cfg = module._tutorial_physics_cfg("newton")
    revo1_cfg = module._tutorial_physics_cfg("newton", gripper="revo1")

    assert isinstance(default_cfg, DefaultPhysicsCfg)
    assert revo1_cfg.solver_cfg["solver_type"] == "dexuni"
    assert revo1_cfg.solver_cfg["coupling"] == "two_way"
    assert revo1_cfg.solver_cfg["vbd_options"]["rigid_contact_history"]
    assert isinstance(newton_cfg, NewtonPhysicsCfg)
    assert newton_cfg.num_substeps == 20
    assert newton_cfg.collision_cfg is None
    assert newton_cfg.solver_cfg == {
        "solver_type": "dexuni",
        "mujoco_options": {
            "solver": "newton",
            "integrator": "implicitfast",
            "iterations": 20,
            "ls_iterations": 100,
            "cone": "elliptic",
            "impratio": 1_000.0,
            "enable_multiccd": True,
        },
    }

    dexsim_cfg = newton_cfg.to_dexsim_cfg(gpu_id=0)
    assert dexsim_cfg.solver_cfg.solver_type == "dexuni"
    assert (
        dexsim_cfg.solver_cfg.mujoco_options == newton_cfg.solver_cfg["mujoco_options"]
    )
    assert dexsim_cfg.solver_cfg.vbd_options == {}
    assert dexsim_cfg.collision_pipeline_cfg is None


@pytest.mark.parametrize(
    (
        "module_name",
        "factory_name",
        "link_name",
        "axis_field",
        "neighbor_offset",
        "expected_axis",
    ),
    (
        (
            "slide",
            "create_drawer_semantics",
            "large_handle_bar",
            "translation_axis",
            (1.0, 1.0, 0.5),
            (2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0),
        ),
        (
            "press",
            "create_button_semantics",
            "button_link",
            "press_axis",
            (-1.0, -1.0, -0.5),
            (-2.0 / 3.0, -2.0 / 3.0, -1.0 / 3.0),
        ),
        (
            "twist",
            "create_knob_semantics",
            "knob_link",
            "twist_axis",
            (0.5, -1.0, -1.0),
            (1.0 / 3.0, -2.0 / 3.0, -2.0 / 3.0),
        ),
    ),
)
def test_articulation_tutorial_semantics_resolve_signed_parent_joint_axis(
    module_name: str,
    factory_name: str,
    link_name: str,
    axis_field: str,
    neighbor_offset: tuple[float, float, float],
    expected_axis: tuple[float, float, float],
) -> None:
    module = importlib.import_module(f"examples.sim.atomic_skill.{module_name}")
    geometry = _tutorial_axis_geometry(neighbor_offset)
    sampled_geometry = _tutorial_articulation_geometry(geometry)
    articulation = _TutorialArticulation(geometry)

    with (
        patch.object(module, "Articulation", _TutorialArticulation),
        patch.object(
            module,
            "sample_initial_articulation_geometry",
            return_value=sampled_geometry,
        ) as sampler,
    ):
        result = getattr(module, factory_name)(articulation)

    semantics = result[0] if isinstance(result, tuple) else result
    sampler.assert_called_once_with(
        articulation,
        link_name,
        initial_qpos=articulation.cfg.init_qpos,
        initial_qpos_joint_names=articulation.joint_names,
        body_scale=articulation.cfg.body_scale,
    )
    expected_geometry = sampled_geometry.to_object_geometry()
    assert set(semantics.geometry) == set(expected_geometry)
    for key, expected_value in expected_geometry.items():
        assert torch.equal(semantics.geometry[key], expected_value)
    assert torch.allclose(
        getattr(semantics.affordance, axis_field),
        torch.tensor(expected_axis),
        atol=1.0e-6,
    )
    if module_name == "slide":
        assert semantics.affordance.mesh_scope == "link"
        attrs = semantics.affordance.validation_attrs
        assert attrs["mass_props"]["mass"] == pytest.approx(0.12)
        assert attrs["material_props"]["static_friction"] == 0.9
    elif module_name == "press":
        assert semantics.affordance.press_position == pytest.approx((2.5, -2.5, 4.0))
    elif module_name == "twist":
        assert semantics.affordance.axis_origin == pytest.approx(
            tuple(float(value) for value in TUTORIAL_REVOLUTE_AXIS_ORIGIN)
        )


def test_should_wait_for_tutorial_input_is_disabled_for_headless_modes() -> None:
    assert (
        should_wait_for_tutorial_input(
            Namespace(
                auto_play=False,
                headless=True,
                diagnose_plan=False,
                headless_play=False,
            )
        )
        is False
    )
    assert (
        should_wait_for_tutorial_input(
            Namespace(
                auto_play=False,
                headless=False,
                viser=True,
                diagnose_plan=False,
                headless_play=False,
            )
        )
        is False
    )
    assert (
        should_wait_for_tutorial_input(
            Namespace(
                auto_play=False,
                headless=False,
                diagnose_plan=True,
                headless_play=False,
            )
        )
        is False
    )
    assert (
        should_wait_for_tutorial_input(
            Namespace(
                auto_play=False,
                headless=False,
                diagnose_plan=False,
                headless_play=True,
            )
        )
        is False
    )


def test_viser_does_not_open_native_tutorial_window() -> None:
    args = Namespace(
        headless=False,
        viser=True,
        diagnose_plan=False,
        headless_play=False,
    )

    assert not should_open_tutorial_window(args)


def test_broadcast_pose_batch_repeats_single_pose_for_each_env() -> None:
    pose = torch.eye(4, dtype=torch.float32)

    batched = broadcast_pose_batch(pose, num_envs=3)

    assert batched.shape == (3, 4, 4)
    assert torch.allclose(batched[0], pose)
    assert torch.allclose(batched[1], pose)
    assert torch.allclose(batched[2], pose)


def test_broadcast_waypoint_pose_batch_repeats_waypoints_for_each_env() -> None:
    waypoints = torch.stack(
        [torch.eye(4, dtype=torch.float32), 2.0 * torch.eye(4, dtype=torch.float32)],
        dim=0,
    )

    batched = broadcast_waypoint_pose_batch(waypoints, num_envs=2)

    assert batched.shape == (2, 2, 4, 4)
    assert torch.allclose(batched[0], waypoints)
    assert torch.allclose(batched[1], waypoints)


def test_clone_local_pose_from_first_env_sets_shared_pose() -> None:
    first_pose = torch.eye(4, dtype=torch.float32)
    first_pose[0, 3] = 0.2
    poses = torch.stack(
        [
            first_pose,
            2.0 * torch.eye(4, dtype=torch.float32),
            3.0 * torch.eye(4, dtype=torch.float32),
        ],
        dim=0,
    )
    entity = MagicMock()
    entity.get_local_pose.return_value = poses

    shared = clone_local_pose_from_first_env(entity)

    expected = first_pose.unsqueeze(0).repeat(3, 1, 1)
    assert torch.allclose(shared, expected)
    entity.set_local_pose.assert_called_once()
    assert torch.allclose(entity.set_local_pose.call_args.args[0], expected)


def test_create_antipodal_semantics_keeps_mesh_data_on_affordance(
    mounted_robot,
) -> None:
    vertices = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    triangles = torch.tensor([[0, 1, 1]])
    obj = MagicMock()
    obj.uid = "cube"
    obj.cfg.shape = MeshCfg(
        fpath="cube.obj",
        collision=MeshCollisionCfg(approximation="convex_decomposition", max_hulls=16),
    )
    obj.cfg.attrs = RigidBodyPhysicsCfg()
    obj.get_vertices.return_value = vertices.unsqueeze(0)
    obj.get_triangles.return_value = triangles.unsqueeze(0)

    semantics = create_antipodal_semantics(obj, label="cube")

    assert semantics.entity_id == "cube"
    assert semantics.label == "cube"
    assert semantics.geometry == {}
    assert semantics.affordance.validation_attrs["collision"]["max_hulls"] == 16
    assert torch.equal(semantics.affordance.mesh_vertices, vertices)
    assert torch.equal(semantics.affordance.mesh_triangles, triangles)
    assert not hasattr(semantics.affordance, "generator_cfg")

    robot = mounted_robot("ur5")
    leader = "gripper_finger1_joint_1"
    robot.cfg.joint_drive_props.max_effort[leader] = 20.0
    generator = create_parallel_jaw_grasp_pose_generator(
        n_sample=64,
        force_refresh=True,
        robot=robot,
    )
    assert (
        generator.validated_labels.hand["joint_drive_props"]["max_effort"][leader]
        == 20.0
    )
    assert generator.algorithm_cfg.sample_count == 64
    assert generator.annotation_cfg.force_refresh is True
    assert generator.gripper_data["model_id"] == "dh_pgi_140_80"


def test_franka_tutorial_config_uses_ur5_gripper_component() -> None:
    ur5_cfg = create_ur5_gripper_robot_cfg()
    franka_cfg = create_franka_panda_robot_cfg()

    assert franka_cfg.urdf_cfg.components["hand"]["urdf_path"] == (
        ur5_cfg.urdf_cfg.components["hand"]["urdf_path"]
    )
    assert franka_cfg.urdf_cfg.components["arm"]["urdf_path"].endswith(
        "/Franka/Panda/Panda.urdf"
    )
    assert franka_cfg.init_qpos[-2:] == [0.0, 0.0]
    assert franka_cfg.init_rot == FRANKA_TUTORIAL_BASE_ROTATION
    for property_name in ("stiffness", "damping", "max_effort"):
        ur5_values = getattr(ur5_cfg.joint_drive_props, property_name)
        franka_values = getattr(franka_cfg.joint_drive_props, property_name)
        assert franka_values["gripper_finger1_joint_1"] == (
            ur5_values["gripper_finger1_joint_1"]
        )
        assert "fr3_finger_joint[1-2]" not in franka_values


def test_place_waypoints_are_rigid_transforms() -> None:
    from examples.sim.atomic_skill.place import make_place_eef_poses

    poses = make_place_eef_poses(torch.device("cpu"))
    rotation = poses[:, :3, :3]
    torch.testing.assert_close(
        rotation.transpose(-1, -2) @ rotation,
        torch.eye(3).expand(len(poses), 3, 3),
        rtol=0.0,
        atol=1e-6,
    )
    torch.testing.assert_close(
        torch.linalg.det(rotation), torch.ones(len(poses)), rtol=0.0, atol=1e-6
    )


def test_coordinated_placement_preserves_baseline_scene_frames() -> None:
    from examples.sim.atomic_skill import coordinated_placement as module
    from embodichain.utils.math import matrix_from_euler

    for angles in (module.TABLE_INIT_ROT, module.PAN_INIT_ROT):
        rotation = matrix_from_euler(torch.tensor(angles).deg2rad(), "XYZ")
        assert float(rotation[2, 2]) > 0.999
    assert module.TABLE_TOP_Z - module.ROBOT_INIT_POS[2] == pytest.approx(
        module.BASELINE_TABLE_TOP_Z - module.BASELINE_ROBOT_INIT_POS[2]
    )


def test_placement_mesh_cache_preserves_authored_axes_and_texture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import trimesh
    from PIL import Image
    from examples.sim.atomic_skill import coordinated_placement as module

    mesh = trimesh.creation.box(extents=(0.1, 0.2, 0.3))
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=torch.zeros((len(mesh.vertices), 2)).numpy(),
        image=Image.new("RGB", (2, 2), (210, 70, 15)),
    )
    source = tmp_path / "asset.glb"
    mesh.export(source)
    monkeypatch.setattr(module, "resolve_cached_data_path", lambda _: str(source))
    monkeypatch.setattr(
        module, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(tmp_path / "cache")
    )

    path = Path(module._placement_mesh_path("asset.glb"))
    loaded = trimesh.load(path, force="mesh", process=False)
    torch.testing.assert_close(
        torch.as_tensor(loaded.bounds.copy()),
        torch.tensor([[-0.05, -0.1, -0.15], [0.05, 0.1, 0.15]], dtype=torch.float64),
        atol=1e-7,
        rtol=0,
    )
    assert loaded.visual.material.image.getpixel((0, 0))[:3] == (210, 70, 15)
    loader = MagicMock(side_effect=AssertionError("Cached mesh must not be reloaded"))
    monkeypatch.setattr(module.trimesh, "load", loader)
    assert module._placement_mesh_path("asset.glb") == str(path)
    loader.assert_not_called()


@pytest.mark.parametrize("is_newton_backend", [False, True])
def test_rubiks_cube_initialization_clears_supported_scope_and_keeps_lock(
    monkeypatch: pytest.MonkeyPatch, is_newton_backend: bool
) -> None:
    from examples.sim.atomic_skill import pickup_rubiks_cube as module

    cleared = []
    cube = SimpleNamespace(locked=False, clear_dynamics=lambda: cleared.append("cube"))

    def reset_world():
        cleared.append("world")
        cube.locked = False

    def update(*, step):
        assert cube.locked

    sim = SimpleNamespace(
        is_newton_backend=is_newton_backend,
        add_articulation=lambda **kwargs: cube,
        prepare=lambda: None,
        update=update,
        reset_objects_state=reset_world,
    )
    monkeypatch.setattr(module.Path, "is_file", lambda _: True)
    monkeypatch.setattr(
        module, "lock_turn_joint", lambda obj: setattr(obj, "locked", True)
    )

    assert module.create_pick_object(sim, "/tmp/cube.usdc") is cube
    assert cube.locked
    assert cleared == (["world"] if is_newton_backend else ["cube"])


def test_ur5_and_franka_configs_share_place_binding_contract() -> None:
    configs = (
        create_ur5_gripper_robot_cfg(),
        create_franka_panda_robot_cfg(),
    )

    assert all(set(cfg.control_parts) == {"arm", "eef"} for cfg in configs)
    assert all(set(cfg.solver_cfg) == {"arm"} for cfg in configs)
    assert configs[0].control_parts["eef"] == configs[1].control_parts["eef"]
    from examples.sim.atomic_skill.tcp_presets import sample_tool_tcp

    for robot_type, cfg in zip(("ur5", "franka"), configs, strict=True):
        assert torch.allclose(
            torch.as_tensor(cfg.solver_cfg["arm"].tcp),
            torch.as_tensor(sample_tool_tcp(robot_type)),
        )


def test_ur10_robotiq_config_matches_six_active_hand_joints_and_tcp() -> None:
    cfg = create_ur10_robotiq_robot_cfg()
    hand_urdf = cfg.urdf_cfg.components["hand"]["urdf_path"]
    active_hand_joints = [
        joint.attrib["name"]
        for joint in ET.parse(hand_urdf).getroot().findall("joint")
        if joint.attrib.get("type") != "fixed"
    ]

    assert cfg.control_parts["eef"] == [ROBOTIQ_HAND_JOINT_PATTERN]
    assert len(active_hand_joints) == 6
    assert all(
        re.fullmatch(ROBOTIQ_HAND_JOINT_PATTERN, joint_name)
        for joint_name in active_hand_joints
    )
    assert len(cfg.init_qpos) == 12
    assert cfg.init_qpos[-6:] == [0.0] * 6
    assert torch.allclose(
        torch.as_tensor(cfg.solver_cfg["arm"].tcp),
        torch.as_tensor(ROBOTIQ_2F_140_TCP),
    )


@pytest.mark.parametrize(
    "factory",
    (create_ur5_gripper_robot_cfg, create_ur10_robotiq_robot_cfg),
)
def test_ur_tutorial_solvers_use_runtime_joint_limits(factory) -> None:
    cfg = factory()

    assert torch.allclose(
        torch.as_tensor(cfg.solver_cfg["arm"].user_qpos_limits),
        UR_RUNTIME_QPOS_LIMITS,
    )


@pytest.mark.parametrize(
    "factory",
    (create_ur5_gripper_robot_cfg, create_ur10_robotiq_robot_cfg),
)
def test_ur_tutorial_solver_limits_skip_noop_hard_limit_warning(factory) -> None:
    cfg = factory()
    solver_limits = torch.as_tensor(cfg.solver_cfg["arm"].user_qpos_limits)
    solver = SimpleNamespace(
        lower_qpos_limits=solver_limits[:, 0].clone(),
        upper_qpos_limits=solver_limits[:, 1].clone(),
    )

    with patch(
        "embodichain.lab.sim.motion.solvers.base_solver.logger.log_warning"
    ) as warning:
        BaseSolver.update_with_robot_limit(solver, UR_RUNTIME_QPOS_LIMITS)

    assert not warning.called


@pytest.mark.parametrize(
    ("robot_type", "arm_dof", "solver_name", "hand_pattern", "expected_tcp"),
    (
        ("ur5", 6, "URSolverCfg", "gripper_finger1_joint_1", None),
        ("franka", 7, "FEPSolverCfg", "gripper_finger1_joint_1", None),
        (
            "ur10",
            6,
            "URSolverCfg",
            ROBOTIQ_HAND_JOINT_PATTERN,
            ROBOTIQ_2F_140_TCP,
        ),
    ),
)
def test_dual_tutorial_configs_share_hand_binding_contract(
    robot_type: str,
    arm_dof: int,
    solver_name: str,
    hand_pattern: str,
    expected_tcp: tuple[tuple[float, ...], ...] | None,
) -> None:
    single_cfg = create_tutorial_robot_cfg(robot_type)
    dual_cfg = create_dual_tutorial_robot_cfg(
        robot_type=robot_type,
        uid=f"test_{robot_type}",
        urdf_name=f"test_dual_{robot_type}",
        tcp_z=0.121,
    )
    if expected_tcp is None:
        expected_tcp_tensor = PGI_TUTORIAL_TCP.clone()
        expected_tcp_tensor[2, 3] = 0.121
    else:
        expected_tcp_tensor = torch.as_tensor(expected_tcp)

    assert tuple(dual_cfg.urdf_cfg.components) == (
        "left_arm",
        "right_arm",
        "left_hand",
        "right_hand",
    )
    expected_arm_home = list(single_cfg.init_qpos[:arm_dof])
    assert dual_cfg.init_qpos[: 2 * arm_dof : 2] == expected_arm_home
    assert dual_cfg.init_qpos[1 : 2 * arm_dof : 2] == expected_arm_home
    for side in ("left", "right"):
        assert len(dual_cfg.control_parts[f"{side}_arm"]) == arm_dof
        assert dual_cfg.control_parts[f"{side}_eef"] == [f"{side}_{hand_pattern}"]
        assert dual_cfg.urdf_cfg.components[f"{side}_hand"]["urdf_path"] == (
            single_cfg.urdf_cfg.components["hand"]["urdf_path"]
        )
        solver = dual_cfg.solver_cfg[f"{side}_arm"]
        assert type(solver).__name__ == solver_name
        assert torch.allclose(torch.as_tensor(solver.tcp), expected_tcp_tensor)
        assert solver.user_qpos_limits == single_cfg.solver_cfg["arm"].user_qpos_limits

    if robot_type == "ur10":
        assert len(dual_cfg.init_qpos) == 24
        assert dual_cfg.init_qpos[-12:] == [0.0] * 12


@pytest.mark.parametrize("stabilizer", [None, True])
def test_dual_scene_mimic_stabilization_is_explicit(stabilizer: bool | None) -> None:
    sim = SimpleNamespace(is_newton_backend=True, add_robot=lambda *, cfg: cfg)
    cfg = add_dual_tutorial_robot(
        sim,
        robot_type="ur5",
        uid="test_dual_mimic",
        urdf_name="test_dual_mimic",
        newton_mimic_stabilizer=stabilizer,
    )
    assert cfg.root_props.newton_mimic_stabilizer is (stabilizer is True)


@pytest.mark.parametrize("robot_type", ("ur5", "ur10"))
def test_dual_pytorch_ur_tutorial_solvers_preserve_runtime_joint_limits(
    robot_type: str,
) -> None:
    cfg = create_dual_tutorial_robot_cfg(
        robot_type=robot_type,
        uid=f"test_{robot_type}_pytorch",
        urdf_name=f"test_dual_{robot_type}_pytorch",
        tcp_z=0.121,
        solver="pytorch",
    )

    for side in ("left", "right"):
        assert torch.allclose(
            torch.as_tensor(cfg.solver_cfg[f"{side}_arm"].user_qpos_limits),
            UR_RUNTIME_QPOS_LIMITS,
        )


def test_dual_franka_mount_preserves_single_arm_facing_direction() -> None:
    cfg = create_dual_tutorial_robot_cfg(
        robot_type="franka",
        uid="test_franka_orientation",
        urdf_name="test_dual_franka_orientation",
        tcp_z=0.121,
    )

    for side in ("left", "right"):
        mount = torch.as_tensor(
            cfg.urdf_cfg.components[f"{side}_arm"]["transform"],
            dtype=torch.float32,
        )
        assert torch.allclose(
            mount[:3, 0],
            DUAL_FRANKA_MOUNT_X_AXIS,
            atol=1e-6,
        )


def test_hand_commands_cover_all_six_robotiq_joints_with_mimic_directions() -> None:
    robot = MagicMock()
    robot.device = torch.device("cpu")
    robot.cfg.control_parts = {
        "left_eef": [
            "left_finger_joint",
            "left_left_inner_knuckle_joint",
            "left_left_inner_finger_joint",
            "left_right_outer_knuckle_joint",
            "left_right_inner_knuckle_joint",
            "left_right_inner_finger_joint",
        ]
    }
    robot.get_qpos_limits.return_value = torch.tensor(
        [
            [
                [0.0, 0.7],
                [-0.8757, 0.8757],
                [-0.8757, 0.8757],
                [-0.725, 0.725],
                [-0.8757, 0.8757],
                [-0.8757, 0.8757],
            ]
        ]
    )

    hand_open, hand_close = get_hand_open_close_qpos(
        robot,
        hand_control_part="left_eef",
        close_qpos=0.4,
    )

    assert torch.allclose(hand_open, torch.zeros(6))
    assert torch.allclose(
        hand_close,
        torch.tensor([0.4, -0.4, 0.4, -0.4, -0.4, 0.4]),
    )


def test_curobo_motion_generator_factory_selects_curobo_backend() -> None:
    robot = MagicMock(uid="tutorial_robot")

    with patch(
        "examples.sim.atomic_skill.support.MotionGenerator"
    ) as motion_generator_cls:
        result = create_curobo_motion_generator(robot, use_cuda_graph=False)

    cfg = motion_generator_cls.call_args.kwargs["cfg"]
    assert result is motion_generator_cls.return_value
    assert cfg.planner_cfg.planner_type == "curobo"
    assert cfg.planner_cfg.robot_uid == "tutorial_robot"
    assert cfg.planner_cfg.use_cuda_graph is False


def test_tutorial_rigid_body_physics_groups_backend_specific_properties() -> None:
    physics = create_tutorial_rigid_body_physics(
        mass=0.05,
        static_friction=0.8,
        dynamic_friction=0.4,
        restitution=0.1,
        linear_damping=0.2,
        angular_damping=0.3,
        max_depenetration_velocity=1.5,
        enable_ccd=True,
        min_position_iters=4,
        min_velocity_iters=2,
        contact_offset=0.01,
        rest_offset=0.001,
    )

    assert physics.mass_props.mass == 0.05
    assert physics.material_props.static_friction == 0.8
    assert physics.material_props.dynamic_friction == 0.4
    assert physics.material_props.restitution == 0.1
    assert physics.rigid_props.linear_damping == 0.2
    assert physics.rigid_props.angular_damping == 0.3
    assert physics.rigid_props.max_depenetration_velocity == 1.5
    assert physics.rigid_props.enable_ccd is True
    assert physics.rigid_props.min_position_iters == 4
    assert physics.rigid_props.min_velocity_iters == 2
    assert physics.collision_props.contact_offset == 0.01
    assert physics.collision_props.rest_offset == 0.001


def test_tutorial_rigid_body_physics_adds_only_newton_contact_response() -> None:
    empty_physics = create_tutorial_rigid_body_physics()
    default_physics = create_tutorial_rigid_body_physics(
        static_friction=0.8,
        dynamic_friction=0.4,
    )
    newton_physics = create_tutorial_rigid_body_physics(
        static_friction=0.8,
        dynamic_friction=0.4,
        newton_contact=True,
    )

    assert empty_physics.material_props is None
    assert type(default_physics.material_props) is RigidBodyMaterialCfg
    assert type(newton_physics.material_props) is NewtonRigidBodyMaterialCfg
    assert newton_physics.material_props.static_friction == pytest.approx(0.8)
    assert newton_physics.material_props.dynamic_friction == pytest.approx(0.4)
    assert newton_physics.material_props.ke == pytest.approx(
        NEWTON_GRASP_CONTACT_STIFFNESS
    )
    assert newton_physics.material_props.kd == pytest.approx(
        NEWTON_GRASP_CONTACT_DAMPING
    )
    assert newton_physics.material_props.torsional_friction == pytest.approx(
        NEWTON_GRASP_TORSIONAL_FRICTION
    )
    assert newton_physics.material_props.rolling_friction == pytest.approx(
        NEWTON_GRASP_ROLLING_FRICTION
    )
    assert newton_physics.collision_props.condim == NEWTON_NATIVE_CONTACT_DIMENSION
    assert default_physics.collision_props is None


def test_sample_keeps_its_own_simulation_alive_through_validation() -> None:
    manager = MagicMock()
    sim = manager.__enter__.return_value
    sim.update.side_effect = KeyboardInterrupt
    args = Namespace(run=MagicMock(), keep_alive=True)
    with patch(
        "examples.sim.atomic_skill.support.create_tutorial_simulation",
        return_value=manager,
    ):
        with sample_simulation(args) as active:
            assert active is sim
            args.run.validate_variants.assert_not_called()
    args.run.validate_variants.assert_called_once_with()
    sim.update.assert_called_once_with(step=1)
    manager.__exit__.assert_called_once()


@pytest.mark.parametrize("planner", TUTORIAL_PLANNERS)
def test_tutorial_motion_generator_factory_selects_requested_backend(
    planner: TutorialPlanner,
) -> None:
    robot = MagicMock(uid="tutorial_robot")

    with patch(
        "examples.sim.atomic_skill.support.MotionGenerator"
    ) as motion_generator_cls:
        result = create_tutorial_motion_generator(robot, planner)

    cfg = motion_generator_cls.call_args.kwargs["cfg"]
    assert result is motion_generator_cls.return_value
    assert cfg.planner_cfg.planner_type == planner
    assert cfg.planner_cfg.robot_uid == "tutorial_robot"


def test_tutorial_motion_generator_factory_rejects_neural_backend() -> None:
    with pytest.raises(ValueError, match="Unsupported tutorial planner"):
        create_tutorial_motion_generator(
            MagicMock(uid="tutorial_robot"), "neural"
        )  # type: ignore[arg-type]


def test_tutorial_motion_generator_factory_defaults_to_trapezoidal() -> None:
    robot = MagicMock(uid="tutorial_robot")

    with patch(
        "examples.sim.atomic_skill.support.MotionGenerator"
    ) as motion_generator_cls:
        create_tutorial_motion_generator(robot)

    cfg = motion_generator_cls.call_args.kwargs["cfg"]
    assert cfg.planner_cfg.planner_type == "trapezoidal"


def test_tutorial_simulation_uses_one_global_sun_light() -> None:
    args = Namespace(num_envs=4, device="cpu", renderer="hybrid")
    simulation = MagicMock()

    with (
        patch(
            "examples.sim.atomic_skill.support.SimulationManager",
            return_value=simulation,
        ),
        patch("examples.sim.atomic_skill.support.SimulationManagerCfg"),
        patch("examples.sim.atomic_skill.support.RenderCfg"),
        patch("examples.sim.atomic_skill.support.LightCfg") as light_cfg,
        patch("examples.sim.atomic_skill.support.visualization_cfg_from_args"),
    ):
        result = create_tutorial_simulation(args)

    assert result is simulation
    simulation.add_light.assert_called_once_with(cfg=light_cfg.return_value)
    light_kwargs = light_cfg.call_args.kwargs
    assert light_kwargs["uid"] == "main_light"
    assert light_kwargs["light_type"] == "sun"
    assert light_kwargs["intensity"] == DEFAULT_TUTORIAL_SUN_INTENSITY
    assert light_kwargs["direction"] == DEFAULT_TUTORIAL_SUN_DIRECTION
    assert "init_pos" not in light_kwargs


@pytest.mark.parametrize("robot_type", ("ur5", "franka", "ur10"))
def test_tutorial_robot_configs_keep_gravity_enabled(robot_type: str) -> None:
    cfg = create_tutorial_robot_cfg(robot_type)

    # Grouped physics configs use ``None`` to preserve the source/backend
    # default (which is enabled for these tutorial URDFs). An explicit
    # Default-only gravity override would be rejected by Newton.
    rigid_props = cfg.attrs.rigid_props
    assert rigid_props is None or rigid_props.has_gravity is not False


def test_shared_robot_selection_keeps_ur5_default_and_accepts_all_variants() -> None:
    parser = create_tutorial_argument_parser("test parser")
    default_args = parser.parse_args([])
    franka_args = parser.parse_args(["--robot", "franka"])
    ur10_args = parser.parse_args(["--robot", "ur10"])
    trapezoidal_args = parser.parse_args(["--planner", "trapezoidal"])

    assert TUTORIAL_ROBOTS == ("ur5", "franka", "ur10")
    assert TUTORIAL_PLANNERS == ("toppra", "trapezoidal", "curobo")
    assert default_args.robot == "ur5"
    assert franka_args.robot == "franka"
    assert ur10_args.robot == "ur10"
    assert default_args.planner == "trapezoidal"
    assert trapezoidal_args.planner == "trapezoidal"


def test_shared_tutorial_planner_selection_excludes_neural_backend() -> None:
    parser = create_tutorial_argument_parser("test parser")

    with pytest.raises(SystemExit):
        parser.parse_args(["--planner", "neural"])


def test_handover_tutorial_defaults_to_cpu_for_grasp_planning() -> None:
    module = importlib.import_module("examples.sim.atomic_skill.handover")

    with patch("sys.argv", ["hand_over.py"]):
        args = module.parse_arguments()

    assert args.device == "cpu"
    assert args.physics == "newton"


def test_assemble_tutorial_uses_center_grasp_for_laid_soda_can() -> None:
    module = importlib.import_module("examples.sim.atomic_skill.assemble")

    assert module.PICKUP_OBJECT_PART == "center"
    assert "pick_object_part=PICKUP_OBJECT_PART" in inspect.getsource(
        module.run_assemble_demo
    )


def test_arm_direction_uses_selected_robot_solver_roots() -> None:
    robot = MagicMock()
    robot.cfg.solver_cfg = {
        "left_arm": SimpleNamespace(root_link_name="left_franka_root"),
        "right_arm": SimpleNamespace(root_link_name="right_franka_root"),
    }
    left_pose = torch.eye(4).unsqueeze(0)
    right_pose = torch.eye(4).unsqueeze(0)
    right_pose[0, 1, 3] = 2.0
    robot.get_link_pose.side_effect = (left_pose, right_pose)

    direction = compute_left_to_right_arm_direction(robot, "cpu")

    assert torch.allclose(direction, torch.tensor([0.0, 1.0, 0.0]))
    assert robot.get_link_pose.call_args_list == [
        call(link_name="left_franka_root", env_ids=[0], to_matrix=True),
        call(link_name="right_franka_root", env_ids=[0], to_matrix=True),
    ]


@pytest.mark.parametrize("module_name", ATOMIC_ACTION_TUTORIAL_MODULES)
def test_all_atomic_skill_tutorials_accept_both_robot_choices(
    module_name: str,
) -> None:
    module = importlib.import_module(f"examples.sim.atomic_skill.{module_name}")

    with patch("sys.argv", [f"{module_name}.py"]):
        default_args = module.parse_arguments()
    with patch("sys.argv", [f"{module_name}.py", "--robot", "franka"]):
        franka_args = module.parse_arguments()
    with patch(
        "sys.argv",
        [f"{module_name}.py", "--planner", "trapezoidal"],
    ):
        trapezoidal_args = module.parse_arguments()

    assert default_args.robot == "ur5"
    assert franka_args.robot == "franka"
    expected_planner = (
        "curobo" if module_name == "dynamic_obstacle_recovery" else "trapezoidal"
    )
    assert default_args.planner == expected_planner
    assert trapezoidal_args.planner == "trapezoidal"


@pytest.mark.parametrize("module_name", ("pickup", "place"))
def test_standalone_revo1_defaults_to_ur10_and_accepts_ur5(module_name: str) -> None:
    module = importlib.import_module(f"examples.sim.atomic_skill.{module_name}")
    argv = [f"{module_name}.py", "--gripper", "revo1"]
    with patch("sys.argv", argv):
        assert module.parse_arguments().robot == "ur10"
    with patch("sys.argv", [*argv, "--robot", "ur5"]):
        assert module.parse_arguments().robot == "ur5"


def test_place_tutorial_registers_pick_object_with_simulation_engine_factory() -> None:
    module = importlib.import_module("examples.sim.atomic_skill.place")
    args = Namespace(
        auto_play=True,
        force_reannotate=False,
        n_sample=1,
        no_vis_eef_axis=True,
        robot="ur5",
        physics="default",
    )
    sim = MagicMock()
    sim.device = torch.device("cpu")
    sim.is_newton_backend = False
    sim.sim_config.physics_dt = PHYSICS_DT
    robot = MagicMock()
    robot.get_qpos.return_value = torch.zeros(1, 8)
    obj = MagicMock()
    obj.uid = "cube"
    obj.get_vertices.return_value = [torch.zeros(1, 3)]
    obj.get_triangles.return_value = [torch.zeros(1, 3, dtype=torch.long)]
    engine = MagicMock()
    engine.compile.return_value = SimpleNamespace(plan_success=torch.tensor([False]))

    with (
        patch.object(module, "parse_arguments", return_value=args),
        patch.object(module, "sample_simulation", return_value=nullcontext(sim)),
        patch.object(module, "add_tutorial_robot", return_value=robot),
        patch.object(module, "create_pick_object", return_value=obj),
        patch.object(module, "create_curobo_motion_generator"),
        patch.object(
            module,
            "get_hand_open_close_qpos",
            return_value=(
                torch.zeros(1),
                torch.ones(1),
            ),
        ),
        patch.object(module, "initialize_pre_pick_robot_pose"),
        patch.object(
            module,
            "create_simulation_atomic_skill_engine",
            return_value=engine,
        ) as engine_factory,
        patch.object(module, "create_parallel_jaw_grasp_pose_generator"),
        patch.object(module, "prepare_tutorial_scene", return_value=False),
    ):
        with pytest.raises(RuntimeError, match="Failed to plan Place"):
            module.main()

    assert engine_factory.call_args.kwargs["scene_entities"] == (obj,)
    engine.initial_context.assert_called_once_with(control_dt=PHYSICS_DT)


@pytest.mark.parametrize(
    "link_name",
    (
        "gripper_finger1_link_1",
        "left_gripper_finger2_link_1",
        "right_gripper_finger1_link_1",
        "left_inner_finger_pad",
        "right_left_outer_knuckle",
    ),
)
def test_shared_tutorial_gripper_uses_newton_contact_material(
    link_name: str,
) -> None:
    sim = SimpleNamespace(is_newton_backend=True)
    robot_cfg = SimpleNamespace(link_attrs=None)

    configure_newton_gripper_contacts(sim, robot_cfg)

    override = robot_cfg.link_attrs["newton_gripper_contacts"]
    material = override.attrs.material_props
    assert isinstance(material, NewtonRigidBodyMaterialCfg)
    assert material.ke == pytest.approx(NEWTON_GRASP_CONTACT_STIFFNESS)
    assert material.kd == pytest.approx(NEWTON_GRASP_CONTACT_DAMPING)
    assert material.torsional_friction == pytest.approx(NEWTON_GRASP_TORSIONAL_FRICTION)
    assert material.rolling_friction == pytest.approx(NEWTON_GRASP_ROLLING_FRICTION)
    assert override.attrs.mass_props.recompute_inertia is True
    assert override.attrs.collision_props.condim == NEWTON_NATIVE_CONTACT_DIMENSION
    assert re.fullmatch(override.link_names_expr[0], link_name)


def test_shared_tutorial_preserves_default_gripper_contact_config() -> None:
    existing_link_attrs = {"existing": MagicMock()}
    sim = SimpleNamespace(is_newton_backend=False)
    robot_cfg = SimpleNamespace(link_attrs=existing_link_attrs)

    configure_newton_gripper_contacts(sim, robot_cfg)

    assert robot_cfg.link_attrs is existing_link_attrs


def test_add_tutorial_robot_authors_newton_contacts_before_spawn() -> None:
    sim = MagicMock()
    sim.is_newton_backend = True
    robot_cfg = SimpleNamespace(link_attrs=None)

    with patch(
        "examples.sim.atomic_skill.support.create_tutorial_robot_cfg",
        return_value=robot_cfg,
    ):
        result = add_tutorial_robot(sim, "ur5")

    assert result is sim.add_robot.return_value
    sim.add_robot.assert_called_once_with(cfg=robot_cfg)
    material = robot_cfg.link_attrs["newton_gripper_contacts"].attrs.material_props
    assert material.ke == pytest.approx(NEWTON_GRASP_CONTACT_STIFFNESS)
    assert material.kd == pytest.approx(NEWTON_GRASP_CONTACT_DAMPING)


def test_shared_tutorial_tunes_selected_newton_articulation_link() -> None:
    sim = SimpleNamespace(is_newton_backend=True)
    articulation_cfg = SimpleNamespace(link_attrs={"existing": MagicMock()})

    configure_newton_link_contacts(
        sim,
        articulation_cfg,
        group_name="newton_handle_contacts",
        link_names_expr=["handle_link"],
    )

    assert "existing" in articulation_cfg.link_attrs
    override = articulation_cfg.link_attrs["newton_handle_contacts"]
    assert override.link_names_expr == ["handle_link"]
    assert override.attrs.material_props.ke == pytest.approx(
        NEWTON_GRASP_CONTACT_STIFFNESS
    )
    assert override.attrs.material_props.kd == pytest.approx(
        NEWTON_GRASP_CONTACT_DAMPING
    )
    assert override.attrs.material_props.torsional_friction == pytest.approx(
        NEWTON_GRASP_TORSIONAL_FRICTION
    )
    assert override.attrs.material_props.rolling_friction == pytest.approx(
        NEWTON_GRASP_ROLLING_FRICTION
    )


@pytest.mark.parametrize(
    ("module_name", "factory_name", "group_name", "contact_link"),
    (
        ("slide", "create_drawer", "newton_handle_contacts", "large_handle_bar"),
        ("open_door", "create_microwave", "newton_handle_contacts", "handle_link"),
        ("twist", "create_microwave", "newton_knob_contacts", "knob_link"),
        ("press", "create_microwave", "newton_button_contacts", "button_link"),
    ),
)
def test_articulation_contact_tutorials_author_newton_material_before_spawn(
    module_name: str,
    factory_name: str,
    group_name: str,
    contact_link: str,
) -> None:
    module = importlib.import_module(f"examples.sim.atomic_skill.{module_name}")
    sim = MagicMock()
    sim.is_newton_backend = True

    with patch.object(module, "get_data_path", return_value="/tmp/tutorial.urdf"):
        result = getattr(module, factory_name)(sim)

    assert result is sim.add_articulation.return_value
    cfg = sim.add_articulation.call_args.kwargs["cfg"]
    assert cfg.asset_physics_mode == "overlay"
    assert cfg.root_props.fixed_base is True
    override = cfg.link_attrs[group_name]
    assert override.link_names_expr == [contact_link]
    assert override.attrs.material_props.ke == pytest.approx(
        NEWTON_GRASP_CONTACT_STIFFNESS
    )
    assert override.attrs.material_props.kd == pytest.approx(
        NEWTON_GRASP_CONTACT_DAMPING
    )
    if group_name == "newton_handle_contacts":
        result.cfg = cfg
        result.link_names = [contact_link]
        result.get_mass.return_value = torch.tensor([0.1])
        attrs = handle_validation_attrs(result, contact_link)
        assert attrs["material_props"]["static_friction"] == 1.0
        assert attrs["material_props"]["ke"] == NEWTON_GRASP_CONTACT_STIFFNESS
        assert attrs["collision_props"]["condim"] == NEWTON_NATIVE_CONTACT_DIMENSION


@pytest.mark.parametrize(
    ("is_newton_backend", "expected_material_type"),
    (
        (False, RigidBodyMaterialCfg),
        (True, NewtonRigidBodyMaterialCfg),
    ),
)
def test_place_cube_uses_backend_scoped_contact_material(
    is_newton_backend: bool,
    expected_material_type: type[RigidBodyMaterialCfg],
) -> None:
    module = importlib.import_module("examples.sim.atomic_skill.place")
    sim = MagicMock()
    sim.is_newton_backend = is_newton_backend
    obj = MagicMock()
    sim.add_rigid_object.return_value = obj

    with patch.object(module, "clone_local_pose_from_first_env"):
        result = module.create_pick_object(sim)

    cfg = sim.add_rigid_object.call_args.kwargs["cfg"]
    assert cfg.attrs.mass_props.mass == pytest.approx(0.05)
    assert cfg.attrs.rigid_props.linear_damping == pytest.approx(0.2)
    assert cfg.attrs.rigid_props.angular_damping == pytest.approx(0.2)
    assert cfg.attrs.rigid_props.enable_ccd is None
    material = cfg.attrs.material_props
    assert type(material) is expected_material_type
    assert material.dynamic_friction == pytest.approx(0.97)
    assert material.static_friction == pytest.approx(0.99)
    if is_newton_backend:
        assert material.ke == pytest.approx(NEWTON_GRASP_CONTACT_STIFFNESS)
        assert material.kd == pytest.approx(NEWTON_GRASP_CONTACT_DAMPING)
        assert material.torsional_friction == pytest.approx(
            NEWTON_GRASP_TORSIONAL_FRICTION
        )
        assert material.rolling_friction == pytest.approx(NEWTON_GRASP_ROLLING_FRICTION)
        assert cfg.attrs.collision_props.condim == NEWTON_NATIVE_CONTACT_DIMENSION
    else:
        assert cfg.attrs.collision_props is None
    result.clear_dynamics.assert_called_once_with()


def test_move_held_object_cup_starts_above_the_ground() -> None:
    module = importlib.import_module("examples.sim.atomic_skill.move_held_object_cup")
    sim = MagicMock()
    sim.is_newton_backend = True
    obj = MagicMock()
    sim.add_rigid_object.return_value = obj

    with patch.object(module, "clone_local_pose_from_first_env"):
        module.create_pick_object(sim)

    cfg = sim.add_rigid_object.call_args.kwargs["cfg"]
    assert cfg.init_pos == [*module.OBJECT_XY, module.OBJECT_INITIAL_Z]
    assert module.OBJECT_INITIAL_Z == pytest.approx(0.05)


@pytest.mark.parametrize("module_name", RIGID_SCENE_TUTORIAL_MODULES)
def test_rigid_scene_tutorials_use_simulation_engine_factory(
    module_name: str,
) -> None:
    module = importlib.import_module(f"examples.sim.atomic_skill.{module_name}")
    source = inspect.getsource(module)

    assert "create_simulation_atomic_skill_engine(" in source
    assert "RigidObjectSceneProvider" not in source
    assert "SceneSnapshot" not in source


@pytest.mark.parametrize("module_name", STATIC_POSE_TUTORIAL_MODULES)
def test_static_pose_tutorials_do_not_construct_scene_snapshots(
    module_name: str,
) -> None:
    module = importlib.import_module(f"examples.sim.atomic_skill.{module_name}")
    source = inspect.getsource(module)

    assert "SceneSnapshot" not in source
    assert "SceneEntityPose" not in source


def test_axis_align_tutorial_exposes_upright_and_horizontal_modes() -> None:
    module = importlib.import_module("examples.sim.atomic_skill.axis_align")

    with patch("sys.argv", ["axis_align.py"]):
        upright_args = module.parse_arguments()
    with patch(
        "sys.argv",
        ["axis_align.py", "--alignment", "horizontal_align"],
    ):
        horizontal_args = module.parse_arguments()

    assert upright_args.alignment == "upright"
    assert horizontal_args.alignment == "horizontal_align"
    assert module.ALIGNMENT_AXES["upright"] == (
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    assert module.ALIGNMENT_AXES["horizontal_align"] == (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    )


def test_pour_tutorial_uses_configured_pickup_and_local_rotation_axis() -> None:
    module = importlib.import_module("examples.sim.atomic_skill.pour")

    with patch("sys.argv", ["pour.py"]):
        default_args = module.parse_arguments()
    with patch("sys.argv", ["pour.py", "--rotate_angle", "-1.25"]):
        configured_args = module.parse_arguments()

    assert default_args.rotate_angle == pytest.approx(math.pi / 4.0)
    assert configured_args.rotate_angle == pytest.approx(-1.25)
    assert module.APPROACH_DIRECTION == pytest.approx((-0.707, 0.0, -0.707))
    assert module.POUR_INTERNAL_AXIS == (1.0, 0.0, 0.0)
    pick_policy = module._create_pick_motion_policy()
    assert pick_policy.sample_count == module.PICK_SAMPLE_INTERVAL
    assert pick_policy.plan_opts is None
    toppra_policy = module._create_pick_motion_policy("toppra")
    assert isinstance(toppra_policy.plan_opts, module.ToppraPlanOptions)
    assert (
        toppra_policy.plan_opts.sample_method is module.TrajectorySampleMethod.QUANTITY
    )
    assert toppra_policy.plan_opts.sample_interval == module.PICK_MOTION_SAMPLE_COUNT


def test_replay_timed_trajectory_uses_arrival_intervals() -> None:
    sim = MagicMock()
    sim.sim_config.physics_dt = 0.1
    robot = MagicMock()
    trajectory = TimedTrajectory.from_positions(
        torch.zeros(1, 3, 2),
        env_ids=torch.tensor([0], dtype=torch.long),
        dt=torch.tensor([[0.0, 0.2, 0.25]]),
    )

    with patch("examples.sim.atomic_skill.support.time.sleep"):
        replay_trajectory(
            sim,
            robot,
            trajectory,
            Namespace(auto_play=False),
            video_prefix="unused",
            hold_steps=0,
        )

    assert sim.update.call_args_list == [call(0.1, 2), call(0.1, 3)]
    assert robot.set_qpos.call_count == 3


def test_replay_timed_trajectory_settles_once_after_newton_native_grasp() -> None:
    sim = MagicMock()
    sim.is_newton_backend = True
    sim.sim_config.physics_dt = 0.1
    robot = MagicMock()
    robot.control_parts = {"arm": ["joint1"], "eef": ["finger_joint"]}
    robot.get_joint_ids.side_effect = lambda *, name: [2] if name == "eef" else [0, 1]
    trajectory = TimedTrajectory.from_positions(
        torch.tensor([[[0.0, 0.0, 0.0], [0.1, 0.0, 0.02], [0.2, 0.0, 0.02]]]),
        env_ids=torch.tensor([0], dtype=torch.long),
        dt=torch.tensor([[0.0, 0.1, 0.1]]),
    )

    with patch("examples.sim.atomic_skill.support.time.sleep"):
        replay_trajectory(
            sim,
            robot,
            trajectory,
            Namespace(auto_play=False),
            video_prefix="unused",
            hold_steps=0,
        )

    assert sim.update.call_args_list == [call(0.1, 1), call(0.1, 4)]
    robot.get_joint_ids.assert_called_once_with(name="eef")


def test_replay_timed_trajectory_settles_after_each_native_hand_phase() -> None:
    sim = MagicMock()
    sim.is_newton_backend = True
    sim.sim_config.physics_dt = 0.1
    robot = MagicMock()
    robot.control_parts = {"arm": ["joint1"], "eef": ["finger_joint"]}
    robot.get_joint_ids.side_effect = lambda *, name: [2] if name == "eef" else [0, 1]
    trajectory = TimedTrajectory.from_positions(
        torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0],
                    [0.1, 0.0, 0.01],
                    [0.2, 0.0, 0.02],
                    [0.3, 0.0, 0.02],
                    [0.4, 0.0, 0.01],
                    [0.5, 0.0, 0.0],
                ]
            ]
        ),
        env_ids=torch.tensor([0], dtype=torch.long),
        dt=torch.tensor([[0.0, 0.1, 0.1, 0.1, 0.1, 0.1]]),
    )

    with patch("examples.sim.atomic_skill.support.time.sleep"):
        replay_trajectory(
            sim,
            robot,
            trajectory,
            Namespace(auto_play=False),
            video_prefix="unused",
            hold_steps=0,
        )

    assert sim.update.call_args_list == [
        call(0.1, 1),
        call(0.1, 1),
        call(0.1, 4),
        call(0.1, 1),
        call(0.1, 1),
        call(0.1, 3),
    ]


def test_broadcast_pose_batch_rejects_wrong_env_count() -> None:
    poses = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(2, 1, 1)

    with pytest.raises(ValueError, match="num_envs"):
        broadcast_pose_batch(poses, num_envs=3)


def test_obstacle_animation_interpolates_and_reaches_target_pose() -> None:
    obstacle, adapter = _run_obstacle_animation(pace_wall_time=False)

    poses = [entry.args[0] for entry in obstacle.set_local_pose.call_args_list]
    expected_y = torch.tensor([-0.14, -0.08, -0.02])
    actual_y = torch.stack([pose[0, 1, 3] for pose in poses])
    assert actual_y.tolist() == pytest.approx(expected_y.tolist())
    assert adapter.sleep.call_args_list == [call(PHYSICS_DT)] * EXPECTED_STEP_COUNT


def test_obstacle_animation_paces_live_viewer_in_wall_time() -> None:
    with patch(
        "examples.sim.atomic_skill.dynamic_obstacle_recovery.time.sleep"
    ) as sleep:
        _run_obstacle_animation(pace_wall_time=True)

    assert sleep.call_args_list == [call(PHYSICS_DT)] * EXPECTED_STEP_COUNT


def test_blocking_pose_targets_the_selected_initial_path_waypoint() -> None:
    start_pose = torch.eye(4).unsqueeze(0)
    path = torch.tensor([[[0.4, -0.1, 0.3], [0.5, 0.0, 0.4], [0.6, 0.1, 0.5]]])

    target_pose, waypoint_index = _blocking_obstacle_pose(
        start_pose,
        path,
        path_fraction=0.5,
    )

    assert waypoint_index == 1
    assert torch.equal(target_pose[:, :3, 3], path[:, waypoint_index])
    assert torch.equal(start_pose, torch.eye(4).unsqueeze(0))


def test_dynamic_obstacle_recovery_keeps_strict_collision_contract() -> None:
    module = importlib.import_module(
        "examples.sim.atomic_skill.dynamic_obstacle_recovery"
    )
    main_source = inspect.getsource(module._simulate)

    assert module.TRACKING_ERROR_THRESHOLD == pytest.approx(
        STRICT_RECOVERY_TRACKING_ERROR
    )
    assert module.COLLISION_SPHERE_FIT_DENSITY == pytest.approx(
        STRICT_RECOVERY_SPHERE_DENSITY
    )
    assert module.MINIMUM_REPLAN_CLEARANCE == pytest.approx(
        STRICT_RECOVERY_MINIMUM_CLEARANCE
    )
    assert "fit_type=" not in main_source
    assert "sphere_density=COLLISION_SPHERE_FIT_DENSITY" in main_source
    assert "collision_sphere_buffer=ROBOT_COLLISION_BUFFER" in main_source
    assert (
        "collision_props=CollisionPropertiesCfg(collision_enabled=False)" in main_source
    )
    assert "blocked_path_clearance > MAXIMUM_BLOCKED_PATH_CLEARANCE" in main_source
    assert "replan_clearance < MINIMUM_REPLAN_CLEARANCE" in main_source


def test_dynamic_obstacle_trigger_scales_down_for_short_paths() -> None:
    assert _obstacle_motion_trigger_command(10, path_fraction=0.10) == 1
    assert _obstacle_motion_trigger_command(3, path_fraction=0.10) == 1
    assert _obstacle_motion_trigger_command(40) == 12


def test_dynamic_obstacle_trigger_rejects_invalid_paths() -> None:
    with pytest.raises(ValueError, match="path_segment_count"):
        _obstacle_motion_trigger_command(0)


def test_maximum_path_deviation_measures_detour_from_reference_polyline() -> None:
    reference_path = torch.tensor([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]]])
    detour_path = torch.tensor([[[0.0, 0.0, 0.0], [0.5, 0.2, 0.0], [1.0, 0.0, 0.0]]])

    deviation = _maximum_path_deviation(detour_path, reference_path)

    assert deviation.tolist() == pytest.approx([0.2])


def test_minimum_cuboid_clearance_is_positive_outside_cuboid() -> None:
    path = torch.tensor([[[0.25, 0.0, 0.0], [0.15, 0.0, 0.0]]])
    cuboid_pose = torch.eye(4).unsqueeze(0)

    clearance = _minimum_cuboid_clearance(
        path,
        cuboid_pose,
        size=CUBOID_SIZE,
    )

    assert clearance.tolist() == pytest.approx([0.05])


def test_minimum_cuboid_clearance_is_negative_inside_cuboid() -> None:
    path = torch.tensor([[[0.05, 0.0, 0.0]]])
    cuboid_pose = torch.eye(4).unsqueeze(0)

    clearance = _minimum_cuboid_clearance(
        path,
        cuboid_pose,
        size=CUBOID_SIZE,
    )

    assert clearance.tolist() == pytest.approx([-0.05])


def test_minimum_cuboid_clearance_uses_cuboid_orientation() -> None:
    path = torch.tensor([[[0.25, 0.0, 0.0]]])
    cuboid_pose = torch.eye(4).unsqueeze(0)
    cuboid_pose[0, :3, :3] = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )

    clearance = _minimum_cuboid_clearance(
        path,
        cuboid_pose,
        size=(0.2, 0.4, 0.2),
    )

    assert clearance.tolist() == pytest.approx([0.05])
