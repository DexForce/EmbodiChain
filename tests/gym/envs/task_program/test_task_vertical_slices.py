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

"""Configuration and non-physical bridge vertical slices for Task Programs."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import pytest
import torch
import yaml

from task_program_support import completed_runtime

from embodichain.lab.task_program import TaskProgramCompiler, decode_task_program
from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.sim.cfg import (
    DefaultPhysicsCfg,
    NewtonCollisionPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
)
from embodichain.lab.task_program.integrations import (
    SimulationRobotSkillProfileBinding,
)
from embodichain.lab.task_program.integrations._configured_composition import (
    _load_configured_task_program_deployment,
)
from embodichain.lab.gym.utils._component_composition import (
    _resolve_environment_component,
    _resolve_gym_components,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
from embodichain.lab.gym.envs.task_program.bridge import (
    TaskProgramDemoBridge,
    BufferedGymCommandSink,
    EnvironmentStepClock,
    RuntimeCommandFrameEncoder,
)
from embodichain.lab.sim.atomic_skills import (
    Affordance,
    ArticulationAffordanceGeometry,
    AtomicSkillEngine,
    DynamicCollisionMode,
    EntityState,
    ObjectSemantics,
    Slide,
    SlideAffordance,
    SlideOptions,
    TimedTerminalAcceptance,
)
from embodichain.lab.task_program.semantics.calls import (
    Pick,
    Place,
    RegisteredSemanticCall,
)
from embodichain.lab.task_program.semantics.scene import (
    SceneAffordanceRef,
    SceneArticulationRef,
    SceneEntityRegistration,
    SceneLinkRef,
    SceneObjectRef,
    SceneRegistry,
)

_REPOSITORY_ROOT = Path(__file__).parents[4]
_REPEATED_CUBE_PROGRAM = Path(
    "tasks/manipulation/repeated_pick_place/task_program/program.yaml"
)
_REPEATED_CUBE_INTEGRATION = Path(
    "tasks/manipulation/repeated_pick_place/task_program/integration.yaml"
)
_REPEATED_CUBE_GYM_CONFIG = Path("tasks/manipulation/repeated_pick_place/task.ur5.yaml")
_RUBIKS_CUBE_GYM_CONFIG = Path(
    "tasks/manipulation/rubiks_cube_pick_place/task.ur5.yaml"
)
_OPEN_DRAWER_PROGRAM = Path("tasks/manipulation/open_drawer/task_program/program.yaml")
_OPEN_DRAWER_GYM_CONFIG = Path("tasks/manipulation/open_drawer/task.ur5.yaml")
_TRAJECTORY_POLICY = Path("components/execution_policies/trajectory_open_loop.yaml")
_UR5_COMPONENT = Path("components/embodiments/ur5_dh_pgi_140_80.yaml")
_OPEN_DRAWER_CALL_ID = "simulation.articulation_link_slide"
_OPEN_DRAWER_ENTITY_ID = "drawer"
_OPEN_DRAWER_HANDLE_ID = "drawer_handle"
_OPEN_DRAWER_HANDLE_LINK_NAME = "large_handle_bar"
_OPEN_DRAWER_SCENE_ID = "task_program_open_drawer"
_OPEN_DRAWER_PROFILE_ID = "ur5_dh_pgi_140_80"
_LIFECYCLE_BATCH_SIZE = 2
_LIFECYCLE_ROBOT_DOF = 3
_LIFECYCLE_STEP_DT = 0.02
_EXPECTED_TRAJECTORY_SAMPLE_COUNT = 40
_EXPECTED_GRASP_SAMPLES = 1_000


def _drawer_handle_point_cloud_geometry() -> dict[str, torch.Tensor]:
    """Return target-local clouds and a prismatic axis oriented toward +Y."""
    target_points = torch.tensor(
        [
            [-0.10, 0.0, 0.0],
            [0.10, 0.0, 0.0],
            [0.0, 0.0, -0.05],
            [0.0, 0.0, 0.05],
        ],
        dtype=torch.float32,
    )
    body_points = torch.tensor(
        [
            [-0.05, 0.15, -0.05],
            [0.05, 0.15, -0.05],
            [-0.05, 0.15, 0.05],
            [0.05, 0.15, 0.05],
        ],
        dtype=torch.float32,
    )
    return {
        "target_link_point_cloud": target_points,
        "articulation_point_cloud": torch.cat((target_points, body_points), dim=0),
        "non_target_articulation_point_cloud": body_points,
        "target_link_prismatic_joint_axis": torch.tensor(
            [0.0, 1.0, 0.0],
            dtype=torch.float32,
        ),
    }


def _drawer_handle_articulation_geometry() -> ArticulationAffordanceGeometry:
    """Return the typed adapter result used by the configured lowerer."""
    geometry = _drawer_handle_point_cloud_geometry()
    return ArticulationAffordanceGeometry(
        target_link_point_cloud=geometry["target_link_point_cloud"],
        articulation_point_cloud=geometry["articulation_point_cloud"],
        prismatic_joint_axis=geometry["target_link_prismatic_joint_axis"],
        non_target_articulation_point_cloud=geometry[
            "non_target_articulation_point_cloud"
        ],
    )


class _NeverObserveProvider:
    """Reject dynamic observations during configuration decoding/compilation."""

    def observe(
        self,
        *,
        timestamp: float,
        env_ids: torch.Tensor,
    ) -> EntityState:
        del timestamp, env_ids
        raise AssertionError("Task configuration compilation must not observe state.")


def _read_payload(relative_path: Path) -> dict[str, object]:
    """Load one packaged JSON/YAML example as inert data."""
    path = (
        _REPOSITORY_ROOT
        / "extensions/src/embodichain/extensions/tasks/configs"
        / relative_path
    )
    if path.suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert type(payload) is dict
    return payload


def _deployment(relative_path: Path):
    """Compose one packaged environment deployment."""
    path = (
        _REPOSITORY_ROOT
        / "extensions/src/embodichain/extensions/tasks/configs"
        / relative_path
    )
    payload = _read_payload(relative_path)
    physical = _resolve_gym_components(payload, base_dir=path.parent)
    assert physical.embodiment_skill_profile is not None
    return _load_configured_task_program_deployment(
        task_program=physical.config["task_program"],
        skill_profile=physical.embodiment_skill_profile,
        base_dir=path.parent,
    )


def _cube_integration():
    """Compose a fresh cube integration from the packaged deployment."""
    return _deployment(_REPEATED_CUBE_GYM_CONFIG).integration


def _drawer_integration():
    """Compose a fresh drawer integration from the packaged deployment."""
    return _deployment(_OPEN_DRAWER_GYM_CONFIG).integration


def _decode_deployed_program(
    payload: dict[str, object],
    *,
    deployment_path: Path,
):
    """Bind a trusted deployment selection before strict decoding."""
    deployment = _deployment(deployment_path)
    selected = deepcopy(payload)
    selected["integration"] = {
        "robot_profile": deployment.selection.robot_profile,
        "scene_registry": deployment.selection.scene_registry,
        "runtime_preset": deployment.selection.runtime_preset,
    }
    return decode_task_program(
        selected,
        validation_context=deployment.integration.registration.catalog,
    )


def _cube_robot_profile_binding() -> SimulationRobotSkillProfileBinding:
    """Return the config-declared repeated Pick/Place robot profile."""
    return _cube_integration().registration.robot_profile_binding


def _drawer_robot_profile_binding() -> SimulationRobotSkillProfileBinding:
    """Return the config-declared Open Drawer robot profile."""
    return _drawer_integration().registration.robot_profile_binding


def _configure_cube_environment():
    """Load the packaged config and register its declared integration."""
    path = (
        _REPOSITORY_ROOT
        / "extensions/src/embodichain/extensions/tasks/configs"
        / _REPEATED_CUBE_GYM_CONFIG
    )
    payload = _read_payload(_REPEATED_CUBE_GYM_CONFIG)
    cfg = config_to_cfg(payload, source_path=path)
    return payload, cfg, REGISTERED_ENVS[str(payload["id"])]


def _configure_packaged_environment(relative_path: Path, *, physics: str | None = None):
    """Load one packaged deployment and its selected physical component."""
    path = (
        _REPOSITORY_ROOT
        / "extensions/src/embodichain/extensions/tasks/configs"
        / relative_path
    )
    payload = _read_payload(relative_path)
    if physics is not None:
        payload, _ = _resolve_environment_component(
            payload,
            base_dir=path.parent,
            selected_backend=physics,
        )
    return payload, config_to_cfg(payload, source_path=path)


@pytest.mark.parametrize(
    "task,variant,default_substeps",
    [
        ("workspace_pose_pick_place", "ur3e", 1),
        ("repeated_pick_place", "dual_ur10_robotiq_arg2f_140", 2),
        ("repeated_pick_place", "dual_ur10_robotiq_arg2f_140_gensim", 2),
    ],
)
def test_ur_grasp_deployments_isolate_dexuni_contacts_and_preserve_control_rate(
    task: str, variant: str, default_substeps: int
) -> None:
    """The DexUni contact settings must not change the Default 25 Hz controller."""
    root = Path("tasks/manipulation") / task
    deployments = _read_payload(root / "catalog.yaml")["deployments"]
    _, newton = _configure_packaged_environment(
        root / deployments[f"{variant}_dexuni"]["config"]
    )
    _, default = _configure_packaged_environment(root / deployments[variant]["config"])

    for cfg in (newton, default):
        assert (
            cfg.sim_cfg.physics_cfg.physics_dt * cfg.sim_steps_per_control
            == pytest.approx(0.04)
        )

    physics = newton.sim_cfg.physics_cfg
    assert isinstance(physics, NewtonPhysicsCfg)
    assert physics.num_substeps == 32
    assert physics.solver_cfg["solver_type"] == "dexuni"
    assert physics.solver_cfg["mujoco_options"]["cone"] == "elliptic"
    assert newton.rigid_object[0].attrs.collision_props.condim == 4

    assert isinstance(default.sim_cfg.physics_cfg, DefaultPhysicsCfg)
    assert default.sim_cfg.physics_cfg.num_substeps == default_substeps
    assert default.rigid_object[0].attrs.collision_props is None


def test_ur10_pgc_isolates_newton_follower_and_pad_settings() -> None:
    """The uncommanded MuJoCo follower must not drive the jaws open."""
    root = Path("tasks/manipulation/repeated_pick_place")
    deployments = _read_payload(root / "catalog.yaml")["deployments"]
    for suffix, backend in (("", DefaultPhysicsCfg), ("_dexuni", NewtonPhysicsCfg)):
        deployment = deployments["ur10_dh_pgc_140_50_m" + suffix]
        _, cfg = _configure_packaged_environment(root / deployment["config"])
        assert isinstance(cfg.sim_cfg.physics_cfg, backend)
        assert cfg.robot.control_parts["eef"] == ["pgc_FINGER1"]
        pads = (cfg.robot.link_attrs or {}).get("pads")
        if backend is NewtonPhysicsCfg:
            assert pads.attrs.collision_props.condim == 6
            assert pads.attrs.material_props.rolling_friction > 0
        else:
            assert pads is None
        drive = cfg.robot.joint_drive_props
        for gains in (drive.stiffness, drive.damping):
            assert gains["pgc_FINGER1"] > 0
            if backend is NewtonPhysicsCfg:
                assert gains["pgc_FINGER2"] == 0
                assert 0 < gains["Joint1"] == gains["Joint6"] < gains["arm"]
            else:
                assert gains["pgc_FINGER2"] == gains["pgc_FINGER1"]
                assert gains["Joint1"] == gains["Joint6"] == gains["arm"]


def test_newton_contact_overlays_are_scoped_in_packaged_manipulation_configs() -> None:
    """Default files stay portable while Newton variants own native contacts."""
    default_payload, default_cfg = _configure_packaged_environment(
        _REPEATED_CUBE_GYM_CONFIG
    )
    assert default_payload["environment"] == {
        "default": "envs/default.yaml",
        "newton": "envs/newton.yaml",
    }
    assert isinstance(default_cfg.sim_cfg.physics_cfg, DefaultPhysicsCfg)
    assert default_cfg.rigid_object[0].attrs.collision_props is None
    assert (
        default_cfg.robot.link_attrs["newton_gripper_contacts"].attrs.mass_props is None
    )

    _, cube_cfg = _configure_packaged_environment(
        _REPEATED_CUBE_GYM_CONFIG,
        physics="newton",
    )
    assert isinstance(cube_cfg.sim_cfg.physics_cfg, NewtonPhysicsCfg)
    cube_physics = cube_cfg.sim_cfg.physics_cfg
    assert cube_physics.num_substeps == 20
    assert cube_physics.collision_cfg is None
    assert cube_physics.solver_cfg == {
        "solver_type": "dexuni",
        "mujoco_options": {
            "solver": "newton",
            "integrator": "implicitfast",
            "iterations": 20,
            "ls_iterations": 100,
            "cone": "elliptic",
            "impratio": 1000.0,
            "enable_multiccd": True,
        },
    }
    cube_collision = cube_cfg.rigid_object[0].attrs.collision_props
    assert isinstance(cube_collision, NewtonCollisionPropertiesCfg)
    assert cube_collision.condim == 4
    cube_material = cube_cfg.rigid_object[0].attrs.material_props
    assert isinstance(cube_material, NewtonRigidBodyMaterialCfg)
    assert cube_material.dynamic_friction == pytest.approx(0.97)
    assert cube_material.static_friction == pytest.approx(0.99)
    assert cube_material.ke == pytest.approx(4.0e4)
    assert cube_material.kd == pytest.approx(4.0e2)
    assert cube_material.torsional_friction == pytest.approx(0.1)
    assert cube_material.rolling_friction == pytest.approx(0.01)
    assert cube_cfg.robot.link_attrs["newton_gripper_contacts"].attrs.mass_props is None

    robot_material = cube_cfg.robot.link_attrs[
        "newton_gripper_contacts"
    ].attrs.material_props
    assert isinstance(robot_material, NewtonRigidBodyMaterialCfg)
    assert robot_material.solref == pytest.approx((0.005, 2.0))
    assert robot_material.solimp == pytest.approx((0.99, 0.995, 0.001, 0.5, 2.0))
    assert robot_material.solmix == pytest.approx(20.0)
    assert robot_material.torsional_friction == pytest.approx(0.1)
    assert robot_material.rolling_friction == pytest.approx(0.01)

    _, franka_cube_cfg = _configure_packaged_environment(
        Path("tasks/manipulation/repeated_pick_place/task.franka.yaml"),
        physics="newton",
    )
    assert isinstance(franka_cube_cfg.sim_cfg.physics_cfg, NewtonPhysicsCfg)
    assert franka_cube_cfg.sim_cfg.physics_cfg.solver_cfg == cube_physics.solver_cfg
    franka_material = franka_cube_cfg.robot.link_attrs[
        "newton_gripper_contacts"
    ].attrs.material_props
    assert isinstance(franka_material, NewtonRigidBodyMaterialCfg)
    assert franka_material.ke == pytest.approx(4.0e4)
    assert franka_material.kd == pytest.approx(4.0e2)
    assert (
        franka_cube_cfg.robot.link_attrs["newton_gripper_contacts"].attrs.mass_props
        is None
    )

    drawer_payload, drawer_cfg = _configure_packaged_environment(
        _OPEN_DRAWER_GYM_CONFIG,
        physics="newton",
    )
    assert drawer_payload["physics"] == "newton"
    assert isinstance(drawer_cfg.sim_cfg.physics_cfg, NewtonPhysicsCfg)
    drawer_physics = drawer_cfg.sim_cfg.physics_cfg
    assert drawer_physics.num_substeps == 20
    assert drawer_physics.collision_cfg is None
    assert drawer_physics.solver_cfg == cube_physics.solver_cfg
    handle_attrs = drawer_cfg.articulation[0].link_attrs["newton_handle_contacts"]
    assert handle_attrs.attrs.collision_props.condim == 4
    assert handle_attrs.attrs.material_props.ke == pytest.approx(4.0e4)
    assert handle_attrs.attrs.material_props.kd == pytest.approx(4.0e2)
    assert handle_attrs.attrs.material_props.torsional_friction == pytest.approx(0.1)
    assert handle_attrs.attrs.material_props.rolling_friction == pytest.approx(0.01)

    default_drawer_payload, default_drawer_cfg = _configure_packaged_environment(
        _OPEN_DRAWER_GYM_CONFIG
    )
    assert default_drawer_payload["environment"] == {
        "default": "envs/default.yaml",
        "newton": "envs/newton.yaml",
    }
    assert isinstance(default_drawer_cfg.sim_cfg.physics_cfg, DefaultPhysicsCfg)
    assert default_drawer_cfg.articulation[0].link_attrs is None


def _cube_compiler() -> TaskProgramCompiler:
    """Build the smallest typed identity registry needed by the cube program."""
    registry = SceneRegistry(
        (
            SceneEntityRegistration(
                ref=SceneObjectRef("cube"),
                state_provider=_NeverObserveProvider(),
            ),
        )
    )
    return TaskProgramCompiler.from_scene_registry(registry)


def _drawer_compiler() -> TaskProgramCompiler:
    """Build typed drawer and handle identities without any motion code."""
    provider = _NeverObserveProvider()
    drawer = SceneArticulationRef("drawer")
    registry = SceneRegistry(
        (
            SceneEntityRegistration(ref=drawer, state_provider=provider),
            SceneEntityRegistration(
                ref=SceneAffordanceRef("drawer_handle"),
                parent=drawer,
                native_name="large_handle_bar",
                affordance=Affordance(),
                relative_pose=torch.eye(4),
            ),
        )
    )
    return TaskProgramCompiler.from_scene_registry(registry)


def test_repeated_cube_program_is_six_grasp_and_placement_segments() -> None:
    """The packaged task preserves three cycles with two semantic subgoals each."""
    config = _decode_deployed_program(
        _read_payload(_REPEATED_CUBE_PROGRAM),
        deployment_path=_REPEATED_CUBE_GYM_CONFIG,
    )

    integration = _cube_integration()
    assert (
        config.integration.scene_registry
        == integration.registration.scene_binding.registry_id
    )
    assert (
        config.integration.robot_profile
        == integration.registration.robot_profile_binding.profile_id
    )

    segments = tuple(_cube_compiler().compile(config))

    assert [segment.name for segment in segments] == ["pick_cube", "place_cube"] * 3
    assert [segment.segment_index for segment in segments] == list(range(6))
    assert [len(segment.calls) for segment in segments] == [1] * 6
    assert all(type(segment.calls[0].call) is Pick for segment in segments[::2])
    assert all(type(segment.calls[0].call) is Place for segment in segments[1::2])
    assert [
        segment.calls[0].target_selections[0].value_index for segment in segments[1::2]
    ] == [0, 1, 0]
    assert all(segment.post_policies == () for segment in segments)
    assert all(segment.validators == () for segment in segments)


def test_packaged_repeated_cube_runs_six_lazy_bridge_lifecycles() -> None:
    """The packaged six-segment program connects to the ordinary bridge contract."""
    config = _decode_deployed_program(
        _read_payload(_REPEATED_CUBE_PROGRAM),
        deployment_path=_REPEATED_CUBE_GYM_CONFIG,
    )
    compiled = _cube_compiler().compile(config)
    runtime = completed_runtime(torch.arange(_LIFECYCLE_BATCH_SIZE))
    clock = EnvironmentStepClock(_LIFECYCLE_STEP_DT)
    qpos = SimpleNamespace(
        current_qpos=lambda ids: torch.zeros(ids.numel(), _LIFECYCLE_ROBOT_DOF)
    )
    sink = BufferedGymCommandSink(RuntimeCommandFrameEncoder(qpos), clock)
    iterator = iter(
        TaskProgramDemoBridge(compiled, runtime, sink, clock).iter_segments()
    )

    for index, expected_name in enumerate(["pick_cube", "place_cube"] * 3):
        segment = next(iterator)
        assert segment.name == expected_name
        assert runtime.start.call_count == index  # Requesting a segment stays lazy.
        assert tuple(segment.actions) == ()
        assert segment.validator().tolist() == [True, True]
        metadata = segment.metadata
        assert metadata["task_program_id"] == compiled.program_id
        assert metadata["program_segment_index"] == index
        assert metadata["segment_count"] == 6
        assert metadata["semantic_call_indices"] == [index]
        assert metadata["validation"]["eligible_mask_before_validation"] == [True, True]
        assert metadata["validation"]["accepted_mask"] == [True, True]

    with pytest.raises(StopIteration):
        next(iterator)
    starts = runtime.start.call_args_list
    assert len(starts) == 6
    assert [len(item.args[0]) for item in starts] == [6, 5, 4, 3, 2, 1]
    assert [item.kwargs["execution_prefix_length"] for item in starts] == [1] * 6
    assert [item.args[0][0].semantic_id for item in starts] == ["pick", "place"] * 3
    assert starts[0].kwargs.get("eligible_mask") is None
    assert [item.kwargs["eligible_mask"].tolist() for item in starts[1:]] == [
        [True, True]
    ] * 5


def test_cube_variant_extends_by_data_without_motion_generation_code() -> None:
    """A fourth destination and cycle require only serialized-data changes."""
    payload = deepcopy(_read_payload(_REPEATED_CUBE_PROGRAM))
    target = payload["targets"]["drop_pose"]
    target["values"].extend(
        (
            {
                "position": [-0.25, -0.20, 0.10],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            {
                "position": [-0.25, 0.20, 0.10],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
        )
    )
    from embodichain.lab.task_program.language.authoring import normalize_task_program

    payload = normalize_task_program(payload).declaration
    payload["program"]["count"] = 4

    config = _decode_deployed_program(
        payload,
        deployment_path=_REPEATED_CUBE_GYM_CONFIG,
    )
    segments = tuple(_cube_compiler().compile(config))

    assert len(segments) == 8
    last_place = segments[-1].calls[-1].call
    assert type(last_place) is Place
    assert last_place.at is not None
    assert last_place.at.position.tolist() == pytest.approx([-0.25, 0.20, 0.10])


def test_open_drawer_program_compiles_to_registered_slide_call() -> None:
    """The drawer config supplies one registered call with no acceptance hooks."""
    payload = _read_payload(_OPEN_DRAWER_PROGRAM)
    config = _decode_deployed_program(
        payload,
        deployment_path=_OPEN_DRAWER_GYM_CONFIG,
    )

    assert config.integration.scene_registry == _OPEN_DRAWER_SCENE_ID
    assert config.integration.robot_profile == _OPEN_DRAWER_PROFILE_ID

    segments = tuple(_drawer_compiler().compile(config))

    assert len(segments) == 1
    assert segments[0].name == "open_drawer"
    assert len(segments[0].calls) == 1
    call = segments[0].calls[0].call
    assert type(call) is RegisteredSemanticCall
    assert call.call_id == _OPEN_DRAWER_CALL_ID
    assert dict(call.arguments) == {
        "handle": "drawer_handle",
    }
    assert dict(call.resources) == {}
    assert segments[0].post_policies == ()
    assert segments[0].validators == ()


def test_open_drawer_config_owns_registered_lowerer_factory() -> None:
    """The decoded registration owns call discovery and fresh live lowerers."""
    integration = _drawer_integration()
    registration = integration.registration

    # The integration also signs the isolated handle placement and approach,
    # independently of the registered Slide call.
    assert (
        registration.fingerprint
        == "8c26f478773895d74399f6f50e7784625719062b20ce76dc3c3c94b8ac7a7005"
    )
    # The grasp generator also signs the PGI v2 source URDF digest.
    assert (
        integration.integration_fingerprint
        == "ab73688b36c6d80f27e08a67625afe84b4a3fae9950cdf539f510a2b13a4269c"
    )
    assert tuple(registration.catalog.registered_semantic_lowerer_declarations) == (
        _OPEN_DRAWER_CALL_ID,
    )
    assert (
        registration.catalog.call_catalog.discover(
            _OPEN_DRAWER_CALL_ID
        ).target_descriptor
        == Slide.descriptor()
    )

    class Drawer:
        link_names = (_OPEN_DRAWER_HANDLE_LINK_NAME,)
        joint_names = ("drawer_joint",)
        cfg = SimpleNamespace(
            init_qpos=(0.0,),
            body_scale=(1.0, 1.0, 1.0),
        )

        @staticmethod
        def get_link_vert_face(name: str) -> tuple[torch.Tensor, torch.Tensor]:
            assert name == _OPEN_DRAWER_HANDLE_LINK_NAME
            return (
                torch.tensor([[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]]),
                torch.tensor([[0, 1, 2]]),
            )

    drawer_ref = SceneArticulationRef(_OPEN_DRAWER_ENTITY_ID)
    registry = SceneRegistry(
        (
            SceneEntityRegistration(
                ref=drawer_ref,
                state_provider=_NeverObserveProvider(),
            ),
            SceneEntityRegistration(
                ref=SceneLinkRef(_OPEN_DRAWER_HANDLE_ID),
                state_provider=_NeverObserveProvider(),
                parent=drawer_ref,
                native_name=_OPEN_DRAWER_HANDLE_LINK_NAME,
            ),
        )
    )
    robot = object()
    engine = AtomicSkillEngine.__new__(AtomicSkillEngine)
    engine._planning_services = SimpleNamespace(  # type: ignore[attr-defined]
        robot=robot,
        device=torch.device("cpu"),
    )
    drawer = Drawer()
    simulation = SimpleNamespace(
        get_articulation=lambda identifier: drawer if identifier == "drawer" else None
    )
    sampled_geometry = _drawer_handle_articulation_geometry()

    with patch(
        "embodichain.lab.task_program.integrations._configured_services."
        "sample_initial_articulation_geometry",
        return_value=sampled_geometry,
    ) as sampler:
        first = registration.create_registered_semantic_lowerers(
            simulation=simulation,
            robot=robot,
            scene_registry=registry,
            engine=engine,
        )
        second = registration.create_registered_semantic_lowerers(
            simulation=simulation,
            robot=robot,
            scene_registry=registry,
            engine=engine,
        )

    assert sampler.call_args_list == [
        call(
            drawer,
            _OPEN_DRAWER_HANDLE_LINK_NAME,
            initial_qpos=drawer.cfg.init_qpos,
            initial_qpos_joint_names=drawer.joint_names,
            body_scale=drawer.cfg.body_scale,
        ),
        call(
            drawer,
            _OPEN_DRAWER_HANDLE_LINK_NAME,
            initial_qpos=drawer.cfg.init_qpos,
            initial_qpos_joint_names=drawer.joint_names,
            body_scale=drawer.cfg.body_scale,
        ),
    ]

    assert type(first[0]) is type(second[0])
    assert type(first[0]).call_id == _OPEN_DRAWER_CALL_ID
    assert first[0] is not second[0]
    first_affordance = first[0]._semantics.affordance
    assert isinstance(first_affordance, SlideAffordance)
    assert torch.equal(
        first_affordance.translation_axis,
        torch.tensor([0.0, 1.0, 0.0]),
    )


def test_open_drawer_lowerer_keeps_optional_legacy_axis_compatibility() -> None:
    """Configured Slide accepts an old axis while new deployments omit it."""
    from embodichain.lab.task_program.integrations.configured import (
        _decode_registered_lowerer,
    )

    config = {
        "kind": "articulation_link_slide",
        "articulation_id": _OPEN_DRAWER_ENTITY_ID,
        "articulation_simulation_uid": _OPEN_DRAWER_ENTITY_ID,
        "link_entity_id": _OPEN_DRAWER_HANDLE_ID,
    }
    automatic = _decode_registered_lowerer(config, path="runtime_services.lowerer")
    legacy = _decode_registered_lowerer(
        {**config, "translation_axis": [0.0, 1.0, 0.0]},
        path="runtime_services.lowerer",
    )

    assert automatic.revision == "4"
    assert automatic.translation_axis is None
    assert legacy.translation_axis == (0.0, 1.0, 0.0)


def test_explicit_slide_axis_bypasses_sampling_with_non_unit_scale() -> None:
    """A non-unit scale cannot block the explicit-axis legacy branch."""
    from embodichain.lab.task_program.integrations.configured import (
        _decode_registered_lowerer,
    )

    factory = _decode_registered_lowerer(
        {
            "kind": "articulation_link_slide",
            "articulation_id": _OPEN_DRAWER_ENTITY_ID,
            "articulation_simulation_uid": _OPEN_DRAWER_ENTITY_ID,
            "link_entity_id": _OPEN_DRAWER_HANDLE_ID,
            "translation_axis": [0.0, -2.0, 0.0],
        },
        path="runtime_services.lowerer",
    )
    vertices = torch.tensor(
        [[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]],
    )
    triangles = torch.tensor([[0, 1, 2]])
    drawer = SimpleNamespace(
        link_names=(_OPEN_DRAWER_HANDLE_LINK_NAME,),
        joint_names=("drawer_joint",),
        cfg=SimpleNamespace(
            init_qpos=(0.0,),
            body_scale=(1.0, 2.0, 1.0),
        ),
        get_link_vert_face=lambda name: (vertices, triangles),
    )
    drawer_ref = SceneArticulationRef(_OPEN_DRAWER_ENTITY_ID)
    registry = SceneRegistry(
        (
            SceneEntityRegistration(
                ref=drawer_ref,
                state_provider=_NeverObserveProvider(),
            ),
            SceneEntityRegistration(
                ref=SceneLinkRef(_OPEN_DRAWER_HANDLE_ID),
                state_provider=_NeverObserveProvider(),
                parent=drawer_ref,
                native_name=_OPEN_DRAWER_HANDLE_LINK_NAME,
            ),
        )
    )
    robot = object()
    engine = AtomicSkillEngine.__new__(AtomicSkillEngine)
    engine._planning_services = SimpleNamespace(  # type: ignore[attr-defined]
        robot=robot,
        device=torch.device("cpu"),
    )
    simulation = SimpleNamespace(
        get_articulation=lambda identifier: (
            drawer if identifier == _OPEN_DRAWER_ENTITY_ID else None
        )
    )

    with patch(
        "embodichain.lab.task_program.integrations._configured_services."
        "sample_initial_articulation_geometry",
        side_effect=AssertionError("explicit axes must not sample geometry"),
    ) as sampler:
        lowerer = factory.create(
            simulation=simulation,
            robot=robot,
            scene_registry=registry,
            engine=engine,
        )

    sampler.assert_not_called()
    assert lowerer._semantics.geometry == {}
    assert torch.equal(
        lowerer._semantics.affordance.translation_axis,
        torch.tensor([0.0, -2.0, 0.0]),
    )


def test_open_drawer_lowerer_accepts_only_canonical_payload() -> None:
    """Serialized calls name the handle while presets own motion options."""
    options = SlideOptions(
        direction="pull",
        hand_interp_steps=12,
        approach_distance=0.10,
        translation_distance=0.18,
    )
    from embodichain.lab.task_program.integrations._configured_services import (
        _ArticulationLinkSlideLowerer,
    )

    lowerer = _ArticulationLinkSlideLowerer(
        ObjectSemantics(
            label="drawer_handle",
            entity_id=_OPEN_DRAWER_HANDLE_ID,
            geometry=_drawer_handle_point_cloud_geometry(),
            affordance=SlideAffordance(
                mesh_vertices=torch.tensor(
                    [[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]]
                ),
                mesh_triangles=torch.tensor([[0, 1, 2]]),
                translation_axis=torch.tensor([-1.0, 0.0, 0.0]),
            ),
        ),
        _OPEN_DRAWER_HANDLE_ID,
    )
    minimal = {"handle": _OPEN_DRAWER_HANDLE_ID}
    lowering = lowerer.lower(
        RegisteredSemanticCall(
            call_id=_OPEN_DRAWER_CALL_ID,
            arguments=minimal,
        ),
        context=None,  # type: ignore[arg-type]
        bound=None,  # type: ignore[arg-type]
        option_template=options,
    )
    assert lowering.goal.target_pose.entity_id == _OPEN_DRAWER_HANDLE_ID

    with pytest.raises(ValueError, match="motion options belong"):
        lowerer.lower(
            RegisteredSemanticCall(
                call_id=_OPEN_DRAWER_CALL_ID,
                arguments={**minimal, "direction": "push"},
            ),
            context=None,  # type: ignore[arg-type]
            bound=None,  # type: ignore[arg-type]
            option_template=options,
        )


def test_open_drawer_lowerer_owns_a_snapshot_of_the_current_target_pose() -> None:
    """Snapshot mode lowers one current pose without a dynamic scene reference."""
    from embodichain.lab.task_program.integrations._configured_services import (
        _ArticulationLinkSlideLowerer,
    )

    observed_pose = torch.eye(4, dtype=torch.float32)
    lowerer = _ArticulationLinkSlideLowerer(
        ObjectSemantics(
            label="drawer_handle",
            entity_id=_OPEN_DRAWER_HANDLE_ID,
            geometry=_drawer_handle_point_cloud_geometry(),
            affordance=SlideAffordance(
                mesh_vertices=torch.tensor(
                    [[-0.1, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]]
                ),
                mesh_triangles=torch.tensor([[0, 1, 2]]),
                translation_axis=torch.tensor([-1.0, 0.0, 0.0]),
            ),
        ),
        _OPEN_DRAWER_HANDLE_ID,
        target_pose_mode="snapshot",
    )
    context = SimpleNamespace(
        scene=SimpleNamespace(
            entities={
                _OPEN_DRAWER_HANDLE_ID: SimpleNamespace(pose=observed_pose),
            }
        )
    )

    lowering = lowerer.lower(
        RegisteredSemanticCall(
            call_id=_OPEN_DRAWER_CALL_ID,
            arguments={"handle": _OPEN_DRAWER_HANDLE_ID},
        ),
        context=context,  # type: ignore[arg-type]
        bound=None,  # type: ignore[arg-type]
        option_template=SlideOptions(),
    )
    observed_pose[0, 0] = 2.0

    assert isinstance(lowering.goal.target_pose, torch.Tensor)
    assert torch.equal(lowering.goal.target_pose, torch.eye(4))


def test_cube_config_registers_embodied_env_with_its_integration_factory() -> None:
    """Repeated Pick/Place needs no environment subclass or task module."""
    payload, cfg, spec = _configure_cube_environment()
    expected = _cube_integration()

    assert payload["id"] == "TaskProgramRepeatedPickPlace-v1"
    assert cfg.task_program is not None
    assert spec.cls is EmbodiedEnv
    assert spec.max_episode_steps == cfg.max_episode_steps
    assert spec.task_program_registration is not None
    assert (
        spec.task_program_registration.fingerprint == expected.registration.fingerprint
    )
    assert spec.task_program_adapter_factory is not None
    assert (
        spec.task_program_adapter_factory.registration is spec.task_program_registration
    )
    assert (
        spec.task_program_adapter_factory.integration_fingerprint
        == expected.integration_fingerprint
    )


@pytest.mark.parametrize(
    "create_binding",
    (_cube_robot_profile_binding, _drawer_robot_profile_binding),
)
def test_example_profiles_execute_only_open_loop_trajectories(
    create_binding: Callable[[], SimulationRobotSkillProfileBinding],
) -> None:
    """Both tutorials use timed execution without effects or retry layers."""
    binding = create_binding()
    preset = binding.presets[0]

    assert preset.preset_id == "trajectory"
    assert preset.motion_policy.sample_count == _EXPECTED_TRAJECTORY_SAMPLE_COUNT
    assert preset.motion_policy.dynamic_collision_mode is DynamicCollisionMode.OFF
    assert preset.tracking_policy.in_flight is None
    assert isinstance(preset.tracking_policy.terminal, TimedTerminalAcceptance)
    assert preset.tracking_policy.terminal.settle_duration == 0.0
    assert preset.recovery_policy.max_replans == 0
    assert preset.recovery_policy.max_skill_retries == 0
    assert preset.workflow_recovery_policy.max_recovery_attempts == 0
    assert dict(preset.effect_monitors) == {}
    assert preset.runner_cfg.hold_on_completion is False
    assert preset.runner_cfg.hold_during_effect_verification is False
    assert preset.runner_cfg.minimum_cycle_time == 0.0


def test_cube_policy_and_skill_parameters_have_single_component_owners() -> None:
    """Execution and grasp tuning live in policy and embodiment components."""
    integration = _read_payload(_REPEATED_CUBE_INTEGRATION)
    policy = _read_payload(_TRAJECTORY_POLICY)
    embodiment = _read_payload(_UR5_COMPONENT)

    assert "motion" not in integration.get("profile", {})
    assert "grasp_pose_generators" not in integration.get("runtime_services", {})
    assert policy["motion"]["sample_count"] == _EXPECTED_TRAJECTORY_SAMPLE_COUNT
    services = embodiment["skill_profile"]["runtime_services"]
    assert services["grasp_pose_generators"]["eef"]["sample_count"] == (
        _EXPECTED_GRASP_SAMPLES
    )


def test_cube_registration_has_no_contact_evidence_route() -> None:
    """The trajectory tutorial does not construct its former contact observer."""
    declaration = (
        _cube_integration().registration.catalog.control_part_evidence_declaration
    )
    assert declaration is None


@pytest.mark.parametrize(
    "relative_path",
    (
        Path("tasks/manipulation/repeated_pick_place/task.ur5.yaml"),
        _RUBIKS_CUBE_GYM_CONFIG,
        Path("tasks/manipulation/open_drawer/task.ur5.yaml"),
    ),
)
def test_example_gym_configs_keep_minimal_recording_configuration(
    relative_path: Path,
) -> None:
    """Runnable examples retain deterministic physics and LeRobot recording."""
    payload = _read_payload(relative_path)
    if relative_path.parent.name in {"repeated_pick_place", "open_drawer"}:
        environment = _read_payload(relative_path.parent / "envs/default.yaml")
        assert payload["environment"] == {
            "default": "envs/default.yaml",
            "newton": "envs/newton.yaml",
        }
    else:
        environment = _read_payload(relative_path.parent / "env.yaml")
        assert payload["environment"] == {"component": "env.yaml"}
    assert set(payload["task_program"]) == {
        "program",
        "integration",
        "execution_policy",
    }
    assert set(payload["embodiment"]) <= {"component", "overrides", "camera_overrides"}
    assert "task_program" not in environment
    assert "version" not in payload
    assert "task_program_path" not in payload
    assert "task_program_integration_path" not in payload
    assert "task_program_runtime" not in payload
    assert environment["env"]["events"] == {}
    assert set(environment["env"]["dataset"]) == {"lerobot"}
    recorder = environment["env"]["dataset"]["lerobot"]
    assert recorder["func"] == "LeRobotRecorder"
    assert recorder["mode"] == "save"
    instruction = _read_payload(relative_path.parent / "task_program/program.yaml")[
        "instruction"
    ]
    assert isinstance(instruction, str) and instruction.strip()
    assert "instruction" not in recorder["params"]
    assert environment["physics"] == "default"
    assert "physics_config" not in environment


def test_vertical_slice_payloads_expose_no_motion_layer_fields() -> None:
    """Official examples remain semantic data without controller/planner knobs."""
    forbidden_fields = {
        "action",
        "control_part",
        "eef",
        "joint_ids",
        "motion_generator",
        "planner",
        "qpos",
        "sample_count",
        "tcp",
        "trajectory",
    }

    def keys(value: object) -> set[str]:
        if type(value) is dict:
            return set(value).union(*(keys(item) for item in value.values()))
        if type(value) is list:
            return set().union(*(keys(item) for item in value))
        return set()

    for path in (_REPEATED_CUBE_PROGRAM, _OPEN_DRAWER_PROGRAM):
        assert forbidden_fields.isdisjoint(keys(_read_payload(path)))


__all__: list[str] = []


def test_slide_joint_targets_are_intent_not_motion_options() -> None:
    from embodichain.lab.task_program.integrations._configured_services import (
        _ArticulationLinkSlideLowerer,
    )
    from embodichain.lab.task_program.integrations.configured import (
        _decode_registered_lowerer,
    )

    factory = _decode_registered_lowerer(
        {
            "kind": "articulation_link_slide",
            "articulation_id": "drawer",
            "articulation_simulation_uid": "drawer",
            "link_entity_id": "drawer_handle",
            "joint_target": {"joint_name": "rail", "axis_sign": -1},
        },
        path="lowerer",
    )
    assert factory.joint_target == ("rail", -1)
    semantics = ObjectSemantics(
        label="handle",
        entity_id="drawer_handle",
        geometry={},
        affordance=SlideAffordance(
            mesh_vertices=torch.zeros(3, 3),
            mesh_triangles=torch.tensor([[0, 1, 2]]),
            joint_name="rail",
            joint_limits=(0.0, 0.3),
        ),
    )
    lowerer = _ArticulationLinkSlideLowerer(
        semantics, "drawer_handle", joint_target=("drawer", "rail", -1)
    )
    options = SlideOptions()
    for position in (0.18, 0.0):
        goal = lowerer.lower(
            RegisteredSemanticCall(
                call_id=_OPEN_DRAWER_CALL_ID,
                arguments={"handle": "drawer_handle", "position": position},
            ),
            context=None,
            bound=None,
            option_template=options,
        ).goal
        assert goal.joint_target.position == position
        assert goal.joint_target.joint_name == "rail"
    assert options.direction == "pull"
    for value in [True, float("nan")]:
        # Registered payload decoding may reject nonfinite values first.
        with pytest.raises((TypeError, ValueError)):
            lowerer.lower(
                RegisteredSemanticCall(
                    call_id=_OPEN_DRAWER_CALL_ID,
                    arguments={"handle": "drawer_handle", "position": value},
                ),
                context=None,
                bound=None,
                option_template=options,
            )
