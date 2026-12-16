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

from __future__ import annotations

from typing import Any

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from embodichain.lab.sim import (
    SimulationManager,
    SimulationManagerCfg,
    VisualMaterialCfg,
)
from embodichain.lab.sim.objects import Articulation, ArticulationJointKinematics, Robot
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    JointDrivePropertiesCfg,
    MassPropertiesCfg,
    physics_cfg_for_backend,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.data import get_data_path
from embodichain.utils.math import matrix_from_quat
from dexsim.types import ActorType, DriveType

ART_PATH = "SlidingBoxDrawer/SlidingBoxDrawer.urdf"
USD_DRAWER_PATH = "DrawerUSD/drawer_001.usdc"
# These small scenes do not inspect pixels; leave room for all tested links.
TEST_SCENE_NODE_CAPACITY = 512
TEST_VIEWPORT_SIZE = 64

NUM_ARENAS = 10
NEWTON_EFFORT_TARGET_MODE = 4
DRIVE_TEST_STIFFNESS = 12.0
DRIVE_TEST_DAMPING = 4.0


@pytest.mark.gpu
@pytest.mark.requires_sim
def test_native_continuous_urdf_joint_preserves_unlimited_rotation(
    tmp_path: Path,
) -> None:
    from dexsim.spawn.adapters import newton_articulation_adapter

    if not getattr(
        newton_articulation_adapter, "PRESERVES_CONTINUOUS_URDF_LIMITS", False
    ):
        pytest.skip("Requires DexSim continuous joint patch.")
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend
    from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg

    path = tmp_path / "continuous.urdf"
    path.write_text(
        """<robot name="continuous">
    <link name="base"/><link name="wheel">
      <inertial><mass value="1"/><inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial>
      <collision><geometry><cylinder radius=".03" length=".01"/></geometry></collision>
      <visual><geometry><cylinder radius=".03" length=".01"/></geometry></visual>
    </link><joint name="spin" type="continuous"><parent link="base"/><child link="wheel"/><axis xyz="0 0 1"/></joint>
    </robot>""",
        encoding="utf-8",
    )
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            startup_summary="off",
            enable_entity_gizmo=False,
            physics_cfg=NewtonPhysicsCfg(
                use_cuda_graph=False,
                num_substeps=1,
                solver_cfg={"solver_type": "mujoco_warp"},
            ),
            render_cfg=RenderCfg(renderer="hybrid"),
        )
    )
    try:
        art = sim.add_articulation(
            ArticulationCfg(
                uid="wheel",
                fpath=str(path),
                init_pos=(0, 0, 1),
                joint_drive_props=JointDrivePropertiesCfg(drive_type="none"),
            )
        )
        sim.prepare()
        backend = get_newton_backend(sim.get_world())
        assert not backend.solver.mj_model.jnt_limited[-1]
        # Newton canonicalizes infinity to its internal unlimited MAXVAL
        # sentinel. Assert source semantics and the actual solver's limit flag.
        joint = sim.spawn_result.handles["arena_0/wheel"].articulation_desc.joints[0]
        assert np.isneginf(joint.lower_limit)
        assert np.isposinf(joint.upper_limit)
        angle = 4 * torch.pi
        art.set_qpos(torch.tensor([[angle]], device=sim.device), target=False)
        sim.update(step=1)
        torch.testing.assert_close(
            art.get_qpos(), torch.tensor([[angle]], device=sim.device)
        )
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


def _inertia_tensor(inertia: torch.Tensor, com_pose: torch.Tensor) -> torch.Tensor:
    """Compare physical inertia independently of the chosen principal axes."""
    rotation = matrix_from_quat(com_pose[..., 3:])
    return rotation @ torch.diag_embed(inertia) @ rotation.transpose(-1, -2)


@pytest.mark.requires_sim
def test_default_sparse_drive_config_preserves_loaded_properties(
    tmp_path: Path,
) -> None:
    """Each configured drive field preserves other loaded fields and joints."""
    from embodichain.lab.sim.cfg import DefaultPhysicsCfg

    asset = tmp_path / "sparse_drive.urdf"
    asset.write_text(
        """<robot name="sparse_drive">
      <link name="base"><inertial><mass value="1"/><inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial></link>
      <link name="slider"><inertial><mass value="1"/><inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial></link>
      <link name="hinge"><inertial><mass value="1"/><inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial></link>
      <joint name="slide" type="prismatic"><parent link="base"/><child link="slider"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="101" velocity="5"/><dynamics damping=".2" friction=".1"/></joint>
      <joint name="hinge" type="revolute"><parent link="slider"/><child link="hinge"/><axis xyz="0 0 1"/><limit lower="-1" upper="1" effort="202" velocity="6"/><dynamics damping=".3" friction=".2"/></joint>
    </robot>""",
        encoding="utf-8",
    )
    overrides = {
        "stiffness": 87.0,
        "damping": 4.0,
        "max_effort": 31.0,
        "max_velocity": 2.5,
        "friction": 0.0,
        "armature": 0.02,
    }
    sim = SimulationManager(
        SimulationManagerCfg(
            num_envs=2,
            headless=True,
            enable_entity_gizmo=False,
            robot_ik_gizmo=None,
            physics_cfg=DefaultPhysicsCfg(device="cpu", gravity=(0, 0, 0)),
            startup_summary="off",
            scene_node_capacity=128,
        ),
        requires_native_renderer=False,
    )
    articulations = {}
    art = source = None
    try:
        config = {"fpath": str(asset), "build_pk_chain": False, "init_qpos": [0, 0]}
        source = sim.add_articulation(
            ArticulationCfg.from_dict({**config, "uid": "source"})
        )
        for field, value in overrides.items():
            articulations[field] = sim.add_articulation(
                ArticulationCfg.from_dict(
                    {
                        **config,
                        "uid": field,
                        "asset_physics_mode": "overlay",
                        "joint_drive_props": {field: {"slide": value}},
                    }
                )
            )
        sim.prepare()
        source_values = source.get_joint_drive()
        source_modes = source.get_joint_drive_type()
        for configured_field, art in articulations.items():
            source_columns = [
                source.joint_names.index(name) for name in art.joint_names
            ]
            selected_column = art.joint_names.index("slide")
            for field, original, actual in zip(
                overrides, source_values, art.get_joint_drive(), strict=True
            ):
                expected = original[:, source_columns].clone()
                if field == configured_field:
                    expected[:, selected_column] = overrides[field]
                torch.testing.assert_close(
                    actual, expected, msg=f"{configured_field}: {field}"
                )
                torch.testing.assert_close(
                    getattr(art, f"default_joint_{field}"), expected
                )
            assert art.get_joint_drive_type() == [
                [row[column] for column in source_columns] for row in source_modes
            ]
    finally:
        art = source = None
        articulations.clear()
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


@pytest.mark.requires_sim
def test_newton_initial_hold_targets_for_multiple_articulations(tmp_path: Path) -> None:
    from embodichain.lab.sim.cfg import NewtonPhysicsCfg

    asset = tmp_path / "initial_slider.urdf"
    asset.write_text("""<robot name="initial_slider">
      <link name="base"><inertial><mass value="1"/><inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial></link>
      <link name="slider"><inertial><mass value="1"/><inertia ixx=".1" ixy="0" ixz="0" iyy=".1" iyz="0" izz=".1"/></inertial></link>
      <joint name="slide" type="prismatic"><parent link="base"/><child link="slider"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="100" velocity="10"/></joint>
    </robot>""")
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            enable_entity_gizmo=False,
            physics_cfg=NewtonPhysicsCfg(
                device="cpu",
                gravity=(0, 0, 0),
                collision_cfg=None,
                solver_cfg={"solver_type": "semi_implicit"},
            ),
        ),
        requires_native_renderer=False,
    )
    articulations = []
    art = None
    try:
        initial_positions = (0.2, -0.3)
        for index, position in enumerate(initial_positions):
            articulations.append(
                sim.add_articulation(
                    ArticulationCfg(
                        uid=f"slider_{index}", fpath=str(asset), init_qpos=[position]
                    )
                )
            )
        sim.prepare()
        for art, position in zip(articulations, initial_positions, strict=True):
            expected = torch.tensor([[position]])
            torch.testing.assert_close(art.get_qpos(), expected)
            torch.testing.assert_close(art.get_qpos(target=True), expected)
    finally:
        art = None
        articulations.clear()
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


def _write_root_pose_with_pending_gpu_selection(
    art: Articulation,
    pose: torch.Tensor,
    env_ids: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise both root writes and standalone refresh after an async selection."""
    view = art.body_data.articulation_view
    batch_type = type(view.batch)
    select = batch_type.select
    compute = batch_type.compute_kinematics
    stream = torch.cuda.Stream(device=pose.device)
    stream.wait_stream(torch.cuda.current_stream(pose.device))
    ready = torch.cuda.Event()

    def delay_selection(batch, rows):
        # Finish the row-to-host conversion before queuing a delay on the
        # producer stream. Native indices are gathered asynchronously after it.
        host_rows = rows.tolist() if isinstance(rows, torch.Tensor) else rows
        torch.cuda._sleep(300_000_000)
        selected = select(batch, host_rows)
        ready.record(stream)
        return selected

    def compute_when_ready(batch):
        assert ready.query(), "Native kinematics received unfinished CUDA indices"
        return compute(batch)

    with monkeypatch.context() as patch, torch.cuda.stream(stream):
        patch.setattr(batch_type, "select", delay_selection)
        patch.setattr(batch_type, "compute_kinematics", compute_when_ready)
        art.set_local_pose(pose, env_ids=env_ids)
        view.compute_kinematics(env_ids)
    torch.cuda.current_stream(pose.device).wait_stream(stream)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("env_ids", [None, [0]], ids=["all", "selected"])
def test_reset_root_and_joint_pose_writes_preserve_physics_state(
    tmp_path: Path,
    device: str,
    env_ids: list[int] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """State restoration publishes link poses without advancing any body."""
    # An off-axis COM makes even a hidden 1 ms step generate joint velocity.
    urdf_path = tmp_path / "pendulum.urdf"
    urdf_path.write_text(
        """<robot name="reset_pendulum">
  <link name="base">
    <inertial><mass value="1"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <link name="arm">
    <inertial><origin xyz="0.1 0 0"/><mass value="1"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <visual><origin xyz="0.1 0 0"/>
      <geometry><box size="0.2 0.02 0.02"/></geometry>
    </visual>
    <collision><origin xyz="0.1 0 0"/>
      <geometry><box size="0.2 0.02 0.02"/></geometry>
    </collision>
  </link>
  <joint name="hinge" type="revolute">
    <parent link="base"/><child link="arm"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="100" velocity="10"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    initial_angle = 0.5
    sim = SimulationManager(
        SimulationManagerCfg(headless=True, device=device, num_envs=2)
    )
    try:
        art = sim.add_articulation(
            ArticulationCfg(
                uid="pendulum",
                fpath=str(urdf_path),
                init_pos=(0.0, 0.0, 1.0),
                init_qpos=[initial_angle],
                asset_physics_mode="overlay",
                joint_drive_props=JointDrivePropertiesCfg(drive_type="none"),
            )
        )
        cube = sim.add_rigid_object(
            RigidObjectCfg(
                uid="falling_cube",
                shape=CubeCfg(size=(0.05, 0.05, 0.05)),
                init_pos=(1.0, 0.0, 2.0),
            )
        )
        sim.prepare()
        changed_qpos = torch.tensor([[0.8], [1.0]], device=sim.device)
        changed_qvel = torch.tensor([[0.2], [0.3]], device=sim.device)
        art.set_qpos(changed_qpos, target=False)
        art.set_qpos(changed_qpos, target=True)
        art.set_qvel(changed_qvel, target=False)
        initial_root = art.get_local_pose().clone()
        root_pose = initial_root.clone()
        cube_pose = cube.get_local_pose().clone()
        cube_velocity = cube.body_data.vel.clone()
        expected_qpos = changed_qpos.clone()
        expected_qvel = changed_qvel.clone()
        selected_rows = [0, 1] if env_ids is None else env_ids

        def assert_state() -> None:
            torch.testing.assert_close(
                art.get_local_pose(), root_pose, rtol=0, atol=1e-7
            )
            torch.testing.assert_close(art.get_qpos(), expected_qpos, rtol=0, atol=1e-7)
            torch.testing.assert_close(art.get_qvel(), expected_qvel, rtol=0, atol=1e-7)
            torch.testing.assert_close(cube.get_local_pose(), cube_pose, rtol=0, atol=0)
            torch.testing.assert_close(
                cube.body_data.vel, cube_velocity, rtol=0, atol=0
            )

            # Link orientation must be current immediately, without a physics step.
            angle = expected_qpos[:, 0]
            quaternion = torch.zeros((2, 4), device=sim.device)
            quaternion[:, 1] = torch.sin(angle / 2)
            quaternion[:, 3] = torch.cos(angle / 2)
            expected_link_pose = torch.eye(4, device=sim.device).repeat(2, 1, 1)
            expected_link_pose[:, :3, :3] = matrix_from_quat(quaternion)
            # The hinge has no origin offset, so arm and root frame origins coincide.
            expected_link_pose[:, :3, 3] = root_pose[:, :3]
            torch.testing.assert_close(
                art.get_link_pose("arm", to_matrix=True),
                expected_link_pose,
                rtol=0,
                atol=1e-6,
            )

        new_qpos = torch.tensor([[0.6], [0.7]], device=sim.device)
        for clear_dynamics in (False, True):
            expected_qpos[selected_rows] = new_qpos[selected_rows]
            art.set_qpos(expected_qpos[selected_rows], env_ids=env_ids, target=False)
            assert_state()

            # Binary fractions stay exact when arena offsets are added/subtracted.
            root_pose[selected_rows, :3] = torch.tensor(
                [0.25, -0.125, 1.5], device=sim.device
            )
            if device == "cuda:0" and env_ids is not None:
                _write_root_pose_with_pending_gpu_selection(
                    art, root_pose[selected_rows], env_ids, monkeypatch
                )
            else:
                art.set_local_pose(root_pose[selected_rows], env_ids=env_ids)
            assert_state()

            # Distinct commands make reset's hold targets and clearing observable.
            changed_target_qpos = torch.tensor([[-0.7], [-0.9]], device=sim.device)
            changed_target_qvel = torch.tensor([[0.4], [0.6]], device=sim.device)
            changed_qf = torch.tensor([[0.5], [0.7]], device=sim.device)
            art.set_qpos(changed_target_qpos, target=True)
            art.set_qvel(changed_target_qvel, target=True)
            art.set_qf(changed_qf)
            expected_target_qpos = changed_target_qpos.clone()
            expected_target_qvel = changed_target_qvel.clone()
            expected_qf = changed_qf.clone()

            art.reset(env_ids=env_ids, clear_dynamics=clear_dynamics)
            expected_qpos[selected_rows] = initial_angle
            expected_target_qpos[selected_rows] = initial_angle
            root_pose[selected_rows] = initial_root[selected_rows]
            if clear_dynamics:
                expected_qvel[selected_rows] = 0.0
                expected_target_qvel[selected_rows] = 0.0
                expected_qf[selected_rows] = 0.0
            torch.testing.assert_close(
                art.get_qpos(target=True), expected_target_qpos, rtol=0, atol=1e-7
            )
            torch.testing.assert_close(
                art.get_qvel(target=True), expected_target_qvel, rtol=0, atol=1e-7
            )
            torch.testing.assert_close(art.get_qf(), expected_qf, rtol=0, atol=1e-7)
            assert_state()
    finally:
        # Let conftest drain cleanup after this frame releases native facades.
        sim.destroy(exit_process=False)


@pytest.mark.parametrize("physics", ["default", "newton"])
def test_usdc_drawer_supports_named_kinematics_and_affordance_geometry(
    physics: str,
) -> None:
    """The three-drawer asset supports geometry and a one-joint Jacobian."""
    from embodichain.lab.sim.atomic_skills.articulation_geometry import (
        sample_initial_articulation_geometry,
    )

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cpu",
            num_envs=1,
            physics_cfg=physics_cfg_for_backend(physics),
        )
    )
    drawer = None
    try:
        drawer = sim.add_articulation(
            ArticulationCfg(
                uid="usd_drawer",
                fpath=get_data_path(USD_DRAWER_PATH),
                init_pos=(0.0, 0.0, 0.8),
                asset_physics_mode="overlay",
                joint_drive_props=JointDrivePropertiesCfg(drive_type="none"),
            )
        )
        sim.prepare()
        assert drawer.pk_chain is not None
        assert drawer.dof == 3
        top_joint = drawer.get_parent_joint_chain("top_drawer")[0]
        assert top_joint.name == "top_slide"
        assert top_joint.joint_type == "prismatic"
        assert top_joint.joint_limits == pytest.approx((-0.26, 0.0))

        geometry = sample_initial_articulation_geometry(
            drawer,
            "top_drawer",
            initial_qpos=drawer.cfg.init_qpos,
            initial_qpos_joint_names=drawer.joint_names,
            body_scale=drawer.cfg.body_scale,
            articulation_point_count=128,
            target_point_count=32,
        )
        assert geometry.target_link_point_cloud.shape == (32, 3)
        assert geometry.articulation_point_cloud.shape == (128, 3)
        assert geometry.non_target_articulation_point_cloud.shape == (128, 3)
        torch.testing.assert_close(
            geometry.prismatic_joint_axis, torch.tensor([0.0, 1.0, 0.0])
        )

        # Move only the top joint halfway open. Physics publishes link poses
        # after update; FK itself must evaluate a named state without mutation.
        top_joint_id = drawer.joint_names.index("top_slide")
        drawer.set_qpos(torch.tensor([[-0.13]]), joint_ids=[top_joint_id], target=False)
        sim.update()
        measured_qpos = drawer.get_qpos().clone()
        assert measured_qpos[0, top_joint_id] < -0.1
        fk = drawer.compute_fk(
            measured_qpos,
            link_names=drawer.link_names,
            qpos_joint_names=drawer.joint_names,
        )
        root = drawer.get_link_pose("cabinet", to_matrix=True)
        for index, link_name in enumerate(drawer.link_names):
            observed = torch.linalg.inv(root) @ drawer.get_link_pose(
                link_name, to_matrix=True
            )
            torch.testing.assert_close(fk[:, index], observed, atol=1e-5, rtol=1e-5)

        # Public state has three sibling joints; top_drawer's serial chain has
        # only top_slide. Passing the full state directly to PK used to fail.
        jacobian = drawer.compute_jacobian(
            drawer.get_qpos(), root_link_name="cabinet", end_link_name="top_drawer"
        )
        assert jacobian.shape == (1, 6, 1)
        torch.testing.assert_close(
            jacobian[0, :, 0], torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        )
        epsilon = 0.001
        delta = torch.zeros_like(measured_qpos)
        delta[:, top_joint_id] = epsilon
        plus = drawer.compute_fk(
            measured_qpos + delta,
            link_names=["top_drawer"],
            qpos_joint_names=drawer.joint_names,
        )
        minus = drawer.compute_fk(
            measured_qpos - delta,
            link_names=["top_drawer"],
            qpos_joint_names=drawer.joint_names,
        )
        torch.testing.assert_close(
            jacobian[:, :3, 0],
            (plus[:, 0, :3, 3] - minus[:, 0, :3, 3]) / (2 * epsilon),
            atol=1e-4,
            rtol=1e-4,
        )
        torch.testing.assert_close(drawer.get_qpos(), measured_qpos)
    finally:
        sim.destroy(exit_process=False)
        del drawer
        SimulationManager.flush_cleanup_queue()


def _assert_newton_collision_groups(entity: Any, env_index: int) -> None:
    """Inspect all link shapes until Scene exposes an articulation filter query."""
    binding = entity._physics_binding
    shape_ids = [shape_id for link in binding.links for shape_id in link.shape_ids]
    assert shape_ids
    groups = binding._runtime.model.shape_collision_group.numpy()
    assert {int(groups[shape_id]) for shape_id in shape_ids} == {env_index + 1}


def _teardown_newton_physics() -> None:
    from dexsim.engine.newton_physics import teardown_newton_physics

    teardown_newton_physics()


class _GravityEntity:
    """Record native gravity calls for an articulation test double."""

    def __init__(self) -> None:
        self.calls: list[bool] = []

    def enable_gravity(self, flag: bool) -> None:
        self.calls.append(flag)


@pytest.mark.no_sim
@pytest.mark.parametrize("enable", [True, False])
def test_set_gravity_updates_only_selected_environments(enable: bool) -> None:
    """Runtime gravity updates are dispatched to the requested native entities."""
    articulation = object.__new__(Articulation)
    articulation._entities = [_GravityEntity() for _ in range(3)]
    articulation._all_indices = torch.arange(3, dtype=torch.int32)

    articulation.set_gravity(enable, env_ids=(2, 0))

    assert articulation._entities[0].calls == [enable]
    assert articulation._entities[1].calls == []
    assert articulation._entities[2].calls == [enable]


@pytest.mark.no_sim
@pytest.mark.parametrize("is_newton_backend", [False, True])
def test_get_joint_type_uses_backend_neutral_descriptor_adapter(
    is_newton_backend: bool,
) -> None:
    """Joint type queries hide Default and Newton native descriptor APIs."""
    joint = SimpleNamespace(
        name="hinge",
        joint_type=SimpleNamespace(name="REVOLUTE"),
    )
    entity = SimpleNamespace(
        get_joint_names=lambda: [joint.name],
        get_joint_info=(lambda _: joint) if not is_newton_backend else (lambda _: None),
        get_joint_desc=(lambda _: joint),
    )
    articulation = object.__new__(Articulation)
    articulation._entities = [entity]
    articulation._data = SimpleNamespace(is_newton_backend=is_newton_backend)

    assert articulation.get_joint_type("hinge") == "revolute"


@pytest.mark.no_sim
def test_get_joint_type_prefers_descriptor_api_over_legacy_info() -> None:
    """Default DexSim must not emit the deprecated JointInfo warning."""
    joint = SimpleNamespace(
        name="hinge",
        joint_type=SimpleNamespace(name="REVOLUTE"),
    )
    legacy_called = False

    def legacy_info(_: str) -> object:
        nonlocal legacy_called
        legacy_called = True
        raise AssertionError("deprecated get_joint_info() was called")

    entity = SimpleNamespace(
        get_joint_names=lambda: [joint.name],
        get_joint_info=legacy_info,
        get_joint_desc=lambda _: joint,
    )
    articulation = object.__new__(Articulation)
    articulation._entities = [entity]
    articulation._data = SimpleNamespace(is_newton_backend=False)

    assert articulation.get_joint_type("hinge") == "revolute"
    assert not legacy_called


@pytest.mark.no_sim
def test_get_joint_type_rejects_unknown_joint() -> None:
    """Joint type queries fail before touching a native descriptor for bad names."""
    entity = SimpleNamespace(get_joint_names=lambda: ["hinge"])
    articulation = object.__new__(Articulation)
    articulation._entities = [entity]
    articulation._data = SimpleNamespace(is_newton_backend=False)

    with pytest.raises(ValueError, match="Unknown articulation joint"):
        articulation.get_joint_type("missing")


@pytest.mark.no_sim
def test_set_gravity_updates_all_environments_by_default() -> None:
    """Omitting environment indices applies gravity to every native entity."""
    articulation = object.__new__(Articulation)
    articulation._entities = [_GravityEntity() for _ in range(3)]
    articulation._all_indices = torch.arange(3, dtype=torch.int32)

    articulation.set_gravity(False)

    assert [entity.calls for entity in articulation._entities] == [
        [False],
        [False],
        [False],
    ]


@pytest.mark.no_sim
def test_clear_dynamics_routes_full_reset_through_backend_view() -> None:
    """Clearing dynamics delegates to the backend's complete native reset."""
    articulation = object.__new__(Articulation)
    articulation._all_indices = torch.arange(2, dtype=torch.int32)
    articulation._data = SimpleNamespace(articulation_view=MagicMock())

    articulation.clear_dynamics()

    articulation._data.articulation_view.clear_dynamics.assert_called_once()
    env_ids = articulation._data.articulation_view.clear_dynamics.call_args.args[0]
    assert torch.equal(env_ids, articulation._all_indices)


def test_get_qf_returns_all_articulation_joint_efforts():
    expected_qf = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=torch.float32)
    articulation = object.__new__(Articulation)
    articulation._data = SimpleNamespace(qf=expected_qf)

    actual_qf = articulation.get_qf()

    assert torch.equal(actual_qf, expected_qf)


@pytest.mark.no_sim
def test_compute_fk_reorders_named_qpos_into_kinematic_joint_order():
    articulation = object.__new__(Articulation)
    captured: dict[str, object] = {}
    expected_result = {"target": object()}

    def forward_kinematics(
        *,
        th: torch.Tensor,
        frame_indices: object,
    ) -> dict[str, object]:
        captured["qpos"] = th.clone()
        captured["frame_indices"] = frame_indices
        return expected_result

    articulation.pk_chain = SimpleNamespace(
        get_joint_parameter_names=lambda: ["joint_a", "joint_b"],
        forward_kinematics=forward_kinematics,
    )

    result = articulation.compute_fk(
        torch.tensor(((2.0, 1.0),)),
        qpos_joint_names=("joint_b", "joint_a"),
        to_dict=True,
    )

    assert result is expected_result
    assert torch.equal(captured["qpos"], torch.tensor(((1.0, 2.0),)))
    assert captured["frame_indices"] is None


@pytest.mark.no_sim
def test_compute_fk_rejects_named_qpos_for_serial_chain():
    articulation = object.__new__(Articulation)
    articulation.pk_chain = SimpleNamespace(
        get_joint_parameter_names=lambda: ["joint"],
    )

    with pytest.raises(ValueError, match="cannot be combined with serial-chain FK"):
        articulation.compute_fk(
            torch.tensor((0.0,)),
            end_link_name="target",
            qpos_joint_names=("joint",),
        )


@pytest.mark.no_sim
def test_get_parent_joint_chain_returns_backend_neutral_child_to_root_values():
    articulation = object.__new__(Articulation)
    articulation._data = SimpleNamespace(link_names=["body", "door", "door_handle"])
    fixed_origin = torch.eye(4).numpy()
    fixed = SimpleNamespace(
        name="handle_fixed",
        joint_type=SimpleNamespace(name="FIXED"),
        parent_link_name="door",
        child_link_name="door_handle",
        origin_pose=fixed_origin,
        axis=torch.zeros(3).numpy(),
        lower_limit=0.0,
        upper_limit=0.0,
    )
    hinge = SimpleNamespace(
        name="door_hinge",
        joint_type=SimpleNamespace(name="REVOLUTE"),
        parent_link_name="body",
        child_link_name="door",
        origin_pose=torch.eye(4).numpy(),
        axis=torch.tensor([0.0, 0.0, 1.0]).numpy(),
        lower_limit=0.0,
        upper_limit=2.0,
    )
    joint_infos = {fixed.name: fixed, hinge.name: hinge}

    def legacy_info(_: str) -> object:
        raise AssertionError("deprecated get_joint_info() was called")

    articulation._entities = [
        SimpleNamespace(
            get_joint_names=lambda: [fixed.name, hinge.name],
            get_joint_info=legacy_info,
            get_joint_desc=joint_infos.__getitem__,
        )
    ]

    chain = articulation.get_parent_joint_chain("door_handle")
    fixed_origin[0, 3] = 9.0

    assert all(isinstance(joint, ArticulationJointKinematics) for joint in chain)
    assert [joint.name for joint in chain] == ["handle_fixed", "door_hinge"]
    assert [joint.joint_type for joint in chain] == ["fixed", "revolute"]
    assert chain[1].joint_limits == (0.0, 2.0)
    assert chain[0].origin_pose[0, 3].item() == 0.0


@pytest.mark.no_sim
def test_get_parent_joint_chain_uses_newton_joint_descriptors_when_needed():
    articulation = object.__new__(Articulation)
    articulation._data = SimpleNamespace(
        link_names=["body", "door", "door_handle"],
        is_newton_backend=True,
    )
    fixed = SimpleNamespace(
        name="handle_fixed",
        joint_type=SimpleNamespace(name="FIXED"),
        parent_link_name="door",
        child_link_name="door_handle",
        origin_pose=np.eye(4, dtype=np.float32),
        axis=np.zeros(3, dtype=np.float32),
        lower_limit=np.asarray([0.0], dtype=np.float32),
        upper_limit=np.asarray([0.0], dtype=np.float32),
    )
    hinge = SimpleNamespace(
        name="door_hinge",
        joint_type=SimpleNamespace(name="REVOLUTE"),
        parent_link_name="body",
        child_link_name="door",
        origin_pose=np.eye(4, dtype=np.float32),
        axis=np.asarray([0.0, 0.0, 1.0], dtype=np.float32),
        lower_limit=np.asarray([0.0], dtype=np.float32),
        upper_limit=np.asarray([2.0], dtype=np.float32),
    )
    joint_descs = {fixed.name: fixed, hinge.name: hinge}
    entity = SimpleNamespace(
        get_joint_names=lambda: [fixed.name, hinge.name],
        get_joint_info=lambda _: None,
        get_joint_desc=joint_descs.__getitem__,
    )
    articulation._entities = [entity]

    chain = articulation.get_parent_joint_chain("door_handle")

    assert [joint.name for joint in chain] == ["handle_fixed", "door_hinge"]
    assert [joint.joint_type for joint in chain] == ["fixed", "revolute"]
    assert chain[1].joint_limits == (0.0, 2.0)


def _make_render_node_articulation(
    asset_type: type[Articulation] = Articulation, num_envs: int = 2
) -> tuple[Articulation, list[object]]:
    asset = object.__new__(asset_type)
    asset.uid = "arm"
    asset._data = SimpleNamespace(link_names=["wrist"])
    nodes = [object() for _ in range(num_envs)]
    asset._entities = []
    for node in nodes:
        entity = MagicMock(spec=["get_link_names", "get_render_body"])
        entity.get_link_names.return_value = ["wrist"]
        entity.get_render_body.return_value.render_node.return_value = node
        asset._entities.append(entity)
    return asset, nodes


@pytest.mark.no_sim
@pytest.mark.parametrize("asset_type", [Articulation, Robot])
@pytest.mark.parametrize("num_envs", [1, 3])
def test_get_link_render_nodes_uses_canonical_link_in_each_arena(
    asset_type: type[Articulation], num_envs: int
) -> None:
    asset, nodes = _make_render_node_articulation(asset_type, num_envs)

    assert asset.get_link_render_nodes("wrist") == nodes
    for entity in asset._entities:
        entity.get_render_body.assert_called_once_with("wrist")


@pytest.mark.no_sim
def test_get_link_render_nodes_rejects_unknown_link_before_native_access() -> None:
    asset, _ = _make_render_node_articulation()

    with pytest.raises(ValueError, match="has no link 'missing'"):
        asset.get_link_render_nodes("missing")

    for entity in asset._entities:
        entity.get_render_body.assert_not_called()


@pytest.mark.no_sim
@pytest.mark.parametrize("failure", ["missing_link", "missing_body", "missing_node"])
def test_get_link_render_nodes_rejects_incomplete_arena_topology(failure: str) -> None:
    asset, _ = _make_render_node_articulation()
    entity = asset._entities[1]
    if failure == "missing_link":
        entity.get_link_names.return_value = []
        error = "missing link 'wrist' in arena 1"
    else:
        if failure == "missing_body":
            entity.get_render_body.return_value = None
        else:
            entity.get_render_body.return_value.render_node.return_value = None
        error = "no render node in arena 1"

    with pytest.raises(RuntimeError, match=error):
        asset.get_link_render_nodes("wrist")


def _link_static_friction(art: Articulation, link_name: str, env_idx: int = 0) -> float:
    return art.get_link_physical_attr(link_names=[link_name], env_ids=[env_idx])[
        0
    ].static_friction


class _EntityMethodOverride:
    """Delegate every entity method except one overridden setter."""

    def __init__(self, entity, method_name: str, override):
        self._entity = entity
        self._method_name = method_name
        self._override = override

    def __getattr__(self, name: str):
        if name == self._method_name:
            return self._override
        return getattr(self._entity, name)


class TestLinkPhysicsOverrideCfg:
    """Pure-Python tests for per-link physics config merging."""

    def test_grouped_override_applies_only_configured_fields(self):
        base = RigidBodyPhysicsCfg.from_dict(
            {
                "rigid_props": {"linear_damping": 0.5},
                "material_props": {
                    "static_friction": 0.3,
                    "dynamic_friction": 0.25,
                },
            }
        )
        override = RigidBodyPhysicsCfg.from_dict(
            {"material_props": {"static_friction": 0.85}}
        )
        merged = override.to_dexsim_physical_attr(base=base.to_dexsim_physical_attr())
        assert abs(merged.static_friction - 0.85) < 1e-6
        assert abs(merged.dynamic_friction - 0.25) < 1e-6
        assert abs(merged.linear_damping - 0.5) < 1e-6


@pytest.mark.requires_sim
class BaseArticulationTest:
    """Shared test logic for CPU and CUDA."""

    DEVICE: str = "cpu"
    PHYSICS: str = "default"

    @staticmethod
    def _create_empty_sim(device: str, physics: str = "default") -> SimulationManager:
        physics_cfg = physics_cfg_for_backend(physics)
        if physics == "newton":
            physics_cfg.solver_cfg = {
                "solver_type": "mujoco_warp",
                "njmax": 8192,
                "nconmax": 8192,
            }
        config = SimulationManagerCfg(
            headless=True,
            device=device,
            num_envs=NUM_ARENAS,
            physics_cfg=physics_cfg,
            scene_node_capacity=TEST_SCENE_NODE_CAPACITY,
            width=TEST_VIEWPORT_SIZE,
            height=TEST_VIEWPORT_SIZE,
        )
        return SimulationManager(config)

    @classmethod
    def _build_scene(
        cls, device: str, physics: str = "default"
    ) -> tuple[SimulationManager, Articulation]:
        sim = cls._create_empty_sim(device, physics)
        art_path = get_data_path(ART_PATH)
        assert os.path.isfile(art_path)

        cfg_dict = {
            "fpath": art_path,
            "asset_physics_mode": "overlay",
            "joint_drive_props": {"drive_type": "force"},
        }
        art: Articulation = sim.add_articulation(
            cfg=ArticulationCfg.from_dict(cfg_dict)
        )
        sim.prepare()
        return sim, art

    @staticmethod
    def _destroy_sim(sim: SimulationManager, physics: str) -> None:
        sim.destroy()
        SimulationManager.flush_cleanup_queue()
        if physics == "newton":
            _teardown_newton_physics()
            import gc

            gc.collect()

    @pytest.fixture(scope="class")
    @classmethod
    def _class_sim(cls):
        sim, art = cls._build_scene(cls.DEVICE, cls.PHYSICS)
        stiffness, damping, max_effort, max_velocity, friction, armature = (
            t.clone() for t in art.get_joint_drive()
        )
        defaults = {
            "qpos_limits": art.body_data.qpos_limits.clone(),
            "stiffness": stiffness,
            "damping": damping,
            "max_effort": max_effort,
            "max_velocity": max_velocity,
            "friction": friction,
            "armature": armature,
        }
        try:
            yield sim, art, defaults
        finally:
            art = defaults = None
            cls._destroy_sim(sim, cls.PHYSICS)
            sim = None

    def _reset_shared_scene(self) -> None:
        if not torch.allclose(
            self.art.body_data.qpos_limits, self._defaults["qpos_limits"]
        ):
            self.art.set_qpos_limits(self._defaults["qpos_limits"].clone())
            if self.physics == "newton":
                self.sim.prepare()
        elif self.physics == "newton":
            backend = getattr(self.sim.spawn_result, "_functional_newton_backend", None)
            if backend is not None and getattr(backend(), "rebuild_required", False):
                self.sim.prepare()
        self.art.reset()
        current_drive = self.art.get_joint_drive()
        drive_keys = (
            "stiffness",
            "damping",
            "max_effort",
            "max_velocity",
            "friction",
            "armature",
        )
        if any(
            not torch.allclose(actual, self._defaults[key])
            for actual, key in zip(current_drive, drive_keys, strict=True)
        ):
            if self._has_native_mujoco_drive_validation():
                self.art.set_joint_drive(
                    stiffness=self._defaults["stiffness"].clone(),
                    damping=self._defaults["damping"].clone(),
                    max_effort=self._defaults["max_effort"].clone(),
                    friction=self._defaults["friction"].clone(),
                    armature=self._defaults["armature"].clone(),
                )
            else:
                self.art.set_joint_drive(
                    stiffness=self._defaults["stiffness"].clone(),
                    damping=self._defaults["damping"].clone(),
                    max_effort=self._defaults["max_effort"].clone(),
                    max_velocity=self._defaults["max_velocity"].clone(),
                    friction=self._defaults["friction"].clone(),
                    armature=self._defaults["armature"].clone(),
                    drive_type="force",
                )
        if self.physics != "newton":
            self.art.set_physical_visible(visible=False)

    @pytest.fixture(autouse=True)
    def _bind_and_reset(self, _class_sim):
        self.sim, self.art, self._defaults = _class_sim
        self.physics = self.PHYSICS
        self._reset_shared_scene()
        yield
        self._reset_shared_scene()
        self.__dict__.clear()

    def _has_native_mujoco_drive_validation(self) -> bool:
        return self.physics == "newton" and callable(
            getattr(self.art._entities[0], "_validate_newton_drive", None)
        )

    def test_local_pose_behavior(self):
        """Test set_local_pose and get_local_pose:
        - Drawer pose is correctly set
        """

        # Set initial poses
        distinct_xyzw = torch.tensor(
            [1.0, 2.0, 3.0, 4.0], device=self.sim.device
        ) / torch.sqrt(torch.tensor(30.0, device=self.sim.device))
        pose = torch.zeros(NUM_ARENAS, 7, device=self.sim.device)
        pose[:, 2] = 1.0
        pose[:, 3:7] = distinct_xyzw

        self.art.set_local_pose(pose, env_ids=None)

        # --- Check poses immediately after setting
        actual_pose = self.art.get_local_pose()
        xyz = actual_pose[0, :3]
        expected_pos = torch.tensor(
            [0.0, 0.0, 1.0], device=self.sim.device, dtype=torch.float32
        )
        assert torch.allclose(
            xyz, expected_pos, atol=1e-5
        ), f"FAIL: Drawer pose not set correctly: {xyz.tolist()}"
        torch.testing.assert_close(
            actual_pose[:, 3:7],
            distinct_xyzw.unsqueeze(0).expand(NUM_ARENAS, -1),
            atol=1e-5,
            rtol=1e-5,
        )

    def test_replicated_link_shapes_are_isolated_by_environment(self):
        """Every link shape must retain its replicated environment isolation."""
        for env_index, entity in enumerate(self.art._entities):
            if self.physics == "newton":
                _assert_newton_collision_groups(entity, env_index)
                continue
            expected = np.asarray([env_index, 1, 0, 0], dtype=np.uint32)
            physical_links = [
                link
                for link in entity.articulation_desc.links
                if link.rigid_body is not None
            ]
            assert physical_links
            for link in physical_links:
                np.testing.assert_array_equal(
                    link.rigid_body.collision_filter_data,
                    expected,
                )

    def test_body_data_exposes_link_mass_properties(self):
        """Current and initialization-time link mass properties share one layout."""
        data = self.art.body_data

        assert data.mass.shape == (NUM_ARENAS, self.art.num_links)
        assert data.inertia.shape == (NUM_ARENAS, self.art.num_links, 3)
        assert data.com_pose.shape == (NUM_ARENAS, self.art.num_links, 7)
        assert data.default_mass.shape == data.mass.shape
        assert data.default_inertia.shape == data.inertia.shape
        assert data.default_com_pose.shape == data.com_pose.shape
        assert torch.allclose(self.art.default_link_masses, data.default_mass)

    @pytest.mark.parametrize(
        "principal_moments",
        [(0.02, 0.02, 0.03), (0.02, 0.025, 0.03)],
        ids=["repeated-moments", "distinct-moments"],
    )
    def test_reset_restores_default_link_mass_properties(
        self, principal_moments: tuple[float, float, float]
    ) -> None:
        """Partial reset restores mass, inertia, and COM only for selected rows."""
        data = self.art.body_data
        link_name = self.art.link_names[0]
        link_id = self.art.link_names.index(link_name)
        env_ids = [0, 1]
        default_mass = data.default_mass[env_ids, link_id : link_id + 1].clone()
        default_inertia = data.default_inertia[env_ids, link_id : link_id + 1].clone()
        default_com_pose = data.default_com_pose[env_ids, link_id : link_id + 1].clone()
        changed_mass = default_mass + 0.5
        changed_inertia = (
            torch.tensor(principal_moments, device=self.sim.device)
            .expand_as(default_inertia)
            .clone()
        )
        changed_com_pose = default_com_pose.clone()
        changed_com_pose[..., 0] += 0.02
        changed_com_pose[..., 3:7] = torch.tensor(
            [1.0, 2.0, 3.0, 4.0], device=self.sim.device
        ) / torch.sqrt(torch.tensor(30.0, device=self.sim.device))

        self.art.set_mass(changed_mass, link_names=[link_name], env_ids=env_ids)
        self.art.set_inertia(
            changed_inertia,
            link_names=[link_name],
            env_ids=env_ids,
        )
        # Matrix writes may reorder principal axes. The COM setter rotates the
        # principal moments currently exposed by the backend.
        moments_for_com = self.art.get_inertia(
            link_names=[link_name], env_ids=env_ids
        ).clone()
        torch.testing.assert_close(
            moments_for_com.sort(dim=-1).values,
            changed_inertia.sort(dim=-1).values,
            atol=1e-5,
            rtol=0.0,
        )
        expected_tensor = _inertia_tensor(moments_for_com, changed_com_pose)
        default_tensor = _inertia_tensor(default_inertia, default_com_pose)
        self.art.set_com_pose(
            changed_com_pose,
            link_names=[link_name],
            env_ids=env_ids,
        )
        self.sim.prepare()
        torch.testing.assert_close(
            _inertia_tensor(
                self.art.get_inertia(link_names=[link_name], env_ids=env_ids),
                self.art.get_com_pose(link_names=[link_name], env_ids=env_ids),
            ),
            expected_tensor,
            atol=1e-5,
            rtol=0.0,
        )

        assert torch.allclose(
            data.default_mass[env_ids, link_id : link_id + 1], default_mass
        )
        assert torch.allclose(
            data.default_inertia[env_ids, link_id : link_id + 1], default_inertia
        )
        assert torch.allclose(
            data.default_com_pose[env_ids, link_id : link_id + 1], default_com_pose
        )

        self.art.reset(env_ids=[env_ids[0]])
        self.sim.prepare()
        mass_after_partial = self.art.get_mass(link_names=[link_name], env_ids=env_ids)
        inertia_after_partial = self.art.get_inertia(
            link_names=[link_name], env_ids=env_ids
        )
        com_after_partial = self.art.get_com_pose(
            link_names=[link_name], env_ids=env_ids
        )

        assert torch.allclose(mass_after_partial[0], default_mass[0], atol=1e-5)
        assert torch.allclose(mass_after_partial[1], changed_mass[1], atol=1e-5)
        # Repeated eigenvalues permit different equivalent principal frames;
        # the body-frame tensor and COM position must still round-trip.
        tensor_after_partial = _inertia_tensor(inertia_after_partial, com_after_partial)
        torch.testing.assert_close(
            tensor_after_partial[0], default_tensor[0], atol=1e-5, rtol=0.0
        )
        torch.testing.assert_close(
            tensor_after_partial[1], expected_tensor[1], atol=1e-5, rtol=0.0
        )
        torch.testing.assert_close(
            com_after_partial[0, ..., :3],
            default_com_pose[0, ..., :3],
            atol=1e-5,
            rtol=0.0,
        )
        torch.testing.assert_close(
            com_after_partial[1, ..., :3],
            changed_com_pose[1, ..., :3],
            atol=1e-5,
            rtol=0.0,
        )

        self.art.reset(env_ids=[env_ids[1]])
        self.sim.prepare()
        assert torch.allclose(
            self.art.get_mass(link_names=[link_name], env_ids=env_ids),
            default_mass,
            atol=1e-5,
        )
        restored_com_pose = self.art.get_com_pose(
            link_names=[link_name], env_ids=env_ids
        )
        torch.testing.assert_close(
            _inertia_tensor(
                self.art.get_inertia(link_names=[link_name], env_ids=env_ids),
                restored_com_pose,
            ),
            default_tensor,
            atol=1e-5,
            rtol=0.0,
        )
        torch.testing.assert_close(
            restored_com_pose[..., :3],
            default_com_pose[..., :3],
            atol=1e-5,
            rtol=0.0,
        )

    def test_control_api(self):
        """Test control API for setting and getting joint positions."""
        # Set initial joint positions
        qpos_zero = torch.zeros(
            (NUM_ARENAS, self.art.dof), dtype=torch.float32, device=self.sim.device
        )
        qpos = qpos_zero.clone()
        qpos[:, -1] = 0.1

        # Test setting joint positions directly.
        self.art.set_qpos(qpos, env_ids=None, target=False)
        target_qpos = self.art.body_data.qpos
        assert torch.allclose(
            target_qpos, qpos, atol=1e-5
        ), f"FAIL: Joint positions not set correctly: {target_qpos.tolist()}"

        self.art.set_qpos(qpos=qpos_zero, env_ids=None, target=False)

        # Position tracking requires explicit gains; a sparse drive_type overlay
        # preserves the drawer's passive source drive.
        self.art.set_joint_drive(
            stiffness=torch.full_like(qpos, 1e4),
            damping=torch.full_like(qpos, 1e3),
            drive_type="force",
        )
        # Test setting joint positions with target=True
        self.art.set_qpos(qpos, env_ids=None, target=True)
        self.sim.update(step=100)
        target_qpos = self.art.body_data.qpos
        assert torch.allclose(
            target_qpos, qpos, atol=1e-5
        ), f"FAIL: Joint positions not set correctly with target=True: {target_qpos.tolist()}"

        self.art.set_qpos(qpos=qpos_zero, env_ids=None, target=False)
        self.art.clear_dynamics()

        # Disable position/velocity servos so the force test measures effort motion.
        self.art.set_joint_drive(
            stiffness=qpos_zero,
            damping=qpos_zero,
            drive_type="force",
        )
        # Test setting joint forces
        qf = torch.ones(
            (NUM_ARENAS, self.art.dof), dtype=torch.float32, device=self.sim.device
        )
        self.art.set_qf(qf, env_ids=None)
        target_qf = self.art.body_data.qf
        assert torch.allclose(
            target_qf, qf, atol=1e-5
        ), f"FAIL: Joint forces not set correctly: {target_qf.tolist()}"
        print("Applying joint forces...")
        print(f"qpos before applying force: {qpos_zero.tolist()}")
        print(f"qf before applying force: {qf.tolist()}")

        self.sim.update(step=100)
        target_qpos = self.art.body_data.qpos
        print(f"target_qpos: {target_qpos}")
        print(f"qpos_zero: {qpos_zero}")
        print("qpos diff:", target_qpos - qpos_zero)
        # check target_qpos is greater than qpos
        assert torch.any(
            (target_qpos - qpos_zero).abs() > 1e-4
        ), f"FAIL: Target qpos did not change after applying force: {target_qpos.tolist()}"

    def test_set_physical_visible(self):
        self.art.set_physical_visible(
            visible=True,
            rgba=(0.1, 0.1, 0.9, 0.4),
        )
        self.art.set_physical_visible(visible=False)
        all_link_names = self.art.link_names
        self.art.set_physical_visible(visible=True, link_names=all_link_names[:3])

    def test_get_joint_drive_with_joint_ids(self):
        """Test get_joint_drive supports joint_ids and env_ids filtering."""
        (
            all_stiffness,
            all_damping,
            all_max_effort,
            all_max_velocity,
            all_friction,
            all_armature,
        ) = self.art.get_joint_drive()

        assert all_stiffness.shape == (
            NUM_ARENAS,
            self.art.dof,
        ), f"FAIL: Expected full stiffness shape {(NUM_ARENAS, self.art.dof)}, got {all_stiffness.shape}"

        if self.art.dof >= 2:
            joint_ids = [0, self.art.dof - 1]
        else:
            joint_ids = [0]

        env_ids = [0, 2, 4] if NUM_ARENAS >= 5 else [0]

        (
            stiffness,
            damping,
            max_effort,
            max_velocity,
            friction,
            armature,
        ) = self.art.get_joint_drive(joint_ids=joint_ids, env_ids=env_ids)

        expected_stiffness = all_stiffness[env_ids][:, joint_ids]
        expected_damping = all_damping[env_ids][:, joint_ids]
        expected_max_effort = all_max_effort[env_ids][:, joint_ids]
        expected_max_velocity = all_max_velocity[env_ids][:, joint_ids]
        expected_friction = all_friction[env_ids][:, joint_ids]
        expected_armature = all_armature[env_ids][:, joint_ids]

        expected_shape = (len(env_ids), len(joint_ids))
        assert (
            stiffness.shape == expected_shape
        ), f"FAIL: Expected stiffness shape {expected_shape}, got {stiffness.shape}"
        assert torch.allclose(
            stiffness, expected_stiffness, atol=1e-5
        ), "FAIL: stiffness does not match expected filtered values"
        assert torch.allclose(
            damping, expected_damping, atol=1e-5
        ), "FAIL: damping does not match expected filtered values"
        assert torch.allclose(
            max_effort, expected_max_effort, atol=1e-5
        ), "FAIL: max_effort does not match expected filtered values"
        assert torch.allclose(
            max_velocity, expected_max_velocity, atol=1e-5
        ), "FAIL: max_velocity does not match expected filtered values"
        assert torch.allclose(
            friction, expected_friction, atol=1e-5
        ), "FAIL: friction does not match expected filtered values"
        assert torch.allclose(
            armature, expected_armature, atol=1e-5
        ), "FAIL: armature does not match expected filtered values"

    def test_joint_limit_getters_support_env_and_joint_filters(self):
        """Test joint limit getters support joint_ids and env_ids filtering."""
        all_qpos_limits = self.art.body_data.qpos_limits
        (
            _stiffness,
            _damping,
            all_qf_limits,
            all_qvel_limits,
            _friction,
            _armature,
        ) = self.art.get_joint_drive()

        joint_ids = [0, self.art.dof - 1] if self.art.dof >= 2 else [0]
        env_ids = [0, 2, 4] if NUM_ARENAS >= 5 else [0]

        qpos_limits = self.art.get_qpos_limits(joint_ids=joint_ids, env_ids=env_ids)
        qvel_limits = self.art.get_qvel_limits(joint_ids=joint_ids, env_ids=env_ids)
        qf_limits = self.art.get_qf_limits(joint_ids=joint_ids, env_ids=env_ids)

        expected_qpos_limits = all_qpos_limits[env_ids][:, joint_ids, :]
        expected_qvel_limits = all_qvel_limits[env_ids][:, joint_ids]
        expected_qf_limits = all_qf_limits[env_ids][:, joint_ids]

        expected_qpos_shape = (len(env_ids), len(joint_ids), 2)
        expected_joint_shape = (len(env_ids), len(joint_ids))

        assert torch.allclose(
            self.art.body_data.qvel_limits, all_qvel_limits, atol=1e-5
        ), "FAIL: qvel_limits backing tensor does not match post-init joint drive state"
        assert torch.allclose(
            self.art.body_data.qf_limits, all_qf_limits, atol=1e-5
        ), "FAIL: qf_limits backing tensor does not match post-init joint drive state"

        assert (
            qpos_limits.shape == expected_qpos_shape
        ), f"FAIL: Expected qpos_limits shape {expected_qpos_shape}, got {qpos_limits.shape}"
        assert (
            qvel_limits.shape == expected_joint_shape
        ), f"FAIL: Expected qvel_limits shape {expected_joint_shape}, got {qvel_limits.shape}"
        assert (
            qf_limits.shape == expected_joint_shape
        ), f"FAIL: Expected qf_limits shape {expected_joint_shape}, got {qf_limits.shape}"

        assert torch.allclose(
            qpos_limits, expected_qpos_limits, atol=1e-5
        ), "FAIL: qpos_limits does not match expected filtered values"
        assert torch.allclose(
            qvel_limits, expected_qvel_limits, atol=1e-5
        ), "FAIL: qvel_limits does not match expected filtered values"
        assert torch.allclose(
            qf_limits, expected_qf_limits, atol=1e-5
        ), "FAIL: qf_limits does not match expected filtered values"

    def test_joint_limit_cache_tracks_set_joint_drive_updates(self):
        """Test qvel/qf limit caches stay aligned with set_joint_drive writes."""
        (
            _stiffness_before,
            _damping_before,
            all_qf_limits_before,
            all_qvel_limits_before,
            _friction_before,
            _armature_before,
        ) = self.art.get_joint_drive()

        joint_ids = [0, self.art.dof - 1] if self.art.dof >= 2 else [0]
        env_ids = [0, 2, 4] if NUM_ARENAS >= 5 else [0]
        env_ids_tensor = torch.as_tensor(
            env_ids, dtype=torch.long, device=self.sim.device
        )
        joint_ids_tensor = torch.as_tensor(
            joint_ids, dtype=torch.long, device=self.sim.device
        )

        new_qvel_limits = torch.full(
            (len(env_ids), len(joint_ids)),
            321.0,
            dtype=torch.float32,
            device=self.sim.device,
        )
        new_qf_limits = torch.full(
            (len(env_ids), len(joint_ids)),
            654.0,
            dtype=torch.float32,
            device=self.sim.device,
        )

        selection = {"joint_ids": joint_ids, "env_ids": env_ids}
        if self._has_native_mujoco_drive_validation():
            with pytest.raises(NotImplementedError, match="velocity_limit"):
                self.art.set_joint_drive(
                    max_effort=new_qf_limits, max_velocity=new_qvel_limits, **selection
                )
            torch.testing.assert_close(
                self.art.get_joint_drive()[2], all_qf_limits_before
            )
            torch.testing.assert_close(
                self.art.body_data.qf_limits, all_qf_limits_before
            )
            new_qvel_limits = all_qvel_limits_before[
                env_ids_tensor[:, None], joint_ids_tensor
            ]
            self.art.set_joint_drive(max_effort=new_qf_limits, **selection)
        else:
            self.art.set_joint_drive(
                max_effort=new_qf_limits, max_velocity=new_qvel_limits, **selection
            )

        (
            _stiffness_after,
            _damping_after,
            all_qf_limits_after,
            all_qvel_limits_after,
            _friction_after,
            _armature_after,
        ) = self.art.get_joint_drive()
        qvel_limits = self.art.get_qvel_limits(joint_ids=joint_ids, env_ids=env_ids)
        qf_limits = self.art.get_qf_limits(joint_ids=joint_ids, env_ids=env_ids)

        expected_qvel_limits = all_qvel_limits_before.clone()
        expected_qvel_limits[env_ids_tensor[:, None], joint_ids_tensor] = (
            new_qvel_limits
        )
        expected_qf_limits = all_qf_limits_before.clone()
        expected_qf_limits[env_ids_tensor[:, None], joint_ids_tensor] = new_qf_limits

        assert torch.allclose(
            self.art.body_data.qvel_limits, expected_qvel_limits, atol=1e-5
        ), "FAIL: qvel_limits backing tensor did not track set_joint_drive max_velocity"
        assert torch.allclose(
            self.art.body_data.qf_limits, expected_qf_limits, atol=1e-5
        ), "FAIL: qf_limits backing tensor did not track set_joint_drive max_effort"
        assert torch.allclose(
            all_qvel_limits_after, expected_qvel_limits, atol=1e-5
        ), "FAIL: live qvel limits did not match expected post-write state"
        assert torch.allclose(
            all_qf_limits_after, expected_qf_limits, atol=1e-5
        ), "FAIL: live qf limits did not match expected post-write state"
        assert torch.allclose(
            qvel_limits, new_qvel_limits, atol=1e-5
        ), "FAIL: filtered qvel_limits did not return the updated max_velocity values"
        assert torch.allclose(
            qf_limits, new_qf_limits, atol=1e-5
        ), "FAIL: filtered qf_limits did not return the updated max_effort values"

    def test_joint_limit_setters_update_selected_envs_and_body_data(self):
        """Test joint limit setters update selected envs and cached body data."""
        joint_ids = [0, self.art.dof - 1] if self.art.dof >= 2 else [0]
        env_ids = [0, 2] if NUM_ARENAS >= 3 else [0]

        original_qpos_limits = self.art.body_data.qpos_limits.clone()
        original_qvel_limits = self.art.body_data.qvel_limits.clone()
        original_qf_limits = self.art.body_data.qf_limits.clone()

        qpos_limits = self.art.get_qpos_limits(
            joint_ids=joint_ids, env_ids=env_ids
        ).clone()
        scale = torch.arange(
            1,
            len(env_ids) * len(joint_ids) + 1,
            dtype=torch.float32,
            device=self.sim.device,
        ).reshape(len(env_ids), len(joint_ids))
        tighten = torch.minimum(
            0.001 * scale,
            0.25 * (qpos_limits[:, :, 1] - qpos_limits[:, :, 0]),
        )
        qpos_limits[:, :, 0] += tighten
        qpos_limits[:, :, 1] -= tighten
        qvel_limits = 0.5 + 0.05 * scale
        qf_limits = 1.0 + 0.25 * scale

        self.art.set_qpos_limits(qpos_limits, joint_ids=joint_ids, env_ids=env_ids)
        if self._has_native_mujoco_drive_validation():
            with pytest.raises(NotImplementedError, match="velocity_limit"):
                self.art.set_qvel_limits(
                    qvel_limits, joint_ids=joint_ids, env_ids=env_ids
                )
            qvel_limits = original_qvel_limits[env_ids][:, joint_ids]
        else:
            self.art.set_qvel_limits(qvel_limits, joint_ids=joint_ids, env_ids=env_ids)
        self.art.set_qf_limits(qf_limits, joint_ids=joint_ids, env_ids=env_ids)

        updated_qpos_limits = self.art.get_qpos_limits(
            joint_ids=joint_ids, env_ids=env_ids
        )
        updated_qvel_limits = self.art.get_qvel_limits(
            joint_ids=joint_ids, env_ids=env_ids
        )
        updated_qf_limits = self.art.get_qf_limits(joint_ids=joint_ids, env_ids=env_ids)

        assert torch.allclose(
            updated_qpos_limits, qpos_limits, atol=1e-5
        ), "FAIL: filtered qpos_limits did not return the written values"
        assert torch.allclose(
            updated_qvel_limits, qvel_limits, atol=1e-5
        ), "FAIL: filtered qvel_limits did not return the written values"
        assert torch.allclose(
            updated_qf_limits, qf_limits, atol=1e-5
        ), "FAIL: filtered qf_limits did not return the written values"
        assert torch.allclose(
            self.art.body_data.qpos_limits[env_ids][:, joint_ids, :],
            qpos_limits,
            atol=1e-5,
        ), "FAIL: body_data qpos_limits cache did not update for the selected slice"
        assert torch.allclose(
            self.art.body_data.qvel_limits[env_ids][:, joint_ids],
            qvel_limits,
            atol=1e-5,
        ), "FAIL: body_data qvel_limits cache did not update for the selected slice"
        assert torch.allclose(
            self.art.body_data.qf_limits[env_ids][:, joint_ids],
            qf_limits,
            atol=1e-5,
        ), "FAIL: body_data qf_limits cache did not update for the selected slice"

        non_selected_joint_ids = [
            joint_id for joint_id in range(self.art.dof) if joint_id not in joint_ids
        ]
        if non_selected_joint_ids:
            assert torch.allclose(
                self.art.body_data.qpos_limits[env_ids][:, non_selected_joint_ids, :],
                original_qpos_limits[env_ids][:, non_selected_joint_ids, :],
                atol=1e-5,
            ), "FAIL: qpos_limits changed for non-selected joints in targeted environments"
            assert torch.allclose(
                self.art.body_data.qvel_limits[env_ids][:, non_selected_joint_ids],
                original_qvel_limits[env_ids][:, non_selected_joint_ids],
                atol=1e-5,
            ), "FAIL: qvel_limits changed for non-selected joints in targeted environments"
            assert torch.allclose(
                self.art.body_data.qf_limits[env_ids][:, non_selected_joint_ids],
                original_qf_limits[env_ids][:, non_selected_joint_ids],
                atol=1e-5,
            ), "FAIL: qf_limits changed for non-selected joints in targeted environments"

        untouched_env_ids = [
            env_id for env_id in range(NUM_ARENAS) if env_id not in env_ids
        ]
        if untouched_env_ids:
            assert torch.allclose(
                self.art.body_data.qpos_limits[untouched_env_ids],
                original_qpos_limits[untouched_env_ids],
                atol=1e-5,
            ), "FAIL: qpos_limits changed for untouched environments"
            assert torch.allclose(
                self.art.body_data.qvel_limits[untouched_env_ids],
                original_qvel_limits[untouched_env_ids],
                atol=1e-5,
            ), "FAIL: qvel_limits changed for untouched environments"
            assert torch.allclose(
                self.art.body_data.qf_limits[untouched_env_ids],
                original_qf_limits[untouched_env_ids],
                atol=1e-5,
            ), "FAIL: qf_limits changed for untouched environments"

    def test_joint_limit_setters_accept_single_env_convenience_shapes(self):
        """Test single-env convenience shapes for joint limit setters."""
        env_ids = [0]
        joint_ids = [0, self.art.dof - 1] if self.art.dof >= 2 else [0]

        original_qpos_limits = self.art.body_data.qpos_limits.clone()
        original_qvel_limits = self.art.body_data.qvel_limits.clone()
        original_qf_limits = self.art.body_data.qf_limits.clone()

        qpos_limits = self.art.get_qpos_limits(joint_ids=joint_ids, env_ids=env_ids)[
            0
        ].clone()
        scale = torch.arange(
            1,
            len(joint_ids) + 1,
            dtype=torch.float32,
            device=self.sim.device,
        )
        tighten = torch.minimum(
            0.001 * scale,
            0.25 * (qpos_limits[:, 1] - qpos_limits[:, 0]),
        )
        qpos_limits[:, 0] += tighten
        qpos_limits[:, 1] -= tighten
        qvel_limits = 0.6 + 0.05 * scale
        qf_limits = 1.5 + 0.1 * scale

        self.art.set_qpos_limits(qpos_limits, joint_ids=joint_ids, env_ids=env_ids)
        if self._has_native_mujoco_drive_validation():
            with pytest.raises(NotImplementedError, match="velocity_limit"):
                self.art.set_qvel_limits(
                    qvel_limits, joint_ids=joint_ids, env_ids=env_ids
                )
            qvel_limits = original_qvel_limits[env_ids[0], joint_ids]
        else:
            self.art.set_qvel_limits(qvel_limits, joint_ids=joint_ids, env_ids=env_ids)
        self.art.set_qf_limits(qf_limits, joint_ids=joint_ids, env_ids=env_ids)

        assert torch.allclose(
            self.art.get_qpos_limits(joint_ids=joint_ids, env_ids=env_ids),
            qpos_limits.unsqueeze(0),
            atol=1e-5,
        ), "FAIL: single-env qpos convenience shape did not write expected values"
        assert torch.allclose(
            self.art.get_qvel_limits(joint_ids=joint_ids, env_ids=env_ids),
            qvel_limits.unsqueeze(0),
            atol=1e-5,
        ), "FAIL: single-env qvel convenience shape did not write expected values"
        assert torch.allclose(
            self.art.get_qf_limits(joint_ids=joint_ids, env_ids=env_ids),
            qf_limits.unsqueeze(0),
            atol=1e-5,
        ), "FAIL: single-env qf convenience shape did not write expected values"

        non_selected_joint_ids = [
            joint_id for joint_id in range(self.art.dof) if joint_id not in joint_ids
        ]
        if non_selected_joint_ids:
            assert torch.allclose(
                self.art.body_data.qpos_limits[env_ids][:, non_selected_joint_ids, :],
                original_qpos_limits[env_ids][:, non_selected_joint_ids, :],
                atol=1e-5,
            ), "FAIL: single-env qpos write changed non-selected joints"
            assert torch.allclose(
                self.art.body_data.qvel_limits[env_ids][:, non_selected_joint_ids],
                original_qvel_limits[env_ids][:, non_selected_joint_ids],
                atol=1e-5,
            ), "FAIL: single-env qvel write changed non-selected joints"
            assert torch.allclose(
                self.art.body_data.qf_limits[env_ids][:, non_selected_joint_ids],
                original_qf_limits[env_ids][:, non_selected_joint_ids],
                atol=1e-5,
            ), "FAIL: single-env qf write changed non-selected joints"

        untouched_env_ids = [
            env_id for env_id in range(NUM_ARENAS) if env_id not in env_ids
        ]
        if untouched_env_ids:
            assert torch.allclose(
                self.art.body_data.qpos_limits[untouched_env_ids],
                original_qpos_limits[untouched_env_ids],
                atol=1e-5,
            ), "FAIL: single-env qpos write changed untouched environments"
            assert torch.allclose(
                self.art.body_data.qvel_limits[untouched_env_ids],
                original_qvel_limits[untouched_env_ids],
                atol=1e-5,
            ), "FAIL: single-env qvel write changed untouched environments"
            assert torch.allclose(
                self.art.body_data.qf_limits[untouched_env_ids],
                original_qf_limits[untouched_env_ids],
                atol=1e-5,
            ), "FAIL: single-env qf write changed untouched environments"

    def test_set_qpos_limits_failure_does_not_update_cache(self):
        """Test a failed DexSim qpos limit write leaves the Python cache unchanged."""
        env_ids = [0]
        joint_ids = [0, self.art.dof - 1] if self.art.dof >= 2 else [0]
        original_qpos_limits = self.art.body_data.qpos_limits.clone()

        qpos_limits = self.art.get_qpos_limits(
            joint_ids=joint_ids, env_ids=env_ids
        ).clone()
        scale = torch.arange(
            1,
            len(joint_ids) + 1,
            dtype=torch.float32,
            device=self.sim.device,
        ).unsqueeze(0)
        tighten = torch.minimum(
            0.001 * scale,
            0.25 * (qpos_limits[:, :, 1] - qpos_limits[:, :, 0]),
        )
        qpos_limits[:, :, 0] += tighten
        qpos_limits[:, :, 1] -= tighten

        original_entity = self.art._entities[0]

        def _fail_set_joint_limits(_limits, _joint_ids):
            return -1

        self.art._entities[0] = _EntityMethodOverride(
            original_entity,
            "set_joint_position_limits",
            _fail_set_joint_limits,
        )
        try:
            with pytest.raises(RuntimeError, match="set_joint_position_limits failed"):
                self.art.set_qpos_limits(
                    qpos_limits, joint_ids=joint_ids, env_ids=env_ids
                )
        finally:
            self.art._entities[0] = original_entity

        assert torch.allclose(
            self.art.body_data.qpos_limits,
            original_qpos_limits,
            atol=1e-5,
        ), "FAIL: qpos_limits cache changed after a failed DexSim write"

    def test_set_qpos_clamps_against_updated_qpos_limits(self):
        """Test set_qpos clamps to the selected environments' exact updated limits."""
        env_ids = [0, 1] if NUM_ARENAS >= 2 else [0]
        joint_ids = [0]
        if len(env_ids) == 2:
            qpos_limits = torch.tensor(
                [[[-0.02, 0.02]], [[-0.05, 0.01]]],
                dtype=torch.float32,
                device=self.sim.device,
            )
            requested_qpos = torch.tensor(
                [[0.5], [-0.5]],
                dtype=torch.float32,
                device=self.sim.device,
            )
            expected_qpos = torch.tensor(
                [[0.02], [-0.05]],
                dtype=torch.float32,
                device=self.sim.device,
            )
        else:
            qpos_limits = torch.tensor(
                [[[-0.02, 0.02]]],
                dtype=torch.float32,
                device=self.sim.device,
            )
            requested_qpos = torch.tensor(
                [[0.5]],
                dtype=torch.float32,
                device=self.sim.device,
            )
            expected_qpos = torch.tensor(
                [[0.02]],
                dtype=torch.float32,
                device=self.sim.device,
            )

        self.art.set_qpos_limits(qpos_limits, joint_ids=joint_ids, env_ids=env_ids)

        self.art.set_qpos(
            requested_qpos,
            joint_ids=joint_ids,
            env_ids=env_ids,
            target=False,
        )

        clamped_qpos = self.art.get_qpos()[env_ids][:, joint_ids]

        assert torch.allclose(
            clamped_qpos, expected_qpos, atol=1e-5
        ), f"FAIL: qpos did not clamp to the per-env updated limits: {clamped_qpos.tolist()}"


@pytest.mark.requires_sim
class BaseArticulationTopologyTest:
    """Isolated articulation topology, spawn-config, and material tests."""

    DEVICE: str = "cpu"
    PHYSICS: str = "default"

    def test_set_visual_material(self):
        """Test setting visual material properties."""
        if self.PHYSICS == "newton":
            pytest.skip(
                "DexSim Newton articulation visual-material helpers are render-Skeleton only."
            )
        sim, art = BaseArticulationTest._build_scene(self.DEVICE, self.PHYSICS)
        try:
            blue_mat = sim.create_visual_material(
                cfg=VisualMaterialCfg(base_color=[0.0, 0.0, 1.0, 1.0])
            )
            art.set_visual_material(blue_mat, link_names=["outer_box", "handle_xpos"])
            mat_insts = art.get_visual_material_inst()
            assert len(mat_insts) == 10
            assert "outer_box" in mat_insts[0]
            assert "handle_xpos" in mat_insts[0]
            assert mat_insts[0]["outer_box"].base_color == pytest.approx(
                [0.0, 0.0, 1.0]
            )
            assert mat_insts[0]["handle_xpos"].base_color == pytest.approx(
                [0.0, 0.0, 1.0]
            )
        finally:
            art = None
            BaseArticulationTest._destroy_sim(sim, self.PHYSICS)
            sim = None

    def test_remove_articulation(self):
        """Test removing an articulation from the simulation."""
        sim, art = BaseArticulationTest._build_scene(self.DEVICE, self.PHYSICS)
        try:
            sim.remove_asset(art.uid)
            assert (
                art.uid not in sim.asset_uids
            ), "FAIL: Articulation UID still present after removal"
        finally:
            art = None
            BaseArticulationTest._destroy_sim(sim, self.PHYSICS)
            sim = None

    def test_setter_methods(self):
        """Test setter methods for articulation properties."""
        sim, art = BaseArticulationTest._build_scene(self.DEVICE, self.PHYSICS)
        try:
            art.set_fix_base(True)
            art.set_fix_base(False)
            art.set_self_collision(False)
            art.set_self_collision(True)
        finally:
            art = None
            BaseArticulationTest._destroy_sim(sim, self.PHYSICS)
            sim = None

    def test_explicit_passive_drive_after_construction(self):
        """An explicit passive overlay disables backend joint drives."""
        sim = BaseArticulationTest._create_empty_sim(self.DEVICE, self.PHYSICS)
        passive_articulation = None
        try:
            passive_articulation = sim.add_articulation(
                cfg=ArticulationCfg(
                    uid="passive_drawer",
                    fpath=get_data_path(ART_PATH),
                    asset_physics_mode="overlay",
                    joint_drive_props=JointDrivePropertiesCfg(drive_type="none"),
                )
            )
            sim.prepare()
            expected_drive_types = [
                [DriveType.NONE] * passive_articulation.dof for _ in range(NUM_ARENAS)
            ]
            assert passive_articulation.get_joint_drive_type() == expected_drive_types
            if sim.is_newton_backend:
                expected_target_modes = [
                    [0] * passive_articulation.dof for _ in range(NUM_ARENAS)
                ]
                assert (
                    passive_articulation.get_joint_target_mode()
                    == expected_target_modes
                )
        finally:
            passive_articulation = None
            BaseArticulationTest._destroy_sim(sim, self.PHYSICS)
            sim = None

    def test_preserve_mode_ignores_urdf_physics_overrides(self):
        """Preserve mode keeps source-resolved URDF link and joint physics."""
        sim = BaseArticulationTest._create_empty_sim(self.DEVICE, self.PHYSICS)
        source = preserved = None
        try:
            source = sim.add_articulation(
                cfg=ArticulationCfg(
                    uid="source_drawer",
                    fpath=get_data_path(ART_PATH),
                    asset_physics_mode="preserve",
                    init_pos=(-1.0, 0.0, 0.0),
                )
            )
            preserved = sim.add_articulation(
                cfg=ArticulationCfg(
                    uid="preserved_drawer",
                    fpath=get_data_path(ART_PATH),
                    asset_physics_mode="preserve",
                    init_pos=(1.0, 0.0, 0.0),
                    attrs=RigidBodyPhysicsCfg(mass_props=MassPropertiesCfg(mass=123.0)),
                    joint_drive_props=JointDrivePropertiesCfg(
                        drive_type="none",
                        stiffness=987.0,
                        damping=654.0,
                        max_effort=321.0,
                        max_velocity=123.0,
                    ),
                    qpos_limits={".*": [-0.01, 0.01]},
                )
            )
            sim.prepare()
            assert torch.allclose(preserved.body_data.mass, source.body_data.mass)
            assert torch.allclose(
                preserved.body_data.qpos_limits,
                source.body_data.qpos_limits,
            )
            for preserved_value, source_value in zip(
                preserved.get_joint_drive(), source.get_joint_drive()
            ):
                assert torch.allclose(preserved_value, source_value)
        finally:
            source = preserved = None
            BaseArticulationTest._destroy_sim(sim, self.PHYSICS)
            sim = None

    def test_qpos_limits_from_cfg_dict_can_tighten(self):
        """Test qpos_limits can be set from ArticulationCfg with a regex dictionary."""
        sim = BaseArticulationTest._create_empty_sim(self.DEVICE, self.PHYSICS)
        art = None
        try:
            cfg = ArticulationCfg(
                uid="drawer_cfg_qpos_limits",
                fpath=get_data_path(ART_PATH),
                asset_physics_mode="overlay",
                joint_drive_props=JointDrivePropertiesCfg(drive_type="force"),
                qpos_limits={".*": [-0.05, 0.05]},
            )
            art = sim.add_articulation(cfg=cfg)
            sim.prepare()
            limits = art.get_qpos_limits()
            assert torch.all(
                limits[..., 0] >= -0.0501
            ), "FAIL: cfg qpos_limits lower bound not applied"
            assert torch.all(
                limits[..., 1] <= 0.0501
            ), "FAIL: cfg qpos_limits upper bound not applied"
        finally:
            art = None
            BaseArticulationTest._destroy_sim(sim, self.PHYSICS)
            sim = None

    def test_qpos_limits_from_cfg_can_expand(self):
        """Test qpos_limits from ArticulationCfg can expand joint limits."""
        sim, base_art = BaseArticulationTest._build_scene(self.DEVICE, self.PHYSICS)
        art = None
        try:
            joint_name = base_art.joint_names[0]
            asset_limits = base_art.get_qpos_limits()[:, 0, :]
            expanded_lower = asset_limits[:, 0].min().item() - 0.1
            expanded_upper = asset_limits[:, 1].max().item() + 0.1

            cfg = ArticulationCfg(
                uid="drawer_expanded_limits",
                fpath=get_data_path(ART_PATH),
                asset_physics_mode="overlay",
                joint_drive_props=JointDrivePropertiesCfg(drive_type="force"),
                qpos_limits={joint_name: [expanded_lower, expanded_upper]},
            )
            art = sim.add_articulation(cfg=cfg)
            limits = art.get_qpos_limits()[:, 0, :]
            assert torch.allclose(
                limits,
                torch.tensor(
                    [expanded_lower, expanded_upper],
                    device=sim.device,
                    dtype=torch.float32,
                ),
                atol=1e-4,
            ), f"FAIL: cfg qpos_limits not applied: {limits.tolist()}"

            requested_qpos = torch.full(
                (NUM_ARENAS, 1), expanded_upper, device=sim.device
            )
            art.set_qpos(requested_qpos, joint_ids=[0], target=False)
            actual_qpos = art.get_qpos()[:, 0]
            assert torch.allclose(
                actual_qpos,
                torch.full_like(actual_qpos, expanded_upper),
                atol=1e-4,
            ), f"FAIL: set_qpos did not use expanded limits: {actual_qpos.tolist()}"
        finally:
            base_art = art = None
            BaseArticulationTest._destroy_sim(sim, self.PHYSICS)
            sim = None


@pytest.mark.requires_sim
class BaseArticulationLinkPhysicsTest:
    """Tests for per-link physics configuration sharing one sim per device."""

    DEVICE: str = "cpu"

    @pytest.fixture(scope="class")
    @classmethod
    def _class_sim(cls):
        config = SimulationManagerCfg(
            headless=True,
            device=cls.DEVICE,
            num_envs=2,
            scene_node_capacity=TEST_SCENE_NODE_CAPACITY,
            width=TEST_VIEWPORT_SIZE,
            height=TEST_VIEWPORT_SIZE,
        )
        sim = SimulationManager(config)
        art_path = get_data_path(ART_PATH)
        assert os.path.isfile(art_path)
        try:
            yield sim, art_path
        finally:
            sim.destroy()
            sim = None
            SimulationManager.flush_cleanup_queue()

    @pytest.fixture(autouse=True)
    def _bind(self, _class_sim):
        self.sim, self.art_path = _class_sim
        yield
        self.__dict__.clear()

    def test_global_attrs_applied_to_all_links(self):
        """Default attrs should set the same static friction on every link."""
        global_friction = 0.31
        cfg = ArticulationCfg(
            uid="drawer_global_attrs",
            fpath=self.art_path,
            asset_physics_mode="overlay",
            joint_drive_props=JointDrivePropertiesCfg(drive_type="force"),
            attrs=RigidBodyPhysicsCfg.from_dict(
                {"material_props": {"static_friction": global_friction}}
            ),
        )
        art: Articulation = self.sim.add_articulation(cfg=cfg)
        self.sim.prepare()
        for link_name in art.link_names:
            assert abs(_link_static_friction(art, link_name) - global_friction) < 1e-3

    def test_link_attrs_override_selected_links(self) -> None:
        """A nested config overrides the handle while every other link inherits friction."""
        cfg = ArticulationCfg.from_dict(
            {
                "uid": "drawer_link_attrs_dict",
                "fpath": self.art_path,
                "asset_physics_mode": "overlay",
                "joint_drive_props": {"drive_type": "force"},
                "attrs": {"material_props": {"static_friction": 0.4}},
                "link_attrs": {
                    "handle": {
                        "link_names_expr": ["handle_xpos"],
                        "attrs": {"material_props": {"static_friction": 0.77}},
                    }
                },
            }
        )
        art: Articulation = self.sim.add_articulation(cfg=cfg)
        self.sim.prepare()
        assert {"handle_xpos", "outer_box"} <= set(art.link_names)
        for link_name in art.link_names:
            expected = 0.77 if link_name == "handle_xpos" else 0.4
            assert _link_static_friction(art, link_name) == pytest.approx(
                expected, abs=1e-3
            )

    def test_set_link_physical_attr_runtime(self):
        """Runtime API should update selected links without affecting others."""
        cfg = ArticulationCfg(
            uid="drawer_runtime_attrs",
            fpath=self.art_path,
            asset_physics_mode="overlay",
            joint_drive_props=JointDrivePropertiesCfg(drive_type="force"),
        )
        art: Articulation = self.sim.add_articulation(cfg=cfg)
        self.sim.prepare()
        source_friction = {
            link_name: _link_static_friction(art, link_name)
            for link_name in art.link_names
        }
        handle_friction = 0.66
        art.set_link_physical_attr(
            RigidBodyPhysicsCfg.from_dict(
                {"material_props": {"static_friction": handle_friction}}
            ),
            link_names=["handle_xpos"],
        )
        self.sim.prepare()
        assert abs(_link_static_friction(art, "handle_xpos") - handle_friction) < 1e-3
        for link_name in art.link_names:
            if link_name == "handle_xpos":
                continue
            assert (
                abs(_link_static_friction(art, link_name) - source_friction[link_name])
                < 1e-3
            )


class TestArticulationLinkPhysicsCPU(BaseArticulationLinkPhysicsTest):
    DEVICE = "cpu"


class TestArticulationLinkPhysicsCUDA(BaseArticulationLinkPhysicsTest):
    DEVICE = "cuda"


class TestArticulationCPU(BaseArticulationTest):
    DEVICE = "cpu"
    PHYSICS = "default"


class TestArticulationCUDA(BaseArticulationTest):
    DEVICE = "cuda"
    PHYSICS = "default"


@pytest.mark.gpu
class TestArticulationNewton(BaseArticulationTest):
    """Articulation coverage on the DexSim Newton physics backend."""

    DEVICE = "cuda"
    PHYSICS = "newton"

    def test_control_api(self):
        """Newton articulation direct state and control buffers round-trip."""
        qpos_zero = torch.zeros(
            (NUM_ARENAS, self.art.dof), dtype=torch.float32, device=self.sim.device
        )
        qpos = qpos_zero.clone()
        qpos[:, -1] = 0.1

        self.art.set_qpos(qpos, env_ids=None, target=False)
        assert torch.allclose(self.art.body_data.qpos, qpos, atol=1e-5)

        self.art.set_qpos(qpos_zero, env_ids=None, target=False)
        self.art.set_qpos(qpos, env_ids=None, target=True)
        assert torch.allclose(self.art.body_data.target_qpos, qpos, atol=1e-5)

        qvel = torch.full(
            (NUM_ARENAS, self.art.dof),
            0.2,
            dtype=torch.float32,
            device=self.sim.device,
        )
        self.art.set_qvel(qvel, env_ids=None, target=False)
        assert torch.allclose(self.art.body_data.qvel, qvel, atol=1e-5)

        qf = torch.ones(
            (NUM_ARENAS, self.art.dof), dtype=torch.float32, device=self.sim.device
        )
        self.art.set_qf(qf, env_ids=None)
        assert torch.allclose(self.art.body_data.qf, qf, atol=1e-5)

        self.art.clear_dynamics()
        assert torch.allclose(self.art.body_data.qvel, qpos_zero, atol=1e-5)
        assert torch.allclose(self.art.body_data.qf, qpos_zero, atol=1e-5)

    @pytest.mark.gpu
    def test_runtime_effort_drive_mode(self):
        """MuJoCo honors its SDK's actuator-layout constraints for effort mode."""
        shape = (NUM_ARENAS, self.art.dof)
        drive = dict(
            stiffness=torch.full(
                shape,
                DRIVE_TEST_STIFFNESS,
                dtype=torch.float32,
                device=self.sim.device,
            ),
            damping=torch.full(
                shape,
                DRIVE_TEST_DAMPING,
                dtype=torch.float32,
                device=self.sim.device,
            ),
            drive_type="force",
            target_mode="effort",
        )
        if self._has_native_mujoco_drive_validation():
            modes_before = self.art.get_joint_target_mode()
            gains_before = self.art.get_joint_drive()[:2]
            with pytest.raises(
                NotImplementedError, match="requires different actuators"
            ):
                self.art.set_joint_drive(**drive)
            assert self.art.get_joint_target_mode() == modes_before
            for actual, expected in zip(self.art.get_joint_drive()[:2], gains_before):
                torch.testing.assert_close(actual, expected)
            return

        self.art.set_joint_drive(**drive)
        assert self.art.get_joint_target_mode() == [
            [NEWTON_EFFORT_TARGET_MODE] * self.art.dof for _ in range(NUM_ARENAS)
        ]
        stiffness, damping, *_ = self.art.get_joint_drive()
        assert torch.count_nonzero(stiffness) == 0
        assert torch.count_nonzero(damping) == 0

    @pytest.mark.skip(
        reason="DexSim Newton articulation physical-visible helpers are render-Skeleton only."
    )
    def test_set_physical_visible(self):
        super().test_set_physical_visible()


class TestArticulationTopologyCPU(BaseArticulationTopologyTest):
    DEVICE = "cpu"
    PHYSICS = "default"


class TestArticulationTopologyCUDA(BaseArticulationTopologyTest):
    DEVICE = "cuda"
    PHYSICS = "default"


@pytest.mark.gpu
class TestArticulationTopologyNewton(BaseArticulationTopologyTest):
    DEVICE = "cuda"
    PHYSICS = "newton"

    def test_set_mass_rebuilds_mass_on_newton(self):
        """A retained Newton per-link mass takes effect at prepare()."""
        sim, art = BaseArticulationTest._build_scene(self.DEVICE, self.PHYSICS)
        try:
            link_name = art.link_names[0]
            original = art.get_mass(link_names=[link_name])[0, 0].item()
            new_mass = original + 1.5
            art.set_mass(
                torch.full(
                    (NUM_ARENAS, 1),
                    new_mass,
                    dtype=torch.float32,
                    device=sim.device,
                ),
                link_names=[link_name],
            )
            sim.prepare()
            live_mass = art.get_mass(link_names=[link_name])[0, 0].item()
            assert (
                abs(live_mass - new_mass) < 1e-3
            ), f"per-link mass {new_mass} not applied after Newton rebuild (got {live_mass})"
        finally:
            art = None
            BaseArticulationTest._destroy_sim(sim, self.PHYSICS)
            sim = None


if __name__ == "__main__":
    pytest.main(["-s", __file__])
