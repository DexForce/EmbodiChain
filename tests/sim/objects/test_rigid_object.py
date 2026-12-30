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

from pathlib import Path
from typing import Any

import os

import numpy as np
import pytest
import torch

from embodichain.lab.sim import (
    SimulationManager,
    SimulationManagerCfg,
    VisualMaterialCfg,
)
from embodichain.data import get_data_path
from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    MassPropertiesCfg,
    NewtonPhysicsCfg,
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    physics_cfg_for_backend,
)
from embodichain.lab.sim.objects import RigidObject
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg, MeshCollisionCfg
from embodichain.utils.math import matrix_from_quat

DUCK_PATH = "ToyDuck/toy_duck.glb"
TABLE_PATH = "ShopTableSimple/shop_table_simple.ply"
CHAIR_PATH = "Chair/chair.glb"
# These small scenes do not inspect pixels; leave room for all tested links.
TEST_SCENE_NODE_CAPACITY = 512
TEST_VIEWPORT_SIZE = 64

NUM_ARENAS = 2
Z_TRANSLATION = 2.0
# Newton stores a full inertia tensor and converts it to/from the principal-frame
# diagonal in float32. The two quaternion rotations introduce small round-trip
# error for imported meshes whose COM frame is not axis-aligned.
NEWTON_INERTIA_ROUND_TRIP_ATOL = 2e-4


@pytest.mark.requires_sim
@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["default", "newton"])
def test_static_friction_preserves_selected_rows_across_rebuild(backend: str) -> None:
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cuda:0",
            num_envs=3,
            physics_cfg=physics_cfg_for_backend(backend),
        )
    )
    surface = extra = None
    try:
        surface = sim.add_rigid_object(
            RigidObjectCfg(uid="surface", body_type="static", shape=CubeCfg())
        )
        sim.prepare()
        expected = surface.get_friction().clone()
        selected = torch.tensor([0.7, 0.2], device=sim.device)
        surface.set_friction(selected, env_ids=[2, 0])
        expected[[2, 0]] = selected
        torch.testing.assert_close(surface.get_friction(), expected)
        torch.testing.assert_close(surface.get_friction([2, 0]), selected)
        extra = sim.add_rigid_object(
            RigidObjectCfg(uid="extra", shape=CubeCfg(), init_pos=(0, 0, 2))
        )
        sim.prepare()
        torch.testing.assert_close(surface.get_friction(), expected)
    finally:
        surface = extra = None
        sim.close()


@pytest.mark.requires_sim
@pytest.mark.gpu
def test_live_contact_edit_respects_scheduled_fields_and_replicas() -> None:
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cuda:0",
            num_envs=2,
            physics_cfg=physics_cfg_for_backend("newton"),
        )
    )
    try:
        surface = sim.add_rigid_object(
            RigidObjectCfg(uid="surface", body_type="static", shape=CubeCfg())
        )
        # A static-only DexUni scene has no active contact solver.
        sim.add_rigid_object(
            RigidObjectCfg(uid="slider", shape=CubeCfg(), init_pos=(0, 0, 4))
        )
        sim.register_contact_material_schedule(
            "surface", {"stiffness": ((0.0, 1200.0),)}
        )
        sim.prepare()
        expected = surface.get_friction().clone()
        with pytest.raises(ValueError, match="scheduled writer"):
            sim.set_newton_contact_properties(
                "surface", dynamic_friction=0.0, ke=2000.0
            )
        torch.testing.assert_close(surface.get_friction(), expected)
        assert (
            sim.set_newton_contact_properties(
                "surface", env_ids=[1], dynamic_friction=0.0
            )
            == 1
        )
        expected[1] = 0.0
        sim.update(step=1)
        torch.testing.assert_close(surface.get_friction(), expected)
        assert not sim.spawn_result.needs_rebuild
        rows = torch.tensor([1, 0], device=sim.device)
        values = torch.tensor([0.19, 0.63], device=sim.device)
        assert (
            sim.set_newton_contact_properties(
                "surface", env_ids=rows, dynamic_friction=values
            )
            == 2
        )
        expected = values.flip(0)
        output = torch.empty((2, 1), device=sim.device)
        result = sim.get_newton_contact_properties(
            "surface", env_ids=rows, out={"dynamic_friction": output}
        )
        assert result["dynamic_friction"] is output
        torch.testing.assert_close(output[:, 0], values)
        with pytest.raises(ValueError, match="scheduled writer"):
            sim.set_newton_contact_properties(
                "surface", env_ids=rows, dynamic_friction=0.5, ke=[100.0, 200.0]
            )
        torch.testing.assert_close(surface.get_friction(), expected)
        sim.add_rigid_object(
            RigidObjectCfg(uid="extra", shape=CubeCfg(), init_pos=(0, 0, 2))
        )
        sim.prepare()
        torch.testing.assert_close(surface.get_friction(), expected)
        torch.testing.assert_close(
            sim.get_newton_contact_properties("surface")["dynamic_friction"][:, 0],
            expected,
        )
    finally:
        sim.close()


@pytest.mark.requires_sim
@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["default", "newton"])
@pytest.mark.parametrize("change", ["disabled", "geometry"])
def test_ground_configuration_changes_live_collision(backend: str, change: str) -> None:
    from dexsim.spawn import GeometryDesc

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cuda:0",
            physics_cfg=physics_cfg_for_backend(backend),
        )
    )
    falling = None
    try:
        if change == "disabled":
            sim.configure_ground_plane_collision(enabled=False)
        else:
            sim.configure_ground_plane_collision(geometry=GeometryDesc.cube((2, 2, 1)))
        falling = sim.add_rigid_object(
            RigidObjectCfg(
                uid="falling", shape=CubeCfg(size=(0.1, 0.1, 0.1)), init_pos=(0, 0, 1)
            )
        )
        sim.prepare()
        sim.update(step=240)
        height = float(falling.get_local_pose()[0, 2])
        if change == "disabled":
            assert height < -1.0
        else:
            assert height == pytest.approx(0.55, abs=0.02)
    finally:
        falling = None
        sim.close()


@pytest.mark.gpu
@pytest.mark.parametrize("graph", [False, True])
def test_sleeping_replicas_survive_selected_edits_and_reset(
    tmp_path: Path, graph: bool
) -> None:
    """Observe wake isolation through the public articulation batch and manager."""
    path = tmp_path / "slider.urdf"
    path.write_text("""<robot name="slider">
<link name="base"><collision><geometry><box size=".1 .1 .1"/></geometry></collision></link>
<link name="tool"><inertial><mass value="1"/><inertia ixx=".01" iyy=".01" izz=".01" ixy="0" ixz="0" iyz="0"/></inertial>
<collision><geometry><box size=".1 .1 .1"/></geometry></collision></link>
<joint name="slide" type="prismatic"><parent link="base"/><child link="tool"/>
<origin xyz="0 0 .3"/><axis xyz="0 1 0"/><limit lower="-.5" upper=".5" effort="20" velocity="1"/></joint>
</robot>""")
    cfg = SimulationManagerCfg(
        device="cuda:0",
        headless=True,
        num_envs=2,
        enable_ground_plane=False,
        physics_cfg=NewtonPhysicsCfg(
            device="cuda:0",
            gravity=(0.0, 0.0, 0.0),
            num_substeps=1,
            use_cuda_graph=graph,
            solver_cfg={
                "solver_type": "dexuni",
                "mujoco_options": {
                    "enable_sleeping": True,
                    "nvmax_buckets": "auto" if graph else [6, 12],
                },
            },
        ),
    )
    with SimulationManager(cfg) as sim:
        arm = sim.add_articulation(
            ArticulationCfg.from_dict(
                {
                    "uid": "arm",
                    "fpath": str(path),
                    "init_qpos": [0.0],
                    "root_props": {
                        "fixed_base": True,
                        "newton_sleep_policy": "allowed",
                    },
                }
            )
        )
        box = sim.add_rigid_object(
            RigidObjectCfg(
                uid="box",
                init_pos=(2.0, 0.0, 0.0),
                shape=CubeCfg(size=(0.1, 0.1, 0.1)),
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(
                        mass=1.0,
                        inertia=(0.002, 0.003, 0.004),
                        com_quaternion=(0.02226, 0.43968, 0.36042, 0.82236),
                    )
                ),
            )
        )
        sim.prepare()
        sim.update(step=30)
        assert arm.is_sleeping().tolist() == [True, True]
        assert arm.get_constraint_island().tolist() == [-1, -1]
        assert arm.is_sleeping([]).numel() == 0
        with pytest.raises(ValueError, match="unique"):
            arm.is_sleeping([0, 0])

        # A clean reset after restoring a rotated inertia must not wake the arm.
        moments = box.get_inertia().clone()
        box.set_inertia(moments[1:] * 2, env_ids=[1])
        box.reset(env_ids=[1])
        torch.testing.assert_close(box.get_inertia(), moments, rtol=1e-6, atol=0.0)
        sim.update(step=30)
        assert arm.is_sleeping().all()
        box.reset(env_ids=[1])
        assert arm.is_sleeping().tolist() == [True, True]
        mass = box.get_mass().clone()
        box.set_mass(mass[1:] * 1.5, env_ids=[1])
        assert arm.is_sleeping([1, 0]).tolist() == [False, True]
        sim.update(step=30)
        assert arm.is_sleeping().all()
        sim.reset_objects_state(env_ids=[1], excluded_uids=["arm"])
        torch.testing.assert_close(box.get_mass(), mass)
        assert arm.is_sleeping().tolist() == [True, False]

        sim.update(step=30)
        sim.set_newton_contact_properties("box", env_ids=[1], kd=42.0)
        assert arm.is_sleeping().tolist() == [True, False]
        sim.update(step=30)
        sim.set_newton_contact_properties(
            "arm", link_name="tool", env_ids=[0], dynamic_friction=0.34
        )
        assert arm.is_sleeping().tolist() == [False, True]
        actual = sim.get_newton_solver_friction("arm", link_name="tool", env_ids=[0])
        assert actual.shape == (1, 1, 3) and actual.device.type == "cpu"
        assert actual[0, 0, 0].item() == pytest.approx(0.34)
        assert sim.get_newton_solver_friction("box", env_ids=[1, 0]).shape == (2, 1, 3)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_rigid_state_writes_do_not_advance_other_bodies(device: str) -> None:
    """State writes take effect immediately and preserve unrelated motion."""
    sim = SimulationManager(
        SimulationManagerCfg(headless=True, device=device, num_envs=2)
    )
    target = other = None
    try:
        target = sim.add_rigid_object(
            RigidObjectCfg(
                uid="target",
                shape=CubeCfg(size=(0.05, 0.05, 0.05)),
                init_pos=(0.0, 0.0, 1.0),
            )
        )
        other = sim.add_rigid_object(
            RigidObjectCfg(
                uid="other",
                shape=CubeCfg(size=(0.05, 0.05, 0.05)),
                init_pos=(1.0, 0.0, 2.0),
            )
        )
        sim.prepare()
        moved_pose = torch.tensor(
            [
                [0.25, -0.125, 2.0, 0.0, 0.0, 0.0, 1.0],
                [0.5, -0.25, 2.5, 0.0, 0.0, 0.0, 1.0],
            ],
            device=sim.device,
        )
        velocity = torch.tensor(
            [[0.125, 0.0, 0.25], [0.25, 0.0, 0.5]], device=sim.device
        )
        target.set_local_pose(moved_pose)
        target.set_velocity(lin_vel=velocity, ang_vel=velocity)
        other.set_velocity(lin_vel=velocity, ang_vel=velocity)
        expected = target.body_state.clone()
        other_state = other.body_state.clone()

        def assert_states() -> None:
            torch.testing.assert_close(target.body_state, expected, rtol=0, atol=0)
            torch.testing.assert_close(other.body_state, other_state, rtol=0, atol=0)

        pose = moved_pose[:1].clone()
        pose[:, :3] = torch.tensor([0.75, 0.125, 1.5], device=sim.device)
        target.set_local_pose(pose, env_ids=[0])
        expected[0, :7] = pose[0]
        assert_states()

        initial_xyz = torch.tensor([0.0, 0.0, 1.0], device=sim.device)
        target.reset(env_ids=[0])
        expected[0, :3] = initial_xyz
        expected[0, 7:] = 0.0
        assert_states()

        # Disturb both rows again so initialization must restore each one.
        target.set_local_pose(moved_pose)
        target.set_velocity(lin_vel=velocity, ang_vel=velocity)
        target._apply_initial_state()
        expected[:, :3] = initial_xyz
        expected[:, 7:] = 0.0
        assert_states()
    finally:
        del target, other
        sim.close()


def _make_test_com_pose(device: torch.device) -> torch.Tensor:
    """Create per-env COM poses using EmbodiChain xyzw quaternion convention."""
    return torch.tensor(
        [
            [0.04, -0.02, 0.03, 0.0, 0.0, 0.0, 1.0],
            [-0.01, 0.05, 0.02, 0.0, 0.0, 0.70710677, 0.70710677],
        ],
        device=device,
        dtype=torch.float32,
    )


def _teardown_newton_physics() -> None:
    from dexsim.engine.newton_physics import teardown_newton_physics

    teardown_newton_physics()


def _assert_newton_collision_groups(entity: Any, env_index: int) -> None:
    """Inspect every runtime shape, including static shapes without body IDs."""
    # The public batch fetches one filter row; this regression checks all shapes.
    binding = entity._physics_binding
    assert binding.shape_ids
    groups = binding._runtime.model.shape_collision_group.numpy()
    assert {int(groups[shape_id]) for shape_id in binding.shape_ids} == {env_index + 1}


@pytest.mark.requires_sim
class BaseRigidObjectTest:
    """Shared test logic for CPU and CUDA."""

    DEVICE: str = "cpu"
    PHYSICS: str = "default"

    @staticmethod
    def _create_empty_sim(device: str, physics: str = "default") -> SimulationManager:
        config = SimulationManagerCfg(
            headless=True,
            device=device,
            num_envs=NUM_ARENAS,
            physics_cfg=physics_cfg_for_backend(physics),
            scene_node_capacity=TEST_SCENE_NODE_CAPACITY,
            width=TEST_VIEWPORT_SIZE,
            height=TEST_VIEWPORT_SIZE,
        )
        return SimulationManager(config)

    @classmethod
    def _build_scene(
        cls,
        device: str,
        physics: str = "default",
        *,
        include_table_and_chair: bool = True,
    ) -> tuple[SimulationManager, RigidObject, RigidObject | None, RigidObject | None]:
        sim = cls._create_empty_sim(device, physics)
        sim.enable_physics(False)
        duck_path = get_data_path(DUCK_PATH)
        assert os.path.isfile(duck_path)

        cfg_dict = {
            "uid": "duck",
            "shape": {
                "shape_type": "Mesh",
                "fpath": duck_path,
            },
            "attrs": {"mass_props": {"mass": 1.0}},
            "body_type": "dynamic",
        }
        duck: RigidObject = sim.add_rigid_object(
            cfg=RigidObjectCfg.from_dict(cfg_dict),
        )
        table = chair = None
        if include_table_and_chair:
            table_path = get_data_path(TABLE_PATH)
            assert os.path.isfile(table_path)
            chair_path = get_data_path(CHAIR_PATH)
            assert os.path.isfile(chair_path)
            table = sim.add_rigid_object(
                cfg=RigidObjectCfg(
                    uid="table", shape=MeshCfg(fpath=table_path), body_type="static"
                ),
            )
            chair = sim.add_rigid_object(
                cfg=RigidObjectCfg(
                    uid="chair",
                    shape=MeshCfg(fpath=chair_path),
                    body_type="kinematic",
                ),
            )

        sim.prepare()
        sim.enable_physics(True)
        return sim, duck, table, chair

    @staticmethod
    def _destroy_sim(sim: SimulationManager, physics: str) -> None:
        sim.close()
        if physics == "newton":
            _teardown_newton_physics()

    @pytest.fixture(scope="class")
    @classmethod
    def _class_sim(cls):
        sim, duck, table, chair = cls._build_scene(cls.DEVICE, cls.PHYSICS)
        defaults = {
            "friction": duck.get_friction().clone(),
            "damping": duck.get_damping().clone(),
            "scale": duck.get_body_scale().clone(),
        }
        try:
            yield sim, duck, table, chair, defaults
        finally:
            duck = table = chair = defaults = None
            cls._destroy_sim(sim, cls.PHYSICS)
            sim = None

    def _reset_shared_scene(self) -> None:
        self.sim.reset_objects_state()
        if not torch.allclose(self.duck.get_friction(), self._defaults["friction"]):
            self.duck.set_friction(self._defaults["friction"].clone())
        if not torch.allclose(self.duck.get_damping(), self._defaults["damping"]):
            self.duck.set_damping(self._defaults["damping"].clone())
        if not torch.allclose(self.duck.get_body_scale(), self._defaults["scale"]):
            self.duck.set_body_scale(self._defaults["scale"].clone())
        self.duck.enable_collision(
            torch.ones(NUM_ARENAS, dtype=torch.bool, device=self.sim.device)
        )
        self.table.set_visible(True)
        self.table.set_physical_visible(False)

    @pytest.fixture(autouse=True)
    def _bind_and_reset(self, _class_sim):
        self.sim, self.duck, self.table, self.chair, self._defaults = _class_sim
        self.physics = self.PHYSICS
        self._reset_shared_scene()
        yield
        self._reset_shared_scene()
        self.__dict__.clear()

    def test_replicated_collision_shapes_are_isolated_by_environment(self):
        """Every rigid shape should use its replicated environment group."""
        for env_index in range(NUM_ARENAS):
            for rigid_object in (self.duck, self.table, self.chair):
                entity = rigid_object._entities[env_index]
                if self.physics == "newton":
                    _assert_newton_collision_groups(entity, env_index)
                    continue
                np.testing.assert_array_equal(
                    entity.object_desc.physics.collision_filter_data,
                    np.asarray([env_index, 1, 0, 0], dtype=np.uint32),
                )

    def test_spawn_clones_distinct_entities(self):
        """Multi-env rigid objects are spawned via prototype + clone_actor_to."""
        assert len(self.duck._entities) == NUM_ARENAS
        handles = {entity.get_native_handle() for entity in self.duck._entities}
        assert len(handles) == NUM_ARENAS, "Each arena clone must be a distinct actor"
        assert {entity.get_name() for entity in self.duck._entities} == {"duck"}
        assert len({entity.path for entity in self.duck._entities}) == NUM_ARENAS

    def test_local_pose_behavior(self):
        """Test set_local_pose and get_local_pose:
        - duck pose is correctly set
        - duck falls after physics update
        - table stays in place throughout
        - chair is kinematic and does not move
        """

        # Set initial poses
        pose_duck = torch.eye(4, device=self.sim.device)
        pose_duck[2, 3] = Z_TRANSLATION
        pose_duck = pose_duck.unsqueeze(0).repeat(NUM_ARENAS, 1, 1)

        pose_table = torch.eye(4, device=self.sim.device)
        pose_table = pose_table.unsqueeze(0).repeat(NUM_ARENAS, 1, 1)

        pose_chair = torch.eye(4, device=self.sim.device)
        pose_chair[0, 3] = 1.0
        pose_chair[1, 3] = 2.0
        pose_chair = pose_chair.unsqueeze(0).repeat(NUM_ARENAS, 1, 1)

        self.duck.set_local_pose(pose_duck)
        self.table.set_local_pose(pose_table)
        self.chair.set_local_pose(pose_chair)

        # --- Check poses immediately after setting
        duck_xyz = self.duck.get_local_pose()[0, :3]
        table_xyz = self.table.get_local_pose()[0, :3]
        chair_xyz = self.chair.get_local_pose()[0, :3]

        expected_duck_pos = torch.tensor(
            [0.0, 0.0, Z_TRANSLATION], device=self.sim.device, dtype=torch.float32
        )
        expected_table_pos = torch.tensor(
            [0.0, 0.0, 0.0], device=self.sim.device, dtype=torch.float32
        )
        expected_chair_pos = torch.tensor(
            [1.0, 2.0, 0.0], device=self.sim.device, dtype=torch.float32
        )

        assert torch.allclose(
            duck_xyz, expected_duck_pos, atol=1e-5
        ), f"FAIL: Duck pose not set correctly: {duck_xyz.tolist()}"
        assert torch.allclose(
            table_xyz, expected_table_pos, atol=1e-5
        ), f"FAIL: Table pose not set correctly: {table_xyz.tolist()}"
        assert torch.allclose(
            chair_xyz, expected_chair_pos, atol=1e-5
        ), f"FAIL: Chair pose not set correctly: {chair_xyz.tolist()}"

        # --- Step simulation
        for _ in range(10):
            self.sim.update(0.01)

        # --- Post-update checks
        duck_z_after = self.duck.get_local_pose()[0, 2].item()
        table_xyz_after = self.table.get_local_pose()[0, :3].tolist()
        chair_xyz_after = self.chair.get_local_pose()[0, :3]

        assert (
            duck_z_after < Z_TRANSLATION
        ), f"FAIL: Duck did not fall: z = {duck_z_after:.3f}"
        assert all(
            abs(x) < 1e-5 for x in table_xyz_after
        ), f"FAIL: Table moved unexpectedly: {table_xyz_after}"
        if self.chair.body_type == "kinematic" and self.physics != "newton":
            assert torch.allclose(
                chair_xyz_after, expected_chair_pos, atol=1e-5
            ), f"FAIL: Chair pose changed unexpectedly: {chair_xyz_after.tolist()}"
        # Newton: kinematic bodies are not pose-locked yet (DexSim TODO).

    def test_dynamic_pose_write_persists_across_physics_step(self):
        """A dynamic pose reset must update Newton's FREE-joint state too."""
        target_xy = torch.tensor(
            [[0.31, -0.27], [-0.42, 0.36]],
            dtype=torch.float32,
            device=self.sim.device,
        )
        pose = torch.eye(4, device=self.sim.device).repeat(NUM_ARENAS, 1, 1)
        pose[:, :2, 3] = target_xy
        pose[:, 2, 3] = Z_TRANSLATION

        self.duck.set_local_pose(pose)
        self.sim.update(step=1)

        torch.testing.assert_close(
            self.duck.get_local_pose()[:, :2],
            target_xy,
            atol=1.0e-4,
            rtol=0.0,
        )

    def test_add_force_torque(self):
        """Test that add_force applies force correctly to the duck object."""

        pose_before = self.duck.get_local_pose()

        force = (
            torch.tensor([10.0, 0.0, 0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        self.duck.add_force_torque(force)

        # Update simulation to apply the force
        self.sim.update(0.01)

        # Check if the duck's z position has changed
        pose_after = self.duck.get_local_pose()
        assert not torch.allclose(
            pose_before, pose_after
        ), "FAIL: Duck pose did not change after applying force"

        pose_before = self.duck.get_local_pose()
        torque = (
            torch.tensor([0.0, 10.0, 0.0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        self.duck.add_force_torque(None, torque=torque)

        # Update simulation to apply the torque
        self.sim.update(0.01)

        pose_after = self.duck.get_local_pose()
        assert not torch.allclose(
            pose_before, pose_after
        ), "FAIL: Duck pose did not change after applying torque"

        # Test clear dynamics
        self.duck.clear_dynamics()

    def test_set_velocity(self):
        """Test that set_velocity correctly assigns linear and angular velocity to the duck."""

        lin_vel = (
            torch.tensor([0.0, 5.0, 0.0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        ang_vel = (
            torch.tensor([0.0, 0.0, 5.0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        self.duck.set_velocity(lin_vel=lin_vel, ang_vel=ang_vel)

        # Read back velocities from the duck and verify they match the values set.
        duck_lin_vel = self.duck.body_data.lin_vel
        duck_ang_vel = self.duck.body_data.ang_vel

        assert duck_lin_vel.shape == lin_vel.shape, (
            f"Linear velocity shape mismatch: expected {lin_vel.shape}, "
            f"got {duck_lin_vel.shape}"
        )
        assert duck_ang_vel.shape == ang_vel.shape, (
            f"Angular velocity shape mismatch: expected {ang_vel.shape}, "
            f"got {duck_ang_vel.shape}"
        )

        assert torch.allclose(
            duck_lin_vel, lin_vel
        ), f"Linear velocity not set correctly: expected {lin_vel}, got {duck_lin_vel}"
        assert torch.allclose(
            duck_ang_vel, ang_vel
        ), f"Angular velocity not set correctly: expected {ang_vel}, got {duck_ang_vel}"

    def test_get_acceleration(self):
        """Test that lin_acc, ang_acc, and acc return correct shapes and values."""

        # Apply a force to generate non-zero acceleration
        force = (
            torch.tensor([10.0, 0.0, 0.0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        self.duck.add_force_torque(force=force)
        self.sim.update(0.01)

        # Read back accelerations
        duck_lin_acc = self.duck.body_data.lin_acc
        duck_ang_acc = self.duck.body_data.ang_acc
        duck_acc = self.duck.body_data.acc

        assert duck_lin_acc.shape == (
            NUM_ARENAS,
            3,
        ), f"Linear acceleration shape mismatch: expected ({NUM_ARENAS}, 3), got {duck_lin_acc.shape}"
        assert duck_ang_acc.shape == (
            NUM_ARENAS,
            3,
        ), f"Angular acceleration shape mismatch: expected ({NUM_ARENAS}, 3), got {duck_ang_acc.shape}"
        assert duck_acc.shape == (
            NUM_ARENAS,
            6,
        ), f"Concatenated acceleration shape mismatch: expected ({NUM_ARENAS}, 6), got {duck_acc.shape}"

        # Verify concatenated acceleration matches individual components
        assert torch.allclose(
            duck_acc[:, :3], duck_lin_acc
        ), "First 3 columns of acc should match lin_acc"
        assert torch.allclose(
            duck_acc[:, 3:], duck_ang_acc
        ), "Last 3 columns of acc should match ang_acc"

    def test_visibility_controls(self):
        """Collision debug and render visibility accept both toggle states."""
        self.table.set_visible(visible=True)
        self.table.set_visible(visible=False)
        # Restore the initial render state before creating collision overlays.
        self.table.set_visible(visible=True)
        self.table.set_physical_visible(
            visible=True,
            rgba=(0.1, 0.1, 0.9, 0.4),
        )
        self.table.set_physical_visible(visible=True)
        self.table.set_physical_visible(visible=False)

    def test_static_flag_and_body_data_by_body_type(self) -> None:
        """Check the static flag and body data for dynamic, static and kinematic objects."""
        assert not self.duck.is_static
        assert self.duck.body_data is not None, "Dynamic duck should have body_data"
        assert self.duck.body_data.mass.shape == (NUM_ARENAS,)
        assert self.duck.body_data.inertia.shape == (NUM_ARENAS, 3)

        assert self.table.is_static
        assert self.table.body_data is None, "Static table should not have body_data"

        assert not self.chair.is_static
        assert self.chair.body_data is not None, "Kinematic chair should have body_data"

    def test_default_physical_properties_remain_at_initialized_values(self):
        """Test runtime writes do not mutate the mass-property snapshots."""
        assert self.duck.body_data is not None
        data = self.duck.body_data
        initial_mass = self.duck.get_mass().clone()
        initial_inertia = self.duck.get_inertia().clone()
        initial_com_pose = data.com_pose.clone()

        assert torch.allclose(data.default_mass, initial_mass)
        assert torch.allclose(data.default_inertia, initial_inertia)
        assert torch.allclose(data.default_com_pose, initial_com_pose)
        assert torch.allclose(self.duck.default_mass, data.default_mass)

        self.duck.set_mass(initial_mass + 0.5)
        self.duck.set_inertia(initial_inertia + 0.1)
        changed_com_pose = initial_com_pose.clone()
        changed_com_pose[:, :3] += 0.05
        self.duck.set_com_pose(changed_com_pose)

        assert torch.allclose(data.default_mass, initial_mass)
        assert torch.allclose(data.default_inertia, initial_inertia)
        assert torch.allclose(data.default_com_pose, initial_com_pose)

    def test_physical_attributes(self):
        """Test getting and setting physical attributes and body states."""
        # 1. Body state
        lin_vel = (
            torch.tensor([1.0, 0.0, 0.0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        ang_vel = (
            torch.tensor([0.0, 0.0, 1.0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        self.duck.set_velocity(lin_vel=lin_vel, ang_vel=ang_vel)

        body_state = self.duck.body_state
        assert body_state.shape == (
            NUM_ARENAS,
            13,
        ), f"Body state shape should be (NUM_ARENAS, 13), got {body_state.shape}"
        assert torch.allclose(
            body_state[:, 7:10], lin_vel, atol=1e-5
        ), "Linear velocity in body_state doesn't match"
        assert torch.allclose(
            body_state[:, 10:13], ang_vel, atol=1e-5
        ), "Angular velocity in body_state doesn't match"

        table_state = self.table.body_state
        assert torch.allclose(
            table_state[:, 7:], torch.zeros_like(table_state[:, 7:])
        ), "Static object should have zero velocities in body_state"

        # 2. is_non_dynamic
        assert not self.duck.is_non_dynamic, "Dynamic duck should not be is_non_dynamic"
        assert self.table.is_non_dynamic, "Static table should be is_non_dynamic"
        assert self.chair.is_non_dynamic == (self.chair.body_type == "kinematic")

        if self.physics == "newton":
            expected_mass = torch.ones(NUM_ARENAS, device=self.sim.device)
            expected_inertia = self.duck.get_inertia()
            assert expected_inertia.shape == (NUM_ARENAS, 3)
            assert (
                expected_inertia >= 0
            ).all(), "Initial inertia should be non-negative"

            assert torch.allclose(self.duck.get_mass(), expected_mass)
            assert self.duck.get_friction().shape == (NUM_ARENAS,)
            assert torch.isfinite(self.duck.get_friction()).all()
            assert self.duck.get_damping().shape == (NUM_ARENAS, 2)
            assert torch.isfinite(self.duck.get_damping()).all()

            self.duck.set_attrs(
                RigidBodyPhysicsCfg.from_dict({"mass_props": {"mass": 2.5}})
            )
            assert torch.allclose(
                self.duck.get_mass(),
                torch.full((NUM_ARENAS,), 2.5, device=self.sim.device),
            )

            # Actor type is topology, not a runtime batch property.
            with pytest.raises(NotImplementedError, match="descriptor mutation"):
                self.duck.set_body_type("kinematic")
            assert self.duck.body_type == "dynamic"

            # Mass: set and verify round-trip
            new_mass = torch.full((NUM_ARENAS,), 2.5, device=self.sim.device)
            self.duck.set_mass(new_mass)
            assert torch.allclose(
                self.duck.get_mass(), new_mass, atol=1e-5
            ), f"Newton set_mass round-trip failed: {self.duck.get_mass()}"

            # Friction: set and verify round-trip
            new_friction = torch.full((NUM_ARENAS,), 0.7, device=self.sim.device)
            self.duck.set_friction(new_friction)
            assert torch.allclose(
                self.duck.get_friction(), new_friction, atol=1e-5
            ), f"Newton set_friction round-trip failed: {self.duck.get_friction()}"

            # Inertia: set and verify round-trip
            new_inertia = torch.full((NUM_ARENAS, 3), 0.3, device=self.sim.device)
            self.duck.set_inertia(new_inertia)
            actual_inertia = self.duck.get_inertia()
            assert torch.allclose(
                actual_inertia,
                new_inertia,
                atol=NEWTON_INERTIA_ROUND_TRIP_ATOL,
                rtol=0.0,
            ), (
                "Newton set_inertia round-trip failed: "
                f"max_abs_error={(actual_inertia - new_inertia).abs().max().item()}"
            )

            # Damping is a runtime no-op on Newton (not modelled per body) but
            # mirrors onto metadata so get_damping stays consistent.
            new_damping = torch.full((NUM_ARENAS, 2), 0.2, device=self.sim.device)
            self.duck.set_damping(new_damping)
            assert torch.allclose(
                self.duck.get_damping(), new_damping, atol=1e-5
            ), "Newton set_damping should mirror onto metadata for get_damping"

            # Static Spawn actors do not have dynamic body ids. Their getters
            # remain readable from source/backend metadata. Empty grouped cfgs
            # intentionally preserve those values rather than authoring defaults.
            assert self.table.get_mass().shape == (NUM_ARENAS,)
            assert torch.isfinite(self.table.get_mass()).all()
            assert self.table.get_friction().shape == (NUM_ARENAS,)
            assert torch.isfinite(self.table.get_friction()).all()
            assert self.table.get_damping().shape == (NUM_ARENAS, 2)
            assert torch.isfinite(self.table.get_damping()).all()
            assert torch.equal(
                self.table.get_inertia(),
                torch.zeros((NUM_ARENAS, 3), device=self.sim.device),
            )
            return

        # 3. body_type
        assert self.duck.body_type == "dynamic"
        with pytest.raises(NotImplementedError, match="descriptor mutation"):
            self.duck.set_body_type("kinematic")
        assert self.duck.body_type == "dynamic"

        if self.chair.body_type == "kinematic":
            with pytest.raises(NotImplementedError, match="descriptor mutation"):
                self.chair.set_body_type("dynamic")
            assert self.chair.body_type == "kinematic"

        # 4. attrs
        new_attrs = RigidBodyPhysicsCfg.from_dict(
            {"mass_props": {"mass": 2.5, "density": 1000.0}}
        )
        self.duck.set_attrs(new_attrs)
        masses = self.duck.get_mass()
        assert torch.allclose(
            masses, torch.tensor([2.5] * NUM_ARENAS, device=self.sim.device)
        ), f"Mass not set correctly: {masses.tolist()}"

        partial_attrs = RigidBodyPhysicsCfg.from_dict({"mass_props": {"mass": 3.0}})
        self.duck.set_attrs(partial_attrs, env_ids=[0])
        masses = self.duck.get_mass()
        assert torch.allclose(
            masses[0], torch.tensor(3.0, device=self.sim.device)
        ), "Mass for env_id 0 should be 3.0"

        # 5. mass, friction, damping, inertia, scale
        new_mass = (
            torch.tensor([1.5, 2.5], device=self.sim.device)
            if NUM_ARENAS == 2
            else torch.ones(NUM_ARENAS, device=self.sim.device) * 2.0
        )
        self.duck.set_mass(new_mass)
        assert torch.allclose(self.duck.get_mass(), new_mass), f"Mass not set correctly"

        new_friction = (
            torch.tensor([0.5, 0.7], device=self.sim.device)
            if NUM_ARENAS == 2
            else torch.ones(NUM_ARENAS, device=self.sim.device) * 0.6
        )
        self.duck.set_friction(new_friction)
        assert torch.allclose(
            self.duck.get_friction(), new_friction, atol=1e-5
        ), f"Friction not set correctly"

        new_damping = (
            torch.tensor([[0.1, 0.2], [0.3, 0.4]], device=self.sim.device)
            if NUM_ARENAS == 2
            else torch.ones(NUM_ARENAS, 2, device=self.sim.device) * 0.15
        )
        self.duck.set_damping(new_damping)
        assert torch.allclose(
            self.duck.get_damping()[:, 0], new_damping[:, 0], atol=1e-5
        ), "Linear damping not set correctly"

        new_inertia = (
            torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=self.sim.device)
            if NUM_ARENAS == 2
            else torch.ones(NUM_ARENAS, 3, device=self.sim.device) * 1.0
        )
        self.duck.set_inertia(new_inertia)
        assert torch.allclose(
            self.duck.get_inertia(), new_inertia, atol=1e-5
        ), f"Inertia not set correctly"

        new_scale = (
            torch.tensor([[2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], device=self.sim.device)
            if NUM_ARENAS == 2
            else torch.ones(NUM_ARENAS, 3, device=self.sim.device) * 2.0
        )
        self.duck.set_body_scale(new_scale)
        assert torch.allclose(
            self.duck.get_body_scale(), new_scale
        ), f"Body scale not set correctly"

    def test_set_com_pose(self):
        """Test setting full and partial center-of-mass poses."""
        assert self.duck.body_data is not None
        assert self.duck.body_data.default_com_pose is not None
        assert self.duck.body_data.default_com_pose.shape == (
            NUM_ARENAS,
            7,
        ), "Default COM pose should have shape (NUM_ARENAS, 7)"

        com_pose = _make_test_com_pose(self.sim.device)

        self.duck.set_com_pose(com_pose)

        actual_com_pose = self.duck.body_data.com_pose
        assert isinstance(
            actual_com_pose, torch.Tensor
        ), "com_pose should be a torch.Tensor"
        assert actual_com_pose.shape == (
            NUM_ARENAS,
            7,
        ), f"COM pose should have shape (NUM_ARENAS, 7), got {actual_com_pose.shape}"
        assert torch.allclose(actual_com_pose, com_pose, atol=1e-5), (
            "COM pose did not match after full set: "
            f"expected {com_pose.tolist()}, got {actual_com_pose.tolist()}"
        )

        partial_com_pose = torch.tensor(
            [[0.07, -0.03, 0.04, 0.0, 0.38268343, 0.0, 0.9238795]],
            device=self.sim.device,
            dtype=torch.float32,
        )
        expected_com_pose = com_pose.clone()
        expected_com_pose[1] = partial_com_pose[0]

        self.duck.set_com_pose(partial_com_pose, env_ids=[1])

        actual_com_pose = self.duck.body_data.com_pose
        assert torch.allclose(actual_com_pose, expected_com_pose, atol=1e-5), (
            "COM pose did not preserve untouched envs after partial set: "
            f"expected {expected_com_pose.tolist()}, got {actual_com_pose.tolist()}"
        )

        assert self.chair.body_data is not None
        chair_com_pose_before = self.chair.body_data.com_pose.clone()
        self.chair.set_com_pose(com_pose)
        if self.chair.body_type == "kinematic":
            assert torch.allclose(
                self.chair.body_data.com_pose, chair_com_pose_before, atol=1e-5
            ), "Kinematic rigid object COM pose should not change"
        else:
            assert torch.allclose(
                self.chair.body_data.com_pose, com_pose, atol=1e-5
            ), "Dynamic rigid object COM pose should change"

        # Static object should not be able to set COM pose.
        self.table.set_com_pose(com_pose)

    def test_geometry_data(self):
        """Test mesh-level read APIs: get_triangles and scaled get_vertices.

        Covers:
        - ``get_triangles`` — shape ``(N, num_tris, 3)``, int32, partial env_ids.
        - ``get_vertices(scale=True)`` — scaled vertices differ from unscaled.
        """
        # --- get_triangles (full) ---
        triangles = self.duck.get_triangles()
        assert isinstance(
            triangles, torch.Tensor
        ), "get_triangles should return a torch.Tensor"
        assert triangles.ndim == 3, "Triangles tensor should be 3-D (N, num_tris, 3)"
        assert (
            triangles.shape[0] == NUM_ARENAS
        ), f"First dim should be {NUM_ARENAS}, got {triangles.shape[0]}"
        assert triangles.shape[2] == 3, "Last dim should be 3 (vertex indices)"
        assert (
            triangles.dtype == torch.int32
        ), f"Triangles dtype should be int32, got {triangles.dtype}"

        # --- get_triangles (partial) ---
        partial_tris = self.duck.get_triangles(env_ids=[0])
        assert (
            partial_tris.shape[0] == 1
        ), "Partial get_triangles should return 1 instance"

        # --- get_vertices(scale=True) ---
        new_scale = torch.full(
            (NUM_ARENAS, 3), 2.0, device=self.sim.device, dtype=torch.float32
        )
        self.duck.set_body_scale(new_scale)

        verts_raw = self.duck.get_vertices()
        verts_scaled = self.duck.get_vertices(scale=True)
        assert torch.allclose(
            verts_scaled, verts_raw * 2.0, atol=1e-5
        ), "Scaled vertices should be 2x the raw vertices"

    def test_enable_collision(self):
        """Test enable_collision toggle for individual arenas.

        Covers:
        - ``enable_collision`` with ``enable=False`` (per-instance mask).
        - ``enable_collision`` with ``enable=True`` (restore).
        - partial ``env_ids`` subset.
        """
        # Disable collision for all arenas and re-enable — no exception should be raised.
        disable = torch.zeros(NUM_ARENAS, dtype=torch.bool, device=self.sim.device)
        self.duck.enable_collision(disable)

        enable = torch.ones(NUM_ARENAS, dtype=torch.bool, device=self.sim.device)
        self.duck.enable_collision(enable)

        # Partial: disable only env 0.
        partial_disable = torch.zeros(1, dtype=torch.bool, device=self.sim.device)
        self.duck.enable_collision(partial_disable, env_ids=[0])

        # Restore env 0.
        partial_enable = torch.ones(1, dtype=torch.bool, device=self.sim.device)
        self.duck.enable_collision(partial_enable, env_ids=[0])

    def test_reset(self):
        """Test reset() restores initial pose and clears dynamics.

        Covers:
        - ``reset()`` — all envs returned to ``cfg.init_pos`` (default origin).
        - Velocities cleared to zero after reset.
        - Partial ``env_ids`` reset: only the specified instance is restored.
        """
        # Move duck far from origin and give it velocity.
        pose_far = (
            torch.eye(4, device=self.sim.device).unsqueeze(0).repeat(NUM_ARENAS, 1, 1)
        )
        pose_far[:, 2, 3] = 5.0
        self.duck.set_local_pose(pose_far)

        lin_vel = (
            torch.tensor([3.0, 0.0, 0.0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        self.duck.set_velocity(lin_vel=lin_vel)

        # Full reset.
        self.duck.reset()

        pos_after = self.duck.get_local_pose()[:, :3]
        origin = torch.zeros(NUM_ARENAS, 3, device=self.sim.device)
        assert torch.allclose(
            pos_after, origin, atol=1e-4
        ), f"Duck should be at origin after reset, got {pos_after.tolist()}"

        # Velocities should be zero after reset.
        assert self.duck.body_data is not None
        lin_vel_after = self.duck.body_data.lin_vel
        assert torch.allclose(
            lin_vel_after, torch.zeros_like(lin_vel_after), atol=1e-5
        ), f"Linear velocity should be zero after reset, got {lin_vel_after.tolist()}"

        # --- Partial reset: move duck again, reset only env 0 ---
        self.duck.set_local_pose(pose_far)
        self.duck.reset(env_ids=[0])

        pos_partial = self.duck.get_local_pose()[:, :3]
        assert torch.allclose(
            pos_partial[0], origin[0], atol=1e-4
        ), f"Env 0 should be at origin after partial reset, got {pos_partial[0].tolist()}"
        # Env 1 was not reset — it should still be displaced.
        assert (
            pos_partial[1, 2].item() > 1.0
        ), f"Env 1 should remain displaced after partial reset, got z={pos_partial[1, 2].item()}"

    def test_reset_restores_default_physical_properties(self):
        """Test full and partial reset restore mass, inertia, and COM defaults."""
        assert self.duck.body_data is not None
        data = self.duck.body_data
        default_mass = data.default_mass.clone()
        default_inertia = data.default_inertia.clone()
        default_com_pose = data.default_com_pose.clone()

        changed_mass = default_mass + 0.5
        changed_inertia = default_inertia + 0.1
        changed_com_pose = default_com_pose.clone()
        changed_com_pose[:, :3] += 0.05
        self.duck.set_mass(changed_mass)
        self.duck.set_inertia(changed_inertia)
        self.duck.set_com_pose(changed_com_pose)

        self.duck.reset(env_ids=[0])

        mass_after_partial = self.duck.get_mass()
        inertia_after_partial = self.duck.get_inertia()
        com_after_partial = data.com_pose
        inertia_atol = (
            NEWTON_INERTIA_ROUND_TRIP_ATOL if self.physics == "newton" else 1e-5
        )
        assert torch.allclose(mass_after_partial[0], default_mass[0], atol=1e-5)
        assert torch.allclose(
            inertia_after_partial[0],
            default_inertia[0],
            atol=inertia_atol,
            rtol=0.0,
        )
        assert torch.allclose(com_after_partial[0], default_com_pose[0], atol=1e-5)
        assert torch.allclose(mass_after_partial[1], changed_mass[1], atol=1e-5)
        assert torch.allclose(
            inertia_after_partial[1],
            changed_inertia[1],
            atol=inertia_atol,
            rtol=0.0,
        )
        assert torch.allclose(com_after_partial[1], changed_com_pose[1], atol=1e-5)

        self.duck.reset()

        assert torch.allclose(self.duck.get_mass(), default_mass, atol=1e-5)
        assert torch.allclose(
            self.duck.get_inertia(),
            default_inertia,
            atol=inertia_atol,
            rtol=0.0,
        )
        assert torch.allclose(data.com_pose, default_com_pose, atol=1e-5)

    def test_local_pose_matrix(self):
        """Test ``get_local_pose(to_matrix=True)`` returns correct shape and values.

        Covers:
        - Shape ``(N, 4, 4)`` output.
        - Rotation and translation columns are consistent with the 7-vec form.
        - Partial ``env_ids``.
        """
        pose_7 = torch.eye(4, device=self.sim.device)
        pose_7[0, 3] = 1.0
        pose_7[1, 3] = 2.0
        pose_7[2, 3] = 3.0
        expected_xyzw = torch.tensor(
            [1.0, 2.0, 3.0, 4.0], device=self.sim.device
        ) / torch.sqrt(torch.tensor(30.0, device=self.sim.device))
        pose_7[:3, :3] = matrix_from_quat(expected_xyzw.unsqueeze(0))[0]
        pose_mat_input = pose_7.unsqueeze(0).repeat(NUM_ARENAS, 1, 1)
        self.duck.set_local_pose(pose_mat_input)

        # 7-vec form
        pose_vec = self.duck.get_local_pose(to_matrix=False)
        assert pose_vec.shape == (
            NUM_ARENAS,
            7,
        ), f"7-vec pose shape should be ({NUM_ARENAS}, 7), got {pose_vec.shape}"
        torch.testing.assert_close(
            pose_vec[:, 3:7],
            expected_xyzw.unsqueeze(0).expand(NUM_ARENAS, -1),
            atol=1e-5,
            rtol=1e-5,
        )

        # Matrix form
        pose_mat = self.duck.get_local_pose(to_matrix=True)
        assert pose_mat.shape == (
            NUM_ARENAS,
            4,
            4,
        ), f"Matrix pose shape should be ({NUM_ARENAS}, 4, 4), got {pose_mat.shape}"

        # Translation columns must match.
        assert torch.allclose(
            pose_mat[:, :3, 3], pose_vec[:, :3], atol=1e-5
        ), "Matrix translation column should match 7-vec xyz"

        # Last row must be [0, 0, 0, 1].
        last_row = (
            torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        assert torch.allclose(
            pose_mat[:, 3, :], last_row, atol=1e-5
        ), "Last row of pose matrix should be [0, 0, 0, 1]"

        # Rotation matrix must be orthogonal (R @ R.T ≈ I).
        R = pose_mat[:, :3, :3]
        eye = torch.eye(3, device=self.sim.device).unsqueeze(0).repeat(NUM_ARENAS, 1, 1)
        assert torch.allclose(
            torch.bmm(R, R.transpose(1, 2)), eye, atol=1e-5
        ), "Rotation sub-matrix should be orthogonal"

        # Partial env_ids.
        pose_mat_partial = self.duck.get_local_pose(to_matrix=True)
        assert pose_mat_partial.shape[0] == NUM_ARENAS

    def test_body_data_vel_clear(self):
        """Test ``body_data.vel``, partial ``clear_dynamics``, and verify dynamics reset.

        Covers:
        - ``body_data.vel`` — shape ``(N, 6)`` concatenated lin+ang vel.
        - ``clear_dynamics()`` — verifies all velocities become zero (not just called).
        - ``clear_dynamics(env_ids=[0])`` — partial clear; only env 0 is zeroed.
        """
        assert self.duck.body_data is not None

        lin_vel = (
            torch.tensor([2.0, 0.0, 0.0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        ang_vel = (
            torch.tensor([0.0, 3.0, 0.0], device=self.sim.device)
            .unsqueeze(0)
            .repeat(NUM_ARENAS, 1)
        )
        self.duck.set_velocity(lin_vel=lin_vel, ang_vel=ang_vel)

        # --- body_data.vel ---
        vel = self.duck.body_data.vel
        assert vel.shape == (
            NUM_ARENAS,
            6,
        ), f"vel shape should be ({NUM_ARENAS}, 6), got {vel.shape}"
        assert torch.allclose(
            vel[:, :3], lin_vel, atol=1e-5
        ), f"First 3 columns of vel should match lin_vel"
        assert torch.allclose(
            vel[:, 3:], ang_vel, atol=1e-5
        ), f"Last 3 columns of vel should match ang_vel"

        # --- clear_dynamics() full — verify velocities go to zero ---
        self.duck.clear_dynamics()
        vel_after_clear = self.duck.body_data.vel
        assert torch.allclose(
            vel_after_clear, torch.zeros_like(vel_after_clear), atol=1e-5
        ), f"Velocities should be zero after clear_dynamics, got {vel_after_clear.tolist()}"

        # --- clear_dynamics(env_ids=[0]) partial ---
        # Give env 1 non-zero velocity again.
        self.duck.set_velocity(lin_vel=lin_vel, ang_vel=ang_vel)
        self.duck.clear_dynamics(env_ids=[0])
        vel_partial = self.duck.body_data.vel
        assert torch.allclose(
            vel_partial[0], torch.zeros(6, device=self.sim.device), atol=1e-5
        ), f"Env 0 should be zeroed after partial clear_dynamics, got {vel_partial[0].tolist()}"
        assert not torch.allclose(
            vel_partial[1], torch.zeros(6, device=self.sim.device), atol=1e-5
        ), "Env 1 should still have non-zero velocity after partial clear_dynamics"

    def test_multi_mesh_geometry_is_combined(self):
        """GLB render meshes are exported as one complete indexed geometry."""
        render_body = self.chair._entities[0].get_render_body()
        expected_vertex_count = sum(
            render_body.get_vertices(mesh_id).shape[0]
            for mesh_id in range(render_body.get_mesh_count())
        )
        expected_triangle_count = sum(
            render_body.get_triangles(mesh_id).shape[0]
            for mesh_id in range(render_body.get_mesh_count())
        )

        vertices = self.chair.get_vertices(env_ids=[0])
        triangles = self.chair.get_triangles(env_ids=[0])

        assert vertices.shape == (1, expected_vertex_count, 3)
        assert triangles.shape == (1, expected_triangle_count, 3)
        assert int(triangles.min()) == 0
        assert int(triangles.max()) < expected_vertex_count


class TestRigidObjectCPU(BaseRigidObjectTest):
    DEVICE = "cpu"
    PHYSICS = "default"


class TestRigidObjectCUDA(BaseRigidObjectTest):
    DEVICE = "cuda"
    PHYSICS = "default"


@pytest.mark.gpu
class TestRigidObjectNewton(BaseRigidObjectTest):
    """Full rigid-object coverage on the DexSim Newton physics backend."""

    DEVICE = "cuda"
    PHYSICS = "newton"

    def test_physical_attributes(self):
        """Newton getters and setters for mass, friction, inertia work via batch API."""
        super().test_physical_attributes()


@pytest.mark.requires_sim
class BaseRigidObjectTopologyTest:
    """Isolated topology and material-mutation tests without overlapping worlds."""

    DEVICE: str = "cpu"
    PHYSICS: str = "default"

    def test_add_sphere(self):
        sim = BaseRigidObjectTest._create_empty_sim(self.DEVICE, self.PHYSICS)
        sphere = None
        try:
            cfg_dict = {
                "uid": "sphere",
                "shape": {"shape_type": "Sphere"},
                "body_type": "dynamic",
            }
            sphere = sim.add_rigid_object(cfg=RigidObjectCfg.from_dict(cfg_dict))
            sim.prepare()
            assert sphere.num_instances == NUM_ARENAS
        finally:
            sphere = None
            BaseRigidObjectTest._destroy_sim(sim, self.PHYSICS)
            sim = None

    def test_add_sdf_mesh(self):
        if self.PHYSICS == "newton":
            pytest.skip(
                "TODO: DexSim Newton SDF rigidbody path is not validated in EmbodiChain yet."
            )
        sim = BaseRigidObjectTest._create_empty_sim(self.DEVICE, self.PHYSICS)
        sdf = None
        try:
            duck_path = get_data_path(DUCK_PATH)
            sdf = sim.add_rigid_object(
                cfg=RigidObjectCfg(
                    uid="duck_sdf",
                    shape=MeshCfg(
                        fpath=duck_path,
                        collision=MeshCollisionCfg(
                            approximation="sdf",
                            sdf_resolution=128,
                        ),
                    ),
                    body_type="dynamic",
                )
            )
            sim.prepare()
            assert sdf.num_instances == NUM_ARENAS
        finally:
            sdf = None
            BaseRigidObjectTest._destroy_sim(sim, self.PHYSICS)
            sim = None

    def test_remove(self):
        sim, duck, _, _ = BaseRigidObjectTest._build_scene(
            self.DEVICE, self.PHYSICS, include_table_and_chair=False
        )
        try:
            sim.remove_asset(duck.uid)
            assert (
                duck.uid not in sim.asset_uids
            ), "Duck UID still present after removal"
        finally:
            duck = None
            BaseRigidObjectTest._destroy_sim(sim, self.PHYSICS)
            sim = None

    def test_misc_properties(self):
        """Test miscellaneous properties like collision filter, vertices, and visual materials."""
        sim, duck, _, _ = BaseRigidObjectTest._build_scene(
            self.DEVICE, self.PHYSICS, include_table_and_chair=False
        )
        cube = None
        try:
            # 1. Collision filter
            filter_data = torch.zeros((NUM_ARENAS, 4), dtype=torch.int32)
            for i in range(NUM_ARENAS):
                filter_data[i, 0] = i + 10
                filter_data[i, 1] = 1
            duck.set_collision_filter(filter_data)

            # 2. Vertices
            vertices = duck.get_vertices()
            assert isinstance(vertices, torch.Tensor)
            assert len(vertices.shape) == 3
            assert vertices.shape[0] == NUM_ARENAS
            assert vertices.shape[2] == 3

            partial_vertices = duck.get_vertices(env_ids=[0])
            assert partial_vertices.shape[0] == 1

            # 3. User IDs
            user_ids = duck.get_user_ids()
            assert isinstance(user_ids, torch.Tensor)
            assert user_ids.shape == (NUM_ARENAS,)
            assert user_ids.dtype == torch.int32

            # 4. Share material
            blue_mat = sim.create_visual_material(
                cfg=VisualMaterialCfg(base_color=[0.0, 0.0, 1.0, 1.0])
            )
            duck.set_visual_material(blue_mat)

            duck_materials = duck.get_visual_material_inst()
            assert isinstance(duck_materials, list)
            assert len(duck_materials) == NUM_ARENAS
            for material in duck_materials:
                assert material.base_color == pytest.approx([0.0, 0.0, 1.0])

            cfg_dict = {
                "uid": "test_cube",
                "shape": {"shape_type": "Cube"},
                "body_type": "dynamic",
            }
            cube = sim.add_rigid_object(cfg=RigidObjectCfg.from_dict(cfg_dict))
            cube.share_visual_material_inst(duck_materials)

            cube_materials = cube.get_visual_material_inst()
            assert len(cube_materials) == NUM_ARENAS
            for i in range(NUM_ARENAS):
                assert cube_materials[i].base_color == pytest.approx([0.0, 0.0, 1.0])
        finally:
            duck = cube = None
            BaseRigidObjectTest._destroy_sim(sim, self.PHYSICS)
            sim = None


class TestRigidObjectTopologyCPU(BaseRigidObjectTopologyTest):
    DEVICE = "cpu"
    PHYSICS = "default"


class TestRigidObjectTopologyCUDA(BaseRigidObjectTopologyTest):
    DEVICE = "cuda"
    PHYSICS = "default"

    def test_kinematic_binding_supports_pose_updates(self):
        sim = BaseRigidObjectTest._create_empty_sim(self.DEVICE, self.PHYSICS)
        anchor = obj = None
        try:
            anchor = sim.add_rigid_object(
                cfg=RigidObjectCfg(
                    uid="gpu_dynamic_anchor",
                    shape=CubeCfg(size=(0.1, 0.1, 0.1)),
                    body_type="dynamic",
                    init_pos=(0.0, 0.0, 2.0),
                )
            )
            sim.prepare()
            sim.enable_physics(True)
            obj = sim.add_rigid_object(
                cfg=RigidObjectCfg(
                    uid="gpu_kinematic",
                    shape=CubeCfg(size=(0.1, 0.1, 0.1)),
                    body_type="kinematic",
                )
            )
            assert obj.body_data is not None

            pose = torch.eye(4, device=sim.device).repeat(NUM_ARENAS, 1, 1)
            pose[:, :3, 3] = torch.tensor([0.2, -0.1, 0.5], device=sim.device)
            obj.set_local_pose(pose)
            sim.update(0.01)

            assert torch.allclose(obj.get_local_pose(to_matrix=True), pose, atol=1e-5)
        finally:
            anchor = obj = None
            BaseRigidObjectTest._destroy_sim(sim, self.PHYSICS)
            sim = None


@pytest.mark.gpu
class TestRigidObjectTopologyNewton(BaseRigidObjectTopologyTest):
    DEVICE = "cuda"
    PHYSICS = "newton"

    def test_newton_native_attrs_desc_native_spawn(self):
        """Typed Newton attributes register through the public Spawn result.

        Newton-native contact/shape parameters are consumed by the descriptor
        adapter without an independently owned manager or legacy patch path.
        """
        sim = BaseRigidObjectTest._create_empty_sim(self.DEVICE, self.PHYSICS)
        obj = None
        try:
            duck_path = get_data_path(DUCK_PATH)
            cfg = RigidObjectCfg(
                uid="duck_newton_native",
                shape=MeshCfg(fpath=duck_path),
                body_type="dynamic",
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=1.0),
                    collision_props=NewtonCollisionPropertiesCfg(margin=0.01),
                    material_props=NewtonRigidBodyMaterialCfg(
                        dynamic_friction=0.5,
                        restitution=0.1,
                        ke=1e3,
                        kd=50.0,
                    ),
                ),
            )
            obj = sim.add_rigid_object(cfg=cfg)
            sim.prepare()

            assert obj.num_instances == NUM_ARENAS
            assert obj.body_type == "dynamic"
            result = sim.spawn_result
            handles = [
                result.get_object(f"{arena_name}/{obj.uid}")
                for arena_name in result.arenas.names[1:]
            ]
            assert len(result.create_rigid_body_batch(handles)) == NUM_ARENAS
            assert all(handle.is_valid for handle in handles)
            assert all(
                handle.desc is not None and handle.desc.physics is not None
                for handle in handles
            )
            # Common fields round-trip via the batch view (mass applied live).
            assert torch.allclose(
                obj.get_mass(),
                torch.full((NUM_ARENAS,), 1.0, device=sim.device),
                atol=1e-5,
            )
        finally:
            obj = None
            BaseRigidObjectTest._destroy_sim(sim, self.PHYSICS)
            sim = None


@pytest.mark.gpu
class TestRigidObjectNewtonMujoco:
    """Focused standalone-rigid state synchronization on MuJoCo-Warp."""

    def setup_method(self):
        physics_cfg = physics_cfg_for_backend("newton")
        physics_cfg.gravity = (0.0, 0.0, 0.0)
        physics_cfg.solver_cfg = {"solver_type": "mujoco_warp"}
        self.sim = SimulationManager(
            SimulationManagerCfg(
                headless=True,
                device="cuda",
                num_envs=1,
                physics_cfg=physics_cfg,
                scene_node_capacity=TEST_SCENE_NODE_CAPACITY,
                width=TEST_VIEWPORT_SIZE,
                height=TEST_VIEWPORT_SIZE,
            )
        )
        self.obj = self.sim.add_rigid_object(
            RigidObjectCfg(
                uid="free_body",
                shape=CubeCfg(size=(0.1, 0.1, 0.1)),
                attrs=RigidBodyPhysicsCfg(
                    mass_props=MassPropertiesCfg(mass=1.0),
                ),
                init_pos=(0.0, 0.0, Z_TRANSLATION),
            )
        )
        self.sim.prepare()

    def teardown_method(self):
        self.sim.close()
        _teardown_newton_physics()

    def test_clear_dynamics_persists_across_mujoco_step(self):
        """Clearing body velocity also clears its reduced FREE-joint velocity."""
        linear_velocity = torch.tensor(
            [[0.4, -0.2, 0.3]],
            dtype=torch.float32,
            device=self.sim.device,
        )
        angular_velocity = torch.tensor(
            [[0.1, 0.2, -0.3]],
            dtype=torch.float32,
            device=self.sim.device,
        )
        self.obj.set_velocity(
            lin_vel=linear_velocity,
            ang_vel=angular_velocity,
        )
        self.sim.update(step=1)
        assert not torch.allclose(
            self.obj.body_data.vel,
            torch.zeros((1, 6), device=self.sim.device),
        )

        self.obj.clear_dynamics()
        self.sim.update(step=1)

        torch.testing.assert_close(
            self.obj.body_data.vel,
            torch.zeros((1, 6), device=self.sim.device),
            atol=1.0e-5,
            rtol=0.0,
        )


if __name__ == "__main__":
    # pytest.main(["-s", __file__])
    test = TestRigidObjectCPU()
    test.setup_method()
    test.test_set_visual_material()
    from IPython import embed

    embed()
