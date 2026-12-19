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

import os
from unittest.mock import Mock

import torch
import pytest

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.objects import RigidBodyGroupData, RigidObjectGroup
from embodichain.lab.sim.cfg import (
    RigidObjectGroupCfg,
    RigidObjectCfg,
    physics_cfg_for_backend,
)
from embodichain.lab.sim.shapes import MeshCfg
from embodichain.data import get_data_path
from dexsim.types import ActorType

DUCK_PATH = "ToyDuck/toy_duck.glb"
TABLE_PATH = "ShopTableSimple/shop_table_simple.ply"
# These small scenes do not inspect pixels; leave room for all tested links.
TEST_SCENE_NODE_CAPACITY = 512
TEST_VIEWPORT_SIZE = 64

NUM_ARENAS = 4
Z_TRANSLATION = 2.0
# Newton converts principal-frame inertia diagonals through a float32 full
# tensor, so imported non-axis-aligned COM frames are not bit-exact on readback.
NEWTON_INERTIA_ROUND_TRIP_ATOL = 2e-4


def _teardown_newton_physics() -> None:
    from dexsim.engine.newton_physics import teardown_newton_physics

    teardown_newton_physics()


@pytest.mark.no_sim
def test_cpu_body_data_reads_angular_velocity_from_angular_api():
    """CPU rigid-object groups must not report linear velocity as angular."""
    expected = torch.tensor([[[4.0, 5.0, 6.0], [4.0, 5.0, 6.0]]])
    body_view = Mock()
    body_view.fetch_angular_velocity.side_effect = lambda out: out.copy_(
        expected.reshape(-1, 3)
    )
    body_data = RigidBodyGroupData(
        body_view,
        num_instances=1,
        num_objects=2,
        device=torch.device("cpu"),
    )

    angular_velocity = body_data.ang_vel

    assert torch.equal(angular_velocity, expected)
    body_view.fetch_angular_velocity.assert_called_once()
    body_view.fetch_linear_velocity.assert_not_called()


@pytest.mark.no_sim
@pytest.mark.parametrize("env_ids", [None, [2, 0], torch.tensor([2, 0]), []])
def test_group_reset_preserves_prepared_variant_poses_and_selection(env_ids):
    from embodichain.lab.sim.shapes import CubeCfg

    explicit_pose = torch.tensor(
        [[0, 0, 1, 9], [1, 0, 0, 8], [0, 1, 0, 7], [0, 0, 0, 1]],
        dtype=torch.float32,
    )
    member = RigidObjectCfg(
        shape=CubeCfg(),
        init_pos=(1, 0, 0),
        env_variants={
            1: RigidObjectCfg(shape=CubeCfg(), init_pos=(5, 0, 0), init_rot=(0, 0, 90)),
            2: RigidObjectCfg(shape=CubeCfg(), init_local_pose=explicit_pose.tolist()),
        },
    )
    group = object.__new__(RigidObjectGroup)
    group.device = torch.device("cpu")
    group.cfg = RigidObjectGroupCfg(
        rigid_objects={
            "variant": member,
            "constant": RigidObjectCfg(shape=CubeCfg(), init_pos=(-1, 0, 0)),
        }
    )
    group._entities = [[object(), object()] for _ in range(3)]
    group._declared_num_objects = 2
    group._all_indices = [0, 1, 2]
    group._all_obj_indices = [0, 1]
    state = torch.eye(4).repeat(3, 2, 1, 1)
    state[:, :, :3, 3] = -99
    expected = state.clone()
    ids = list(range(3)) if env_ids is None else [int(index) for index in env_ids]
    initial = torch.eye(4).repeat(3, 2, 1, 1)
    initial[:, 1, 0, 3] = -1
    initial[0, 0, 0, 3] = 1
    initial[1, 0] = torch.tensor(
        [[0, -1, 0, 5], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=torch.float32,
    )
    initial[2, 0] = explicit_pose
    expected[ids] = initial[ids]
    group._restore_default_physical_properties = Mock()
    group.clear_dynamics = Mock()

    def write_pose(poses, *, env_ids):
        state[env_ids] = poses

    group.set_local_pose = Mock(side_effect=write_pose)

    group.reset(env_ids)

    torch.testing.assert_close(state, expected, atol=1e-6, rtol=0)
    group.clear_dynamics.assert_called_once_with(env_ids=ids)


@pytest.mark.requires_sim
class BaseRigidObjectGroupTest:
    """Shared test logic for CPU and CUDA."""

    DEVICE: str = "cpu"
    PHYSICS: str = "default"

    @staticmethod
    def _build_simulation(
        device: str, physics: str = "default"
    ) -> tuple[SimulationManager, RigidObjectGroup]:
        config = SimulationManagerCfg(
            headless=True,
            device=device,
            num_envs=NUM_ARENAS,
            physics_cfg=physics_cfg_for_backend(physics),
            scene_node_capacity=TEST_SCENE_NODE_CAPACITY,
            width=TEST_VIEWPORT_SIZE,
            height=TEST_VIEWPORT_SIZE,
        )
        sim = SimulationManager(config)

        duck_path = get_data_path(DUCK_PATH)
        assert os.path.isfile(duck_path)
        table_path = get_data_path(TABLE_PATH)
        assert os.path.isfile(table_path)

        cfg_dict = {
            "uid": "group",
            "rigid_objects": {
                "duck1": {
                    "shape": {
                        "shape_type": "Mesh",
                        "fpath": duck_path,
                    },
                },
                "duck2": {
                    "shape": {
                        "shape_type": "Mesh",
                        "fpath": duck_path,
                    },
                },
            },
        }
        obj_group: RigidObjectGroup = sim.add_rigid_object_group(
            cfg=RigidObjectGroupCfg.from_dict(cfg_dict)
        )

        sim.prepare()
        sim.enable_physics(True)
        return sim, obj_group

    @staticmethod
    def _destroy_simulation(sim: SimulationManager, physics: str) -> None:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()
        if physics == "newton":
            _teardown_newton_physics()

    @pytest.fixture(scope="class")
    @classmethod
    def _class_sim(cls):
        sim, obj_group = cls._build_simulation(cls.DEVICE, cls.PHYSICS)
        try:
            yield sim, obj_group
        finally:
            obj_group = None
            cls._destroy_simulation(sim, cls.PHYSICS)
            sim = None

    @pytest.fixture(autouse=True)
    def _bind_and_reset(self, _class_sim):
        self.sim, self.obj_group = _class_sim
        self.physics = self.PHYSICS
        self.obj_group.reset()
        yield
        if self.obj_group.uid in self.sim.asset_uids:
            self.obj_group.reset()
        self.__dict__.clear()

    def test_local_pose_behavior(self):

        # Set initial poses
        pose_duck1 = torch.eye(4, device=self.sim.device)
        pose_duck1[2, 3] = Z_TRANSLATION
        pose_duck1 = pose_duck1.unsqueeze(0).repeat(NUM_ARENAS, 1, 1)

        pose_duck2 = torch.eye(4, device=self.sim.device)
        pose_duck2[2, 3] = Z_TRANSLATION
        pose_duck2 = pose_duck2.unsqueeze(0).repeat(NUM_ARENAS, 1, 1)

        combined_pose = torch.stack([pose_duck1, pose_duck2], dim=1)

        self.obj_group.set_local_pose(combined_pose)
        group_pos = self.obj_group.get_local_pose()[..., :3]
        assert torch.allclose(
            group_pos,
            combined_pose[..., :3, 3],
            atol=1e-5,
        ), "FAIL: Local poses do not match after setting."

        distinct_xyzw = torch.tensor(
            [1.0, 2.0, 3.0, 4.0], device=self.sim.device
        ) / torch.sqrt(torch.tensor(30.0, device=self.sim.device))
        vector_pose = torch.zeros(
            NUM_ARENAS,
            self.obj_group.num_objects,
            7,
            device=self.sim.device,
        )
        vector_pose[..., :3] = combined_pose[..., :3, 3]
        vector_pose[..., 3:7] = distinct_xyzw

        self.obj_group.set_local_pose(vector_pose)

        torch.testing.assert_close(
            self.obj_group.get_local_pose(),
            vector_pose,
            atol=1e-5,
            rtol=1e-5,
        )

    def test_body_data_exposes_mass_properties(self):
        """Current and initialization-time properties use [env, object] layout."""
        data = self.obj_group.body_data
        expected_prefix = (NUM_ARENAS, self.obj_group.num_objects)

        assert data.mass.shape == expected_prefix
        assert data.inertia.shape == (*expected_prefix, 3)
        assert data.com_pose.shape == (*expected_prefix, 7)
        assert data.default_mass.shape == data.mass.shape
        assert data.default_inertia.shape == data.inertia.shape
        assert data.default_com_pose.shape == data.com_pose.shape

    def test_reset_restores_default_mass_properties(self):
        """Partial reset restores Group mass properties only in selected envs."""
        data = self.obj_group.body_data
        env_ids = [0, 1]
        obj_ids = [0]
        default_mass = data.default_mass[env_ids, :1].clone()
        default_inertia = data.default_inertia[env_ids, :1].clone()
        default_com_pose = data.default_com_pose[env_ids, :1].clone()
        changed_mass = default_mass + 0.5
        changed_inertia = default_inertia * 1.25
        changed_com_pose = default_com_pose.clone()
        changed_com_pose[..., 0] += 0.02
        changed_com_pose[..., 3:7] = torch.tensor(
            [1.0, 2.0, 3.0, 4.0], device=self.sim.device
        ) / torch.sqrt(torch.tensor(30.0, device=self.sim.device))

        self.obj_group.set_mass(changed_mass, env_ids=env_ids, obj_ids=obj_ids)
        self.obj_group.set_inertia(
            changed_inertia,
            env_ids=env_ids,
            obj_ids=obj_ids,
        )
        self.obj_group.set_com_pose(
            changed_com_pose,
            env_ids=env_ids,
            obj_ids=obj_ids,
        )

        assert torch.allclose(data.default_mass[env_ids, :1], default_mass)
        assert torch.allclose(data.default_inertia[env_ids, :1], default_inertia)
        assert torch.allclose(data.default_com_pose[env_ids, :1], default_com_pose)

        self.obj_group.reset(env_ids=[env_ids[0]])
        mass_after_partial = self.obj_group.get_mass(env_ids=env_ids, obj_ids=obj_ids)
        inertia_after_partial = self.obj_group.get_inertia(
            env_ids=env_ids, obj_ids=obj_ids
        )
        com_after_partial = self.obj_group.get_com_pose(
            env_ids=env_ids, obj_ids=obj_ids
        )
        inertia_atol = (
            NEWTON_INERTIA_ROUND_TRIP_ATOL if self.physics == "newton" else 1e-5
        )

        assert torch.allclose(mass_after_partial[0], default_mass[0], atol=1e-5)
        assert torch.allclose(mass_after_partial[1], changed_mass[1], atol=1e-5)
        assert torch.allclose(
            inertia_after_partial[0],
            default_inertia[0],
            atol=inertia_atol,
            rtol=0.0,
        )
        assert torch.allclose(
            inertia_after_partial[1],
            changed_inertia[1],
            atol=inertia_atol,
            rtol=0.0,
        )
        assert torch.allclose(com_after_partial[0], default_com_pose[0], atol=1e-5)
        assert torch.allclose(com_after_partial[1], changed_com_pose[1], atol=1e-5)

        self.obj_group.reset(env_ids=[env_ids[1]])
        assert torch.allclose(
            self.obj_group.get_mass(env_ids=env_ids, obj_ids=obj_ids),
            default_mass,
            atol=1e-5,
        )
        assert torch.allclose(
            self.obj_group.get_inertia(env_ids=env_ids, obj_ids=obj_ids),
            default_inertia,
            atol=inertia_atol,
            rtol=0.0,
        )
        assert torch.allclose(
            self.obj_group.get_com_pose(env_ids=env_ids, obj_ids=obj_ids),
            default_com_pose,
            atol=1e-5,
        )

    def test_get_user_ids(self):
        """Test get_user_ids method."""
        user_ids = self.obj_group.get_user_ids()

        assert user_ids.shape == (NUM_ARENAS, self.obj_group.num_objects), (
            f"Unexpected user_ids shape: {user_ids.shape}, "
            f"expected ({NUM_ARENAS}, {self.obj_group.num_objects})"
        )

    def test_get_object_mesh_geometry(self):
        """Test constituent render geometry used by external visualizers."""
        vertices = self.obj_group.get_object_vertices(
            0,
            env_ids=[0],
            scale=True,
        )
        triangles = self.obj_group.get_object_triangles(0, env_ids=[0])

        assert vertices.ndim == 3 and vertices.shape[0] == 1
        assert triangles.ndim == 3 and triangles.shape[0] == 1
        assert int(triangles.max()) < vertices.shape[1]

    def test_visibility_controls(self):
        """Collision debug and render visibility accept both toggle states."""
        self.obj_group.set_visible(visible=True)
        self.obj_group.set_visible(visible=False)
        # Restore the initial render state before creating collision overlays.
        self.obj_group.set_visible(visible=True)
        self.obj_group.set_physical_visible(visible=True)
        self.obj_group.set_physical_visible(visible=False)


class TestRigidObjectGroupCPU(BaseRigidObjectGroupTest):
    DEVICE = "cpu"
    PHYSICS = "default"


class TestRigidObjectGroupCUDA(BaseRigidObjectGroupTest):
    DEVICE = "cuda"
    PHYSICS = "default"


@pytest.mark.gpu
class TestRigidObjectGroupNewton(BaseRigidObjectGroupTest):
    DEVICE = "cuda"
    PHYSICS = "newton"


@pytest.mark.requires_sim
@pytest.mark.parametrize(
    ("device", "physics"),
    [
        pytest.param("cpu", "default", id="cpu"),
        pytest.param("cuda", "default", marks=pytest.mark.gpu, id="cuda"),
        pytest.param("cuda", "newton", marks=pytest.mark.gpu, id="newton"),
    ],
)
def test_remove_rigid_object_group(device: str, physics: str) -> None:
    """Removing a rigid object group removes its UID cleanly across backends."""
    sim, obj_group = BaseRigidObjectGroupTest._build_simulation(device, physics)
    try:
        sim.remove_asset(obj_group.uid)

        assert (
            obj_group.uid not in sim.asset_uids
        ), "Object group UID still present after removal"
    finally:
        obj_group = None
        BaseRigidObjectGroupTest._destroy_simulation(sim, physics)
        sim = None


if __name__ == "__main__":
    pytest.main(["-s", __file__])
