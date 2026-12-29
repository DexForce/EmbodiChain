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

import importlib.util
import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from dexsim.scene import ArticulationBatch, RigidBodyBatch, Scene
from dexsim.types import Renderer

import embodichain.lab.sim.objects.backends as backends
import embodichain.lab.sim.objects.backends.newton as newton_backend
from embodichain.lab.sim.objects.articulation import ArticulationData
from embodichain.lab.sim.objects.backends.scene import (
    SceneArticulationView,
    SceneRigidBodyView,
    _batch_pose,
    _embodichain_pose,
)
from embodichain.lab.sim.objects.rigid_object import RigidBodyData

pytestmark = pytest.mark.no_sim


def test_deprecated_batch_adapters_are_removed() -> None:
    deprecated_exports = {
        "DefaultArticulationView",
        "DefaultRigidBodyView",
        "NewtonArticulationView",
        "NewtonRigidBodyView",
        "SpawnArticulationView",
        "SpawnRigidBodyView",
        "apply_collision_filter_for_entities",
        "apply_collision_filter_for_envs",
    }

    assert deprecated_exports.isdisjoint(backends.__all__)
    assert all(not hasattr(backends, name) for name in deprecated_exports)
    assert (
        importlib.util.find_spec("embodichain.lab.sim.objects.backends.spawn") is None
    )
    assert (
        importlib.util.find_spec("embodichain.lab.sim.objects.backends.default") is None
    )


def test_scene_views_match_installed_dexsim_batch_surface() -> None:
    rigid_methods = {
        "select",
        "apply_pose",
        "fetch_pose",
        "apply_com_local_pose",
        "fetch_com_local_pose",
        "apply_linear_velocity",
        "fetch_linear_velocity",
        "apply_angular_velocity",
        "fetch_angular_velocity",
        "fetch_linear_acceleration",
        "fetch_angular_acceleration",
        "apply_force",
        "apply_torque",
        "apply_mass",
        "fetch_mass",
        "apply_inertia_diagonal",
        "fetch_inertia_diagonal",
        "apply_friction",
        "fetch_friction",
        "apply_restitution",
        "fetch_restitution",
        "apply_contact_offset",
        "fetch_contact_offset",
        "apply_damping",
        "fetch_damping",
        "apply_collision_filter",
        "fetch_collision_filter",
    }
    articulation_methods = {
        "select",
        "apply_root_pose",
        "apply_root_linear_velocity",
        "apply_root_angular_velocity",
        "fetch_root_pose",
        "fetch_root_linear_velocity",
        "fetch_root_angular_velocity",
        "apply_joint_position",
        "fetch_joint_position",
        "apply_joint_target_position",
        "fetch_joint_target_position",
        "apply_joint_velocity",
        "fetch_joint_velocity",
        "apply_joint_target_velocity",
        "fetch_joint_target_velocity",
        "apply_joint_force",
        "fetch_joint_force",
        "clear_dynamics",
        "fetch_joint_properties",
        "fetch_state",
        "apply_state",
        "fetch_joint_acceleration",
        "fetch_link_pose",
        "fetch_link_linear_velocity",
        "fetch_link_angular_velocity",
        "apply_link_com_local_pose",
        "compute_kinematics",
    }
    articulation_metadata = {
        "dof_counts",
        "link_counts",
        "joint_names_per_articulation",
        "link_names_per_articulation",
        "joint_layouts_per_articulation",
        "dof_width",
        "link_width",
    }

    assert rigid_methods <= set(dir(RigidBodyBatch))
    assert articulation_methods <= set(dir(ArticulationBatch))
    assert articulation_metadata <= set(dir(ArticulationBatch))
    assert callable(Scene.create_rigid_body_batch)
    assert callable(Scene.create_articulation_batch)
    for method_name in (
        "apply_joint_position",
        "apply_joint_target_position",
        "apply_joint_velocity",
        "apply_joint_target_velocity",
        "apply_joint_force",
    ):
        assert (
            "dof_ids"
            in inspect.signature(getattr(ArticulationBatch, method_name)).parameters
        )


def test_scene_pose_adapters_preserve_embodichain_xyzw_order() -> None:
    pose = torch.tensor([[1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9]])
    expected_batch = torch.tensor([[0.1, 0.2, 0.3, 0.9, 1.0, 2.0, 3.0]])

    torch.testing.assert_close(_batch_pose(pose), expected_batch)
    torch.testing.assert_close(_embodichain_pose(expected_batch), pose)


class _SelectedRigidBatch:
    def __init__(self, owner: _RigidBatch, rows: torch.Tensor) -> None:
        self.owner = owner
        self.rows = rows

    def apply_force(self, values: torch.Tensor) -> int:
        self.owner.force[self.rows] = values
        return len(self.rows)

    def apply_pose(self, values: torch.Tensor) -> int:
        self.owner.pose[self.rows] = values
        return len(self.rows)

    def apply_linear_velocity(self, values: torch.Tensor) -> int:
        self.owner.linear_velocity[self.rows] = values
        return len(self.rows)

    def apply_angular_velocity(self, values: torch.Tensor) -> int:
        self.owner.angular_velocity[self.rows] = values
        return len(self.rows)

    def apply_friction(self, values: torch.Tensor) -> int:
        self.owner.friction[self.rows] = values
        return len(self.rows)

    def apply_collision_filter(self, values: torch.Tensor) -> int:
        self.owner.collision_filter[self.rows] = values
        return len(self.rows)

    def fetch_friction(self, out: torch.Tensor) -> int:
        out.copy_(self.owner.friction[self.rows])
        return len(self.rows)

    def fetch_collision_filter(self, out: torch.Tensor) -> int:
        out.copy_(self.owner.collision_filter[self.rows])
        return len(self.rows)


class _RigidBatch:
    def __init__(self) -> None:
        self.force = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
        self.pose = torch.tensor(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0],
            ]
        )
        self.friction = torch.tensor([[0.1], [0.2], [0.3]])
        self.collision_filter = torch.zeros((3, 4), dtype=torch.int32)
        self.linear_velocity = torch.zeros((3, 3))
        self.angular_velocity = torch.zeros((3, 3))
        self.selections: list[tuple[int, ...]] = []

    def __len__(self) -> int:
        return len(self.force)

    def select(self, rows: torch.Tensor) -> _SelectedRigidBatch:
        selected = rows.detach().cpu().to(dtype=torch.long)
        self.selections.append(tuple(selected.tolist()))
        return _SelectedRigidBatch(self, selected)

    def apply_collision_filter(self, values: torch.Tensor) -> int:
        self.collision_filter.copy_(values.to(dtype=self.collision_filter.dtype))
        return len(self)

    def fetch_friction(self, out: torch.Tensor) -> int:
        out.copy_(self.friction)
        return len(self)

    def fetch_collision_filter(self, out: torch.Tensor) -> int:
        out.copy_(self.collision_filter)
        return len(self)


class _SelectedArticulationBatch:
    def __init__(self, owner: _ArticulationBatch, rows: torch.Tensor) -> None:
        self.owner = owner
        self.rows = rows

    def apply_joint_force(
        self,
        values: torch.Tensor,
        *,
        dof_ids: torch.Tensor | None = None,
    ) -> int:
        columns = (
            torch.arange(self.owner.dof_width)
            if dof_ids is None
            else dof_ids.detach().cpu().to(dtype=torch.long)
        )
        self.owner.force[self.rows[:, None], columns] = values
        self.owner.last_dof_ids = tuple(columns.tolist())
        return len(self.rows)

    def clear_dynamics(self) -> int:
        self.owner.target_position[self.rows] = self.owner.position[self.rows]
        self.owner.velocity[self.rows] = 0.0
        self.owner.target_velocity[self.rows] = 0.0
        self.owner.force[self.rows] = 0.0
        self.owner.root_linear_velocity[self.rows] = 0.0
        self.owner.root_angular_velocity[self.rows] = 0.0
        self.owner.solver_warmstart[self.rows] = 0.0
        self.owner.external_wrench[self.rows] = 0.0
        self.owner.clear_dynamics_rows.append(tuple(self.rows.tolist()))
        return len(self.rows)

    def apply_joint_velocity(self, values: torch.Tensor) -> int:
        self.owner.velocity[self.rows] = values
        return len(self.rows)

    def apply_joint_target_velocity(self, values: torch.Tensor) -> int:
        self.owner.target_velocity[self.rows] = values
        return len(self.rows)

    def apply_root_linear_velocity(self, values: torch.Tensor) -> int:
        self.owner.root_linear_velocity[self.rows] = values
        return len(self.rows)

    def apply_root_angular_velocity(self, values: torch.Tensor) -> int:
        self.owner.root_angular_velocity[self.rows] = values
        return len(self.rows)

    def fetch_root_linear_velocity(self, out: torch.Tensor) -> int:
        out.copy_(self.owner.root_linear_velocity[self.rows])
        return len(self.rows)

    def fetch_root_angular_velocity(self, out: torch.Tensor) -> int:
        out.copy_(self.owner.root_angular_velocity[self.rows])
        return len(self.rows)

    def fetch_root_pose(self, out: torch.Tensor) -> int:
        self.owner.root_pose_fetch_rows.append(tuple(self.rows.tolist()))
        out.copy_(self.owner.root_pose[self.rows])
        return len(self.rows)

    def apply_root_pose(self, values: torch.Tensor) -> int:
        self.owner.root_pose_apply_rows.append(tuple(self.rows.tolist()))
        self.owner.root_pose[self.rows] = values
        return len(self.rows)


class _ArticulationBatch:
    def __init__(self) -> None:
        layouts = tuple(
            SimpleNamespace(name=f"joint_{index}", dof_start=index, dof_count=1)
            for index in range(3)
        )
        self.dof_counts = (3, 3)
        self.link_counts = (1, 1)
        self.joint_names_per_articulation = (("joint_0", "joint_1", "joint_2"),) * 2
        self.link_names_per_articulation = (("root",),) * 2
        self.joint_layouts_per_articulation = (layouts,) * 2
        self.dof_width = 3
        self.link_width = 1
        self.force = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.position = self.force.clone()
        self.target_position = torch.zeros_like(self.position)
        self.velocity = self.force.clone()
        self.target_velocity = self.force.clone()
        self.solver_warmstart = self.force.clone()
        self.external_wrench = torch.ones((2, 1, 6))
        self.root_linear_velocity = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.root_angular_velocity = torch.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
        # Scene articulation batches use xyzw + xyz layout.
        self.root_pose = torch.tensor(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0],
            ]
        )
        self.last_dof_ids: tuple[int, ...] | None = None
        self.root_pose_fetch_rows: list[tuple[int, ...]] = []
        self.root_pose_apply_rows: list[tuple[int, ...]] = []
        self.clear_dynamics_rows: list[tuple[int, ...]] = []
        self.selections: list[tuple[int, ...]] = []
        self.joint_properties = {
            "position_limits": torch.tensor(
                [
                    [[-1.0, 1.0], [-2.0, 2.0], [-3.0, 3.0]],
                    [[-4.0, 4.0], [-5.0, 5.0], [-6.0, 6.0]],
                ]
            ),
            **{
                field: self.position + offset
                for offset, field in enumerate(
                    (
                        "velocity_limit",
                        "effort_limit",
                        "stiffness",
                        "damping",
                        "friction",
                        "armature",
                    )
                )
            },
        }
        self.property_reads: list[tuple[str, ...]] = []
        self.property_status = len(self)

    def fetch_joint_properties(self, **outputs: torch.Tensor | None) -> int:
        selected = {name: out for name, out in outputs.items() if out is not None}
        self.property_reads.append(tuple(selected))
        for name, out in selected.items():
            out.copy_(self.joint_properties[name])
        return self.property_status

    def fetch_state(
        self,
        qpos: torch.Tensor,
        qvel: torch.Tensor,
        pose: torch.Tensor,
        linear: torch.Tensor,
        angular: torch.Tensor,
    ) -> int:
        for out, source in zip(
            (qpos, qvel, pose, linear, angular),
            (
                self.position,
                self.velocity,
                self.root_pose,
                self.root_linear_velocity,
                self.root_angular_velocity,
            ),
            strict=True,
        ):
            out.copy_(source)
        return len(self)

    def apply_state(
        self,
        *,
        rows: torch.Tensor | None = None,
        dof_ids: torch.Tensor | None = None,
        clear_dynamics: bool = False,
        **fields: torch.Tensor,
    ) -> int:
        rows = (
            torch.arange(len(self)) if rows is None else rows.as_subclass(torch.Tensor)
        )
        columns = (
            torch.arange(self.dof_width)
            if dof_ids is None
            else dof_ids.as_subclass(torch.Tensor)
        )
        self.last_dof_ids = tuple(columns.tolist())
        selected = _SelectedArticulationBatch(self, rows)
        if "joint_position" in fields:
            self.position[rows[:, None], columns] = fields["joint_position"]
        if clear_dynamics:
            selected.clear_dynamics()
        joint_fields = {
            "joint_position": "position",
            "joint_target_position": "target_position",
            "joint_velocity": "velocity",
            "joint_target_velocity": "target_velocity",
            "joint_force": "force",
        }
        for name, value in fields.items():
            if name == "joint_position":
                continue
            elif name in joint_fields:
                getattr(self, joint_fields[name])[rows[:, None], columns] = value
            else:
                getattr(selected, f"apply_{name}")(value)
        return len(rows)

    def __len__(self) -> int:
        return len(self.force)

    def select(self, rows: torch.Tensor) -> _SelectedArticulationBatch:
        selected = rows.detach().cpu().to(dtype=torch.long)
        self.selections.append(tuple(selected.tolist()))
        return _SelectedArticulationBatch(self, selected)

    def fetch_joint_force(self, out: torch.Tensor) -> int:
        out.copy_(self.force)
        return len(self)

    def apply_joint_force(self, values: torch.Tensor) -> int:
        self.force.copy_(values)
        return len(self)


class _Scene(Scene):
    def __init__(self, backend: str = "newton") -> None:
        self.backend = backend
        self._topology_revision = 0
        self.rigid_batch = _RigidBatch()
        self.articulation_batch = _ArticulationBatch()
        self.rigid_batch_objects: list[object] | None = None
        self.articulation_batch_objects: list[object] | None = None

    def create_rigid_body_batch(self, objects: list[object]) -> _RigidBatch:
        self.rigid_batch_objects = objects
        return self.rigid_batch

    def create_articulation_batch(
        self,
        articulations: list[object],
    ) -> _ArticulationBatch:
        self.articulation_batch_objects = articulations
        return self.articulation_batch


class _ArticulationEntity:
    def get_joint_position_limits(self) -> list[list[float]]:
        return [[-1.0, 1.0]] * 3

    def get_joint_velocity_limit(self) -> list[float]:
        return [2.0] * 3

    def get_joint_effort_limit(self) -> list[float]:
        return [3.0] * 3


class _NewtonRenderBody:
    def __init__(self) -> None:
        self.vertices = (
            torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]),
        )
        self.faces = (
            torch.tensor([[0, 1, 2]], dtype=torch.int32),
            torch.tensor([[0, 2, 1]], dtype=torch.int32),
        )

    def get_mesh_count(self) -> int:
        return len(self.vertices)

    def get_vertices(self, mesh_id: int = 0) -> torch.Tensor:
        return self.vertices[mesh_id]

    def get_triangles(self, mesh_id: int = 0) -> torch.Tensor:
        return self.faces[mesh_id]


class _NewtonArticulationEntity(_ArticulationEntity):
    def __init__(self) -> None:
        self.render_body = _NewtonRenderBody()

    def get_render_body(self, link_name: str) -> _NewtonRenderBody:
        assert link_name == "root"
        return self.render_body

    def get_link_vert_face(self, link_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        assert link_name == "root"
        return (
            self.render_body.get_vertices(),
            self.render_body.get_triangles(),
        )


class _NoHostTransferTensor(torch.Tensor):
    """Tensor selection that fails if production code copies it to the host."""

    @staticmethod
    def __new__(cls, values: list[int]) -> _NoHostTransferTensor:
        return torch.as_tensor(values, dtype=torch.long).as_subclass(cls)

    def cpu(self, *args, **kwargs):
        del args, kwargs
        raise AssertionError("joint selection was copied to CPU")


def test_is_newton_scene_requires_current_scene_batch_api() -> None:
    assert newton_backend.is_newton_scene(_Scene("newton")) is True
    assert newton_backend.is_newton_scene(_Scene("dexsim")) is False
    assert newton_backend.is_newton_scene(SimpleNamespace(backend="newton")) is False


@pytest.mark.parametrize("backend", ["dexsim", "newton"])
def test_rigid_body_data_uses_scene_view(backend: str) -> None:
    scene = _Scene(backend)
    entities = [object(), object(), object()]

    data = RigidBodyData(entities, scene, torch.device("cpu"))

    assert isinstance(data.body_view, SceneRigidBodyView)
    assert data.is_newton_backend is (backend == "newton")
    assert scene.rigid_batch_objects == entities


def test_rigid_body_data_rejects_raw_physics_scene_path() -> None:
    with pytest.raises(TypeError, match="requires a finalized DexSim Scene"):
        RigidBodyData([object()], SimpleNamespace(), torch.device("cpu"))


@pytest.mark.parametrize("backend", ["dexsim", "newton"])
def test_articulation_data_uses_scene_view(backend: str) -> None:
    scene = _Scene(backend)
    entities = [_ArticulationEntity(), _ArticulationEntity()]

    data = ArticulationData(entities, scene, torch.device("cpu"))

    assert isinstance(data.articulation_view, SceneArticulationView)
    assert data.is_newton_backend is (backend == "newton")
    assert scene.articulation_batch_objects == entities


@pytest.mark.parametrize("backend", ["dexsim", "newton"])
def test_articulation_properties_use_batch_and_preserve_per_env_values(
    backend: str,
) -> None:
    scene = _Scene(backend)
    scalar = Mock(side_effect=AssertionError("per-articulation property read"))
    entities = [
        SimpleNamespace(
            get_joint_position_limits=scalar,
            get_joint_velocity_limit=scalar,
            get_joint_effort_limit=scalar,
            get_drive=scalar,
            get_newton_drive=scalar,
        )
        for _ in range(2)
    ]
    data = ArticulationData(entities, scene, torch.device("cpu"))
    batch = scene.articulation_batch
    assert batch.property_reads == [
        ("position_limits", "velocity_limit", "effort_limit")
    ]
    for value, name in (
        (data.qpos_limits, "position_limits"),
        (data.qvel_limits, "velocity_limit"),
        (data.qf_limits, "effort_limit"),
    ):
        torch.testing.assert_close(value, batch.joint_properties[name])
    for name in ("stiffness", "damping", "friction", "armature"):
        previous = getattr(data, f"joint_{name}")
        expected = batch.joint_properties[name].clone()
        batch.joint_properties[name].add_(10.0)
        current = getattr(data, f"joint_{name}")
        torch.testing.assert_close(previous, expected)
        torch.testing.assert_close(current, batch.joint_properties[name])
    scalar.assert_not_called()


def test_articulation_property_reads_do_not_track_model_parameter_gradients() -> None:
    scene = _Scene("newton")
    for value in scene.articulation_batch.joint_properties.values():
        value.requires_grad_()

    data = ArticulationData([_ArticulationEntity()] * 2, scene, torch.device("cpu"))
    for output, name in (
        (data.qpos_limits, "position_limits"),
        (data.qvel_limits, "velocity_limit"),
        (data.qf_limits, "effort_limit"),
        *(
            (getattr(data, f"joint_{name}"), name)
            for name in ("stiffness", "damping", "friction", "armature")
        ),
    ):
        source = scene.articulation_batch.joint_properties[name]
        torch.testing.assert_close(output, source)
        assert not output.requires_grad
        assert output.grad_fn is None
        assert source.requires_grad


def test_articulation_property_initialization_reports_batch_failure() -> None:
    scene = _Scene()
    scene.articulation_batch.property_status = -1
    with pytest.raises(RuntimeError, match="fetch_joint_properties"):
        ArticulationData([_ArticulationEntity()] * 2, scene, torch.device("cpu"))


@pytest.mark.parametrize("backend", ["dexsim", "newton"])
def test_articulation_state_read_preserves_layout_and_refreshes_after_write(
    backend: str,
) -> None:
    scene = _Scene(backend)
    batch = scene.articulation_batch
    batch.fetch_state = Mock(wraps=batch.fetch_state)
    data = ArticulationData(
        [_ArticulationEntity(), _ArticulationEntity()], scene, torch.device("cpu")
    )
    first = data.fetch_state()
    for key, source in (
        ("root_pose", _embodichain_pose(batch.root_pose)),
        ("qpos", batch.position),
        ("qvel", batch.velocity),
        ("root_lin_vel", batch.root_linear_velocity),
        ("root_ang_vel", batch.root_angular_velocity),
    ):
        torch.testing.assert_close(first[key], source)
    unchanged = {key: value[0].clone() for key, value in first.items()}
    batch.apply_state(
        rows=torch.tensor([1]),
        root_pose=torch.tensor([[0.0, 0.0, 0.0, 1.0, 7.0, 8.0, 9.0]]),
        joint_position=torch.tensor([[4.0, 5.0, 6.0]]),
        clear_dynamics=True,
    )
    second = data.fetch_state()
    for key, value in second.items():
        torch.testing.assert_close(value[0], unchanged[key])
    torch.testing.assert_close(second["root_pose"], _embodichain_pose(batch.root_pose))
    torch.testing.assert_close(second["qpos"], batch.position)
    torch.testing.assert_close(second["qvel"][1], torch.zeros(3))
    reads = batch.fetch_state.call_args_list
    assert len(reads) == 2
    assert reads[0].args[2].data_ptr() == reads[1].args[2].data_ptr()


def test_newton_articulation_geometry_merges_every_render_mesh() -> None:
    scene = _Scene("newton")
    entities = [_NewtonArticulationEntity(), _NewtonArticulationEntity()]
    data = ArticulationData(entities, scene, torch.device("cpu"))

    vertices, faces = data.link_vert_face["root"]

    torch.testing.assert_close(
        vertices,
        torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
            ]
        ),
    )
    assert torch.equal(
        faces,
        torch.tensor([[0, 1, 2], [3, 5, 4]], dtype=torch.int32),
    )


def test_articulation_data_rejects_raw_physics_scene_path() -> None:
    with pytest.raises(TypeError, match="requires a finalized DexSim Scene"):
        ArticulationData(
            [_ArticulationEntity()],
            SimpleNamespace(),
            torch.device("cpu"),
        )


def test_rigid_partial_writes_delegate_to_selected_batch() -> None:
    batch = _RigidBatch()
    view = SceneRigidBodyView(
        SimpleNamespace(backend="newton"),
        batch,
        torch.device("cpu"),
    )

    view.apply_force(torch.tensor([[10.0, 20.0, 30.0]]), torch.tensor([1]))
    view.apply_friction(torch.tensor([[0.9]]), torch.tensor([2]))

    assert torch.equal(
        batch.force,
        torch.tensor([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0], [7.0, 8.0, 9.0]]),
    )
    assert torch.equal(batch.friction, torch.tensor([[0.1], [0.2], [0.9]]))
    assert batch.selections == [(1,), (2,)]


def test_rigid_partial_fetch_reads_only_selected_batch() -> None:
    batch = _RigidBatch()
    view = SceneRigidBodyView(
        SimpleNamespace(backend="dexsim"),
        batch,
        torch.device("cpu"),
    )
    out = torch.empty((2, 1))

    view.fetch_friction(out, torch.tensor([2, 0]))

    assert torch.equal(out, torch.tensor([[0.3], [0.1]]))
    assert batch.selections == [(2, 0)]


def test_rigid_full_fetch_uses_original_batch() -> None:
    batch = _RigidBatch()
    view = SceneRigidBodyView(
        SimpleNamespace(backend="dexsim"),
        batch,
        torch.device("cpu"),
    )
    out = torch.empty((3, 1))

    view.fetch_friction(out)

    assert torch.equal(out, batch.friction)
    assert batch.selections == []


def test_newton_reset_ignores_only_roundoff_in_inertia() -> None:
    """A float32 COM-frame round trip must not wake an unedited replica."""
    batch = _RigidBatch()
    selected = Mock(spec=RigidBodyBatch)
    batch.select = Mock(return_value=selected)
    view = SceneRigidBodyView(
        SimpleNamespace(backend="newton"), batch, torch.device("cpu")
    )
    defaults = torch.tensor([[0.002, 0.003, 0.004], [1e-8, 2e-8, 3e-8]])
    current = defaults.clone()
    current[0, 0] += 4.66e-10  # Two float32 ULPs at 0.002.
    current[1, 0] *= 1.1  # A real edit smaller than the default isclose atol.
    selected.fetch_inertia_diagonal.side_effect = lambda out: out.copy_(current)
    selected.fetch_mass.side_effect = lambda out: out.fill_(1)
    selected.fetch_com_local_pose.side_effect = lambda out: out.zero_()
    view._restore_newton_properties(
        torch.tensor([0, 1]), torch.ones(2), defaults, torch.zeros(2, 7)
    )
    selected.select.assert_called_once()
    assert selected.select.call_args.args[0].tolist() == [1]
    write = selected.select.return_value.apply_inertia_diagonal
    write.assert_called_once()
    assert torch.equal(write.call_args.args[0], defaults[1:])


def test_rigid_batch_failure_status_is_not_silently_ignored() -> None:
    batch = _RigidBatch()
    view = SceneRigidBodyView(
        SimpleNamespace(backend="dexsim"),
        batch,
        torch.device("cpu"),
    )
    selected = batch.select(torch.tensor([0]))
    selected.fetch_friction = lambda _out: -2
    batch.select = lambda _rows: selected

    with pytest.raises(RuntimeError, match="fetch_friction.*status -2"):
        view.fetch_friction(torch.empty((1, 1)), torch.tensor([0]))


def test_newton_rigid_pose_write_synchronizes_free_joint_state(monkeypatch) -> None:
    batch = _RigidBatch()
    current_state = object()
    other_state = object()
    runtime = SimpleNamespace(
        model=object(),
        current_state=current_state,
        other_state=other_state,
    )
    batch._binding = SimpleNamespace(
        _runtime=runtime,
        _indices=torch.tensor([10, 11, 12]),
    )
    synchronized_states: list[tuple[object, object]] = []
    created_body_ids: list[tuple[int, ...]] = []

    class _StateSync:
        def synchronize(self, states: tuple[object, object]) -> None:
            synchronized_states.append(states)

    def _create_state_sync(_model: object, body_ids: list[int]) -> _StateSync:
        created_body_ids.append(tuple(body_ids))
        return _StateSync()

    monkeypatch.setattr(
        newton_backend,
        "_create_newton_standalone_state_sync",
        _create_state_sync,
    )
    view = SceneRigidBodyView(
        SimpleNamespace(backend="newton", topology_revision=3),
        batch,
        torch.device("cpu"),
    )

    view.apply_pose(
        torch.tensor([[4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 1.0]]),
        torch.tensor([1]),
    )
    view.apply_pose(
        torch.tensor([[7.0, 8.0, 9.0, 0.0, 0.0, 0.0, 1.0]]),
        torch.tensor([2]),
    )

    assert created_body_ids == [(10, 11, 12)]
    assert synchronized_states == [
        (current_state, other_state),
        (current_state, other_state),
    ]
    assert torch.equal(
        batch.pose[1:],
        torch.tensor(
            [
                [0.0, 0.0, 0.0, 1.0, 4.0, 5.0, 6.0],
                [0.0, 0.0, 0.0, 1.0, 7.0, 8.0, 9.0],
            ]
        ),
    )


def test_newton_rigid_velocity_writes_synchronize_free_joint_state(
    monkeypatch,
) -> None:
    batch = _RigidBatch()
    current_state = object()
    other_state = object()
    runtime = SimpleNamespace(
        model=object(),
        current_state=current_state,
        other_state=other_state,
    )
    batch._binding = SimpleNamespace(
        _runtime=runtime,
        _indices=torch.tensor([10, 11, 12]),
    )
    synchronized_states: list[tuple[object, object]] = []
    created_body_ids: list[tuple[int, ...]] = []

    class _StateSync:
        def synchronize(self, states: tuple[object, object]) -> None:
            synchronized_states.append(states)

    def _create_state_sync(_model: object, body_ids: list[int]) -> _StateSync:
        created_body_ids.append(tuple(body_ids))
        return _StateSync()

    monkeypatch.setattr(
        newton_backend,
        "_create_newton_standalone_state_sync",
        _create_state_sync,
    )
    view = SceneRigidBodyView(
        SimpleNamespace(backend="newton", topology_revision=3),
        batch,
        torch.device("cpu"),
    )

    view.apply_linear_velocity(
        torch.tensor([[1.0, 2.0, 3.0]]),
        torch.tensor([1]),
    )
    view.apply_angular_velocity(
        torch.tensor([[4.0, 5.0, 6.0]]),
        torch.tensor([2]),
    )

    assert created_body_ids == [(10, 11, 12)]
    assert synchronized_states == [
        (current_state, other_state),
        (current_state, other_state),
    ]
    assert torch.equal(batch.linear_velocity[1], torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(batch.angular_velocity[2], torch.tensor([4.0, 5.0, 6.0]))


def test_articulation_partial_force_preserves_other_rows_and_dofs() -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"),
        batch,
        torch.device("cpu"),
    )

    view.apply_qf(
        torch.tensor([[50.0]]),
        env_ids=torch.tensor([1]),
        joint_ids=torch.tensor([1]),
    )

    assert torch.equal(
        batch.force,
        torch.tensor([[1.0, 2.0, 3.0], [4.0, 50.0, 6.0]]),
    )
    assert batch.selections == []
    assert batch.last_dof_ids == (0, 1, 2)


def test_articulation_joint_mapping_stays_on_the_view_device() -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"),
        batch,
        torch.device("cpu"),
    )

    columns = view._joint_columns(_NoHostTransferTensor([1]))

    assert torch.equal(columns, torch.tensor([1]))


def test_articulation_joint_write_keeps_selections_on_device(monkeypatch) -> None:
    batch = _ArticulationBatch()
    store_state = batch.apply_state

    def native_write(**fields) -> int:
        return store_state(
            **{name: value for name, value in fields.items() if value is not None}
        )

    batch._binding = SimpleNamespace(apply_state=native_write)
    # Run the published batch entry point: it normalizes rows via select(),
    # including identity selections, before forwarding to the native binding.
    monkeypatch.setattr(
        batch,
        "apply_state",
        lambda **fields: ArticulationBatch.apply_state(batch, **fields),
    )
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"),
        batch,
        torch.device("cpu"),
    )

    view.apply_qf(
        torch.tensor([[50.0]]),
        env_ids=_NoHostTransferTensor([1]),
        joint_ids=_NoHostTransferTensor([1]),
    )

    assert batch.force[1, 1] == 50.0
    assert batch.selections == []


def test_articulation_static_full_rows_bypass_native_selection(monkeypatch) -> None:
    batch = _ArticulationBatch()
    write = Mock(wraps=batch.apply_state)
    monkeypatch.setattr(batch, "apply_state", write)
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"), batch, torch.device("cpu")
    )

    view.apply_qf(torch.full((2, 3), 9.0), env_ids=[0, 1], joint_ids=None)

    assert write.call_args.kwargs["rows"] is None
    torch.testing.assert_close(batch.force, torch.full((2, 3), 9.0))


@pytest.mark.parametrize(
    ("field", "attribute", "native_field"),
    [
        ("qpos", "position", "joint_position"),
        ("target_qpos", "target_position", "joint_target_position"),
        ("qvel", "velocity", "joint_velocity"),
        ("target_qvel", "target_velocity", "joint_target_velocity"),
        ("qf", "force", "joint_force"),
    ],
)
def test_selected_joint_state_preserves_live_unselected_values(
    field: str, attribute: str, native_field: str, monkeypatch
) -> None:
    batch = _ArticulationBatch()
    current = getattr(batch, attribute)

    def fetch(out: torch.Tensor) -> int:
        out.copy_(current)
        return len(batch)

    monkeypatch.setattr(batch, f"fetch_{native_field}", fetch, raising=False)
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"), batch, torch.device("cpu")
    )
    expected = current.clone()
    for value in (50.0, 60.0):
        current[0, 0] = expected[0, 0] = value + 1.0
        view.apply_state(
            env_ids=_NoHostTransferTensor([1]),
            joint_ids=_NoHostTransferTensor([1]),
            **{field: torch.tensor([[value]])},
        )
        expected[1, 1] = value
        torch.testing.assert_close(current, expected)


def test_articulation_clear_dynamics_clears_selected_root_and_joint_motion() -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"),
        batch,
        torch.device("cpu"),
    )

    view.clear_dynamics(env_ids=torch.tensor([1]))

    assert torch.equal(batch.velocity[0], torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(batch.target_velocity[0], torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(batch.force[0], torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(batch.root_linear_velocity[0], torch.tensor([1.0, 2.0, 3.0]))
    assert torch.equal(batch.root_angular_velocity[0], torch.tensor([7.0, 8.0, 9.0]))
    assert not torch.count_nonzero(batch.velocity[1])
    assert not torch.count_nonzero(batch.target_velocity[1])
    assert not torch.count_nonzero(batch.force[1])
    assert not torch.count_nonzero(batch.root_linear_velocity[1])
    assert not torch.count_nonzero(batch.root_angular_velocity[1])
    assert torch.equal(batch.target_position[1], batch.position[1])
    assert not torch.count_nonzero(batch.solver_warmstart[1])
    assert not torch.count_nonzero(batch.external_wrench[1])
    assert batch.clear_dynamics_rows == [(1,)]


def test_newton_idempotent_root_pose_write_is_skipped() -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"),
        batch,
        torch.device("cpu"),
    )
    current_pose = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
        ]
    )

    view.apply_root_pose(current_pose, env_ids=torch.tensor([0, 1]))

    assert batch.root_pose_fetch_rows == [(0, 1)]
    assert batch.root_pose_apply_rows == []


def test_newton_root_pose_write_keeps_only_changed_rows() -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"),
        batch,
        torch.device("cpu"),
    )
    target_pose = torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        ]
    )

    view.apply_root_pose(target_pose, env_ids=torch.tensor([0, 1]))

    assert batch.root_pose_fetch_rows == [(0, 1)]
    assert batch.root_pose_apply_rows == [(1,)]
    assert torch.equal(
        batch.root_pose,
        torch.tensor(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 1.0],
            ]
        ),
    )


def test_newton_root_pose_rejects_mismatched_selection_shape() -> None:
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"),
        _ArticulationBatch(),
        torch.device("cpu"),
    )

    with pytest.raises(ValueError, match="Expected selected data shape \\(2, 7\\)"):
        view.apply_root_pose(
            torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]),
            env_ids=torch.tensor([0, 1]),
        )


def test_articulation_joint_selection_rejects_negative_indices() -> None:
    view = SceneArticulationView(
        SimpleNamespace(backend="dexsim"),
        _ArticulationBatch(),
        torch.device("cpu"),
    )

    with pytest.raises(IndexError, match="outside \\[0, 3\\)"):
        view.apply_qf(
            torch.tensor([[1.0]]),
            env_ids=torch.tensor([0]),
            joint_ids=torch.tensor([-1]),
        )


def test_scene_views_use_current_scene_batch_factories() -> None:
    scene = _Scene()
    rigid_entities = [object(), object(), object()]
    articulation_entities = [object(), object()]

    rigid_view = SceneRigidBodyView.from_entities(
        scene, rigid_entities, torch.device("cpu")
    )
    articulation_view = SceneArticulationView.from_entities(
        scene, articulation_entities, torch.device("cpu")
    )

    rigid_view.apply_friction(torch.tensor([[0.8]]), torch.tensor([1]))
    articulation_view.apply_qf(
        torch.tensor([[20.0]]),
        env_ids=torch.tensor([1]),
        joint_ids=torch.tensor([2]),
    )

    assert scene.rigid_batch_objects == rigid_entities
    assert scene.articulation_batch_objects == articulation_entities
    assert torch.equal(scene.rigid_batch.friction, torch.tensor([[0.1], [0.8], [0.3]]))
    assert torch.equal(
        scene.articulation_batch.force,
        torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 20.0]]),
    )


def test_scene_rigid_collision_filter_delegates_to_batch() -> None:
    scene = _Scene()
    view = SceneRigidBodyView.from_entities(
        scene, [object(), object(), object()], torch.device("cpu")
    )
    expected = torch.tensor(
        [[0, 1, 0, 0], [1, 1, 0, 0], [2, 1, 0, 0]], dtype=torch.int32
    )

    view.apply_collision_filter(expected, torch.tensor([0, 1, 2]))
    actual = torch.empty_like(expected)
    view.fetch_collision_filter(actual)

    assert torch.equal(actual, expected)


@pytest.mark.parametrize("env_ids", [[1], torch.tensor([1])], ids=["list", "tensor"])
def test_root_velocity_writes_preserve_unselected_rows(
    env_ids: list[int] | torch.Tensor,
) -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(SimpleNamespace(), batch, torch.device("cpu"))
    velocity = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
    view.apply_root_velocity(velocity, env_ids=env_ids)
    assert batch.selections == [(1,)]
    torch.testing.assert_close(batch.root_linear_velocity[1:2], velocity[:, :3])
    torch.testing.assert_close(batch.root_angular_velocity[1:2], velocity[:, 3:])
    torch.testing.assert_close(
        batch.root_linear_velocity[0], torch.tensor([1.0, 2.0, 3.0])
    )
    torch.testing.assert_close(
        batch.root_angular_velocity[0], torch.tensor([7.0, 8.0, 9.0])
    )


def test_root_velocity_writes_follow_reordered_selection() -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(SimpleNamespace(), batch, torch.device("cpu"))
    velocity = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    view.apply_root_velocity(velocity, env_ids=[1, 0])
    assert batch.selections == [(1, 0)]
    torch.testing.assert_close(batch.root_linear_velocity[[1, 0]], velocity[:, :3])
    torch.testing.assert_close(batch.root_angular_velocity[[1, 0]], velocity[:, 3:])


def test_empty_root_velocity_selection_leaves_velocities_unchanged() -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(SimpleNamespace(), batch, torch.device("cpu"))
    linear_before = batch.root_linear_velocity.clone()
    angular_before = batch.root_angular_velocity.clone()
    view.apply_root_velocity(torch.empty((0, 6)), env_ids=[])
    assert batch.selections == []
    torch.testing.assert_close(batch.root_linear_velocity, linear_before)
    torch.testing.assert_close(batch.root_angular_velocity, angular_before)


@pytest.mark.parametrize(
    "component, failure",
    [("linear", "status"), ("angular", "status"), ("angular", "exception")],
)
def test_failed_root_velocity_write_restores_previous_values(
    monkeypatch: pytest.MonkeyPatch,
    component: str,
    failure: str,
) -> None:
    env_ids = [1]
    batch = _ArticulationBatch()
    view = SceneArticulationView(SimpleNamespace(), batch, torch.device("cpu"))
    # A previous successful write must not leave a stale rollback snapshot.
    view.apply_root_velocity(torch.full((2, 6), 2.0), env_ids=[0, 1])
    linear_before = batch.root_linear_velocity.clone()
    angular_before = batch.root_angular_velocity.clone()
    method = f"apply_root_{component}_velocity"
    original = getattr(_SelectedArticulationBatch, method)
    error = RuntimeError("injected root velocity write failure")
    calls = 0

    def fail_once(selected: _SelectedArticulationBatch, values: torch.Tensor) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            target = getattr(selected.owner, f"root_{component}_velocity")
            target[selected.rows[0]] = values[0]
            if failure == "status":
                return -7
            raise error
        return original(selected, values)

    monkeypatch.setattr(_SelectedArticulationBatch, method, fail_once)
    requested = torch.arange(len(env_ids) * 6, dtype=torch.float32).reshape(-1, 6)
    with pytest.raises(RuntimeError) as caught:
        view.apply_root_velocity(requested, env_ids=env_ids)
    if failure == "exception":
        assert caught.value is error
    else:
        assert method in str(caught.value) and "status -7" in str(caught.value)
    torch.testing.assert_close(batch.root_linear_velocity, linear_before)
    torch.testing.assert_close(batch.root_angular_velocity, angular_before)

    view.apply_root_velocity(requested, env_ids=env_ids)
    torch.testing.assert_close(batch.root_linear_velocity[env_ids], requested[:, :3])
    torch.testing.assert_close(batch.root_angular_velocity[env_ids], requested[:, 3:])


def test_root_velocity_snapshot_failure_does_not_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(SimpleNamespace(), batch, torch.device("cpu"))
    linear_before = batch.root_linear_velocity.clone()
    angular_before = batch.root_angular_velocity.clone()
    monkeypatch.setattr(
        _SelectedArticulationBatch,
        "fetch_root_angular_velocity",
        lambda self, out: -8,
    )
    with pytest.raises(RuntimeError, match="status -8"):
        view.apply_root_velocity(torch.zeros(1, 6), env_ids=[1])
    torch.testing.assert_close(batch.root_linear_velocity, linear_before)
    torch.testing.assert_close(batch.root_angular_velocity, angular_before)


def test_root_velocity_rollback_failure_attempts_both_components(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(SimpleNamespace(), batch, torch.device("cpu"))
    original_error = RuntimeError("injected angular write failure")
    calls = {"linear": 0, "angular": 0}

    def writer(component: str):
        original = getattr(
            _SelectedArticulationBatch, f"apply_root_{component}_velocity"
        )

        def apply(selected: _SelectedArticulationBatch, values: torch.Tensor) -> int:
            calls[component] += 1
            if calls[component] == 2 and component == "linear":
                return -9
            result = original(selected, values)
            if calls[component] == 1 and component == "angular":
                raise original_error
            return result

        return apply

    for component in calls:
        monkeypatch.setattr(
            _SelectedArticulationBatch,
            f"apply_root_{component}_velocity",
            writer(component),
        )
    with pytest.raises(RuntimeError, match="rollback") as caught:
        view.apply_root_velocity(torch.zeros(1, 6), env_ids=[1])
    assert caught.value.__cause__ is original_error
    assert "apply_root_linear_velocity" in str(caught.value)
    assert "status -9" in str(caught.value)
    assert calls == {"linear": 2, "angular": 2}


@pytest.mark.parametrize("shape", [(2, 6), (1, 5), (1, 7)])
def test_root_velocity_view_rejects_shape_before_writing(
    shape: tuple[int, int],
) -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(SimpleNamespace(), batch, torch.device("cpu"))
    linear_before = batch.root_linear_velocity.clone()
    angular_before = batch.root_angular_velocity.clone()
    with pytest.raises(ValueError, match="Expected selected data shape"):
        view.apply_root_velocity(torch.zeros(shape), env_ids=[1])
    assert batch.selections == []
    torch.testing.assert_close(batch.root_linear_velocity, linear_before)
    torch.testing.assert_close(batch.root_angular_velocity, angular_before)


@pytest.mark.parametrize(
    ("method", "batch_method", "width"),
    [
        ("apply_link_mass", "apply_link_mass", None),
        ("apply_link_inertia", "apply_link_inertia_diagonal", 3),
        ("apply_link_com_pose", "apply_link_com_local_pose", 7),
    ],
)
def test_selected_link_property_writes_preserve_layout_and_errors(
    method: str,
    batch_method: str,
    width: int | None,
) -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(_Scene("newton"), batch, torch.device("cpu"))
    selected = Mock()
    call = Mock(return_value=1)
    setattr(batch if width == 7 else selected, batch_method, call)
    batch.select = Mock(return_value=selected)
    values = torch.arange(width or 1, dtype=torch.float32).reshape(
        (1, 1) if width is None else (1, 1, width)
    )
    getattr(view, method)(values, [1], [0])
    if width == 7:
        batch.select.assert_not_called()
        torch.testing.assert_close(call.call_args.kwargs["rows"], torch.tensor([1]))
    else:
        torch.testing.assert_close(batch.select.call_args.args[0], torch.tensor([1]))
    expected = _batch_pose(values) if width == 7 else values
    torch.testing.assert_close(call.call_args.args[0], expected)
    assert call.call_args.kwargs["link_ids"] == [0]
    call.return_value = -1
    with pytest.raises(RuntimeError, match=batch_method):
        getattr(view, method)(values, [1], [0])
    batch.select.reset_mock()
    getattr(view, method)(values[:0], [], [0])
    batch.select.assert_not_called()


@pytest.mark.parametrize(
    "method", ["apply_link_mass", "apply_link_inertia", "apply_link_com_pose"]
)
def test_empty_link_property_selection_is_noop(method: str) -> None:
    batch = _ArticulationBatch()
    view = SceneArticulationView(_Scene("newton"), batch, torch.device("cpu"))
    batch.select = Mock()
    width = {
        "apply_link_mass": (),
        "apply_link_inertia": (3,),
        "apply_link_com_pose": (7,),
    }[method]
    getattr(view, method)(torch.empty((1, 0) + width), [1], [])
    batch.select.assert_not_called()


def test_spawn_static_friction_uses_live_batch_and_selected_rows(monkeypatch):
    from embodichain.lab.sim.objects import rigid_object as rigid_module
    from embodichain.lab.sim.objects.rigid_object import RigidObject

    values = torch.tensor([[0.3], [0.6], [0.9]])

    class View:
        def apply_friction(self, data, ids):
            values[ids.long()] = data

        def fetch_friction(self, out, ids):
            out.copy_(values[ids.long()])

    factory = Mock(return_value=View())
    monkeypatch.setattr(SceneRigidBodyView, "from_entities", factory)
    rigid = RigidObject.__new__(RigidObject)
    rigid._spawn_result = SimpleNamespace(backend="newton")
    rigid._entities = [object(), object(), object()]
    rigid._data = None
    rigid.device = torch.device("cpu")
    rigid._all_indices = [0, 1, 2]
    rigid.set_friction(torch.tensor([1.2, 0.4]), env_ids=[2, 0])
    torch.testing.assert_close(rigid.get_friction(), torch.tensor([0.4, 0.6, 1.2]))
    first = rigid.get_friction([0])
    rigid.set_friction(torch.tensor([0.7]), env_ids=[0])
    torch.testing.assert_close(first, torch.tensor([0.4]))
    assert factory.call_count == 1

    # Rebinding a facade after a topology rebuild replaces its native batch.
    from embodichain.lab.sim.common import BatchEntity

    class RebuiltScene:
        world = SimpleNamespace(get_renderer_type=lambda: Renderer.HYBRID)
        backend = "newton"

    monkeypatch.setattr(rigid_module, "Scene", RebuiltScene)
    monkeypatch.setattr(BatchEntity, "__init__", lambda *args, **kwargs: None)
    rigid.cfg = SimpleNamespace(body_type="static")
    rigid._declared_num_instances = 3
    rigid._apply_spawn_visual_uv = Mock()
    rigid._initialize_existing_visual_material = Mock()
    rigid._apply_initial_state = Mock()
    rebuilt = RebuiltScene()
    rigid._initialize_spawn_bound(rebuilt)
    rigid.get_friction([0])
    assert factory.call_count == 2
    assert factory.call_args.args[0] is rebuilt


def test_scoped_link_reads_use_arena_local_rows_and_own_the_result() -> None:
    import numpy as np
    from scipy.spatial.transform import Rotation
    from embodichain.lab.sim.objects.articulation import Articulation
    from embodichain.lab.sim.objects.backends._numeric_observations import (
        numeric_observation_scope,
    )

    roots = {}
    handles = []
    expected = []
    for row in range(2):
        root = np.eye(4, dtype=np.float32)
        root[:3, :3] = Rotation.from_euler("z", 0.7 * row).as_matrix()
        root[0, 3] = 2.0 * row
        local = np.eye(4, dtype=np.float32)
        local[:3, :3] = Rotation.from_euler("x", 0.2 + row).as_matrix()
        local[1, 3] = 1.0 + row
        roots[str(row)] = Mock()
        roots[str(row)].get_root_node.return_value.get_world_pose.return_value = root
        handles.append(
            SimpleNamespace(
                arena_name=str(row), get_link_pose=Mock(return_value=root @ local)
            )
        )
        expected.append(torch.from_numpy(local))
    scene = SimpleNamespace(get_arena=roots.__getitem__, topology_revision=0)
    data = SimpleNamespace(
        articulation_view=SimpleNamespace(batch=object(), scene=scene)
    )
    robot = SimpleNamespace(
        body_data=data, _data=data, _entities=handles, link_names=["base"]
    )
    sim = SimpleNamespace(
        physics_backend="default",
        device=torch.device("cpu"),
        physics_step_index=0,
        get_rigid_object_uid_list=lambda: [],
    )
    with numeric_observation_scope(sim, robot):
        rows = [1, 0, 1]
        poses = Articulation.get_link_pose(robot, "base", env_ids=rows, to_matrix=True)
        torch.testing.assert_close(poses, torch.stack([expected[i] for i in rows]))
        poses.zero_()
        observed = Articulation.get_link_pose(
            robot, "base", env_ids=torch.tensor([1]), to_matrix=True
        )
        torch.testing.assert_close(observed[0], expected[1])
        handles[1].get_link_pose.assert_called_once_with("base")
        sim.physics_step_index += 1
        handles[0].get_link_pose.return_value = np.eye(4, dtype=np.float32)
        observed = Articulation.get_link_pose(
            robot, "base", env_ids=[0], to_matrix=True
        )
        torch.testing.assert_close(observed[0], torch.eye(4))


def test_numeric_boundary_owns_samples_and_invalidates_writes_and_revisions() -> None:
    from contextvars import copy_context
    from embodichain.lab.sim.objects.backends._numeric_observations import (
        numeric_observation_scope,
        shared_pose,
    )
    from embodichain.lab.sim.objects.backends.scene import _checked_batch_call

    class Batch:
        def __init__(self):
            self.value = torch.ones(2, 3)
            self.reads = 0

        def fetch_joint_position(self, out):
            self.reads += 1
            out.copy_(self.value)
            return 2

        def apply_joint_position(self, value):
            self.value.copy_(value)
            return 2

        def apply_failed(self):
            self.value.fill_(9)
            raise RuntimeError("partial native write")

    batch = Batch()
    sim = SimpleNamespace(
        physics_backend="default",
        device=torch.device("cpu"),
        physics_step_index=0,
        _spawn_scene=SimpleNamespace(topology_revision=0),
        get_rigid_object_uid_list=lambda: (),
    )
    robot = SimpleNamespace(
        _data=SimpleNamespace(
            articulation_view=SimpleNamespace(batch=batch, scene=sim._spawn_scene)
        )
    )

    def read():
        out = torch.empty(2, 3)
        assert _checked_batch_call(batch, "fetch_joint_position", out) == 2
        return out

    with numeric_observation_scope(sim, robot):
        escaped = copy_context()
        first = read()
        first.fill_(77)
        torch.testing.assert_close(copy_context().run(read), torch.ones(2, 3))
        assert batch.reads == 1
        derived_calls = []

        def derive():
            derived_calls.append(True)
            return batch.value @ torch.eye(3) + 10

        derived = shared_pose(batch, True, derive)
        derived.fill_(88)
        torch.testing.assert_close(
            shared_pose(batch, True, derive), torch.full((2, 3), 11.0)
        )
        assert len(derived_calls) == 1
        torch.testing.assert_close(
            shared_pose(batch, False, lambda: batch.value.clone()), torch.ones(2, 3)
        )
        _checked_batch_call(batch, "apply_joint_position", torch.full((2, 3), 2.0))
        torch.testing.assert_close(read(), torch.full((2, 3), 2.0))
        assert batch.reads == 2
        torch.testing.assert_close(
            shared_pose(batch, True, derive), torch.full((2, 3), 12.0)
        )
        assert len(derived_calls) == 2
        with torch.autocast("cpu", dtype=torch.bfloat16):
            torch.testing.assert_close(
                shared_pose(batch, True, derive),
                torch.full((2, 3), 12.0, dtype=torch.bfloat16),
            )
        assert len(derived_calls) == 3
        sim.physics_step_index += 1
        batch.value.fill_(3)
        assert read()[0, 0] == 3 and batch.reads == 3
        sim._spawn_scene.topology_revision += 1
        batch.value.fill_(4)
        assert read()[0, 0] == 4 and batch.reads == 4
        with pytest.raises(RuntimeError, match="partial native"):
            _checked_batch_call(batch, "apply_failed")
        assert read()[0, 0] == 9 and batch.reads == 5
        with numeric_observation_scope(sim, robot):
            _checked_batch_call(batch, "apply_joint_position", torch.full((2, 3), 6.0))
            assert read()[0, 0] == 6
        assert read()[0, 0] == 6 and batch.reads == 7
    # Same physics tick, new boundary: reset/prepare writes are never reused.
    batch.value.fill_(8)
    with numeric_observation_scope(sim, robot):
        assert read()[0, 0] == 8 and batch.reads == 8
    batch.value.fill_(10)
    assert escaped.run(read)[0, 0] == 10 and batch.reads == 9
    batch.value.fill_(11)
    assert escaped.run(read)[0, 0] == 11 and batch.reads == 10


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_scene_root_pose_reads_preserve_stream_order_and_public_layout():
    view = SceneArticulationView.__new__(SceneArticulationView)
    view.device = torch.device("cuda:0")
    view._root_pose_scratch = None
    view._root_pose_stream = None
    view.scene = SimpleNamespace(backend="newton")
    native = torch.arange(14, device=view.device, dtype=torch.float32).reshape(2, 7)
    buffers = []

    def fetch(output):
        buffers.append(output)
        output.copy_(native)
        return len(native)

    view.batch = SimpleNamespace(fetch_root_pose=fetch)
    a, b = torch.cuda.Stream(), torch.cuda.Stream()
    first, second = torch.empty_like(native), torch.empty_like(native)
    a.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(a):
        view.fetch_root_pose(first)
        view.fetch_root_pose(second)
        torch.testing.assert_close(
            first, torch.cat((native[:, 4:], native[:, :4]), dim=1)
        )
    b.wait_stream(a)
    with torch.inference_mode(), torch.cuda.stream(b):
        native.add_(17.0)
        view.fetch_root_pose(second)
        torch.testing.assert_close(
            second, torch.cat((native[:, 4:], native[:, :4]), dim=1)
        )
    b.synchronize()
    assert buffers[0] is buffers[1] and buffers[1] is not buffers[2]


def test_scene_articulation_full_permutation_apply_skips_fetch_and_preserves_inference_safety():
    batch = _ArticulationBatch()
    fetches = 0

    def counted_fetch(out):
        nonlocal fetches
        fetches += 1
        out.copy_(batch.target_position)
        return len(batch)

    batch.fetch_joint_target_position = counted_fetch
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"), batch, torch.device("cpu")
    )
    values = torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])

    # Inside inference_mode with full host permutation (2, 0, 1): skips fetch, writes exact inverse map.
    with torch.inference_mode():
        view.apply_state(None, (2, 0, 1), target_qpos=values)
    assert fetches == 0
    torch.testing.assert_close(
        batch.target_position, torch.tensor([[20.0, 30.0, 10.0], [50.0, 60.0, 40.0]])
    )

    # Exiting inference_mode must still allow in-place reuse of the cached scratch buffer.
    values2 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    view.apply_state(None, (2, 0, 1), target_qpos=values2)
    assert fetches == 0
    torch.testing.assert_close(
        batch.target_position, torch.tensor([[2.0, 3.0, 1.0], [5.0, 6.0, 4.0]])
    )

    # Partial selection still fetches existing DOFs and updates only selected columns.
    view.apply_state(
        None, torch.tensor([1]), target_qpos=torch.tensor([[99.0], [88.0]])
    )
    assert fetches == 1
    torch.testing.assert_close(
        batch.target_position, torch.tensor([[2.0, 99.0, 1.0], [5.0, 88.0, 4.0]])
    )


def test_scene_articulation_accepts_gradient_bearing_joint_commands():
    batch = _ArticulationBatch()
    view = SceneArticulationView(
        SimpleNamespace(backend="newton"), batch, torch.device("cpu")
    )
    values = torch.arange(6.0).reshape(2, 3).requires_grad_()
    expected = torch.tensor([[1.0, 2.0, 0.0], [4.0, 5.0, 3.0]])

    view.apply_qf(values, None, (2, 0, 1))
    torch.testing.assert_close(batch.force, expected)
    view.apply_qf(values[:, :1], None, torch.tensor([0]))
    view.apply_qf(values.detach() + 10.0, None, (2, 0, 1))
    torch.testing.assert_close(batch.force, expected + 10.0)


def test_scene_articulation_newton_clear_dynamics_uses_inference_mode_under_no_grad():
    observed: list[bool] = []
    batch = _ArticulationBatch()

    def record_apply_state(**kwargs):
        observed.append(torch.is_inference_mode_enabled())
        return len(batch)

    batch.apply_state = record_apply_state
    newton_view = SceneArticulationView(
        SimpleNamespace(backend="newton"), batch, torch.device("cpu")
    )
    default_view = SceneArticulationView(
        SimpleNamespace(backend="default"), batch, torch.device("cpu")
    )
    qpos = torch.zeros(2, 3)

    with torch.no_grad():
        newton_view.apply_state(None, None, qpos=qpos, clear_dynamics=True)
        newton_view.apply_state(None, None, qpos=qpos, clear_dynamics=False)
        default_view.apply_state(None, None, qpos=qpos, clear_dynamics=True)

    newton_view.apply_state(
        None, None, qpos=qpos.clone().requires_grad_(), clear_dynamics=True
    )

    assert observed == [True, False, False, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_full_joint_writes_from_two_cuda_streams_reach_the_producer_in_order():
    device = torch.device("cuda:0")
    batch = _ArticulationBatch()
    view = SceneArticulationView(SimpleNamespace(backend="newton"), batch, device)
    a, b, producer = (torch.cuda.Stream(device=device) for _ in range(3))
    first = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    second = first + 10
    snapshots = [torch.empty_like(first) for _ in range(2)]
    commands = iter(snapshots)

    batch.apply_state = lambda **kwargs: len(batch)
    with torch.inference_mode(), torch.cuda.stream(a):
        a.wait_stream(torch.cuda.default_stream(device))
        view.apply_qf(first, None, (2, 0, 1))
    a.synchronize()

    def apply_state(*, joint_force, **kwargs):
        caller = torch.cuda.current_stream(device)
        producer.wait_stream(caller)
        with torch.cuda.stream(producer):
            next(commands).copy_(joint_force)
        caller.wait_stream(producer)
        return len(batch)

    batch.apply_state = apply_state
    torch.cuda.current_stream(device).synchronize()
    with torch.cuda.stream(producer):
        # Leave both independent caller streams time to populate their inputs.
        torch.cuda._sleep(300_000_000)
    with torch.inference_mode(), torch.cuda.stream(a):
        view.apply_qf(first, None, (2, 0, 1))
    with torch.inference_mode(), torch.cuda.stream(b):
        view.apply_qf(second, None, (2, 0, 1))
    producer.synchronize()
    torch.testing.assert_close(snapshots[0], first[:, [1, 2, 0]])
    torch.testing.assert_close(snapshots[1], second[:, [1, 2, 0]])
