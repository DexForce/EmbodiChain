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

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from embodichain.lab.sim.cfg import (
    ArticulationRootPropertiesCfg,
    GaussianSplatCfg,
    RigidObjectCfg,
    VisualElementCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.objects import (
    Articulation,
    DeformableObject,
    FluidObject,
    RigidObject,
    RigidObjectGroup,
    Robot,
)
from embodichain.lab.sim.spawn.scene import SpawnScene
from dexsim.spawn import (
    MaterialDesc,
    MeshObjectDesc,
    ObjectDesc,
    SceneBuilder,
    SceneDesc,
)

pytestmark = pytest.mark.no_sim


def test_material_resolution_rejects_conflicting_explicit_definitions():
    scene = object.__new__(SpawnScene)
    original = MaterialDesc(name="shared", roughness=0.2)
    scene.builder = SimpleNamespace(materials={"shared": original})
    scene._usd_texture_files = SimpleNamespace(resolve=lambda materials: materials)

    assert scene._resolve_materials({"shared": original}) == {"shared": original}
    with pytest.raises(ValueError, match="Conflicting visual material"):
        scene._resolve_materials({"shared": MaterialDesc(name="shared", roughness=0.9)})

    assert scene.builder.materials["shared"] is original


def test_no_render_preserves_authored_alpha_recipe_without_native_alpha_write():
    scene = object.__new__(SpawnScene)
    scene.builder = SimpleNamespace(materials={})
    scene._usd_texture_files = SimpleNamespace(resolve=lambda materials: materials)
    scene._material_resources = SimpleNamespace(renderer="no-render")
    original = MaterialDesc(
        name="glass", alpha_mode="BLEND", base_color_map="authored.png"
    )

    native = scene._resolve_materials({"glass": original})

    assert native["glass"].alpha_mode is None
    assert native["glass"].base_color_map is None
    assert original.alpha_mode == "BLEND"
    assert original.base_color_map == "authored.png"
    scene.builder.materials.update(native)
    assert scene._material_definition("glass") is original
    with pytest.raises(ValueError, match="Conflicting visual material"):
        scene._resolve_materials(
            {"glass": MaterialDesc(name="glass", alpha_mode="MASK")}
        )


def _make_scene(handles: dict[str, object]) -> SpawnScene:
    scene = object.__new__(SpawnScene)
    scene._num_envs = 1
    scene.builder = SimpleNamespace(
        is_finalized=True,
        result=SimpleNamespace(handles=handles),
    )
    scene._assets = {}
    return scene


@pytest.mark.parametrize("backend", ["newton", "dexsim"])
def test_invalid_prepared_variants_fail_before_declaration(backend: str) -> None:
    scene = _make_scene({})
    scene.builder.backend = backend
    scene.builder.add_object = MagicMock()
    descriptor = SimpleNamespace(
        name="variant", per_env=True, env_variants={1: object()}
    )
    expected_error = ValueError if backend == "newton" else NotImplementedError
    with pytest.raises(expected_error):
        scene.declare("rigid_object", "variant", descriptor)
    scene.builder.add_object.assert_not_called()
    assert "variant" not in scene


def _material_assignment_scene(kind: str):
    originals = [MagicMock(name=f"original_{i}") for i in range(2)]
    stale = MagicMock(name="stale_descriptor_material")
    for i, material in enumerate([*originals, stale]):
        material.get_name.return_value = str(i)
        material.get_template.return_value.get_name.return_value = "template"
    current = list(originals)
    body = MagicMock(name="render_body")
    body.get_mesh_count.return_value = len(current)
    body.get_material.side_effect = lambda mesh_id: current[mesh_id]
    body.set_material.side_effect = lambda mesh_id, material: current.__setitem__(
        mesh_id, material
    )
    entity = SimpleNamespace(get_render_body=lambda *args: body)
    scene = _make_scene({"asset": entity})
    facade = SimpleNamespace(
        is_spawn_bound=True,
        is_declared=False,
        link_names=["link"],
        attach_spawn_handles=lambda handles: None,
    )
    scene.track(
        kind, "asset", SimpleNamespace(name="asset", per_env=False), facade=facade
    )
    result = scene.builder.result
    result.needs_rebuild = True
    scene.builder.has_pending_changes = True

    def rebuild(builder):
        current[:] = [stale] * len(current)
        builder.has_pending_changes = False
        result.needs_rebuild = False
        return result

    result.rebuild = rebuild
    return scene, body, current, originals


@pytest.mark.parametrize(
    "kind", ["rigid_object", "articulation", "soft_object", "cloth_object"]
)
def test_rebuild_preserves_current_per_segment_materials_over_stale_descriptors(kind):
    scene, _, current, originals = _material_assignment_scene(kind)

    scene.commit()
    assert (
        current != originals
    )  # Model the native rebuild consuming stale descriptions.
    scene.bind()

    assert current == originals
    assert scene._pending_material_assignments is None


def test_material_replay_retries_after_partial_native_failure():
    scene, body, current, originals = _material_assignment_scene("rigid_object")
    scene.commit()
    body.set_material.side_effect = RuntimeError("native assignment failed")

    with pytest.raises(RuntimeError, match="native assignment failed"):
        scene.bind()

    assert scene._pending_material_assignments is not None
    body.set_material.side_effect = lambda mesh_id, material: current.__setitem__(
        mesh_id, material
    )
    scene.bind()
    assert current == originals
    assert scene._pending_material_assignments is None


def test_removing_failed_replay_discards_materials_before_same_uid_replacement():
    scene, body, _, _ = _material_assignment_scene("rigid_object")
    scene.commit()
    body.set_material.side_effect = RuntimeError("native assignment failed")
    with pytest.raises(RuntimeError, match="native assignment failed"):
        scene.bind()

    scene.builder.remove_object = lambda name: scene._assets[name].descriptor
    scene.remove("asset")
    replacement_material = MagicMock(name="replacement_material")
    replacement_body = MagicMock()
    replacement_body.get_mesh_count.return_value = (
        1  # Different topology from the removed object.
    )
    replacement_body.get_material.return_value = replacement_material
    scene.builder.result.handles["asset"] = SimpleNamespace(
        get_render_body=lambda: replacement_body
    )
    facade = _RetryableFacade()
    scene.track(
        "rigid_object",
        "asset",
        SimpleNamespace(name="asset", per_env=False),
        facade=facade,
    )

    scene.bind()

    assert facade.bind_attempts == 1
    replacement_body.set_material.assert_not_called()
    assert scene._pending_material_assignments is None


class _RetryableFacade:
    def __init__(self, *, fail_first: bool = False) -> None:
        self._entities: list[object] = []
        self.is_declared = True
        self.declared_num_instances: int | None = None
        self.fail_first = fail_first
        self.bind_attempts = 0

    def _initialize_spawn_declaration(self, num_instances: int) -> None:
        self.declared_num_instances = num_instances

    def attach_spawn_handles(self, entities: tuple[object, ...]) -> None:
        self._entities = list(entities)

    def bind_spawn(self, _result: object) -> None:
        self.bind_attempts += 1
        if self.fail_first and self.bind_attempts == 1:
            raise RuntimeError("bind failed")
        self.is_declared = False


class _RuntimeConfigFacade(_RetryableFacade):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events

    def attach_spawn_handles(self, entities: tuple[object, ...]) -> None:
        self.events.append("attach")
        super().attach_spawn_handles(entities)

    def _prepare_spawn_runtime_config(self, _result: object) -> None:
        self.events.append("runtime_config")


def test_bind_retries_only_incomplete_declarations() -> None:
    first_handle = object()
    second_handle = object()
    scene = _make_scene({"first": first_handle, "second": second_handle})
    first = _RetryableFacade()
    second = _RetryableFacade(fail_first=True)

    scene.track(
        "rigid_object",
        "first",
        SimpleNamespace(name="first", per_env=False),
        facade=first,
    )
    scene.track(
        "rigid_object",
        "second",
        SimpleNamespace(name="second", per_env=False),
        facade=second,
    )

    with pytest.raises(RuntimeError, match="bind failed"):
        scene.bind()
    scene.bind()
    scene.bind()

    assert first._entities == [first_handle]
    assert second._entities == [second_handle]
    assert first.declared_num_instances == 1
    assert second.declared_num_instances == 1
    assert first.bind_attempts == 1
    assert second.bind_attempts == 2


@pytest.mark.parametrize("per_env,instances", [(True, 3), (False, 1)])
def test_declare_initializes_facade_with_spawn_instance_count(
    per_env, instances
) -> None:
    scene = object.__new__(SpawnScene)
    scene._num_envs = 3
    scene.builder = SimpleNamespace(
        is_finalized=False,
        result=None,
        add_object=lambda descriptor: descriptor,
    )
    scene._assets = {}
    facade = _RetryableFacade()

    scene.declare(
        "rigid_object",
        "cube",
        SimpleNamespace(name="cube", per_env=per_env),
        facade=facade,
    )

    assert facade.declared_num_instances == instances


@pytest.mark.parametrize("failure", ["duplicate", "partial_add"])
def test_visual_owner_add_failure_preserves_existing_companion(failure):
    companion = MeshObjectDesc(name="room__visual_0_mesh")
    builder = object.__new__(SceneBuilder)
    builder.world = SimpleNamespace()
    builder.backend = "dexsim"
    builder.scene_desc = SceneDesc(mesh_objects=[companion])
    builder._finalized = False
    builder._pending_changes = {}
    builder.result = None
    builder._adapter = SimpleNamespace(
        backend="dexsim",
        add=MagicMock(side_effect=RuntimeError("partial native add")),
        remove=MagicMock(),
    )
    scene = object.__new__(SpawnScene)
    scene.builder = builder
    scene._assets = {"room": SimpleNamespace()}
    scene._material_resources = SimpleNamespace(renderer="fast-rt")
    uid = companion.name if failure == "duplicate" else "new_owner"
    facade = SimpleNamespace(
        uid=uid, num_instances=1, cfg=VisualObjectCfg(uid=uid, visuals=[])
    )
    error = ValueError if failure == "duplicate" else RuntimeError
    message = "already" if failure == "duplicate" else "partial native add"

    with pytest.raises(error, match=message):
        scene.declare("visual_object", uid, ObjectDesc(name=uid), facade=facade)

    assert len(builder.mesh_objects) == 1
    assert builder.mesh_objects[0] is companion
    assert set(scene._assets) == {"room"}
    assert getattr(facade, "_visual_binding", None) is None


def test_deferred_gaussian_reserves_name_until_visual_owner_removal(tmp_path) -> None:
    path = tmp_path / "surface.ply"
    path.touch()
    desc = SceneDesc()
    builder = SimpleNamespace(
        backend="newton",
        is_finalized=False,
        result=SimpleNamespace(handles={}),
        replicate_plan=SimpleNamespace(env_names=lambda: ("arena_0",)),
        scene_desc=desc,
        mesh_objects=desc.mesh_objects,
        add_object=desc.add_mesh_object,
        remove_object=lambda name: desc.mesh_objects.pop(),
    )
    spawn = object.__new__(SpawnScene)
    spawn.builder = builder
    spawn._assets = {}
    spawn._reserved_visual_names = set()
    spawn._material_resources = SimpleNamespace(renderer="fast-rt")
    facade = SimpleNamespace(
        uid="scan",
        num_instances=1,
        cfg=VisualObjectCfg(
            uid="scan",
            visuals=[
                VisualElementCfg(
                    id="surface",
                    representation=GaussianSplatCfg(file_path=str(path)),
                )
            ],
        ),
    )
    name = "scan__visual_0_surface"
    camera_path = f"arena_0/{name}"
    camera = object()
    builder.result.handles[camera_path] = camera
    with pytest.raises(ValueError, match=camera_path):
        spawn.declare("visual_object", "scan", ObjectDesc(name="scan"), facade=facade)
    assert builder.result.handles == {camera_path: camera}
    assert not builder.mesh_objects and "scan" not in spawn
    builder.result.handles.clear()

    spawn.declare("visual_object", "scan", ObjectDesc(name="scan"), facade=facade)
    with pytest.raises(ValueError, match="already declared"):
        spawn.declare("rigid_object", name, ObjectDesc(name=name))
    assert [desc.name for desc in builder.mesh_objects] == ["scan"]
    spawn.remove("scan")
    spawn.declare("rigid_object", name, ObjectDesc(name=name))
    assert name in spawn


def test_rigid_object_receives_instance_count_only_when_declared() -> None:
    scene = object.__new__(SpawnScene)
    scene._num_envs = 3
    scene.builder = SimpleNamespace(
        is_finalized=False,
        result=None,
        add_object=lambda descriptor: descriptor,
    )
    scene._assets = {}
    facade = RigidObject(RigidObjectCfg(uid="cube"))

    with pytest.raises(RuntimeError, match="registered through SpawnScene"):
        _ = facade.num_instances

    scene.declare(
        "rigid_object",
        "cube",
        SimpleNamespace(name="cube", per_env=True),
        facade=facade,
    )

    assert facade.num_instances == 3
    assert facade._all_indices == [0, 1, 2]


@pytest.mark.parametrize(
    "facade_type",
    [RigidObject, Articulation, Robot, RigidObjectGroup, DeformableObject, FluidObject],
)
def test_object_constructors_hide_spawn_lifecycle_parameters(
    facade_type: type[object],
) -> None:
    parameters = inspect.signature(facade_type.__init__).parameters

    assert "declared_num_instances" not in parameters
    assert "spawn_result" not in parameters
    assert "positions" not in parameters
    assert "pose" not in parameters
    assert "on_write" not in parameters


def test_runtime_config_attaches_articulation_before_preparing_it() -> None:
    scene = _make_scene({})
    events: list[str] = []
    facade = _RuntimeConfigFacade(events)
    scene.track(
        "articulation",
        "robot",
        SimpleNamespace(name="robot", per_env=False),
        facade=facade,
    )
    handle = object()
    scene.builder.result.handles["robot"] = handle

    scene.prepare_runtime_config(scene.builder.result)

    assert facade._entities == [handle]
    assert events == ["attach", "runtime_config"]


def test_default_root_properties_prepare_once_per_topology_revision() -> None:
    native_articulation = MagicMock()
    articulation = object.__new__(Articulation)
    articulation.cfg = SimpleNamespace(
        root_props=ArticulationRootPropertiesCfg(
            min_position_iters=32,
            min_velocity_iters=8,
        )
    )
    articulation._entities = [SimpleNamespace(_physics_binding=native_articulation)]
    articulation._prepared_default_root_topology_revision = -1
    result = SimpleNamespace(backend="dexsim", topology_revision=3)

    articulation._prepare_spawn_runtime_config(result)
    articulation._prepare_spawn_runtime_config(result)

    native_articulation.set_solver_iteration_counts.assert_called_once_with(
        min_position_iters=32,
        min_velocity_iters=8,
    )

    result.topology_revision = 4
    articulation._prepare_spawn_runtime_config(result)
    assert native_articulation.set_solver_iteration_counts.call_count == 2


def test_newton_skips_default_root_runtime_properties() -> None:
    native_articulation = MagicMock()
    articulation = object.__new__(Articulation)
    articulation.cfg = SimpleNamespace(
        root_props=ArticulationRootPropertiesCfg(
            min_position_iters=32,
            min_velocity_iters=8,
        )
    )
    articulation._entities = [SimpleNamespace(_physics_binding=native_articulation)]
    articulation._prepared_default_root_topology_revision = -1

    articulation._prepare_spawn_runtime_config(
        SimpleNamespace(backend="newton", topology_revision=3)
    )

    native_articulation.set_solver_iteration_counts.assert_not_called()


def test_commit_resolves_and_configures_before_finalize(monkeypatch) -> None:
    events: list[str] = []
    descriptor = SimpleNamespace(name="robot", per_env=True, links=[])
    result = object()
    builder = SimpleNamespace(
        backend="newton",
        is_finalized=False,
        result=None,
        replicate_plan=SimpleNamespace(env_names=lambda: ["arena_0"]),
        add_articulation=lambda value: value,
    )

    def resolve_source(_builder: object, value: object) -> None:
        events.append("resolve")
        value.links = [SimpleNamespace(name="base")]

    def finalize() -> object:
        events.append("finalize")
        builder.is_finalized = True
        builder.result = result
        return result

    builder.finalize = finalize
    monkeypatch.setattr(
        "embodichain.lab.sim.spawn.source.resolve_articulation_source",
        resolve_source,
    )
    scene = object.__new__(SpawnScene)
    scene.builder = builder
    scene._assets = {}

    def configure(value: object) -> None:
        assert value.links[0].name == "base"
        events.append("configure")

    scene.declare(
        "articulation",
        "robot",
        descriptor,
        configure_source=configure,
    )

    assert scene.commit() is result
    assert events == ["resolve", "configure", "finalize"]


@pytest.mark.parametrize("is_finalized", [False, True])
def test_materialized_articulation_is_configured_before_backend_add(
    is_finalized: bool,
) -> None:
    events: list[str] = []
    descriptor = SimpleNamespace(name="robot", per_env=True, links=[])
    result = SimpleNamespace(handles={})
    builder = SimpleNamespace(
        is_finalized=is_finalized,
        result=result,
        replicate_plan=SimpleNamespace(env_names=lambda: ["arena_0"]),
    )

    def resolve_source(value: object) -> None:
        events.append("resolve")
        value.links = [SimpleNamespace(name="base")]

    def configure(value: object) -> None:
        assert value.links[0].name == "base"
        events.append("configure")

    def add_articulation(value: object) -> object:
        assert value.links[0].name == "base"
        events.append("add")
        return value

    builder.resolve_articulation_source = resolve_source
    builder.add_articulation = add_articulation
    scene = object.__new__(SpawnScene)
    scene.builder = builder
    scene._assets = {}

    scene.declare(
        "articulation",
        "robot",
        descriptor,
        configure_source=configure,
    )

    assert events == ["resolve", "configure", "add"]


@pytest.mark.parametrize("is_finalized", [False, True])
def test_default_eager_articulation_is_configured_after_native_add(
    is_finalized: bool,
) -> None:
    events: list[str] = []
    descriptor = SimpleNamespace(name="robot", per_env=True, links=[])
    result = SimpleNamespace(backend="dexsim", handles={})
    builder = SimpleNamespace(
        backend="dexsim",
        is_finalized=is_finalized,
        result=result,
        replicate_plan=SimpleNamespace(env_names=lambda: ["arena_0"]),
    )

    def configure(value: object) -> None:
        assert value.links[0].name == "base"
        events.append("configure")

    def add_articulation(value: object) -> object:
        events.append("add")
        value.links = [SimpleNamespace(name="base")]
        result.handles["arena_0/robot"] = SimpleNamespace(
            articulation_desc=value,
            apply_dexsim_properties=lambda source: events.append("apply"),
        )
        return value

    builder.add_articulation = add_articulation
    scene = object.__new__(SpawnScene)
    scene.builder = builder
    scene._assets = {}

    scene.declare(
        "articulation",
        "robot",
        descriptor,
        configure_source=configure,
    )

    assert events == ["add", "configure", "apply"]


def test_source_configuration_retries_failure_then_runs_only_once() -> None:
    events: list[str] = []
    descriptor = SimpleNamespace(name="robot", per_env=True, links=[])
    builder = SimpleNamespace(
        is_finalized=False,
        result=None,
        replicate_plan=SimpleNamespace(env_names=lambda: ["arena_0"]),
        add_articulation=lambda value: value,
    )

    def resolve_sources() -> None:
        events.append("resolve")
        descriptor.links = [SimpleNamespace(name="base")]

    attempts = 0

    def configure(_value: object) -> None:
        nonlocal attempts
        attempts += 1
        events.append("configure")
        if attempts == 1:
            raise RuntimeError("configuration failed")

    builder.resolve_sources = resolve_sources
    scene = object.__new__(SpawnScene)
    scene.builder = builder
    scene._assets = {}

    scene.declare(
        "articulation",
        "robot",
        descriptor,
        configure_source=configure,
    )

    with pytest.raises(RuntimeError, match="configuration failed"):
        scene.resolve_sources()
    scene.resolve_sources()
    scene.resolve_sources()

    assert attempts == 2
    assert events == [
        "resolve",
        "configure",
        "resolve",
        "configure",
        "resolve",
    ]


class _RetryableArticulation(Articulation):
    bind_attempts = 0
    reset_attempts = 0

    def __init__(
        self,
        cfg: object,
        device: object = "cpu",
    ) -> None:
        self.cfg = cfg
        self.uid = cfg.uid
        self.device = device
        self._entities: list[object] = []
        self._spawn_result = None
        self._world = None
        self._declared_num_instances: int | None = None
        self._data = SimpleNamespace(is_newton_backend=False)

    def _initialize_spawn_declaration(self, num_instances: int) -> None:
        self._declared_num_instances = num_instances

    def _initialize_spawn_bound(self, result: object) -> None:
        self._spawn_result = result
        self._world = object()

    def attach_spawn_handles(self, entities: list[object]) -> None:
        self._entities = list(entities)

    def _apply_spawn_config(self) -> None:
        type(self).bind_attempts += 1
        if type(self).bind_attempts == 1:
            raise RuntimeError("configuration failed")

    def reset(self, env_ids: object | None = None) -> None:
        del env_ids
        type(self).reset_attempts += 1


def test_articulation_binding_is_atomic_and_retryable() -> None:
    _RetryableArticulation.bind_attempts = 0
    _RetryableArticulation.reset_attempts = 0
    facade = _RetryableArticulation(
        SimpleNamespace(uid="robot"),
    )
    facade._initialize_spawn_declaration(1)
    result = object()
    handles = [object()]
    facade.attach_spawn_handles(handles)

    with pytest.raises(RuntimeError, match="configuration failed"):
        facade.bind_spawn(result)

    assert facade.is_declared
    assert _RetryableArticulation.reset_attempts == 0
    facade.bind_spawn(result)
    assert facade.is_spawn_bound
    assert facade._entities == handles
    assert _RetryableArticulation.reset_attempts == 1


@pytest.mark.parametrize("is_newton", [False, True])
def test_articulation_binding_does_not_clear_partial_newton_world(
    is_newton: bool,
) -> None:
    facade = _RetryableArticulation(SimpleNamespace(uid="robot"))
    facade._initialize_spawn_declaration(1)
    facade._data = SimpleNamespace(is_newton_backend=is_newton)
    facade._apply_spawn_config = lambda: None
    facade.reset = MagicMock()

    facade.bind_spawn(object())

    if is_newton:
        facade.reset.assert_called_once_with(clear_dynamics=False)
    else:
        facade.reset.assert_called_once_with()


def test_replacement_declaration_does_not_attach_uncommitted_old_handle() -> None:
    old_handle, new_handle = object(), object()
    scene = _make_scene({"box": old_handle})
    scene.builder.backend = "newton"
    scene.builder.has_pending_changes = True
    scene.builder.add_object = lambda desc: desc
    facade = _RetryableFacade()

    scene.declare(
        "rigid_object", "box", SimpleNamespace(name="box", per_env=False), facade=facade
    )

    assert not facade._entities
    scene.builder.result.handles["box"] = new_handle
    scene.builder.has_pending_changes = False
    scene.bind()
    assert facade._entities == [new_handle]


def test_no_render_retains_visual_declaration_without_native_transform_binding():
    scene = _make_scene({})
    scene._material_resources = SimpleNamespace(renderer="no-render")
    facade = MagicMock()
    facade.is_declared = True
    scene.builder.add_object = MagicMock()
    scene.declare(
        "visual_object", "visual", SimpleNamespace(name="visual"), facade=facade
    )

    scene.bind()

    facade.bind_spawn.assert_not_called()
    facade.attach_spawn_handles.assert_not_called()
    scene.builder.add_object.assert_not_called()
    assert "visual" in scene._assets
    scene.remove("visual")
    assert "visual" not in scene._assets


def test_no_render_excludes_visual_materials_during_native_spawn() -> None:
    scene = object.__new__(SpawnScene)
    material = MaterialDesc(name="textured", base_color_map="texture.png")
    observed_materials = []

    def add_object(descriptor):
        observed_materials.append(dict(scene.builder.materials))
        return descriptor

    def finalize():
        observed_materials.append(dict(scene.builder.materials))
        return SimpleNamespace(handles={})

    scene.builder = SimpleNamespace(
        materials={"texture": material},
        is_finalized=False,
        result=None,
        backend="dexsim",
        add_object=add_object,
        finalize=finalize,
    )
    scene._num_envs = 1
    scene._assets = {}
    scene._material_resources = SimpleNamespace(renderer="no-render")
    scene._resource_material_definitions = {}

    scene.declare("rigid_object", "box", SimpleNamespace(name="box", per_env=False))
    scene.commit()

    assert observed_materials == [{}, {}]
    assert scene.builder.materials == {"texture": material}
