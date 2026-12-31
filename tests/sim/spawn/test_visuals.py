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

from types import SimpleNamespace
from unittest.mock import MagicMock
import json
import numpy as np
import pytest
import torch

from embodichain.lab.sim.cfg import (
    GaussianSplatCfg,
    GaussianRenderCfg,
    VisualElementCfg,
    VisualObjectCfg,
    RigidObjectCfg,
    ArticulationCfg,
    RobotCfg,
)
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.sim.spawn._visuals import _VisualBinding
from embodichain.lab.sim.spawn.descriptors import (
    visual_desc_from_cfg,
    rigid_desc_from_cfg,
)
from embodichain.lab.sim.cfg.visuals import _visual_elements
from embodichain.lab.sim.sim_manager import SimulationManager

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize("wrapper", ["rigid", "group", "environment"])
def test_integer_variant_keys_survive_nested_serialization(wrapper):
    from embodichain.lab.sim.cfg import RigidObjectGroupCfg
    from embodichain.lab.gym.envs import EmbodiedEnvCfg

    cfg = RigidObjectCfg(
        uid="piece",
        shape=CubeCfg(),
        env_variants={
            1: RigidObjectCfg(shape=CubeCfg(size=(0.2, 0.3, 0.4))),
        },
    )
    if wrapper == "group":
        group = RigidObjectGroupCfg(uid="group", rigid_objects={"piece": cfg})
        restored = RigidObjectGroupCfg.from_dict(group.to_dict()).rigid_objects["piece"]
    elif wrapper == "environment":
        data = EmbodiedEnvCfg(rigid_object=[cfg]).to_dict()
        restored = RigidObjectCfg.from_dict(data["rigid_object"][0])
    else:
        restored = RigidObjectCfg.from_dict(cfg.to_dict())
    assert list(restored.env_variants) == [1]
    np.testing.assert_allclose(restored.env_variants[1].shape.size, [0.2, 0.3, 0.4])


@pytest.mark.parametrize("group", [False, True])
@pytest.mark.parametrize("canonical", [False, True])
def test_projective_uv_skips_replacement_rows(group, canonical):
    from embodichain.lab.sim.cfg import RigidObjectGroupCfg
    from embodichain.lab.sim.objects import RigidObject, RigidObjectGroup
    from embodichain.lab.sim.shapes import MeshCfg

    mesh = MeshCfg(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        triangles=[[0, 1, 2]],
        compute_uv=True,
        project_direction=[0, 0, 1],
    )
    cfg = RigidObjectCfg(
        shape=CubeCfg() if canonical else mesh,
        visuals=[VisualElementCfg(representation=mesh)] if canonical else None,
        env_variants={1: RigidObjectCfg(shape=CubeCfg())},
    )
    bodies = [MagicMock(), MagicMock(), MagicMock()]
    entities = [
        SimpleNamespace(get_render_body=lambda body=body: body) for body in bodies
    ]
    if group:
        owner = SimpleNamespace(
            cfg=RigidObjectGroupCfg(rigid_objects={"piece": cfg}),
            _entities=[[entity] for entity in entities],
        )
        RigidObjectGroup._apply_spawn_visual_uv(owner)
    else:
        RigidObject._apply_spawn_visual_uv(SimpleNamespace(cfg=cfg, _entities=entities))
    bodies[1].set_projective_uv.assert_not_called()
    for index in (0, 2):
        bodies[index].set_projective_uv.assert_called_once()
        np.testing.assert_allclose(
            bodies[index].set_projective_uv.call_args.args[0], [0, 0, 1]
        )


def test_legacy_visual_mesh_preserves_existing_relative_path(tmp_path, monkeypatch):
    from embodichain.lab.sim.shapes import MeshCfg

    path = tmp_path / "appearance.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    monkeypatch.chdir(tmp_path)
    with pytest.warns(DeprecationWarning, match="visuals"):
        cfg = RigidObjectCfg(
            uid="piece", shape=CubeCfg(), visual_shape=MeshCfg(fpath="appearance.obj")
        )
    descriptor, _ = rigid_desc_from_cfg(cfg)
    assert descriptor.renders[0].file_path == str(path)
    assert cfg.visuals[0].representation.fpath == "appearance.obj"


@pytest.mark.parametrize("path_kind", ["bare", "nested", "parent", "absolute"])
def test_legacy_visual_descriptors_preserve_deferred_file_paths(
    tmp_path, monkeypatch, path_kind
):
    from embodichain.data import constants
    from embodichain.lab.sim.shapes import MeshCfg

    paths = {
        "bare": "cup.glb",
        "nested": "./future/cup.obj",
        "parent": "../cup.ply",
        "absolute": str(tmp_path / "missing.obj"),
    }
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        constants, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(tmp_path / "data")
    )
    path = paths[path_kind]
    with pytest.warns(DeprecationWarning, match="visuals"):
        cfg = RigidObjectCfg(
            uid="deferred", shape=CubeCfg(), visual_shape=MeshCfg(fpath=path)
        )
    descriptor, _ = rigid_desc_from_cfg(cfg)
    assert descriptor.renders[0].file_path == path
    assert cfg.visuals[0].representation.fpath == path


def test_visual_catalog_reference_still_uses_registered_asset_resolution(
    tmp_path, monkeypatch
):
    from embodichain.data import constants, dataset
    from embodichain.lab.sim.cfg.visuals import _resolve_visual_path

    class Asset:
        extract_dir = str(tmp_path / "downloaded")

    monkeypatch.setattr(
        constants, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(tmp_path / "data")
    )
    monkeypatch.setattr(
        dataset, "get_data_class", lambda name: Asset if name == "KnownMeshes" else None
    )
    assert _resolve_visual_path("KnownMeshes/cup.glb") == str(
        tmp_path / "downloaded" / "cup.glb"
    )


def test_deferred_visual_resolution_does_not_hide_known_catalog_failures(monkeypatch):
    from embodichain.lab.sim.cfg.visuals import _resolve_visual_path
    from embodichain.data import _asset_registry

    def fail(path):
        raise AttributeError("registered catalog failure")

    monkeypatch.setattr("embodichain.data.get_data_path", fail)
    monkeypatch.setattr(_asset_registry, "_asset_specs", lambda: {"KnownMeshes": {}})
    with pytest.raises(AttributeError, match="registered catalog failure"):
        _resolve_visual_path("KnownMeshes/cup.glb")


@pytest.mark.parametrize("proxy", [False, True])
def test_semantic_queries_without_file_companions_never_read_empty_render_geometry(
    proxy,
):
    from embodichain.lab.sim.objects import RigidObject
    from embodichain.lab.sim.shapes import MeshCfg

    cfg = RigidObjectCfg(
        uid="renderless",
        shape=CubeCfg(size=(0.2, 0.3, 0.4)),
        visuals=[
            VisualElementCfg(id="file", representation=MeshCfg(fpath="deferred.obj")),
            VisualElementCfg(id="box", representation=CubeCfg()),
        ],
        semantic_shape=CubeCfg(size=(0.7, 0.8, 0.9)) if proxy else None,
    )
    owner = object.__new__(RigidObject)
    owner.cfg, owner.device, owner._entities = (
        cfg,
        torch.device("cpu"),
        [object(), object()],
    )
    owner.get_body_scale = lambda ids: torch.tensor(
        [[1.0] * 3 if i == 0 else [2.0] * 3 for i in ids]
    )
    owner.get_vertices = MagicMock(
        side_effect=AssertionError("empty native render read")
    )
    owner.get_triangles = MagicMock(
        side_effect=AssertionError("empty native render read")
    )
    vertices, faces = owner.get_semantic_mesh([1, 0])
    expected = torch.tensor([0.7, 0.8, 0.9] if proxy else [0.2, 0.3, 0.4])
    torch.testing.assert_close(
        vertices.amax(1) - vertices.amin(1), torch.stack([expected * 2, expected])
    )
    assert faces.shape[0] == 2 and faces.shape[1] > 0
    owner.get_vertices.assert_not_called()
    owner.get_triangles.assert_not_called()


@pytest.mark.parametrize(
    "layout", ["files", "file_array", "file_primitive", "compound"]
)
def test_file_visual_batches_use_supported_singleton_imports(
    tmp_path, monkeypatch, layout
):
    from dexsim.spawn.adapters import common
    from embodichain.lab.sim.shapes import (
        MeshCfg,
        MeshCollisionCfg,
        CompoundShapeCfg,
        ShapePartCfg,
    )

    paths = []
    for index in range(2):
        path = tmp_path / f"part_{index}.obj"
        path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
        paths.append(path)
    visuals = [
        VisualElementCfg(id=f"part_{i}", representation=MeshCfg(fpath=str(p)))
        for i, p in enumerate(paths)
    ]
    if layout == "file_array":
        visuals[1].representation = MeshCfg(
            vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], triangles=[[0, 1, 2]]
        )
    elif layout == "file_primitive":
        visuals[1].representation = CubeCfg()
    elif layout == "compound":
        visuals = [
            VisualElementCfg(
                representation=CompoundShapeCfg(
                    parts=[
                        ShapePartCfg(
                            shape=MeshCfg(
                                fpath=str(path),
                                collision=MeshCollisionCfg(approximation="convex_hull"),
                            ),
                            position=(0.25, 0, 0) if index == 0 else (0, 0, 0.25),
                        )
                        for index, path in enumerate(paths)
                    ]
                ),
                local_pose=np.array(
                    [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]],
                    dtype=np.float32,
                ),
                scale=2,
            )
        ]
    cfg = RigidObjectCfg(uid="batch", shape=CubeCfg(), visuals=visuals)
    descriptor, _ = rigid_desc_from_cfg(cfg, newton_solver_type="mujoco_warp")
    assert descriptor.renders == []
    assert len(descriptor.collisions) == 1
    assert descriptor.collisions[0].render_source_index is None
    spawn = SimpleNamespace(
        builder=SimpleNamespace(materials={}),
        _resolve_materials=lambda values: values,
        _bind_resource_materials=lambda descriptor: None,
    )
    owner = SimpleNamespace(
        cfg=cfg, uid="batch", num_instances=1, device=torch.device("cpu")
    )
    binding = _VisualBinding(owner, spawn)
    if layout == "compound":
        np.testing.assert_allclose(
            binding.elements[0].descriptor.renders[0].local_transform[:3, 3],
            [1, 2.5, 3],
        )
        np.testing.assert_allclose(
            binding.elements[1].descriptor.renders[0].local_transform[:3, 3],
            [1, 2, 3.5],
        )
    arena = MagicMock()
    arena.create_actor.return_value.get_render_body.return_value.add_mesh.return_value = (
        0
    )
    arena.load_actor.return_value.get_render_body.return_value.get_mesh_count.return_value = (
        0
    )
    monkeypatch.setattr(common, "_attach_then_name", lambda *args, **kwargs: None)
    monkeypatch.setattr(common, "refresh_render_body_materials", lambda *args: None)
    for element in binding.elements:
        assert len(element.descriptor.renders) == 1
        common.create_render_actor(arena, element.descriptor, {})
    expected_files = paths[:1] if layout in {"file_array", "file_primitive"} else paths
    assert [call.args[0] for call in arena.load_actor.call_args_list] == [
        str(p) for p in expected_files
    ]
    assert arena.create_actor.called is (len(expected_files) == 1)


def test_file_visual_variant_batch_fails_before_unsupported_materialization(tmp_path):
    from embodichain.lab.sim.shapes import MeshCfg

    cfg = RigidObjectCfg(
        uid="batch",
        shape=CubeCfg(),
        visuals=[
            VisualElementCfg(
                id=f"part_{i}", representation=MeshCfg(fpath=str(tmp_path / f"{i}.obj"))
            )
            for i in range(2)
        ],
        env_variants={1: RigidObjectCfg(shape=CubeCfg())},
    )
    with pytest.raises(NotImplementedError, match="file appearance with env_variants"):
        rigid_desc_from_cfg(cfg, newton_solver_type="mujoco_warp")


@pytest.mark.parametrize(
    "alias", ["visual_shape", "visual_parts", "nested_visual_shape"]
)
def test_legacy_rigid_appearance_normalizes_and_rejects_competing_inputs(alias):
    from embodichain.lab.sim.shapes import CompoundShapeCfg, ShapePartCfg

    def config(*, canonical=False):
        kwargs = {"uid": "legacy", "shape": CubeCfg()}
        if canonical:
            kwargs["visuals"] = []
        if alias == "visual_shape":
            kwargs["visual_shape"] = CubeCfg(size=(2, 3, 4))
        elif alias == "nested_visual_shape":
            kwargs["visual_shape"] = CompoundShapeCfg(
                parts=[ShapePartCfg(shape=CubeCfg())],
                visual_parts=[
                    ShapePartCfg(shape=CubeCfg(size=(2, 3, 4)), position=(1, 2, 3))
                ],
            )
        else:
            kwargs["shape"] = CompoundShapeCfg(
                parts=[ShapePartCfg(shape=CubeCfg())],
                visual_parts=[
                    ShapePartCfg(shape=CubeCfg(size=(2, 3, 4)), position=(1, 2, 3))
                ],
            )
        return RigidObjectCfg(**kwargs)

    with pytest.warns(DeprecationWarning, match="visuals"):
        cfg = config()
    assert cfg.visual_shape is None
    assert getattr(cfg.shape, "visual_parts", None) is None
    assert len(cfg.visuals) == 1
    restored = RigidObjectCfg.from_dict(cfg.to_dict())
    assert restored.visual_shape is None
    assert restored.visuals[0].id == cfg.visuals[0].id
    assert (
        restored.visuals[0].representation.to_dict()
        == cfg.visuals[0].representation.to_dict()
    )
    np.testing.assert_array_equal(
        restored.visuals[0].local_pose, cfg.visuals[0].local_pose
    )
    desc, _ = rigid_desc_from_cfg(restored, newton_solver_type="dexuni")
    assert desc.renders[0].size == (2, 3, 4)
    assert desc.collisions[0].size == (1, 1, 1)
    with pytest.raises(ValueError, match="one appearance input"):
        config(canonical=True)


def test_canonical_rigid_mesh_visuals_preserve_transform_and_semantic_surface():
    from embodichain.lab.sim.objects import RigidObject

    pose = np.eye(4, dtype=np.float32)
    pose[:3, 3] = [1, 2, 3]
    cfg = RigidObjectCfg(
        uid="canonical",
        shape=CubeCfg(size=(0.1, 0.2, 0.3)),
        visuals=[
            VisualElementCfg(
                id="outer",
                representation=CubeCfg(size=(2, 3, 4)),
                local_pose=pose,
                scale=2,
            )
        ],
    )
    desc, _ = rigid_desc_from_cfg(cfg, newton_solver_type="dexuni")
    np.testing.assert_allclose(desc.renders[0].local_transform[:3, :3], np.eye(3) * 2)
    np.testing.assert_allclose(desc.renders[0].local_transform[:3, 3], [1, 2, 3])
    assert desc.collisions[0].render_source_index is None
    owner = SimpleNamespace(
        cfg=cfg,
        device=torch.device("cpu"),
        num_instances=2,
        get_body_scale=lambda ids: torch.ones((len(ids), 3)),
    )
    vertices, _ = RigidObject.get_semantic_mesh(owner, [0, 1])
    torch.testing.assert_close(
        vertices.amax(1) - vertices.amin(1),
        torch.tensor([[0.1, 0.2, 0.3]]).repeat(2, 1),
    )


@pytest.mark.parametrize("compound", [False, True])
def test_canonical_visual_paths_resolve_data_root_without_mutating_cfg(
    tmp_path, monkeypatch, compound
):
    from embodichain.data import constants
    from embodichain.lab.sim.shapes import (
        MeshCfg,
        MeshCollisionCfg,
        CompoundShapeCfg,
        ShapePartCfg,
    )

    path = tmp_path / "asset_bank" / "appearance.obj"
    path.parent.mkdir()
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    monkeypatch.setattr(constants, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(tmp_path))
    mesh = MeshCfg(
        fpath="asset_bank/appearance.obj",
        collision=MeshCollisionCfg(approximation="convex_hull"),
    )
    representation = (
        CompoundShapeCfg(parts=[ShapePartCfg(shape=mesh)]) if compound else mesh
    )
    cfg = RigidObjectCfg(
        uid="asset",
        shape=CubeCfg(),
        visuals=[VisualElementCfg(representation=representation)],
    )
    descriptor, _ = rigid_desc_from_cfg(cfg, newton_solver_type="dexuni")
    assert descriptor.renders[0].file_path == str(path)
    source = cfg.visuals[0].representation
    assert (
        source.parts[0].shape if compound else source
    ).fpath == "asset_bank/appearance.obj"


@pytest.mark.parametrize(
    "unsupported",
    [
        "semantic_shape",
        "source",
        "Gaussian visuals",
        "source_pose_mode",
        "asset_physics_mode",
    ],
)
def test_rigid_variants_reject_fields_without_per_environment_runtime_support(
    unsupported,
):
    from embodichain.lab.sim.cfg import UsdSourceCfg

    variant = RigidObjectCfg(shape=CubeCfg())
    if unsupported == "semantic_shape":
        variant.semantic_shape = CubeCfg()
    elif unsupported == "source":
        variant.source = UsdSourceCfg(file_path="asset.usda")
    elif unsupported == "Gaussian visuals":
        variant.visuals = [
            VisualElementCfg(representation=GaussianSplatCfg(file_path="scan.ply"))
        ]
    elif unsupported == "source_pose_mode":
        variant.source_pose_mode = "preserve"
    else:
        variant.asset_physics_mode = "overlay"
    with pytest.raises(ValueError, match=unsupported):
        RigidObjectCfg(shape=CubeCfg(), env_variants={1: variant})


def test_rigid_variant_semantics_follow_physical_shape_and_shared_proxy():
    from embodichain.lab.sim.objects import RigidObject

    cfg = RigidObjectCfg(
        uid="variants",
        shape=CubeCfg(size=(0.1, 0.1, 0.1)),
        env_variants={
            1: RigidObjectCfg(
                shape=CubeCfg(size=(0.8, 0.8, 0.8)),
                visuals=[VisualElementCfg(representation=CubeCfg(size=(2, 2, 2)))],
            )
        },
    )
    owner = object.__new__(RigidObject)
    owner.cfg, owner.device, owner._entities = (
        cfg,
        torch.device("cpu"),
        [object(), object()],
    )
    owner.get_body_scale = lambda ids: torch.ones((len(ids), 3))
    vertices, _ = owner.get_semantic_mesh([1, 0])
    torch.testing.assert_close(
        vertices[:, :, 0].amax(1) - vertices[:, :, 0].amin(1), torch.tensor([0.8, 0.1])
    )
    cfg.semantic_shape = CubeCfg(size=(0.3, 0.3, 0.3))
    vertices, _ = owner.get_semantic_mesh([1, 0])
    torch.testing.assert_close(
        vertices[:, :, 0].amax(1) - vertices[:, :, 0].amin(1), torch.tensor([0.3, 0.3])
    )
    with pytest.raises(KeyError, match="Unknown env_variants"):
        RigidObjectCfg.from_dict({"env_variants": {"1": {"unknown_appearance": []}}})


def _semantic_selection_owner(mode):
    from embodichain.lab.sim.objects import RigidObject

    owner = object.__new__(RigidObject)
    owner.device = torch.device("cpu")
    owner._entities = [object(), object()]
    owner.cfg = RigidObjectCfg(
        uid="selected",
        shape=CubeCfg(size=(0.1, 0.1, 0.1)),
        visuals=[VisualElementCfg(representation=CubeCfg())],
        env_variants={1: RigidObjectCfg(shape=CubeCfg(size=(0.8, 0.8, 0.8)))},
    )
    owner.get_body_scale = MagicMock(side_effect=lambda ids: torch.ones((len(ids), 3)))
    vertices = torch.tensor(
        [[[-0.05, 0, 0], [0.05, 0, 0]], [[-0.4, 0, 0], [0.4, 0, 0]]]
    )
    faces = torch.empty((2, 0, 3), dtype=torch.int32)
    owner.get_vertices = MagicMock(
        side_effect=lambda ids, **kwargs: vertices[ids].clone()
    )
    owner.get_triangles = MagicMock(side_effect=lambda ids: faces[ids].clone())
    if mode == "proxy":
        owner.cfg.semantic_shape = CubeCfg(size=(0.1, 0.1, 0.1))
    elif mode == "companion":
        binding = object.__new__(_VisualBinding)
        binding.owner, binding.semantic = owner, (vertices, faces)
        owner._visual_binding = binding
    elif mode == "native":
        owner.cfg.visuals = owner.cfg.env_variants = None
    return owner


@pytest.mark.parametrize("mode", ["descriptor", "proxy", "companion", "native"])
@pytest.mark.parametrize(
    "ids,error",
    [
        ([-1], IndexError),
        ([True], IndexError),
        ([1.9], IndexError),
        ([2], IndexError),
        ([0, 0], ValueError),
        (torch.tensor([1.0]), IndexError),
    ],
)
def test_semantic_selection_rejects_invalid_ids_before_geometry_reads(
    mode, ids, error, monkeypatch
):
    import embodichain.lab.sim.spawn._visuals as visual_module

    owner = _semantic_selection_owner(mode)
    decode = MagicMock(
        side_effect=AssertionError("invalid selection must precede decoding")
    )
    monkeypatch.setattr(visual_module, "_semantic_mesh_arrays", decode)
    with pytest.raises(error):
        owner.get_semantic_mesh(ids)
    decode.assert_not_called()
    owner.get_body_scale.assert_not_called()
    owner.get_vertices.assert_not_called()
    owner.get_triangles.assert_not_called()


@pytest.mark.parametrize("mode", ["descriptor", "proxy", "companion", "native"])
@pytest.mark.parametrize(
    "ids", [None, [1, 0], np.array([1, 0], dtype=np.int64), torch.tensor([1, 0]), []]
)
def test_semantic_selection_preserves_valid_order_and_empty_batches(mode, ids):
    owner = _semantic_selection_owner(mode)
    vertices, faces = owner.get_semantic_mesh(ids)
    expected_ids = [0, 1] if ids is None else [int(index) for index in ids]
    assert vertices.shape[0] == faces.shape[0] == len(expected_ids)
    if not expected_ids:
        assert vertices.shape == faces.shape == (0, 0, 3)
        assert vertices.dtype == torch.float32 and faces.dtype == torch.int32
        owner.get_body_scale.assert_not_called()
        owner.get_vertices.assert_not_called()
        owner.get_triangles.assert_not_called()
    if expected_ids:
        widths = [0.1, 0.1] if mode == "proxy" else [0.1, 0.8]
        torch.testing.assert_close(
            vertices[:, :, 0].amax(1) - vertices[:, :, 0].amin(1),
            torch.tensor([widths[index] for index in expected_ids]),
        )


@pytest.mark.parametrize("mode", ["descriptor", "proxy", "companion", "native"])
def test_empty_semantic_selection_does_not_require_geometry_handles(mode):
    owner = _semantic_selection_owner(mode)
    # Use the real geometry/scale methods with deliberately non-render handles.
    # Any helper access would fail instead of supplying mock-only empty shapes.
    for name in ("get_body_scale", "get_vertices", "get_triangles"):
        del owner.__dict__[name]
    vertices, faces = owner.get_semantic_mesh([])
    assert vertices.shape == faces.shape == (0, 0, 3)
    assert vertices.dtype == torch.float32 and faces.dtype == torch.int32


@pytest.mark.parametrize("parent_explicit", [False, True])
def test_variant_visual_visibility_and_reset_use_selected_effective_configs(
    parent_explicit,
):
    from embodichain.lab.sim.objects import RigidObject

    element = VisualElementCfg(representation=CubeCfg())
    owner = object.__new__(RigidObject)
    owner.cfg = RigidObjectCfg(
        uid="visibility",
        shape=CubeCfg(),
        visuals=[element] if parent_explicit else None,
        env_variants={
            1: RigidObjectCfg(shape=CubeCfg(), visuals=[element]),
            2: RigidObjectCfg(shape=CubeCfg()),
        },
    )
    owner.device = torch.device("cpu")
    owner._all_indices = [0, 1, 2]
    owner._spawn_result = object()
    owner._data = None
    visible = [True, True, True]
    owner._entities = [
        SimpleNamespace(
            set_visible=lambda value, index=index: visible.__setitem__(index, value)
        )
        for index in range(3)
    ]
    owner.restore_visual_material = MagicMock()
    owner._restore_default_physical_properties = MagicMock()
    owner.clear_dynamics = MagicMock()
    owner.set_local_pose = MagicMock()

    owner.set_visible(False)
    owner.set_visual_visibility(True, env_ids=torch.tensor([1]))
    assert visible == [False, True, False]
    owner.set_visual_visibility(False, env_ids=[1])
    with pytest.raises(ValueError, match="Explicit visuals"):
        owner.set_visual_visibility(True, env_ids=[1, 2])
    assert visible == [False, False, False]
    owner.set_visual_visibility(True, env_ids=[])
    assert visible == [False, False, False]
    owner.reset(env_ids=torch.tensor([2, 1]))
    assert visible == [False, True, False]
    owner.reset(env_ids=[])
    assert visible == [False, True, False]


@pytest.mark.parametrize("slot", ["shape", "visuals", "compound"])
def test_variants_reject_post_load_uv_at_each_geometry_owner(slot):
    from embodichain.lab.sim.shapes import (
        MeshCfg,
        CompoundShapeCfg,
        ShapePartCfg,
        MeshCollisionCfg,
    )

    mesh = MeshCfg(
        fpath="surface.obj",
        compute_uv=True,
        collision=MeshCollisionCfg(approximation="convex_hull"),
    )
    variant = RigidObjectCfg(shape=CubeCfg())
    if slot == "shape":
        variant.shape = mesh
    elif slot == "visuals":
        variant.visuals = [VisualElementCfg(representation=mesh)]
    else:
        variant.shape = CompoundShapeCfg(parts=[ShapePartCfg(shape=mesh)])
    with pytest.raises(ValueError, match="compute_uv"):
        RigidObjectCfg(shape=CubeCfg(), env_variants={0: variant})


def test_variant_shape_can_be_assembled_before_final_validation():
    from embodichain.lab.sim.shapes import CompoundShapeCfg, ShapePartCfg

    variant = RigidObjectCfg(shape=CompoundShapeCfg())
    cfg = RigidObjectCfg(uid="deferred", shape=CubeCfg(), env_variants={0: variant})
    cfg.env_variants[0].shape.parts = [
        ShapePartCfg(shape=CubeCfg(size=(0.2, 0.3, 0.4)))
    ]
    cfg.validate()
    descriptor, _ = rigid_desc_from_cfg(cfg, newton_solver_type="dexuni")
    assert descriptor.env_variants[0].collisions[0].size == (0.2, 0.3, 0.4)


@pytest.mark.parametrize("file_backed", [False, True])
def test_compound_semantic_mesh_preserves_every_part_transform_and_face_offset(
    tmp_path, file_backed
):
    from embodichain.lab.sim.objects import RigidObject
    from embodichain.lab.sim.shapes import CompoundShapeCfg, ShapePartCfg, MeshCfg

    from embodichain.lab.sim.shapes import MeshCollisionCfg

    mesh_vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    mesh_faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
    if file_backed:
        pytest.importorskip("trimesh")
        path = tmp_path / "tetrahedron.obj"
        path.write_text(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
            "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
        )
        mesh = MeshCfg(
            fpath=str(path), collision=MeshCollisionCfg(approximation="convex_hull")
        )
    else:
        mesh = MeshCfg(
            vertices=mesh_vertices,
            triangles=mesh_faces,
            collision=MeshCollisionCfg(approximation="convex_hull"),
        )
    # Cyclic rotation maps (x, y, z) to (z, x, y).
    shape = CompoundShapeCfg(
        parts=[
            ShapePartCfg(
                shape=CubeCfg(size=(2, 4, 6)),
                position=(1, 2, 3),
                quaternion=(0.5, 0.5, 0.5, 0.5),
            ),
            ShapePartCfg(
                shape=mesh, position=(10, 20, 30), quaternion=(0.5, 0.5, 0.5, 0.5)
            ),
        ],
    )
    owner = SimpleNamespace(
        cfg=RigidObjectCfg(semantic_shape=shape),
        num_instances=2,
        device=torch.device("cpu"),
        get_body_scale=lambda ids: torch.tensor([[2, 3, 4]], dtype=torch.float32),
    )

    vertices, faces = RigidObject.get_semantic_mesh(owner, [1])

    assert vertices.shape[1] > 4
    torch.testing.assert_close(
        vertices[0, :-4].amin(dim=0), torch.tensor([-4, 3, 4], dtype=torch.float32)
    )
    torch.testing.assert_close(
        vertices[0, :-4].amax(dim=0), torch.tensor([8, 9, 20], dtype=torch.float32)
    )
    torch.testing.assert_close(
        vertices[0, -4:],
        torch.tensor(
            [[20, 60, 120], [20, 63, 120], [20, 60, 124], [22, 60, 120]],
            dtype=torch.float32,
        ),
    )
    expected_faces = torch.tensor(mesh_faces, dtype=torch.int32) + vertices.shape[1] - 4
    assert torch.equal(faces[0, -4:], expected_faces)
    assert faces.min() >= 0 and faces.max() < vertices.shape[1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"file_path": "scene.usdz"},
        {"file_path": "scene.gsq", "lod_path": "scene.dgslod"},
        {"file_path": "scene.ply", "lod_enabled": True},
        {"file_path": "scene.ply", "lod_detail_scale": float("nan")},
        {"file_path": "scene.ply", "type": "mesh"},
    ],
)
def test_gaussian_resource_rejects_unsupported_contracts(kwargs):
    with pytest.raises(ValueError):
        GaussianSplatCfg(**kwargs)


def test_visual_config_roundtrip_and_explicit_empty_replacement():
    data = {
        "uid": "room",
        "visuals": [
            {
                "id": "scan",
                "representation": {"type": "gaussian_splat", "file_path": "room.ply"},
            }
        ],
    }
    cfg = VisualObjectCfg.from_dict(data)
    assert isinstance(cfg.visuals[0].representation, GaussianSplatCfg)
    desc, _ = visual_desc_from_cfg(cfg)
    assert desc.physics is None and desc.collisions == [] and desc.renders == []
    assert VisualObjectCfg.from_dict({"uid": "empty", "visuals": []}).visuals == []
    assert VisualObjectCfg(uid="legacy", shape=CubeCfg()).visuals is None
    link = ArticulationCfg.from_dict({"link_visuals": {"tool": data["visuals"]}})
    assert isinstance(link.link_visuals["tool"][0], VisualElementCfg)


@pytest.mark.parametrize(
    "cfg_type", [VisualObjectCfg, RigidObjectCfg, ArticulationCfg, RobotCfg]
)
def test_gaussian_visual_config_serialization_roundtrip(tmp_path, cfg_type):
    pose = np.eye(4)
    pose[:3, 3] = [0.1, 0.2, 0.3]
    elements = [
        VisualElementCfg(
            id="scan",
            representation=GaussianSplatCfg(
                file_path="room.ply", color_gain=(0.7, 0.8, 0.9)
            ),
            local_pose=pose,
            scale=1.5,
        ),
        VisualElementCfg(id="mesh", representation=CubeCfg(size=(0.2, 0.3, 0.4))),
    ]
    linked = issubclass(cfg_type, ArticulationCfg)
    kwargs = {"link_visuals": {"tool": elements}} if linked else {"visuals": elements}
    cfg = cfg_type(uid="owner", **kwargs)
    if isinstance(cfg, RobotCfg):
        path = tmp_path / "robot.json"
        cfg.save_to_file(path)
        data = json.loads(path.read_text())
    else:
        data = cfg.to_dict()
    restored = cfg_type.from_dict(data)
    actual = restored.link_visuals["tool"] if linked else restored.visuals
    assert isinstance(actual[0].representation, GaussianSplatCfg)
    assert actual[0].representation.file_path == "room.ply"
    assert actual[0].representation.color_gain == (0.7, 0.8, 0.9)
    np.testing.assert_allclose(actual[0].local_pose, pose)
    assert actual[0].scale == 1.5
    assert isinstance(actual[1].representation, CubeCfg)
    assert tuple(actual[1].representation.size) == (0.2, 0.3, 0.4)


@pytest.mark.parametrize(
    "cfg_type,form",
    [
        (VisualObjectCfg, "direct"),
        (RigidObjectCfg, "list"),
        (ArticulationCfg, "mapping"),
        (RobotCfg, "mapping_list"),
    ],
)
def test_single_gaussian_shorthand_reaches_binding_and_roundtrips(
    tmp_path, cfg_type, form
):
    from embodichain.lab.sim.common import BatchEntity

    path = tmp_path / "scan.ply"
    path.write_text("fixture")
    resource = GaussianSplatCfg(file_path=str(path), color_gain=(0.7, 0.8, 0.9))
    value = resource.to_dict() if form.startswith("mapping") else resource
    if form in {"list", "mapping_list"}:
        value = [value]
    linked = issubclass(cfg_type, ArticulationCfg)
    fields = {"link_visuals": {"tool": value}} if linked else {"visuals": value}
    cfg = (
        cfg_type.from_dict({"uid": "owner", **fields})
        if form.startswith("mapping")
        else cfg_type(uid="owner", **fields)
    )
    owner = SimpleNamespace(
        cfg=cfg, uid="owner", num_instances=1, device=torch.device("cpu")
    )
    metadata = BatchEntity.get_visual_elements(owner)
    assert len(metadata) == 1
    assert metadata[0]["id"] == "appearance"
    assert metadata[0]["representation"] == "gaussian_splat"
    assert metadata[0]["link_name"] == ("tool" if linked else None)
    binding = _VisualBinding(owner, SimpleNamespace())
    element = binding.elements[0]
    assert element.gaussian and element.config.id == "appearance"
    assert element.config.representation.color_gain == (0.7, 0.8, 0.9)
    np.testing.assert_array_equal(element.config.local_pose, np.eye(4))
    restored = cfg_type.from_dict(cfg.to_dict())
    actual = restored.link_visuals["tool"] if linked else restored.visuals
    assert len(actual) == 1
    assert actual[0].id == "appearance"
    assert actual[0].representation.file_path == str(path)


def test_multiple_gaussians_still_require_explicit_visual_element_ids():
    resource = GaussianSplatCfg(file_path="scan.ply")
    with pytest.raises(ValueError, match="single|one|explicit"):
        _visual_elements([resource, resource])


def test_invalid_binding_transform_and_duplicate_ids_reject():
    with pytest.raises(ValueError, match="unique"):
        _visual_elements([VisualElementCfg(representation=CubeCfg())] * 2)
    pose = np.eye(4)
    pose[0, 1] = 0.2
    with pytest.raises(ValueError, match="rigid"):
        VisualElementCfg(representation=CubeCfg(), local_pose=pose)
    with pytest.raises(ValueError, match="uniform"):
        VisualElementCfg(representation=CubeCfg(), scale=-1)


def test_visual_replacement_does_not_compile_gaussians_as_collision_geometry():
    cfg = RigidObjectCfg(uid="body", shape=CubeCfg(size=(0.2, 0.3, 0.4)))
    before, _ = rigid_desc_from_cfg(cfg)
    cfg.visuals = [
        VisualElementCfg(representation=GaussianSplatCfg(file_path="scan.ply"))
    ]
    after, _ = rigid_desc_from_cfg(cfg)
    assert before.physics == after.physics
    assert before.collisions[0].size == after.collisions[0].size
    assert before.body_scale.tolist() == after.body_scale.tolist()


def _binding(tmp_path, link=None):
    path = tmp_path / "scan.ply"
    path.write_text("fixture")
    element = VisualElementCfg(
        id="scan", representation=GaussianSplatCfg(file_path=str(path))
    )
    element.local_pose[:3, 3] = [0.25, 0.5, 1]
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    pose[:3, 3] = [2, 3, 4]
    cfg = (
        VisualObjectCfg(uid="owner", visuals=[element])
        if link is None
        else ArticulationCfg(uid="owner", link_visuals={link: [element]})
    )
    owner = SimpleNamespace(
        cfg=cfg,
        uid="owner",
        num_instances=4,
        device=torch.device("cpu"),
        link_names=["tool"],
        get_local_pose=lambda **kw: torch.tensor(np.stack([pose] * 4)),
        get_link_pose=lambda *a, **kw: torch.tensor(np.stack([pose] * 4)),
        _entities=[],
    )
    spawn = SimpleNamespace(
        builder=SimpleNamespace(), arena_names=tuple(f"arena_{i}" for i in range(4))
    )
    binding = _VisualBinding(owner, spawn)
    roots = [np.eye(4, dtype=np.float32) for _ in range(4)]
    for i, root in enumerate(roots):
        root[0, 3] = i * 10
    batch = MagicMock()
    handles = {
        f"arena_{i}/{binding.elements[0].name}": SimpleNamespace(
            get_resource_id=lambda: 42
        )
        for i in range(4)
    }
    scene = SimpleNamespace(
        topology_revision=1,
        handles=handles,
        clear_visual_meshes=MagicMock(),
        create_gaussian_splat_batch=lambda h: batch,
        get_arena=lambda name: SimpleNamespace(
            get_root_node=lambda: SimpleNamespace(
                get_world_pose=lambda: roots[int(name[-1])]
            )
        ),
    )
    spawn.builder.result = scene
    return binding, scene, batch, roots, pose


@pytest.mark.parametrize("link", [None, "tool"])
def test_owner_and_link_compose_arena_offset_once_and_selectively_reset(tmp_path, link):
    binding, scene, batch, roots, pose = _binding(tmp_path, link)
    binding.sync()
    expected = np.stack(
        [r @ pose @ binding.elements[0].config.local_pose for r in roots]
    )
    np.testing.assert_allclose(batch.apply.call_args.kwargs["world_poses"], expected)
    assert batch.apply.call_count == 1
    binding.set_visible(False, [1, 3])
    binding.sync()
    assert batch.apply.call_args.kwargs["visible"].tolist() == [
        True,
        False,
        True,
        False,
    ]
    binding.reset([1])
    binding.sync()
    assert batch.apply.call_args.kwargs["visible"].tolist() == [True, True, True, False]
    binding.describe()[0]["local_pose"][0, 3] = 999
    assert binding.elements[0].config.local_pose[0, 3] == 0.25


def test_unknown_link_and_unshared_resources_fail_preparation(tmp_path):
    binding, scene, _, _, _ = _binding(tmp_path, "missing")
    with pytest.raises(ValueError, match="Unknown visual link"):
        binding.bind(scene)
    binding, scene, _, _, _ = _binding(tmp_path)
    scene.handles[f"arena_3/{binding.elements[0].name}"].get_resource_id = lambda: 43
    with pytest.raises(RuntimeError, match="share"):
        binding.bind(scene)


def test_gaussian_capture_rejects_failure_and_wrong_group_without_overwriting_success():
    sim = object.__new__(SimulationManager)
    sim._world = SimpleNamespace(
        get_gaussian_frame_status=lambda: dict(
            valid=True, completed=True, outcome="SUCCESS", group_id=8, frame_index=42
        ),
        get_gaussian_output_contract=lambda: {
            "depth": {"definition": "view-Z"},
            "group_id": 8,
            "frame_index": 42,
            "completed": True,
            "same_frame_identity": True,
        },
        get_renderer_type=lambda: SimpleNamespace(name="FASTRT"),
    )
    sim._visualization_sim_time = 0.1
    sim.sim_config = SimpleNamespace(
        render_cfg=SimpleNamespace(
            tone_mapping_enabled=False,
            tone_mapping_exposure=1,
            denoising=SimpleNamespace(offscreen="off"),
        )
    )
    sim._spawn_scene = SimpleNamespace(_gaussian_capture_state=lambda: {})
    first = sim._capture_gaussian_status(8)
    assert first["renderer"] == "FASTRT"
    assert first["configured_offscreen_denoising"] == "off"
    assert first["camera_pose_convention"] == "opengl"
    with pytest.raises(RuntimeError, match="mismatch"):
        sim._capture_gaussian_status(9)
    original_contract = sim._world.get_gaussian_output_contract
    sim._world.get_gaussian_output_contract = lambda: dict(
        original_contract(), frame_index=43
    )
    with pytest.raises(RuntimeError, match="changed between"):
        sim._capture_gaussian_status(8)
    sim._world.get_gaussian_output_contract = original_contract
    sim._world.get_gaussian_frame_status = lambda: dict(
        valid=True, completed=True, outcome="ALLOCATION_FAILURE", group_id=8
    )
    with pytest.raises(RuntimeError, match="failed"):
        sim._capture_gaussian_status(8)
    assert first["status"]["outcome"] == "SUCCESS"


@pytest.mark.parametrize(
    "failure_stage", ["publication", "completion", "window_completion", "render"]
)
def test_failed_frame_cannot_republish_previous_camera_capture(tmp_path, failure_stage):
    from embodichain.lab.sim.sensors import Camera

    binding, scene, batch, _, _ = _binding(tmp_path)
    sim = object.__new__(SimulationManager)
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(is_finalized=True, result=scene),
        has_visual_composition=True,
        has_gaussians=True,
        sync_visuals=binding.sync,
    )
    sim.physics = SimpleNamespace(sync_render_state=MagicMock())
    sim.sim_config = SimpleNamespace(render_cfg=SimpleNamespace(renderer="hybrid"))
    sim._world = SimpleNamespace(
        render_camera_group=MagicMock(),
        _flush_render_updates=MagicMock(return_value=0),
    )
    camera = object.__new__(Camera)
    camera._camera_groups = (SimpleNamespace(get_group_id=lambda: 8),)
    camera._owner_ref = lambda: sim
    camera.cfg = SimpleNamespace()
    camera._capture_metadata = {"valid": True, "frame_id": 41}
    sim._sensors = {"camera": camera}
    sim._gaussian_captures = {8: {"frame_id": 41}}
    sim._render_state_published = False
    if failure_stage == "window_completion":
        sim.is_window_opened = True
        sim._log_scene_summary = lambda: None
        sim.render_camera_group([])
        sim._world._flush_render_updates.assert_not_called()
        assert batch.apply.called
    failing_call = {
        "publication": batch.apply,
        "completion": sim._world._flush_render_updates,
        "window_completion": sim._world._flush_render_updates,
        "render": sim._world.render_camera_group,
    }[failure_stage]
    failing_call.side_effect = RuntimeError("native frame failure")
    with pytest.raises(RuntimeError, match="native frame failure"):
        sim.render_camera_group([8])
    assert camera.capture_metadata["valid"] is False
    with pytest.raises(RuntimeError, match="No completed Gaussian capture"):
        camera.update(fetch_only=True)
    # Clearing the native failure allows a full state publication, but an old
    # image still cannot acquire a new capture identity without rendering.
    failing_call.side_effect = None
    sim.sync_render_state()
    with pytest.raises(RuntimeError, match="No completed Gaussian capture"):
        camera.update(fetch_only=True)
    assert not hasattr(scene, "step")


def test_companion_failure_rolls_back_declaration_without_deleting_existing_assets(
    tmp_path,
):
    binding, scene, batch, roots, pose = _binding(tmp_path)
    builder = binding.spawn.builder
    binding.spawn.handles = lambda uid: ()
    builder.scene_desc = SimpleNamespace(iter_entities=lambda: ())
    builder.add_gaussian_splat = MagicMock(
        side_effect=RuntimeError("invalid Gaussian data")
    )
    builder.remove_gaussian_splat = MagicMock()
    with pytest.raises(RuntimeError, match="invalid Gaussian"):
        binding.declare()
    builder.remove_gaussian_splat.assert_called_once_with(binding.elements[0].name)
    builder.remove_gaussian_splat.reset_mock()
    builder.scene_desc.iter_entities = lambda: (
        SimpleNamespace(name=binding.elements[0].name),
    )
    with pytest.raises(ValueError, match="already exist"):
        binding.declare()
    builder.remove_gaussian_splat.assert_not_called()


@pytest.mark.parametrize("foreign_gaussian", [False, True], ids=["mesh", "gaussian"])
def test_newton_visual_binding_reuses_and_removes_only_its_handles(
    tmp_path, foreign_gaussian: bool
) -> None:
    from dexsim.scene import SpawnedGaussianSplat

    binding, scene, _, _, _ = _binding(tmp_path)
    binding.spawn.builder.backend = "newton"
    binding.spawn._reserved_visual_names = set()
    scene.handles.clear()
    element = binding.elements[0]

    def add(desc, arena):
        path = f"{arena}/{element.name}"
        handle = SpawnedGaussianSplat(path, desc, object(), int(arena[-1]))
        scene.handles[path] = handle
        return handle

    scene.add_gaussian_splat = MagicMock(side_effect=add)
    scene.clone_gaussian_splat = MagicMock(
        side_effect=lambda source, name, arena: add(element.descriptor, arena)
    )
    scene.remove_gaussian_splat = MagicMock(side_effect=scene.handles.pop)

    binding._materialize_scene_gaussians(scene)
    binding._materialize_scene_gaussians(scene)
    assert scene.add_gaussian_splat.call_count == 1
    assert scene.clone_gaussian_splat.call_count == 3

    scene.handles.pop(f"arena_0/{element.name}")
    binding._materialize_scene_gaussians(scene)
    assert scene.add_gaussian_splat.call_count == 1
    scene.clone_gaussian_splat.assert_called_with(
        f"arena_1/{element.name}", element.name, "arena_0"
    )

    replaced_path = f"arena_1/{element.name}"
    foreign = add(element.descriptor, "arena_1") if foreign_gaussian else object()
    scene.handles[replaced_path] = foreign
    with pytest.raises(ValueError, match="Gaussian companion path already exists"):
        binding._materialize_scene_gaussians(scene)
    binding.remove()
    assert list(scene.handles) == [replaced_path]
    assert scene.handles[replaced_path] is foreign


def test_declared_visual_metadata_does_not_require_native_resources():
    from embodichain.lab.sim.objects import VisualObject

    obj = VisualObject(
        VisualObjectCfg(
            uid="scan",
            visuals=[
                VisualElementCfg(representation=GaussianSplatCfg(file_path="scan.ply"))
            ],
        )
    )
    metadata = obj.get_visual_elements()
    assert (
        metadata[0]["representation"] == "gaussian_splat"
        and metadata[0]["resource_ids"] == ()
    )
    metadata[0]["local_pose"][0, 3] = 100
    assert obj.cfg.visuals[0].local_pose[0, 3] == 0


def test_gaussian_render_budget_and_missing_sidecar_validate_without_engine():
    with pytest.raises(ValueError, match="nonnegative"):
        GaussianRenderCfg(workspace_memory_budget_mb=-1)
    with pytest.raises(TypeError, match="booleans"):
        GaussianRenderCfg(enabled="yes")
    for value in (0, "false"):
        with pytest.raises(TypeError, match="booleans"):
            GaussianRenderCfg(apply_display_srgb=value)
    with pytest.raises(ValueError, match="physical shape"):
        rigid_desc_from_cfg(
            RigidObjectCfg(
                uid="missing",
                visuals=[
                    VisualElementCfg(
                        representation=GaussianSplatCfg(file_path="scan.ply")
                    )
                ],
            )
        )


def test_explicit_semantic_geometry_is_independent_without_visual_replacement():
    from embodichain.lab.sim.objects import RigidObject

    owner = SimpleNamespace(
        cfg=RigidObjectCfg(
            uid="body",
            shape=CubeCfg(size=(1, 1, 1)),
            semantic_shape=CubeCfg(size=(0.2, 0.3, 0.4)),
        ),
        num_instances=2,
        device=torch.device("cpu"),
        get_body_scale=lambda ids: torch.full((len(ids), 3), 2.0),
    )
    vertices, triangles = RigidObject.get_semantic_mesh(owner, [1])
    torch.testing.assert_close(
        vertices.amax(1) - vertices.amin(1), torch.tensor([[0.4, 0.6, 0.8]])
    )
    assert triangles.shape[0] == 1


def test_robot_visual_annotations_resolve_across_configclass_inheritance():
    from typing import get_type_hints
    from embodichain.lab.sim.cfg import RobotCfg
    from embodichain.lab.sim.robots import DualArmRobotCfg

    def reflected(value):
        pass

    for cls in (ArticulationCfg, RobotCfg, DualArmRobotCfg):
        reflected.__annotations__ = {
            "value": cls.__init__.__annotations__["link_visuals"]
        }
        assert (
            get_type_hints(reflected, globalns={}, localns={})["value"]
            == dict[str, list[VisualElementCfg | GaussianSplatCfg] | GaussianSplatCfg]
        )


def test_visual_material_operations_reject_gaussian_only_selection(tmp_path):
    binding, scene, _, _, _ = _binding(tmp_path)
    binding.bind(scene)
    with pytest.raises(TypeError, match="captured SH"):
        binding.set_material(object(), [0])
    with pytest.raises(TypeError, match="captured SH"):
        binding.apply_material_inst(0, object())


def test_gaussian_randomization_is_selective_validated_and_resettable(tmp_path):
    binding, scene, batch, *_ = _binding(tmp_path)
    binding.set_gaussian_state(
        "scan",
        [1, 3],
        color_gain=[[0, 1, 0], [0.5, 0.5, 0.5]],
        opacity_gain=[0.2, 0.8],
        geometry_scales=[2, 0.5],
        visible=[False, True],
    )
    binding.sync()
    values = batch.apply.call_args.kwargs
    np.testing.assert_array_equal(values["geometry_scales"], [1, 2, 1, 0.5])
    np.testing.assert_array_equal(
        values["color_gain"], [[1, 1, 1], [0, 1, 0], [1, 1, 1], [0.5, 0.5, 0.5]]
    )
    with pytest.raises(ValueError):
        binding.set_gaussian_state("scan", [1], color_gain=[2, 2, 2], opacity_gain=-1)
    np.testing.assert_array_equal(
        binding.describe()[0]["instance_state"]["color_gain"][1], [0, 1, 0]
    )
    # Rebinding retains current values; reset restores only selected baseline rows.
    scene.topology_revision += 1
    binding.sync()
    binding.reset([1])
    binding.sync()
    values = batch.apply.call_args.kwargs
    np.testing.assert_array_equal(values["geometry_scales"], [1, 1, 1, 0.5])
    np.testing.assert_array_equal(values["color_gain"][3], [0.5, 0.5, 0.5])
    assert values["visible"].all()
    snapshot = binding.describe()[0]["instance_state"]
    snapshot["geometry_scales"][:] = 99
    assert binding.gaussian_state[0]["geometry_scales"][0] == 1


@pytest.mark.parametrize("bound", [False, True])
def test_rigid_render_ids_preserve_physical_ids_and_environment_selection(bound):
    from embodichain.lab.sim.objects import RigidObject

    owner = object.__new__(RigidObject)
    owner.device = torch.device("cpu")
    owner._entities = [object(), object()]
    owner._all_indices = [0, 1]
    owner.user_ids = torch.tensor([2, 6], dtype=torch.int32)
    expected = torch.tensor([[2], [6]], dtype=torch.int32)
    if bound:
        owner._visual_binding = SimpleNamespace(
            elements=[
                SimpleNamespace(gaussian=False),
                SimpleNamespace(gaussian=True),
                SimpleNamespace(gaussian=True),
            ],
            handles=[
                tuple(
                    SimpleNamespace(get_user_id=lambda uid=uid: uid) for uid in [3, 7]
                ),
                tuple(
                    SimpleNamespace(
                        native=SimpleNamespace(get_user_id=lambda uid=uid: uid)
                    )
                    for uid in [11, 15]
                ),
                (object(), object()),  # Handles without Entity IDs are skipped.
            ],
        )
        expected = torch.tensor([[2, 3, 11], [6, 7, 15]], dtype=torch.int32)
    torch.testing.assert_close(owner.get_render_ids(), expected)
    torch.testing.assert_close(owner.get_render_ids([1, 0]), expected[[1, 0]])
    torch.testing.assert_close(owner.get_render_ids([]), expected[:0])
    torch.testing.assert_close(owner.get_user_ids(), expected[:, 0])
    with pytest.raises(IndexError):
        owner.get_render_ids([-1])
    with pytest.raises(ValueError):
        owner.get_render_ids([0, 0])


def test_visual_object_render_ids_and_usd_gaussian_ids():
    from embodichain.lab.sim.objects import RigidObject, VisualObject

    visual = object.__new__(VisualObject)
    visual.device = torch.device("cpu")
    visual._declared_num_instances = 2
    visual._entities = [object(), object()]
    visual._spawn_result = object()
    visual._pose_view = SimpleNamespace(
        user_ids=torch.tensor([4, 8], dtype=torch.int32)
    )
    visual._visual_binding = SimpleNamespace(
        elements=[SimpleNamespace(gaussian=True)],
        handles=[
            tuple(
                SimpleNamespace(native=SimpleNamespace(get_user_id=lambda uid=uid: uid))
                for uid in [12, 16]
            )
        ],
    )
    torch.testing.assert_close(
        visual.get_render_ids(), torch.tensor([[4, 12], [8, 16]], dtype=torch.int32)
    )
    torch.testing.assert_close(
        visual.get_user_ids([1]), torch.tensor([8], dtype=torch.int32)
    )

    usd_rigid = object.__new__(RigidObject)
    usd_rigid.device = torch.device("cpu")
    usd_rigid._all_indices = [0, 1]
    usd_rigid.user_ids = torch.tensor([1, 5], dtype=torch.int32)
    usd_rigid._entities = [
        SimpleNamespace(
            _gaussian_visuals=(SimpleNamespace(get_user_id=lambda uid=uid: uid),)
        )
        for uid in [2, 6]
    ]
    torch.testing.assert_close(
        usd_rigid.get_render_ids(), torch.tensor([[1, 2], [5, 6]], dtype=torch.int32)
    )


def test_gaussian_camera_validation_sort_mode_and_capture_metadata_v07():
    from embodichain.lab.sim.cfg import GaussianRenderCfg, RenderCfg
    from embodichain.lab.sim.sensors import CameraCfg

    assert CameraCfg(gaussian_sort_mode="radial").gaussian_sort_mode == "radial"
    with pytest.raises(ValueError, match="gaussian_sort_mode"):
        CameraCfg(gaussian_sort_mode="auto")

    sim = object.__new__(SimulationManager)
    sim._world = SimpleNamespace(
        get_gaussian_effective_config=lambda: {
            "normalized": {
                "approach": SimpleNamespace(name="RAY_TRACING"),
                "shading_mode": SimpleNamespace(name="APPROXIMATE_LAMBERT"),
            },
            "effective": {"approach_available": True},
        },
        get_gaussian_frame_status=lambda: {
            "valid": True,
            "completed": True,
            "outcome": "SUCCESS",
            "group_id": 3,
            "frame_index": 9,
        },
        get_gaussian_output_contract=lambda: {
            "depth": {"definition": "view-Z", "opacity_threshold": 0.4},
            "group_id": 3,
            "frame_index": 9,
            "completed": True,
            "same_frame_identity": True,
        },
        get_renderer_type=lambda: SimpleNamespace(name="FASTRT"),
    )
    sim._visualization_sim_time = 0.5
    sim.sim_config = SimpleNamespace(
        render_cfg=RenderCfg.for_gaussian(
            gaussian={
                "approach": "ray_tracing",
                "shading_mode": "approximate_lambert",
                "depth_opacity_threshold": 0.4,
            }
        )
    )
    sim._spawn_scene = SimpleNamespace(_gaussian_capture_state=lambda: {})

    # DexSim 0.7.0+ allows mask & normal, rejects position and RTX radial sort.
    sim._validate_gaussian_camera(
        CameraCfg(enable_mask=True, enable_normal=True, enable_depth=True)
    )
    with pytest.raises(ValueError, match="position"):
        sim._validate_gaussian_camera(CameraCfg(enable_position=True))
    with pytest.raises(ValueError, match="radial"):
        sim._validate_gaussian_camera(CameraCfg(gaussian_sort_mode="radial"))

    snapshot = sim._capture_gaussian_status(3)
    assert snapshot["gaussian_approach"] == "RAY_TRACING"
    assert snapshot["gaussian_shading_mode"] == "APPROXIMATE_LAMBERT"
    assert snapshot["depth_opacity_threshold"] == pytest.approx(0.4)


def test_bind_gaussian_capture_resolves_visual_object_and_rejects_invalid_targets():
    from embodichain.lab.sim.cfg import GaussianRenderCfg, RenderCfg
    from embodichain.lab.sim.objects import RigidObject, VisualObject

    sentinel_handle = SimpleNamespace(path="default/scan__visual_0_appearance")
    scene = SimpleNamespace(
        handles={sentinel_handle.path: sentinel_handle},
        bind_gaussian_capture=MagicMock(return_value="capture-binding"),
        bind_gaussian_poses=MagicMock(return_value="pose-binding"),
    )
    visual = object.__new__(VisualObject)
    visual.uid = "scan"
    visual._declared_num_instances = 1
    visual._entities = [object()]
    visual._spawn_result = scene
    visual._visual_binding = SimpleNamespace(
        elements=[
            SimpleNamespace(gaussian=True, config=SimpleNamespace(id="appearance"))
        ],
        handles=[(sentinel_handle,)],
    )
    rigid = object.__new__(RigidObject)
    rigid.uid = "cube"

    sim = object.__new__(SimulationManager)
    sim._spawn_scene = SimpleNamespace(builder=SimpleNamespace(result=scene))
    sim._visual_objects = {"scan": visual}
    sim._rigid_objects = {"cube": rigid}
    sim._articulations = {}
    sim._robots = {}
    sim.sim_config = SimpleNamespace(
        render_cfg=RenderCfg(gaussian=GaussianRenderCfg(enabled=True))
    )
    sim.sync_render_state = MagicMock()

    capture_binding = sim.bind_gaussian_capture(["scan"])
    assert capture_binding.native_binding == "capture-binding"
    scene.bind_gaussian_capture.assert_called_once_with((sentinel_handle,))
    pose_binding = sim.bind_gaussian_poses([visual])
    assert pose_binding.native_binding == "pose-binding"
    scene.bind_gaussian_poses.assert_called_once_with((sentinel_handle,))

    with pytest.raises(ValueError, match="physics-free VisualObject"):
        sim.bind_gaussian_capture(["cube"])
    with pytest.raises(ValueError, match="physics-free VisualObject"):
        sim.bind_gaussian_capture([rigid])
    with pytest.raises(ValueError, match="at least one target"):
        sim.bind_gaussian_poses([])

    sim.sim_config = SimpleNamespace(
        render_cfg=RenderCfg.for_gaussian(gaussian={"approach": "ray_tracing"})
    )
    with pytest.raises(NotImplementedError, match="splatting"):
        sim.bind_gaussian_capture([visual])


def test_bind_gaussian_poses_apply_persists_across_sync_for_single_multi_and_usd(
    tmp_path,
):
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.cfg import RenderCfg
    from embodichain.lab.sim.objects import VisualObject

    # 1. Single-element VisualObject with non-zero arena origin and local element offset.
    binding, scene, batch, roots, base_pose = _binding(tmp_path)
    owner_poses = np.repeat(base_pose[None, ...].astype(np.float32), 4, axis=0)
    elem_offset = np.eye(4, dtype=np.float32)
    elem_offset[:3, 3] = [0.2, -0.1, 0.3]
    binding.gaussian_local_poses[0][:] = elem_offset
    binding.initial_gaussian_local_poses[0][:] = elem_offset
    binding.sync()

    visual = object.__new__(VisualObject)
    visual.uid = "scan"
    visual.device = torch.device("cpu")
    visual._declared_num_instances = 4
    visual._entities = [object() for _ in range(4)]
    visual._spawn_result = scene
    visual._visual_binding = binding

    def _set_local_pose(pose: torch.Tensor, env_ids=None) -> None:
        ids = list(range(4)) if env_ids is None else list(env_ids)
        for idx, env in enumerate(ids):
            owner_poses[env] = pose[idx].detach().cpu().numpy()

    visual.get_local_pose = lambda to_matrix=False, env_ids=None: torch.as_tensor(
        owner_poses[list(range(4)) if env_ids is None else list(env_ids)],
        dtype=torch.float32,
    )
    visual.set_local_pose = MagicMock(side_effect=_set_local_pose)
    binding.owner.get_local_pose = visual.get_local_pose

    native_binding = SimpleNamespace(
        apply_object_poses=MagicMock(
            side_effect=lambda poses: SimpleNamespace(
                world_poses=np.asarray(poses, dtype=np.float32)
            )
        )
    )
    scene.bind_gaussian_poses = MagicMock(return_value=native_binding)

    sim = object.__new__(SimulationManager)
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(result=scene),
        arena_names=binding.spawn.arena_names,
    )
    sim._visual_objects = {"scan": visual}
    sim._rigid_objects = {}
    sim._articulations = {}
    sim._robots = {}
    sim.sim_config = SimpleNamespace(
        render_cfg=RenderCfg(gaussian=GaussianRenderCfg(enabled=True))
    )
    sim.sync_render_state = MagicMock(side_effect=binding.sync)

    pose_binding = sim.bind_gaussian_poses([visual], env_ids=[2])
    fitted_world = np.eye(4, dtype=np.float32)
    fitted_world[:3, :3] = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    fitted_world[:3, 3] = [2.4, -0.6, 1.25]
    pose_binding.apply_object_poses(fitted_world[None, ...])
    visual.set_local_pose.assert_called_once()
    # A subsequent sync_render_state() must preserve the exact fitted world pose.
    batch.apply.reset_mock()
    sim.sync_render_state()
    published = batch.apply.call_args.kwargs["world_poses"]
    np.testing.assert_allclose(published[2], fitted_world, atol=1e-5)

    # Native failure must not mutate the owning VisualObject pose.
    visual.set_local_pose.reset_mock()
    native_binding.apply_object_poses.side_effect = ValueError("detached required")
    with pytest.raises(ValueError, match="detached required"):
        pose_binding.apply_object_poses(fitted_world[None, ...])
    visual.set_local_pose.assert_not_called()

    # 2. Multi-element VisualObject updates only the bound element without moving siblings.
    splat = tmp_path / "scan.ply"
    multi_owner = SimpleNamespace(
        uid="multi",
        num_instances=2,
        device=torch.device("cpu"),
        cfg=VisualObjectCfg(
            uid="multi",
            visuals=[
                VisualElementCfg(
                    id="first", representation=GaussianSplatCfg(file_path=str(splat))
                ),
                VisualElementCfg(
                    id="second", representation=GaussianSplatCfg(file_path=str(splat))
                ),
            ],
        ),
        _entities=[SimpleNamespace(path=f"arena_{i}/multi") for i in range(2)],
    )
    multi_poses = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
    multi_poses[:, :3, 3] = [[0.0, 0.0, 0.5], [0.0, 0.0, 0.8]]
    multi_owner.get_local_pose = lambda to_matrix=False, env_ids=None: torch.as_tensor(
        multi_poses[list(range(2)) if env_ids is None else list(env_ids)],
        dtype=torch.float32,
    )
    multi_batch = SimpleNamespace(apply=MagicMock())
    multi_roots = np.repeat(np.eye(4, dtype=np.float32)[None], 2, axis=0)
    multi_roots[1, 0, 3] = 3.0
    multi_scene = SimpleNamespace(
        topology_revision=1,
        handles={},
        clear_visual_meshes=MagicMock(),
        create_gaussian_splat_batch=MagicMock(return_value=multi_batch),
        get_arena=lambda arena: SimpleNamespace(
            get_root_node=lambda: SimpleNamespace(
                get_world_pose=lambda: multi_roots[int(arena[-1])]
            )
        ),
        bind_gaussian_poses=MagicMock(
            return_value=SimpleNamespace(
                apply_object_poses=lambda poses: SimpleNamespace(
                    world_poses=np.asarray(poses, dtype=np.float32)
                )
            )
        ),
    )
    multi_spawn = SimpleNamespace(
        arena_names=("arena_0", "arena_1"),
        builder=SimpleNamespace(result=multi_scene),
    )
    multi_binding = _VisualBinding(multi_owner, multi_spawn)
    for elem in multi_binding.elements:
        for arena in multi_spawn.arena_names:
            path = f"{arena}/{elem.name}"
            multi_scene.handles[path] = SimpleNamespace(
                path=path, get_resource_id=lambda: 7
            )
    multi_binding.sync()

    multi_visual = object.__new__(VisualObject)
    multi_visual.uid = "multi"
    multi_visual.device = torch.device("cpu")
    multi_visual._declared_num_instances = 2
    multi_visual._entities = multi_owner._entities
    multi_visual._spawn_result = multi_scene
    multi_visual._visual_binding = multi_binding
    multi_visual.get_local_pose = multi_owner.get_local_pose
    multi_visual.set_local_pose = MagicMock()

    sim_multi = object.__new__(SimulationManager)
    sim_multi._spawn_scene = multi_spawn
    sim_multi._visual_objects = {"multi": multi_visual}
    sim_multi._rigid_objects = {}
    sim_multi._articulations = {}
    sim_multi._robots = {}
    sim_multi.sim_config = SimpleNamespace(
        render_cfg=RenderCfg(gaussian=GaussianRenderCfg(enabled=True))
    )
    sim_multi.sync_render_state = MagicMock(side_effect=multi_binding.sync)

    multi_pose_binding = sim_multi.bind_gaussian_poses(
        [multi_visual], env_ids=[1], element_id="first"
    )
    fitted_elem = np.eye(4, dtype=np.float32)
    fitted_elem[:3, 3] = [3.5, 0.25, 1.4]
    multi_pose_binding.apply_object_poses(fitted_elem[None, ...])
    multi_visual.set_local_pose.assert_not_called()
    multi_batch.apply.reset_mock()
    sim_multi.sync_render_state()
    published_multi = multi_batch.apply.call_args.kwargs["world_poses"]
    # gaussian_rows order: (0, 0), (0, 1), (1, 0), (1, 1)
    np.testing.assert_allclose(published_multi[1], fitted_elem, atol=1e-5)
    # Sibling element (1, 1) stays at arena_1 root + owner pose.
    np.testing.assert_allclose(
        published_multi[3], multi_roots[1] @ multi_poses[1], atol=1e-5
    )
    # Resetting restores the element's initial transform.
    multi_binding.reset([1])
    sim_multi.sync_render_state()
    restored_multi = multi_batch.apply.call_args.kwargs["world_poses"]
    np.testing.assert_allclose(
        restored_multi[1], multi_roots[1] @ multi_poses[1], atol=1e-5
    )

    # 3. USD-native VisualObject (no _visual_binding) updates owner local pose directly.
    usd_entity = SimpleNamespace(path="arena_0/usd_scan", _gaussian_visuals=(object(),))
    usd_scene = SimpleNamespace(
        handles={usd_entity.path: usd_entity},
        get_arena=lambda arena: SimpleNamespace(
            get_root_node=lambda: SimpleNamespace(
                get_world_pose=lambda: np.eye(4, dtype=np.float32)
            )
        ),
        bind_gaussian_poses=MagicMock(
            return_value=SimpleNamespace(
                apply_object_poses=lambda poses: SimpleNamespace(
                    world_poses=np.asarray(poses, dtype=np.float32)
                )
            )
        ),
    )
    usd_visual = object.__new__(VisualObject)
    usd_visual.uid = "usd_scan"
    usd_visual.device = torch.device("cpu")
    usd_visual._declared_num_instances = 1
    usd_visual._entities = [usd_entity]
    usd_visual._spawn_result = usd_scene
    usd_visual._visual_binding = None
    usd_visual.set_local_pose = MagicMock()

    sim_usd = object.__new__(SimulationManager)
    sim_usd._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(result=usd_scene),
        arena_names=("arena_0",),
    )
    sim_usd._visual_objects = {"usd_scan": usd_visual}
    sim_usd._rigid_objects = {}
    sim_usd._articulations = {}
    sim_usd._robots = {}
    sim_usd.sim_config = SimpleNamespace(
        render_cfg=RenderCfg(gaussian=GaussianRenderCfg(enabled=True))
    )
    sim_usd.sync_render_state = MagicMock()

    usd_pose = np.eye(4, dtype=np.float32)
    usd_pose[:3, 3] = [0.3, -0.2, 0.9]
    sim_usd.bind_gaussian_poses([usd_visual]).apply_object_poses(usd_pose[None, ...])
    usd_visual.set_local_pose.assert_called_once()
    applied_arg, applied_kwargs = usd_visual.set_local_pose.call_args
    assert applied_kwargs["env_ids"] == [0]
    np.testing.assert_allclose(applied_arg[0][0].numpy(), usd_pose, atol=1e-5)


def test_camera_get_gaussian_sort_mode_supports_env_ids():
    from embodichain.lab.sim.sensors import Camera

    cam = object.__new__(Camera)
    cam._is_destroyed = False
    cam._num_instances = 3
    cam._scene = SimpleNamespace(topology_revision=1)
    cam._batch_revision = 1
    cam._camera_batch = SimpleNamespace(fetch_gaussian_sort_mode=lambda: [0, 1, 0])
    cam._camera_handles = ()
    cam._gaussian_sort_modes = ["depth", "radial", "depth"]

    assert cam.get_gaussian_sort_mode() == ("depth", "radial", "depth")
    assert cam.get_gaussian_sort_mode(env_ids=[1]) == ("radial",)
    assert cam.get_gaussian_sort_mode(env_ids=[2, 1]) == ("depth", "radial")
    assert cam.get_gaussian_sort_mode(env_ids=[]) == ()


@pytest.mark.requires_sim
@pytest.mark.gpu
@pytest.mark.renderer
def test_file_appearance_camera_mask_matches_logical_foreground(tmp_path):
    from embodichain.lab.gym.envs.managers.observations import compute_semantic_mask
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import DefaultPhysicsCfg, DenoisingCfg, RenderCfg
    from embodichain.lab.sim.sensors import CameraCfg
    from embodichain.lab.sim.shapes import MeshCfg

    mesh = tmp_path / "tetra.obj"
    mesh.write_text(
        "v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nv 0 0 0.1\n"
        "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
    )
    offset = np.eye(4)
    offset[0, 3] = 0.7
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            device="cpu",
            width=64,
            height=64,
            enable_ground_plane=False,
            physics_cfg=DefaultPhysicsCfg(),
            render_cfg=RenderCfg(
                renderer="hybrid",
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    try:
        owner = sim.add_rigid_object(
            RigidObjectCfg(
                uid="foreground",
                body_type="static",
                shape=CubeCfg(size=(0.1, 0.1, 0.1)),
                visuals=[
                    VisualElementCfg(
                        id="file",
                        representation=MeshCfg(fpath=str(mesh)),
                        local_pose=offset,
                    ),
                    VisualElementCfg(id="cube", representation=CubeCfg()),
                ],
            )
        )
        camera = sim.add_sensor(
            CameraCfg(
                uid="camera",
                width=32,
                height=32,
                intrinsics=(28, 28, 16, 16),
                enable_mask=True,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=(0, 0, 3), target=(0, 0, 0), up=(0, 1, 0)
                ),
            )
        )
        sim.prepare()
        physical_ids = owner.get_user_ids().clone()
        sim.render_camera_group([camera.group_id])
        camera.update(fetch_only=True)
        mask = camera.get_data()["mask"]
        center_id = int(mask[0, 16, 16])
        assert center_id != int(physical_ids[0])
        assert center_id in owner.get_render_ids()[0].tolist()
        env = SimpleNamespace(
            sim=sim,
            robot=SimpleNamespace(
                link_names=[], user_ids=torch.empty((1, 0), dtype=torch.int32)
            ),
        )
        labels = compute_semantic_mask(
            env,
            {"sensor": {"camera": {"mask": mask}}},
            entity_cfg=SimpleNamespace(uid="camera"),
            foreground_uids=[owner.uid],
        )
        assert bool(labels[0, 16, 16, 1])
        assert not bool(labels[0, 16, 16, 0])
        torch.testing.assert_close(owner.get_user_ids(), physical_ids)
    finally:
        sim.close()


def test_managed_gaussian_capture_public_api_resolves_cameras_and_targets():
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.cfg import GaussianRenderCfg, RenderCfg
    from embodichain.lab.sim.diff import (
        GaussianAttributeOverride,
        GaussianCameras,
        GaussianCaptureInputs,
        se3_exp,
    )
    from embodichain.lab.sim.objects import VisualObject
    from embodichain.lab.sim.sensors import Camera

    # 1. se3_exp returns identity at zero twist with finite gradients.
    twist = torch.zeros((2, 6), dtype=torch.float32, requires_grad=True)
    mats = se3_exp(twist)
    assert mats.shape == (2, 4, 4)
    torch.testing.assert_close(mats.detach(), torch.eye(4).unsqueeze(0).expand(2, 4, 4))
    mats.sum().backward()
    assert twist.grad is not None and torch.isfinite(twist.grad).all()
    assert float(twist.grad.abs().sum().item()) > 0.0
    with pytest.raises(ValueError, match="final dimension 6"):
        se3_exp(torch.zeros((2, 3)))

    # 2. GaussianCameras.from_look_at matches OpenCV world_to_optical convention.
    K = torch.tensor(
        [[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=torch.float32
    )
    cams = GaussianCameras.from_look_at(
        K=K,
        eye=[(0.0, -1.5, 1.0), (0.0, -2.0, 1.0)],
        target=(0.0, 0.0, 1.0),
        width=64,
        height=64,
        env_ids=[0],
        device="cpu",
    )
    assert cams.K.shape == (2, 3, 3)
    assert cams.world_to_optical.shape == (2, 4, 4)
    expected_w2o = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
            [0.0, 1.0, 0.0, 1.5],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(
        cams.world_to_optical[0], expected_w2o, atol=1e-5, rtol=0
    )

    # 3. GaussianCameras.from_camera converts OpenGL camera pose to world_to_optical.
    gl_c2w = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, -1.5],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    fake_cam = object.__new__(Camera)
    fake_cam._entities = [SimpleNamespace(get_world_pose=lambda: gl_c2w)]
    fake_cam.num_instances = 1
    fake_cam.cfg = SimpleNamespace(width=64, height=64, near=0.05, far=50.0)
    fake_cam.get_intrinsics = lambda: K.unsqueeze(0)
    sensor_cams = GaussianCameras.from_camera(fake_cam, device="cpu")
    assert sensor_cams.env_ids == (0,)
    assert sensor_cams.near == pytest.approx(0.05)
    assert sensor_cams.far == pytest.approx(50.0)
    torch.testing.assert_close(
        sensor_cams.world_to_optical[0], expected_w2o, atol=1e-5, rtol=0
    )

    # 4. Managed GaussianCaptureBinding translates cameras, arenas, and target overrides.
    h0 = SimpleNamespace(path="arena_0/scan__visual_0_appearance")
    h1 = SimpleNamespace(path="arena_1/scan__visual_0_appearance")
    captured_calls = []

    native_binding = SimpleNamespace(
        layout=SimpleNamespace(paths=(h0.path, h1.path)),
        capture=lambda native_in: captured_calls.append(native_in) or "images",
    )
    scene = SimpleNamespace(
        handles={h0.path: h0, h1.path: h1},
        bind_gaussian_capture=MagicMock(return_value=native_binding),
    )
    visual = object.__new__(VisualObject)
    visual.uid = "scan"
    visual._declared_num_instances = 2
    visual._entities = [object(), object()]
    visual._spawn_result = scene
    visual._visual_binding = SimpleNamespace(
        elements=[
            SimpleNamespace(gaussian=True, config=SimpleNamespace(id="appearance"))
        ],
        handles=[(h0, h1)],
    )
    sim = object.__new__(SimulationManager)
    sim._spawn_scene = SimpleNamespace(
        builder=SimpleNamespace(result=scene),
        arena_names=("arena_0", "arena_1"),
    )
    sim._visual_objects = {"scan": visual}
    sim._rigid_objects = {}
    sim._articulations = {}
    sim._robots = {}
    sim.sim_config = SimpleNamespace(
        render_cfg=RenderCfg(gaussian=GaussianRenderCfg(enabled=True))
    )
    sim.sync_render_state = MagicMock()

    binding = sim.bind_gaussian_capture([visual])
    gain = torch.tensor([1.0, 0.8, 0.9])
    # Multiple bound envs for the same VisualObject require env_id disambiguation.
    with pytest.raises(ValueError, match="matched 2 bound entries"):
        binding.capture(
            cameras=cams,
            attributes=(GaussianAttributeOverride(target=visual, color_gain=gain),),
        )

    assert (
        binding.capture(
            cameras=cams,
            attributes=(
                GaussianAttributeOverride(target=visual, env_id=1, color_gain=gain),
            ),
        )
        == "images"
    )
    native_call = captured_calls[-1]
    assert native_call.cameras.arenas == ("arena_0", "arena_0")
    assert len(native_call.attributes) == 1
    assert native_call.attributes[0].target == h1.path
    torch.testing.assert_close(native_call.attributes[0].color_gain, gain)

    # Also supports GaussianCaptureInputs with a Camera sensor and integer/UID targets.
    assert (
        binding.capture(
            GaussianCaptureInputs(
                cameras=fake_cam,
                attributes=(
                    GaussianAttributeOverride(target="scan", env_id=0, color_gain=gain),
                    GaussianAttributeOverride(target=1, color_gain=gain),
                ),
            )
        )
        == "images"
    )
    native_call2 = captured_calls[-1]
    assert native_call2.cameras.arenas == ("arena_0",)
    assert native_call2.attributes[0].target == h0.path
    assert native_call2.attributes[1].target == h1.path

    # Native DexSim inputs pass through untouched.
    sentinel_native = object()
    assert binding.capture(sentinel_native) == "images"
    assert captured_calls[-1] is sentinel_native
