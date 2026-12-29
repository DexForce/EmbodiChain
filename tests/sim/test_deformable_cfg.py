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

"""Typed deformable configuration and descriptor contracts."""

from __future__ import annotations

import pickle
from dataclasses import fields

import pytest

from embodichain.lab.sim import cfg as sim_cfg
from embodichain.lab.sim.cfg import (
    SurfaceDeformableObjectCfg,
    TetrahedralModelCfg,
    TriangleSurfaceModelCfg,
    VolumeDeformableObjectCfg,
)
from embodichain.lab.sim.spawn.descriptors import (
    surface_deformable_desc_from_cfg,
    volume_deformable_desc_from_cfg,
)
from embodichain.lab.sim.shapes import MeshCfg

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize(
    "config_type,model_type,kind,compile_descriptor,density_attr",
    [
        (
            VolumeDeformableObjectCfg,
            TetrahedralModelCfg,
            "tetrahedral",
            volume_deformable_desc_from_cfg,
            "volume_density",
        ),
        (
            SurfaceDeformableObjectCfg,
            TriangleSurfaceModelCfg,
            "triangle_surface",
            surface_deformable_desc_from_cfg,
            "surface_density",
        ),
    ],
)
def test_nested_mesh_model_round_trip_and_descriptor(
    config_type, model_type, kind, compile_descriptor, density_attr
) -> None:
    model_fields = {"shape": {"fpath": "body.obj"}, "attrs": {"density": 7.0}}
    cfg = config_type.from_dict(
        {"uid": "body", "model": {"kind": kind, **model_fields}}
    )
    serialized = cfg.copy().to_dict()
    assert "shape" not in serialized and "attrs" not in serialized
    restored = config_type.from_dict(serialized)
    assert isinstance(restored.model, model_type)
    nested, _ = compile_descriptor(restored)
    flat, _ = compile_descriptor(config_type.from_dict({"uid": "body", **model_fields}))
    assert nested.name == flat.name == "body"
    assert nested.mesh.file_path == flat.mesh.file_path == "body.obj"
    assert (
        getattr(nested.physics, density_attr)
        == getattr(flat.physics, density_attr)
        == 7.0
    )

    with pytest.raises(ValueError, match="Explicit deformable models"):
        config_type(model=restored.model, shape=MeshCfg(fpath="other.obj"))


@pytest.mark.parametrize("topology", ["volume", "surface"])
def test_new_schema_preserves_defaults_and_round_trips(topology):
    cls = (
        VolumeDeformableObjectCfg
        if topology == "volume"
        else SurfaceDeformableObjectCfg
    )
    cfg = cls.from_dict(
        {"uid": "body", "shape": {"shape_type": "Mesh", "fpath": "mesh.obj"}}
    )
    data = cfg.to_dict()
    assert "attrs" in data and "physical_attr" not in data
    assert "surface_props" in data["attrs"]
    assert {f.name for f in fields(cfg.attrs.surface_props)} == {
        "tri_ke",
        "tri_ka",
        "tri_kd",
        "tri_drag",
        "tri_lift",
        "edge_ke",
        "edge_kd",
    }
    expected = 0.0 if topology == "volume" else None
    assert all(v == expected for v in data["attrs"]["surface_props"].values())
    restored = cls.from_dict(data)
    assert restored.attrs.to_dict() == cfg.attrs.to_dict()
    assert restored.shape.fpath == "mesh.obj"
    copied = cfg.copy()
    copied.attrs.surface_props.tri_ke = 12.0
    assert cfg.attrs.surface_props.tri_ke == expected
    assert pickle.loads(pickle.dumps(cfg)).attrs.to_dict() == cfg.attrs.to_dict()


@pytest.mark.parametrize(
    "cfg_type,compile_desc,fields,config_cls",
    [
        (
            SurfaceDeformableObjectCfg,
            surface_deformable_desc_from_cfg,
            {"tri_yield_strain": [0.0, -1.0], "edge_bend_yield_angle": 0.12},
            sim_cfg.ClothPlasticityCfg,
        ),
        (
            VolumeDeformableObjectCfg,
            volume_deformable_desc_from_cfg,
            {"tet_yield_strain": [0.0, 0.025], "tet_hardening": 0.3},
            sim_cfg.SoftBodyPlasticityCfg,
        ),
    ],
)
def test_plasticity_preserves_element_values(
    cfg_type, compile_desc, fields, config_cls
):
    cfg = cfg_type.from_dict(
        {
            "uid": "sample",
            "model": {"shape": {"fpath": "mesh.obj"}, "attrs": {"plasticity": fields}},
        }
    )
    restored = cfg_type.from_dict(cfg.to_dict())
    assert isinstance(restored.model.attrs.plasticity, config_cls)
    desc, _ = compile_desc(restored)
    for key, value in fields.items():
        assert getattr(desc.physics.plasticity, key) == pytest.approx(value)


def test_plastic_bending_rejects_conflicting_yield_modes():
    cfg = SurfaceDeformableObjectCfg.from_dict(
        {
            "uid": "sample",
            "shape": {"fpath": "paper.obj"},
            "attrs": {
                "plasticity": {
                    "edge_bend_yield_angle": 0.0,
                    "edge_bend_yield_strain": 0.1,
                    "edge_thickness": 0.01,
                }
            },
        }
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        surface_deformable_desc_from_cfg(cfg)


def test_volume_partial_surface_group_keeps_zero_descriptor_defaults():
    cfg = VolumeDeformableObjectCfg.from_dict(
        {
            "uid": "body",
            "shape": {"shape_type": "Mesh", "fpath": "mesh.obj"},
            "attrs": {"surface_props": {"tri_ke": 12.0}},
        }
    )
    desc, _ = volume_deformable_desc_from_cfg(cfg)
    assert desc.physics.surface_tri_ke == 12.0
    assert desc.physics.surface_edge_ke == 0.0


def test_unknown_nested_fields_are_rejected():
    with pytest.raises(TypeError, match="tri_kee"):
        SurfaceDeformableObjectCfg.from_dict(
            {"attrs": {"surface_props": {"tri_kee": 1.0}}}
        )


@pytest.mark.parametrize(
    "mode", ["isothermal", "adiabatic", "target_volume", "prescribed_gauge_pressure"]
)
def test_cloth_pneumatic_round_trip_and_descriptor(mode: str) -> None:
    """Keep cavity law and physical parameters through config serialization."""
    gas = {
        "mode": mode,
        "reference_absolute_pressure": 117325.0,
        "ambient_pressure": 101325.0,
        "target_volume": 2.4e-4,
        "volume_stiffness": 2000.0,
        "bulk_damping": 3e6,
        "max_absolute_pressure": 5e5,
        "heat_capacity_ratio": 1.4,
        "min_volume_ratio": 0.05,
        "prescribed_gauge_pressure": 16000.0,
    }
    cfg = SurfaceDeformableObjectCfg.from_dict(
        {"uid": "pouch", "shape": {"fpath": "pouch.obj"}, "attrs": {"pneumatic": gas}}
    )
    restored = SurfaceDeformableObjectCfg.from_dict(cfg.to_dict())
    descriptor, _ = surface_deformable_desc_from_cfg(restored)
    assert restored.attrs.pneumatic == gas
    for name, value in gas.items():
        assert getattr(descriptor.physics.pneumatic, name) == value


def test_ordinary_cloth_does_not_require_pneumatic_support(monkeypatch) -> None:
    """Omitting a cavity remains compatible with wheels lacking its descriptor."""
    import dexsim.spawn

    monkeypatch.delattr(dexsim.spawn, "PneumaticPhysicsDesc")
    cfg = SurfaceDeformableObjectCfg(uid="cloth", shape=MeshCfg(fpath="cloth.obj"))
    descriptor, _ = surface_deformable_desc_from_cfg(cfg)
    assert descriptor.physics.pneumatic is None


def test_cha_surface_model_uses_explicit_panels() -> None:
    from dexsim import spawn

    if not hasattr(spawn, "NewtonCHAClothMaterialDesc"):
        pytest.skip("Requires DexSim CHA panel materials.")
    cfg = SurfaceDeformableObjectCfg.from_dict(
        {
            "uid": "panel",
            "model": {
                "kind": "triangle_surface",
                "shape": {
                    "vertices": [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]],
                    "triangles": [[0, 1, 2]],
                },
                "attrs": {
                    "density": 0.3,
                    "newton_cha": {
                        "panel_vertices": [[0, 0], [0.1, 0], [0, 0.1]],
                        "panel_triangles": [[0, 1, 2]],
                        "stretch": [10, 20, 30],
                        "bending": [1, 2, 3],
                    },
                },
            },
        }
    )
    restored = SurfaceDeformableObjectCfg.from_dict(cfg.to_dict())
    desc, _ = surface_deformable_desc_from_cfg(restored, newton_solver_type="dexunicha")
    assert desc.physics.surface_density == 0.3
    assert desc.physics.newton_cha.stretch == (10, 20, 30)
    with pytest.raises(ValueError, match="requires DexUniCHA"):
        surface_deformable_desc_from_cfg(restored, newton_solver_type="dexuni")


def test_explicit_cavity_rejects_unsupported_wheel(monkeypatch) -> None:
    """Never silently discard requested gas physics on an older SDK."""
    import dexsim.spawn

    monkeypatch.delattr(dexsim.spawn, "PneumaticPhysicsDesc")
    cfg = SurfaceDeformableObjectCfg.from_dict(
        {"uid": "pouch", "shape": {"fpath": "pouch.obj"}, "attrs": {"pneumatic": {}}}
    )
    with pytest.raises(NotImplementedError, match="PneumaticPhysicsDesc"):
        surface_deformable_desc_from_cfg(cfg)


@pytest.mark.parametrize(
    "gas, error",
    [
        ({"reference_absolute_pressure": float("nan")}, ValueError),
        ({"bulk_damping": -1.0}, ValueError),
        ({"mode": "unknown"}, ValueError),
        ({"reference_pressure_typo": 1.0}, TypeError),
        (True, TypeError),
    ],
)
def test_cloth_cavity_rejects_invalid_parameters(gas: object, error: type) -> None:
    """Validate gas parameters before committing native scene resources."""
    cfg = SurfaceDeformableObjectCfg.from_dict(
        {"uid": "pouch", "shape": {"fpath": "pouch.obj"}, "attrs": {"pneumatic": gas}}
    )
    with pytest.raises(error):
        surface_deformable_desc_from_cfg(cfg)


@pytest.mark.parametrize("angle", [None, 0.0, 0.35, -0.4])
def test_cloth_rest_angle_round_trip_and_descriptor(angle: float | None) -> None:
    """Preserve inferred or authored signed rest angles through config lowering."""
    cfg = SurfaceDeformableObjectCfg.from_dict(
        {
            "uid": "shirt",
            "shape": {"fpath": "shirt.obj"},
            "attrs": {"edge_rest_angle": angle},
        }
    )
    restored = SurfaceDeformableObjectCfg.from_dict(cfg.to_dict())
    assert restored.attrs.edge_rest_angle == angle
    descriptor, _ = surface_deformable_desc_from_cfg(restored)
    assert descriptor.physics.edge_rest_angle == angle


@pytest.mark.parametrize("angle", [float("nan"), float("inf"), -float("inf")])
def test_cloth_rest_angle_rejects_nonfinite_values(angle: float) -> None:
    """Reject invalid rest geometry before creating native scene resources."""
    cfg = SurfaceDeformableObjectCfg.from_dict(
        {
            "uid": "shirt",
            "shape": {"fpath": "shirt.obj"},
            "attrs": {"edge_rest_angle": angle},
        }
    )
    with pytest.raises(ValueError, match="edge_rest_angle.*finite"):
        surface_deformable_desc_from_cfg(cfg)


@pytest.mark.parametrize("topology", ["volume", "surface"])
def test_surface_coefficients_compile_without_changing_values(topology: str) -> None:
    cls = (
        VolumeDeformableObjectCfg
        if topology == "volume"
        else SurfaceDeformableObjectCfg
    )
    compile_cfg = (
        volume_deformable_desc_from_cfg
        if topology == "volume"
        else surface_deformable_desc_from_cfg
    )
    values = {
        "tri_ke": 12.0,
        "tri_ka": 13.0,
        "tri_kd": 14.0,
        "tri_drag": 15.0,
        "tri_lift": 16.0,
        "edge_ke": 17.0,
        "edge_kd": 18.0,
    }
    cfg = cls.from_dict(
        {
            "uid": "body",
            "shape": {"fpath": "mesh.obj"},
            "attrs": {"surface_props": values},
        }
    )
    desc, _ = compile_cfg(cfg)
    for field, value in values.items():
        native_field = f"surface_{field}" if topology == "volume" else field
        assert getattr(desc.physics, native_field) == value


@pytest.mark.parametrize("topology", ["volume", "surface"])
def test_deformable_contact_material_reaches_native_descriptor(topology: str) -> None:
    cfg_type = (
        VolumeDeformableObjectCfg
        if topology == "volume"
        else SurfaceDeformableObjectCfg
    )
    compile_cfg = (
        volume_deformable_desc_from_cfg
        if topology == "volume"
        else surface_deformable_desc_from_cfg
    )
    material = {"stiffness": 3000.0, "damping": 0.2, "dynamic_friction": 0.7}
    cfg = cfg_type.from_dict(
        {
            "uid": "body",
            "shape": {"fpath": "mesh.obj"},
            "attrs": {"contact_material": material},
        }
    )

    desc, _ = compile_cfg(cfg_type.from_dict(cfg.to_dict()))
    native = desc.physics.contact_material
    assert native.stiffness == pytest.approx(material["stiffness"])
    assert native.damping == pytest.approx(material["damping"])
    assert native.dynamic_friction == pytest.approx(material["dynamic_friction"])


def test_volume_elasticity_uses_short_names() -> None:
    cfg = VolumeDeformableObjectCfg.from_dict(
        {
            "uid": "body",
            "shape": {"fpath": "mesh.obj"},
            "attrs": {"youngs": 1000.0, "poissons": 0.3},
        }
    )
    desc, _ = volume_deformable_desc_from_cfg(cfg)
    assert desc.physics.k_mu == pytest.approx(1000.0 / (2.0 * 1.3))
    assert desc.physics.k_lambda == pytest.approx(1000.0 * 0.3 / (1.3 * 0.4))
    assert "youngs" in cfg.attrs.to_dict() and "poissons" in cfg.attrs.to_dict()


@pytest.mark.parametrize(
    "cfg_type, values",
    [
        (VolumeDeformableObjectCfg, {"physical_attr": {}}),
        (VolumeDeformableObjectCfg, {"voxel_attr": {}}),
        (sim_cfg.VolumeDeformablePhysicsCfg, {"youngs_modulus": 1.0}),
        (sim_cfg.VolumeDeformablePhysicsCfg, {"poissons_ratio": 0.3}),
        (sim_cfg.VolumeDeformablePhysicsCfg, {"surface_tri_ke": 1.0}),
        (sim_cfg.SurfaceDeformablePhysicsCfg, {"tri_ke": 1.0}),
    ],
)
def test_only_current_config_keywords_are_accepted(cfg_type, values) -> None:
    with pytest.raises(TypeError):
        cfg_type(**values)


@pytest.mark.parametrize("topology", ["volume", "surface"])
@pytest.mark.usefixtures("requires_particle_contact_material")
def test_particle_contact_material_round_trip_and_lowering(topology) -> None:
    values = {"stiffness": 5e4, "damping": 0.05, "dynamic_friction": 0.7}
    cls = (
        VolumeDeformableObjectCfg
        if topology == "volume"
        else SurfaceDeformableObjectCfg
    )
    cfg = cls.from_dict(
        {
            "uid": "particles",
            "shape": {
                "shape_type": "Mesh",
                "fpath": "particles.obj",
            },
            "attrs": {"contact_material": values},
        }
    )
    restored = cls.from_dict(cfg.to_dict())
    assert restored.attrs.contact_material == values
    lower = (
        volume_deformable_desc_from_cfg
        if topology == "volume"
        else surface_deformable_desc_from_cfg
    )
    desc, _ = lower(restored)
    assert desc.physics.contact_material.stiffness == values["stiffness"]
    assert desc.physics.contact_material.damping == values["damping"]
    assert desc.physics.contact_material.dynamic_friction == values["dynamic_friction"]


@pytest.mark.parametrize("property_name", ["stiffness", "damping", "dynamic_friction"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), True])
@pytest.mark.usefixtures("requires_particle_contact_material")
def test_invalid_particle_contact_material_values_fail_at_lowering(
    property_name, value
) -> None:
    cfg = SurfaceDeformableObjectCfg.from_dict(
        {
            "uid": "cloth",
            "shape": {"shape_type": "Mesh", "fpath": "cloth.obj"},
            "attrs": {"contact_material": {property_name: value}},
        }
    )
    with pytest.raises(ValueError, match=property_name):
        surface_deformable_desc_from_cfg(cfg)


def test_explicit_particle_material_rejects_unsupported_engine(monkeypatch) -> None:
    import dexsim.spawn

    monkeypatch.delattr(
        dexsim.spawn, "NewtonParticleContactMaterialDesc", raising=False
    )
    cfg = SurfaceDeformableObjectCfg.from_dict(
        {
            "uid": "cloth",
            "shape": {"shape_type": "Mesh", "fpath": "cloth.obj"},
            "attrs": {"contact_material": {"stiffness": 1e3}},
        }
    )
    with pytest.raises(RuntimeError, match="per-object particle materials"):
        surface_deformable_desc_from_cfg(cfg)


def _two_tet_mesh():
    import numpy as np

    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.25, 0.25, 0.25],
        ],
        dtype=np.float32,
    )
    tetrahedra = np.array([[0, 1, 2, 5], [1, 2, 3, 4]], dtype=np.int32)
    return vertices, tetrahedra


def test_mesh_particle_selections_follow_simulation_nodes_and_survive_round_trip():
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    model = TriangleSurfaceModelCfg(
        shape=MeshCfg(vertices=vertices, triangles=[[0, 1, 2]]),
        particle_selections={"rail": [2, 0]},
        particle_masses=[0.01, 0.02, 0.03],
    )
    cfg = SurfaceDeformableObjectCfg(uid="fabric", model=model)
    restored = SurfaceDeformableObjectCfg.from_dict(cfg.to_dict())
    desc, _ = surface_deformable_desc_from_cfg(restored)
    assert desc.particle_selections["rail"].tolist() == [2, 0]
    assert desc.particle_masses.tolist() == pytest.approx([0.01, 0.02, 0.03])
    cfg.model.particle_selections["rail"] = [0, 3]
    with pytest.raises(ValueError, match="rail"):
        surface_deformable_desc_from_cfg(cfg)
    cfg.model.particle_selections["rail"] = [0]
    cfg.model.particle_masses = [0.01, 0.02]
    with pytest.raises(ValueError, match="per node"):
        surface_deformable_desc_from_cfg(cfg)


def test_volume_explicit_tetrahedra_keep_particle_order() -> None:
    import numpy as np
    from dexsim.spawn.soft_body_meshing import extract_tet_surface_triangles

    vertices, tetrahedra = _two_tet_mesh()
    cfg = VolumeDeformableObjectCfg.from_dict(
        {
            "uid": "block",
            "shape": {"vertices": vertices, "triangles": None},
            "tetrahedra": tetrahedra.tolist(),
        }
    )
    desc, _ = volume_deformable_desc_from_cfg(cfg)

    np.testing.assert_array_equal(desc.positions, vertices)
    np.testing.assert_array_equal(desc.tetrahedra, tetrahedra)
    np.testing.assert_array_equal(
        desc.surface_triangles, extract_tet_surface_triangles(tetrahedra)
    )
    assert desc.meshing is None
    assert desc.meshing_stats.source_kind == "tet_mesh"
    assert desc.meshing_stats.particle_count == len(vertices)
    surface_ids = np.unique(desc.surface_triangles)
    np.testing.assert_array_equal(desc.mesh.vertices, vertices[surface_ids])


def test_volume_explicit_tetrahedra_accept_authored_surface() -> None:
    import numpy as np

    vertices, tetrahedra = _two_tet_mesh()
    surface = np.array([[0, 2, 1], [1, 2, 3]], dtype=np.int32)
    cfg = VolumeDeformableObjectCfg(
        uid="block",
        shape={"vertices": vertices, "triangles": surface},
        tetrahedra=tetrahedra,
    )
    desc, _ = volume_deformable_desc_from_cfg(cfg)
    np.testing.assert_array_equal(desc.surface_triangles, surface)


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"shape": {"fpath": "mesh.obj"}}, ValueError, "array-backed"),
        ({"tetrahedra": [[0, 1, 2, 9]]}, ValueError, "outside the vertices"),
        ({"tetrahedra": [[0.0, 1.0, 2.0, 3.0]]}, TypeError, "integer"),
        ({"tetrahedra": [[0, 1, 2]]}, ValueError, r"\(M, 4\)"),
        ({"tetrahedra": [[2**32, 1, 2, 3]]}, ValueError, "fit int32"),
        ({"tetrahedra": [[-(2**32), 1, 2, 3]]}, ValueError, "fit int32"),
    ],
)
def test_volume_explicit_tetrahedra_reject_invalid_input(
    overrides, error, message
) -> None:
    vertices, tetrahedra = _two_tet_mesh()
    data = {
        "uid": "block",
        "shape": {"vertices": vertices, "triangles": None},
        "tetrahedra": tetrahedra,
        **overrides,
    }
    with pytest.raises(error, match=message):
        volume_deformable_desc_from_cfg(VolumeDeformableObjectCfg.from_dict(data))


@pytest.mark.parametrize("index", [2**32, -(2**32)])
@pytest.mark.parametrize("field", ["tetrahedra", "triangles"])
def test_explicit_mesh_indices_are_checked_before_native_integer_narrowing(
    index, field
):
    import numpy as np

    vertices, tetrahedra = _two_tet_mesh()
    cfg = VolumeDeformableObjectCfg(
        uid="block",
        shape={"vertices": vertices, "triangles": None},
        tetrahedra=tetrahedra,
    )
    if field == "tetrahedra":
        # Mutating a config must not bypass validation at the native boundary.
        cfg.tetrahedra = np.array([[index, 1, 2, 3]], dtype=np.int64)
    else:
        cfg.shape.triangles = np.array([[index, 1, 2]], dtype=np.int64)
    with pytest.raises(ValueError, match="outside the vertices"):
        volume_deformable_desc_from_cfg(cfg)


def test_material_point_volume_round_trip_lowers_local_points_and_masses():
    import numpy as np
    from embodichain.lab.sim.spawn.descriptors import material_point_desc_from_cfg

    volume = VolumeDeformableObjectCfg.from_dict(
        {
            "uid": "sample",
            "init_pos": [1.0, 2.0, 3.0],
            "particle_radius": 0.025,
            "model": {
                "kind": "material_point",
                "sampling": {
                    "kind": "lattice",
                    "dims": [2, 1, 1],
                    "origin": [0.1, 0, 0],
                    "spacing": 0.05,
                },
                "physics": {"particle_masses": [0.02, 0.03], "friction": 0.4},
            },
        }
    )
    restored = VolumeDeformableObjectCfg.from_dict(volume.to_dict())
    desc, _ = material_point_desc_from_cfg(restored)
    np.testing.assert_allclose(desc.positions, [[0.1, 0, 0], [0.15, 0, 0]])
    np.testing.assert_allclose(desc.pose[:3, 3], [1, 2, 3])
    np.testing.assert_allclose(desc.particle_masses, [0.02, 0.03])
    assert desc.physics.friction == 0.4
    with pytest.raises(ValueError, match="own sampling"):
        VolumeDeformableObjectCfg.from_dict(
            {**volume.to_dict(), "tetrahedra": [[0, 1, 2, 3]]}
        )
