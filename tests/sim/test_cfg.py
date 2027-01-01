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


from dataclasses import fields

import dexsim
import numpy as np
import pytest

import embodichain.lab.sim.cfg as sim_cfg

from dexsim.engine.newton_physics import (
    NewtonCollisionPipelineCfg as SpawnNewtonCollisionPipelineCfg,
)
from dexsim.spawn import DexsimCollisionDesc, DexsimPhysicsDesc, NewtonCollisionDesc
from dexsim.types import RTRenderMode, Renderer, ToneMappingType

from embodichain.lab.sim.cfg import (
    ArticulationCfg,
    ArticulationRootPropertiesCfg,
    CollisionPropertiesCfg,
    DefaultCollisionPropertiesCfg,
    DefaultPhysicsCfg,
    DefaultRigidBodyPropertiesCfg,
    DLSSCfg,
    JointDrivePropertiesCfg,
    LinkPhysicsOverrideCfg,
    MassPropertiesCfg,
    MeshCollisionCfg,
    NewtonCollisionPipelineCfg,
    NewtonCollisionPropertiesCfg,
    NewtonJointDrivePropertiesCfg,
    NewtonPhysicsCfg,
    NewtonRigidBodyMaterialCfg,
    PhysicsBackendCfg,
    RenderCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
    RobotCfg,
    RobotPresetCfg,
    physics_cfg_for_backend,
)
from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg
from embodichain.utils import configclass


def test_cfg_package_preserves_the_public_facade() -> None:
    from embodichain.lab.sim.cfg.rigid import (
        RigidBodyPhysicsCfg as LeafRigidBodyPhysicsCfg,
    )
    from embodichain.lab.sim.cfg.robot import RobotCfg as LeafRobotCfg

    assert hasattr(sim_cfg, "__path__")
    assert not hasattr(sim_cfg, "PhysicsCfg")
    assert sim_cfg.RigidBodyPhysicsCfg is LeafRigidBodyPhysicsCfg
    assert sim_cfg.RobotCfg is LeafRobotCfg


def test_simulation_cfg_legacy_module_facades_split_domains() -> None:
    """Rendering and physics configs have dedicated modules with old aliases."""
    from embodichain.lab.sim.cfg import physics, rendering, simulation

    assert sim_cfg.RenderCfg is rendering.RenderCfg
    assert sim_cfg.DenoisingCfg is rendering.DenoisingCfg
    assert sim_cfg.NRDCfg is rendering.NRDCfg
    assert sim_cfg.NewtonPhysicsCfg is physics.NewtonPhysicsCfg
    assert sim_cfg.GPUMemoryCfg is physics.GPUMemoryCfg
    assert simulation.RenderCfg is rendering.RenderCfg
    assert simulation.NewtonPhysicsCfg is physics.NewtonPhysicsCfg


def test_articulation_cfg_defaults_to_preserving_asset_physics() -> None:
    """Generic articulations do not author source drive properties."""
    articulation_cfg = ArticulationCfg()

    assert articulation_cfg.joint_drive_props is None
    assert articulation_cfg.resolve_asset_physics_mode() == "preserve"


def test_articulation_cfg_uses_grouped_physics_fields_only() -> None:
    field_names = {item.name for item in fields(ArticulationCfg)}
    root_props = ArticulationCfg().root_props

    assert {
        "fix_base",
        "disable_self_collision",
        "sleep_threshold",
        "min_position_iters",
        "min_velocity_iters",
        "articulation_props",
        "drive_pros",
        "joint_props",
    }.isdisjoint(field_names)
    assert root_props == ArticulationRootPropertiesCfg()
    assert root_props.fixed_base is None
    assert root_props.self_collision_enabled is None


@pytest.mark.parametrize(
    "field_name",
    [
        "fix_base",
        "disable_self_collision",
        "sleep_threshold",
        "min_position_iters",
        "min_velocity_iters",
        "articulation_props",
        "drive_pros",
        "joint_props",
    ],
)
def test_removed_articulation_fields_fail_with_migration_target(
    field_name: str,
) -> None:
    with pytest.raises(ValueError, match=f"{field_name} ->"):
        ArticulationCfg.from_dict({field_name: True})

    with pytest.raises(ValueError, match=f"{field_name} ->"):
        merge_robot_cfg(RobotCfg(), {field_name: True})


def test_physics_cfg_factory_rejects_noncanonical_backend_names() -> None:
    with pytest.raises(ValueError, match="expected 'default' or 'newton'"):
        physics_cfg_for_backend("alternate")  # type: ignore[arg-type]


def test_articulation_cfg_parses_sparse_drive_overrides() -> None:
    """Unspecified drive fields remain source-owned."""
    articulation_cfg = ArticulationCfg.from_dict(
        {"joint_drive_props": {"stiffness": 0.0, "damping": 0.0}}
    )

    assert articulation_cfg.joint_drive_props.drive_type is None
    assert articulation_cfg.joint_drive_props.stiffness == 0.0
    assert articulation_cfg.joint_drive_props.damping == 0.0
    assert articulation_cfg.joint_drive_props.max_effort is None


def test_robot_cfg_defaults_to_portable_position_velocity_drive() -> None:
    """The original force drive resolves to position+velocity targets."""
    robot_cfg = RobotCfg()

    assert robot_cfg.joint_drive_props.drive_type == "force"
    assert robot_cfg.joint_drive_props.target_mode is None
    assert robot_cfg.joint_drive_props._resolve_modes() == (
        "position_velocity",
        "force",
    )
    assert robot_cfg.resolve_asset_physics_mode() == "overlay"


def test_robot_cfg_partial_drive_properties_preserve_portable_drive() -> None:
    """Partial robot drive overrides retain the original force mode."""
    robot_cfg = RobotCfg.from_dict(
        {"joint_drive_props": {"stiffness": 0.0, "damping": 0.0}}
    )

    assert robot_cfg.joint_drive_props.drive_type == "force"
    assert robot_cfg.joint_drive_props.target_mode is None
    assert robot_cfg.joint_drive_props._resolve_modes() == (
        "position_velocity",
        "force",
    )


def test_drive_type_override_replaces_robot_force_default() -> None:
    override = {"joint_drive_props": {"drive_type": "none"}}
    robot_cfg = RobotCfg.from_dict(override)
    merged_cfg = merge_robot_cfg(RobotCfg(), override)

    for cfg in (robot_cfg, merged_cfg):
        assert cfg.joint_drive_props.target_mode is None
        assert cfg.joint_drive_props.drive_type == "none"
        assert cfg.joint_drive_props._resolve_modes() == ("none", "none")


def test_common_target_mode_does_not_require_newton_subclass() -> None:
    articulation_cfg = ArticulationCfg.from_dict(
        {
            "joint_drive_props": {
                "target_mode": "effort",
                "drive_type": "force",
            }
        }
    )

    assert type(articulation_cfg.joint_drive_props) is JointDrivePropertiesCfg
    assert articulation_cfg.joint_drive_props.target_mode == "effort"
    assert articulation_cfg.joint_drive_props.drive_type == "force"


def test_asset_physics_policy_uses_explicit_modes() -> None:
    rigid_cfg = RigidObjectCfg()
    articulation_cfg = ArticulationCfg()
    robot_cfg = RobotCfg()
    overlay_cfg = ArticulationCfg(asset_physics_mode="overlay")

    assert rigid_cfg.asset_physics_mode == "preserve"
    assert rigid_cfg.resolve_asset_physics_mode() == "preserve"
    assert articulation_cfg.asset_physics_mode == "preserve"
    assert articulation_cfg.resolve_asset_physics_mode() == "preserve"
    assert robot_cfg.asset_physics_mode == "overlay"
    assert robot_cfg.resolve_asset_physics_mode() == "overlay"
    assert overlay_cfg.resolve_asset_physics_mode() == "overlay"

    invalid_cfg = RigidObjectCfg(asset_physics_mode="replace")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must be 'preserve' or 'overlay'"):
        invalid_cfg.resolve_asset_physics_mode()


def test_articulation_cfg_parses_polymorphic_newton_joint_drive() -> None:
    articulation_cfg = ArticulationCfg.from_dict(
        {
            "joint_drive_props": {
                "backend": "newton",
                "stiffness": {"arm_.*": 25.0},
                "target_mode": "position",
            }
        }
    )

    assert articulation_cfg.joint_drive_props.drive_type is None
    assert isinstance(articulation_cfg.joint_drive_props, NewtonJointDrivePropertiesCfg)
    assert articulation_cfg.joint_drive_props.stiffness == {"arm_.*": 25.0}
    assert articulation_cfg.joint_drive_props.target_mode == "position"


def test_joint_drive_from_dict_preserves_newton_subclass_defaults() -> None:
    defaults = NewtonJointDrivePropertiesCfg(
        stiffness=10.0,
        target_mode="position",
    )

    cfg = JointDrivePropertiesCfg.from_dict(
        {"damping": 4.0},
        defaults=defaults,
    )

    assert isinstance(cfg, NewtonJointDrivePropertiesCfg)
    assert cfg.stiffness == 10.0
    assert cfg.damping == 4.0
    assert cfg.target_mode == "position"


def test_robot_cfg_merge_preserves_typed_backend_property_configs() -> None:
    base = RobotCfg(
        joint_drive_props=NewtonJointDrivePropertiesCfg(
            stiffness=10.0,
            target_mode="position",
        ),
        attrs=RigidBodyPhysicsCfg(
            collision_props=NewtonCollisionPropertiesCfg(margin=0.01),
            material_props=NewtonRigidBodyMaterialCfg(ke=1000.0),
        ),
    )

    merged = merge_robot_cfg(
        base,
        {
            "joint_drive_props": {"backend": "newton", "damping": 4.0},
            "attrs": {"material_props": {"backend": "newton", "kd": 50.0}},
        },
    )

    assert isinstance(merged.joint_drive_props, NewtonJointDrivePropertiesCfg)
    assert merged.joint_drive_props.stiffness == 10.0
    assert merged.joint_drive_props.damping == 4.0
    assert merged.joint_drive_props.target_mode == "position"
    assert isinstance(merged.attrs, RigidBodyPhysicsCfg)
    assert isinstance(merged.attrs.material_props, NewtonRigidBodyMaterialCfg)
    assert merged.attrs.material_props.ke == 1000.0
    assert merged.attrs.material_props.kd == 50.0


@pytest.mark.parametrize("named_link", [False, True])
@pytest.mark.parametrize("friction", [None, 0.0])
def test_legacy_contact_promotion_preserves_portable_robot_defaults(
    named_link: bool,
    friction: float | None,
) -> None:
    from embodichain.lab.sim.cfg import (
        CollisionPropertiesCfg,
        RigidBodyMaterialCfg,
        RigidBodyPhysicsCfg,
        LinkPhysicsOverrideCfg,
        RobotCfg,
        NewtonCollisionPropertiesCfg,
        NewtonRigidBodyMaterialCfg,
    )
    from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg

    attrs = RigidBodyPhysicsCfg(
        collision_props=CollisionPropertiesCfg(contact_offset=0.1, rest_offset=0.04),
        material_props=RigidBodyMaterialCfg(dynamic_friction=0.73),
    )
    cfg = RobotCfg(
        attrs=attrs.copy(),
        link_attrs={
            "tip": LinkPhysicsOverrideCfg(
                link_names_expr=["tip"],
                attrs=attrs.copy(),
            )
        },
    )
    overlay = {"attrs": {"collision_props": {"solref": [0.002, 1.0]}}}
    if friction is not None:
        overlay["attrs"]["material_props"] = {"dynamic_friction": friction}
    override = {"link_attrs": {"tip": overlay}} if named_link else overlay
    with pytest.warns(DeprecationWarning, match="material_props"):
        merged = merge_robot_cfg(cfg, override)
    result = merged.link_attrs["tip"].attrs if named_link else merged.attrs
    assert isinstance(result.collision_props, NewtonCollisionPropertiesCfg)
    assert isinstance(result.material_props, NewtonRigidBodyMaterialCfg)
    assert result.collision_props.contact_offset == pytest.approx(0.1)
    assert result.collision_props.rest_offset == pytest.approx(0.04)
    assert result.material_props.dynamic_friction == pytest.approx(
        0.73 if friction is None else friction
    )
    assert result.material_props.solref == pytest.approx([0.002, 1.0])


def test_robot_cfg_merge_preserves_sparse_link_physics_defaults() -> None:
    base = RobotCfg(
        link_attrs={
            "gripper_contacts": LinkPhysicsOverrideCfg(
                link_names_expr=["finger_.*"],
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(condim=4),
                    material_props=NewtonRigidBodyMaterialCfg(
                        ke=40000.0,
                        kd=400.0,
                        torsional_friction=0.1,
                    ),
                ),
            )
        }
    )

    merged = merge_robot_cfg(
        base,
        {
            "link_attrs": {
                "gripper_contacts": {
                    "attrs": {
                        "material_props": {
                            "backend": "newton",
                            "kd": 800.0,
                        }
                    }
                }
            }
        },
    )

    group = merged.link_attrs["gripper_contacts"]
    assert group.link_names_expr == ["finger_.*"]
    assert isinstance(group.attrs.collision_props, NewtonCollisionPropertiesCfg)
    assert group.attrs.collision_props.condim == 4
    assert isinstance(group.attrs.material_props, NewtonRigidBodyMaterialCfg)
    assert group.attrs.material_props.ke == pytest.approx(40000.0)
    assert group.attrs.material_props.kd == pytest.approx(800.0)
    assert group.attrs.material_props.torsional_friction == pytest.approx(0.1)


def test_robot_cfg_merge_portable_link_fields_preserve_newton_defaults() -> None:
    base = RobotCfg(
        link_attrs={
            "gripper_contacts": LinkPhysicsOverrideCfg(
                link_names_expr=["finger_.*"],
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(condim=4),
                    material_props=NewtonRigidBodyMaterialCfg(
                        ke=40000.0,
                        kd=400.0,
                    ),
                ),
            )
        }
    )

    merged = merge_robot_cfg(
        base,
        {
            "link_attrs": {
                "gripper_contacts": {
                    "attrs": {
                        "collision_props": {"collision_enabled": False},
                        "material_props": {"dynamic_friction": 0.8},
                    }
                }
            }
        },
    )

    group = merged.link_attrs["gripper_contacts"]
    assert isinstance(group.attrs.collision_props, NewtonCollisionPropertiesCfg)
    assert group.attrs.collision_props.collision_enabled is False
    assert group.attrs.collision_props.condim == 4
    assert group.attrs.collision_props.contact_offset is None
    assert group.attrs.collision_props.rest_offset is None
    assert isinstance(group.attrs.material_props, NewtonRigidBodyMaterialCfg)
    assert group.attrs.material_props.dynamic_friction == pytest.approx(0.8)
    assert group.attrs.material_props.ke == pytest.approx(40000.0)
    assert group.attrs.material_props.kd == pytest.approx(400.0)


def test_robot_cfg_merge_preserves_explicit_link_contact_envelope() -> None:
    base = RobotCfg(
        link_attrs={
            "gripper_contacts": LinkPhysicsOverrideCfg(
                link_names_expr=["finger_.*"],
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(
                        contact_offset=0.009,
                        rest_offset=0.003,
                    )
                ),
            )
        }
    )

    merged = merge_robot_cfg(
        base,
        {
            "link_attrs": {
                "gripper_contacts": {
                    "attrs": {"collision_props": {"collision_enabled": False}}
                }
            }
        },
    )

    collision_props = merged.link_attrs["gripper_contacts"].attrs.collision_props
    assert collision_props.contact_offset == pytest.approx(0.009)
    assert collision_props.rest_offset == pytest.approx(0.003)


def test_robot_cfg_merge_preserves_top_level_newton_contact_envelope() -> None:
    base = RobotCfg(
        attrs=RigidBodyPhysicsCfg(
            collision_props=NewtonCollisionPropertiesCfg(
                contact_offset=0.009,
                rest_offset=0.003,
            )
        )
    )

    merged = merge_robot_cfg(
        base,
        {"attrs": {"collision_props": {"collision_enabled": False}}},
    )

    collision_props = merged.attrs.collision_props
    assert collision_props.contact_offset == pytest.approx(0.009)
    assert collision_props.rest_offset == pytest.approx(0.003)


def test_robot_cfg_merge_applies_explicit_link_contact_envelope_override() -> None:
    base = RobotCfg(
        link_attrs={
            "gripper_contacts": LinkPhysicsOverrideCfg(
                link_names_expr=["finger_.*"],
                attrs=RigidBodyPhysicsCfg(
                    collision_props=NewtonCollisionPropertiesCfg(
                        contact_offset=0.009,
                        rest_offset=0.003,
                    )
                ),
            )
        }
    )

    merged = merge_robot_cfg(
        base,
        {
            "link_attrs": {
                "gripper_contacts": {
                    "attrs": {
                        "collision_props": {
                            "contact_offset": 0.006,
                            "rest_offset": 0.002,
                        }
                    }
                }
            }
        },
    )

    collision_props = merged.link_attrs["gripper_contacts"].attrs.collision_props
    assert collision_props.contact_offset == pytest.approx(0.006)
    assert collision_props.rest_offset == pytest.approx(0.002)


def test_robot_cfg_merge_adds_link_physics_group_without_replacing_defaults() -> None:
    base = RobotCfg(
        link_attrs={
            "gripper_contacts": LinkPhysicsOverrideCfg(link_names_expr=["finger_.*"])
        }
    )

    merged = merge_robot_cfg(
        base,
        {
            "link_attrs": {
                "tool_contacts": {
                    "link_names_expr": ["tool"],
                    "attrs": {
                        "material_props": {
                            "backend": "newton",
                            "ke": 1000.0,
                        }
                    },
                }
            }
        },
    )

    assert set(merged.link_attrs) == {"gripper_contacts", "tool_contacts"}
    assert merged.link_attrs["tool_contacts"].link_names_expr == ["tool"]


def test_robot_cfg_merge_empty_link_physics_mapping_is_noop() -> None:
    base = RobotCfg(
        link_attrs={
            "gripper_contacts": LinkPhysicsOverrideCfg(link_names_expr=["finger_.*"])
        }
    )

    merged = merge_robot_cfg(base, {"link_attrs": {}})

    assert set(merged.link_attrs) == {"gripper_contacts"}


def test_robot_cfg_merge_empty_link_physics_mapping_preserves_none() -> None:
    base = RobotCfg(link_attrs=None)

    merged = merge_robot_cfg(base, {"link_attrs": {}})

    assert merged.link_attrs is None


def test_robot_cfg_merge_null_link_physics_group_removes_only_that_group() -> None:
    base = RobotCfg(
        link_attrs={
            "gripper_contacts": LinkPhysicsOverrideCfg(link_names_expr=["finger_.*"]),
            "tool_contacts": LinkPhysicsOverrideCfg(link_names_expr=["tool"]),
        }
    )

    merged = merge_robot_cfg(
        base,
        {"link_attrs": {"gripper_contacts": None}},
    )

    assert set(merged.link_attrs) == {"tool_contacts"}


def test_robot_cfg_merge_null_link_physics_mapping_clears_defaults() -> None:
    base = RobotCfg(
        link_attrs={
            "gripper_contacts": LinkPhysicsOverrideCfg(link_names_expr=["finger_.*"])
        }
    )

    merged = merge_robot_cfg(base, {"link_attrs": None})

    assert merged.link_attrs is None


def test_rigid_physics_uses_one_slot_per_physical_concept() -> None:
    """Backend blocks and geometry cooking are not parallel physics owners."""
    assert {item.name for item in fields(RigidBodyPhysicsCfg)} == {
        "mass_props",
        "rigid_props",
        "collision_props",
        "material_props",
    }
    assert issubclass(DefaultCollisionPropertiesCfg, CollisionPropertiesCfg)
    assert issubclass(NewtonCollisionPropertiesCfg, CollisionPropertiesCfg)
    assert issubclass(NewtonRigidBodyMaterialCfg, RigidBodyMaterialCfg)
    assert issubclass(NewtonJointDrivePropertiesCfg, JointDrivePropertiesCfg)
    for removed_name in (
        "DefaultRigidBodyPhysicsCfg",
        "NewtonRigidBodyPhysicsCfg",
        "MeshCollisionPropertiesCfg",
        "NewtonMeshCollisionPropertiesCfg",
    ):
        assert not hasattr(sim_cfg, removed_name)


def test_backend_property_groups_track_dexsim_spawn_descriptors() -> None:
    def names(config_type: type) -> set[str]:
        return {item.name for item in fields(config_type)}

    assert names(DefaultRigidBodyPropertiesCfg) == names(DexsimPhysicsDesc)
    default_collision_fields = (
        (names(CollisionPropertiesCfg) - {"collision_enabled"})
        | (names(DefaultCollisionPropertiesCfg) - names(CollisionPropertiesCfg))
        | names(RigidBodyMaterialCfg)
    )
    assert default_collision_fields == names(DexsimCollisionDesc)

    newton_fields = (
        names(NewtonCollisionPropertiesCfg) - names(CollisionPropertiesCfg)
    ) | (names(NewtonRigidBodyMaterialCfg) - names(RigidBodyMaterialCfg))
    newton_fields.remove("torsional_friction")
    newton_fields.remove("rolling_friction")
    newton_fields.update(
        {
            "mu",
            "restitution",
            "mu_torsional",
            "mu_rolling",
            "is_hydroelastic",
            "sdf_narrow_band_range",
            "sdf_target_voxel_size",
            "sdf_max_resolution",
            "sdf_texture_format",
            "force_sdf",
            "sdf_padding",
        }
    )
    intentionally_unowned_shape_fields = {
        "is_solid",
        "collision_group",
        "collision_filter_parent",
        "is_visible",
        "is_site",
        # Asset-loading adapter option, not a native ShapeConfig parameter.
        "use_native_mesh_loader",
        "convert_to_heightfield",
        "heightfield_resolution",
        "max_hull_vertices",  # Mesh cooking is outside rigid-body physics.
    }
    # Raw MuJoCo parameters are capability-gated for older SDK builds; they
    # become normal descriptor fields once the bundled SDK patch is applied.
    optional_native_fields = {"solref", "solimp", "solmix"} - names(NewtonCollisionDesc)
    assert (
        newton_fields - optional_native_fields
        == names(NewtonCollisionDesc) - intentionally_unowned_shape_fields
    )

    assert names(NewtonCollisionPipelineCfg) - {"soft_contact_margin"} == names(
        SpawnNewtonCollisionPipelineCfg
    ) - {"requires_grad", "soft_contact_gap", "soft_contact_margin"}


def test_rigid_physics_from_dict_selects_backend_subclasses() -> None:
    cfg = RigidBodyPhysicsCfg.from_dict(
        {
            "mass_props": {"mass": 2.0},
            "rigid_props": {"backend": "default", "has_gravity": False},
            "collision_props": {"backend": "newton", "margin": 0.01},
            "material_props": {
                "backend": "newton",
                "dynamic_friction": 0.4,
                "ke": 1000.0,
            },
        }
    )

    assert isinstance(cfg.mass_props, MassPropertiesCfg)
    assert isinstance(cfg.rigid_props, DefaultRigidBodyPropertiesCfg)
    assert isinstance(cfg.collision_props, NewtonCollisionPropertiesCfg)
    assert isinstance(cfg.material_props, NewtonRigidBodyMaterialCfg)


def test_recompute_inertia_is_a_mass_property() -> None:
    cfg = RigidBodyPhysicsCfg.from_dict(
        {"mass_props": {"mass": 2.0, "recompute_inertia": True}}
    )

    assert "replace_inertial" not in {
        item.name for item in fields(LinkPhysicsOverrideCfg)
    }
    assert cfg.mass_props.recompute_inertia is True
    assert cfg.to_dict()["mass_props"]["recompute_inertia"] is True

    link_cfg = LinkPhysicsOverrideCfg.from_dict(
        {
            "link_names_expr": ["finger_.*"],
            "attrs": {"mass_props": {"recompute_inertia": True}},
        }
    )
    assert link_cfg.attrs.mass_props.recompute_inertia is True

    with pytest.raises(ValueError, match="attrs.mass_props.recompute_inertia"):
        LinkPhysicsOverrideCfg.from_dict(
            {
                "link_names_expr": ["finger_.*"],
                "replace_inertial": True,
            }
        )


@pytest.mark.parametrize(
    ("removed_field", "replacement"),
    [
        ("default_props", "polymorphic property slot"),
        ("newton_props", "polymorphic property slot"),
        ("mesh_collision_props", "MeshCfg.collision"),
    ],
)
def test_rigid_physics_rejects_removed_parallel_owners(
    removed_field: str,
    replacement: str,
) -> None:
    with pytest.raises(ValueError, match=replacement):
        RigidBodyPhysicsCfg.from_dict({removed_field: {}})


def test_articulation_cfg_parses_joint_drive_and_dynamics() -> None:
    cfg = ArticulationCfg.from_dict(
        {
            "joint_drive_props": {
                "stiffness": 12.0,
                "max_effort": 20.0,
                "friction": {"arm_.*": 0.2},
            },
        }
    )

    assert cfg.joint_drive_props.stiffness == pytest.approx(12.0)
    assert cfg.joint_drive_props.max_effort == pytest.approx(20.0)
    assert cfg.joint_drive_props.friction == {"arm_.*": 0.2}


def test_robot_cfg_merge_composes_single_slot_and_joint_drive_properties() -> None:
    base = RobotCfg(
        attrs=RigidBodyPhysicsCfg(
            rigid_props=DefaultRigidBodyPropertiesCfg(linear_damping=0.1),
        ),
        joint_drive_props=JointDrivePropertiesCfg(
            max_effort={"arm": 10.0},
            friction=0.1,
        ),
    )

    merged = merge_robot_cfg(
        base,
        {
            "attrs": {
                "rigid_props": {
                    "backend": "default",
                    "angular_damping": 0.2,
                },
            },
            "joint_drive_props": {
                "max_effort": {"wrist": 20.0},
                "armature": 0.3,
            },
        },
    )

    assert merged.attrs.rigid_props.linear_damping == pytest.approx(0.1)
    assert merged.attrs.rigid_props.angular_damping == pytest.approx(0.2)
    assert merged.joint_drive_props.max_effort == {"arm": 10.0, "wrist": 20.0}
    assert merged.joint_drive_props.friction == pytest.approx(0.1)
    assert merged.joint_drive_props.armature == pytest.approx(0.3)


def test_portable_collision_envelope_round_trips_as_common_config() -> None:
    cfg = RigidBodyPhysicsCfg.from_dict(
        {
            "collision_props": {
                "collision_enabled": True,
                "contact_offset": 0.01,
                "rest_offset": 0.002,
            }
        }
    )

    assert type(cfg.collision_props) is CollisionPropertiesCfg
    assert cfg.to_dict()["collision_props"] == {
        "collision_enabled": True,
        "contact_offset": 0.01,
        "rest_offset": 0.002,
    }


def test_portable_collision_envelope_uses_the_shared_default_profile() -> None:
    common = CollisionPropertiesCfg()

    assert common.contact_offset == pytest.approx(0.002)
    assert common.rest_offset == pytest.approx(0.0)
    assert DefaultCollisionPropertiesCfg().contact_offset is None
    assert DefaultCollisionPropertiesCfg().rest_offset is None
    assert NewtonCollisionPropertiesCfg().contact_offset is None
    assert NewtonCollisionPropertiesCfg().rest_offset is None


@configclass
class _RobotPhysicsPresetCfg(RobotPresetCfg):
    default: RobotCfg = RobotCfg(uid="default")
    newton: RobotCfg = RobotCfg(uid="newton")
    newton_xpbd: RobotCfg = RobotCfg(uid="newton_xpbd")


def test_robot_preset_selects_complete_backend_and_solver_variants() -> None:
    preset = _RobotPhysicsPresetCfg()

    default_cfg = preset.resolve(DefaultPhysicsCfg())
    newton_cfg = preset.resolve(NewtonPhysicsCfg())
    xpbd_cfg = preset.resolve(NewtonPhysicsCfg(solver_cfg={"solver_type": "xpbd"}))

    assert default_cfg.uid == "default"
    assert newton_cfg.uid == "newton"
    assert xpbd_cfg.uid == "newton_xpbd"
    assert default_cfg is not preset.default


@configclass
class _CommonRobotPresetCfg(RobotPresetCfg):
    default: RobotCfg = RobotCfg(uid="portable")


def test_robot_preset_falls_back_to_one_portable_definition() -> None:
    preset = _CommonRobotPresetCfg()

    assert preset.resolve(DefaultPhysicsCfg()).uid == "portable"
    assert preset.resolve(NewtonPhysicsCfg()).uid == "portable"


@configclass
class _NewtonSolverAliasRobotPresetCfg(RobotPresetCfg):
    default: RobotCfg = RobotCfg(uid="fallback")
    newton_mjwarp: RobotCfg = RobotCfg(uid="mjwarp")


def test_robot_preset_accepts_newton_solver_alias() -> None:
    preset = _NewtonSolverAliasRobotPresetCfg()

    assert preset.resolve(DefaultPhysicsCfg()).uid == "fallback"
    assert preset.resolve(NewtonPhysicsCfg()).uid == "mjwarp"
    assert (
        preset.resolve(NewtonPhysicsCfg(solver_cfg={"solver_type": "mjwarp"})).uid
        == "mjwarp"
    )


@configclass
class _UnsupportedRobotPresetCfg(RobotPresetCfg):
    default: RobotCfg = RobotCfg(uid="default")
    alternate: RobotCfg = RobotCfg(uid="alternate")


def test_robot_preset_rejects_noncanonical_backend_names() -> None:
    with pytest.raises(TypeError, match="unsupported preset name"):
        _UnsupportedRobotPresetCfg().resolve(DefaultPhysicsCfg())


def test_backend_property_configs_round_trip_without_losing_subclasses() -> None:
    cfg = RigidBodyPhysicsCfg(
        collision_props=NewtonCollisionPropertiesCfg(margin=0.01),
        material_props=NewtonRigidBodyMaterialCfg(ke=1000.0),
    )

    serialized = cfg.to_dict()
    restored = RigidBodyPhysicsCfg.from_dict(serialized)

    assert serialized["rigid_props"] is None
    assert serialized["collision_props"]["backend"] == "newton"
    assert serialized["material_props"]["backend"] == "newton"
    assert isinstance(restored.collision_props, NewtonCollisionPropertiesCfg)
    assert isinstance(restored.material_props, NewtonRigidBodyMaterialCfg)


def test_default_property_configs_use_the_default_discriminator() -> None:
    cfg = RigidBodyPhysicsCfg(
        rigid_props=DefaultRigidBodyPropertiesCfg(linear_damping=0.2),
        collision_props=DefaultCollisionPropertiesCfg(
            contact_offset=0.01,
            disable_strong_friction=True,
        ),
        material_props=RigidBodyMaterialCfg(dynamic_friction=0.5),
    )

    serialized = cfg.to_dict()
    restored = RigidBodyPhysicsCfg.from_dict(serialized)

    assert serialized["rigid_props"]["backend"] == "default"
    assert serialized["collision_props"]["backend"] == "default"
    assert "backend" not in serialized["material_props"]
    assert isinstance(restored.rigid_props, DefaultRigidBodyPropertiesCfg)
    assert isinstance(restored.collision_props, DefaultCollisionPropertiesCfg)
    assert type(restored.material_props) is RigidBodyMaterialCfg


def test_backend_property_parser_infers_unique_fields_without_discriminator() -> None:
    cfg = RigidBodyPhysicsCfg.from_dict(
        {
            "rigid_props": {"linear_damping": 0.2},
            "collision_props": {"margin": 0.01},
            "material_props": {"rolling_friction": 0.03},
        }
    )

    assert isinstance(cfg.rigid_props, DefaultRigidBodyPropertiesCfg)
    assert isinstance(cfg.collision_props, NewtonCollisionPropertiesCfg)
    assert isinstance(cfg.material_props, NewtonRigidBodyMaterialCfg)


def test_mesh_collision_cfg_requires_explicit_strategy_fields() -> None:
    collision = MeshCollisionCfg(
        approximation="convex_decomposition",
        max_hulls=8,
        acd_method="coacd",
    )

    assert collision.max_hulls == 8
    with pytest.raises(ValueError, match="valid only for convex_decomposition"):
        MeshCollisionCfg(approximation="convex_hull", acd_method="coacd")
    with pytest.raises(ValueError, match="only one"):
        MeshCollisionCfg(
            approximation="sdf",
            sdf_resolution=64,
            sdf_target_voxel_size=0.005,
        )


@pytest.mark.parametrize(
    ("legacy_max_hulls", "expected_approximation", "expected_max_hulls"),
    [
        (1, "convex_hull", None),
        (4, "convex_decomposition", 4),
    ],
)
def test_mesh_collision_cfg_accepts_deprecated_hull_count_alias(
    legacy_max_hulls: int,
    expected_approximation: str,
    expected_max_hulls: int | None,
) -> None:
    with pytest.warns(DeprecationWarning):
        collision = MeshCollisionCfg(max_convex_hull_num=legacy_max_hulls)

    assert collision.approximation == expected_approximation
    assert collision.max_hulls == expected_max_hulls
    assert "max_convex_hull_num" not in collision.to_dict()


def test_mesh_collision_cfg_deprecated_hull_count_view_uses_canonical_value() -> None:
    collision = MeshCollisionCfg(
        approximation="convex_decomposition",
        max_hulls=4,
    )

    assert collision.max_convex_hull_num == 4


def test_mesh_collision_cfg_rejects_both_hull_count_names() -> None:
    with (
        pytest.warns(DeprecationWarning),
        pytest.raises(ValueError, match="cannot both be configured"),
    ):
        MeshCollisionCfg(
            approximation="convex_decomposition",
            max_hulls=4,
            max_convex_hull_num=8,
        )


@pytest.mark.parametrize(
    "collision_kwargs",
    [
        {"approximation": "convex_decomposition", "max_hulls": 2.5},
        {"approximation": "sdf", "sdf_resolution": 64.5},
        {"approximation": "sdf", "sdf_padding": float("nan")},
        {"approximation": "sdf", "sdf_texture_format": "invalid"},
    ],
)
def test_mesh_collision_cfg_rejects_invalid_numeric_types_and_values(
    collision_kwargs: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        MeshCollisionCfg(**collision_kwargs)


def test_mesh_cfg_legacy_collision_fields_normalize_to_nested_config() -> None:
    with pytest.warns(DeprecationWarning):
        cfg = RigidObjectCfg.from_dict(
            {
                "uid": "mesh",
                "shape": {
                    "shape_type": "Mesh",
                    "fpath": "mesh.obj",
                    "max_convex_hull_num": 4,
                    "acd_method": "coacd",
                },
            }
        )

    assert cfg.shape.collision == MeshCollisionCfg(
        approximation="convex_decomposition",
        max_hulls=4,
        acd_method="coacd",
    )
    serialized_shape = cfg.shape.to_dict()
    assert "max_convex_hull_num" not in serialized_shape
    assert serialized_shape["collision"]["approximation"] == "convex_decomposition"


def test_rigid_object_legacy_physics_mesh_collision_moves_to_shape() -> None:
    with pytest.warns(DeprecationWarning):
        cfg = RigidObjectCfg.from_dict(
            {
                "uid": "mesh",
                "shape": {"shape_type": "Mesh", "fpath": "mesh.obj"},
                "attrs": {
                    "mesh_collision_props": {"max_convex_hull_num": 4},
                },
            }
        )

    assert cfg.shape.collision.approximation == "convex_decomposition"
    assert cfg.shape.collision.max_hulls == 4
    assert "mesh_collision_props" not in cfg.attrs.to_dict()


def test_legacy_mesh_collision_physics_rejects_non_mesh_shape() -> None:
    with pytest.raises(ValueError, match="only to a MeshCfg"):
        RigidObjectCfg.from_dict(
            {
                "uid": "cube",
                "shape": {"shape_type": "Cube", "size": [1.0, 1.0, 1.0]},
                "attrs": {
                    "mesh_collision_props": {"max_convex_hull_num": 4},
                },
            }
        )


def test_backend_joint_and_articulation_configs_round_trip() -> None:
    drive = NewtonJointDrivePropertiesCfg(target_mode=None)
    root = ArticulationRootPropertiesCfg(
        fixed_base=False,
        newton_gravity_compensation=0.5,
        newton_mimic_stabilizer=True,
    )

    restored_drive = JointDrivePropertiesCfg.from_dict(drive.to_dict())
    restored_root = ArticulationRootPropertiesCfg.from_dict(root.to_dict())

    assert isinstance(restored_drive, NewtonJointDrivePropertiesCfg)
    assert root.to_dict() == {
        "fixed_base": False,
        "self_collision_enabled": None,
        "sleep_threshold": None,
        "min_position_iters": None,
        "min_velocity_iters": None,
        "newton_mimic_solref": None,
        "newton_mimic_solimp": None,
        "newton_gravity_compensation": 0.5,
        "newton_sleep_policy": None,
        "newton_mimic_stabilizer": True,
    }
    assert type(restored_root) is ArticulationRootPropertiesCfg
    assert restored_root == root
    # The positional tail predates the optional sleeping policy.
    assert (
        ArticulationRootPropertiesCfg(
            False, None, None, None, None, None, None, 0.5, True
        )
        == root
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("backend", "newton"),
        ("newton_kinematic", True),
        ("newton_shape_collision", False),
        ("newton_shape_collision_links", ["tool"]),
        ("newton_particle_collision_links", ["tool"]),
        ("newton_mesh_approximation", {"method": "convex_hull"}),
        ("newton_force_sdf", True),
    ],
)
def test_articulation_root_config_rejects_unsupported_fields(name, value) -> None:
    with pytest.raises(TypeError, match=name):
        ArticulationRootPropertiesCfg.from_dict({name: value})
    with pytest.raises(TypeError, match=name):
        ArticulationCfg.from_dict({"root_props": {name: value}})


def test_articulation_sleep_policy_does_not_enable_solver_sleeping() -> None:
    with pytest.raises(ValueError, match="newton_sleep_policy"):
        ArticulationRootPropertiesCfg(newton_sleep_policy="always")
    options = (
        NewtonPhysicsCfg(solver_cfg={"solver_type": "dexuni"})
        .to_dexsim_cfg(0)
        .solver_cfg.mujoco_options
    )
    assert not options.get("enable_sleeping")
    assert "nvmax_buckets" not in options


def test_articulation_root_config_round_trip() -> None:
    root = ArticulationRootPropertiesCfg(
        fixed_base=True,
        newton_mimic_solref=(0.002, 1.0),
        newton_mimic_solimp=(0.9999, 0.9999, 0.001, 0.5, 2.0),
        sleep_threshold=0.005,
        min_position_iters=8,
        min_velocity_iters=2,
    )

    restored = ArticulationRootPropertiesCfg.from_dict(root.to_dict())

    assert type(restored) is ArticulationRootPropertiesCfg
    assert restored == root
    assert "backend" not in root.to_dict()


def test_articulation_root_requires_both_solver_iteration_counts() -> None:
    with pytest.raises(ValueError, match="must be configured together"):
        ArticulationRootPropertiesCfg(min_position_iters=8)


@pytest.mark.parametrize("value", [(0.0, 1.0), (0.002, -1.0), (0.002, float("nan"))])
def test_articulation_root_rejects_invalid_mimic_reference(value) -> None:
    with pytest.raises(ValueError, match="newton_mimic_solref"):
        ArticulationRootPropertiesCfg(newton_mimic_solref=value)


@pytest.mark.parametrize(
    "value", [(0.99, 0.9, 0.001, 0.5, 2.0), (0.9, 0.99, 0.0, 0.5, 2.0)]
)
def test_articulation_root_rejects_invalid_mimic_impedance(value) -> None:
    with pytest.raises(ValueError, match="newton_mimic_solimp"):
        ArticulationRootPropertiesCfg(newton_mimic_solimp=value)


def test_robot_cfg_round_trip_preserves_grouped_backend_types() -> None:
    cfg = RobotCfg(
        attrs=RigidBodyPhysicsCfg(
            collision_props=NewtonCollisionPropertiesCfg(margin=0.01),
            material_props=NewtonRigidBodyMaterialCfg(ke=1000.0),
        ),
        joint_drive_props=NewtonJointDrivePropertiesCfg(target_mode="position"),
        root_props=ArticulationRootPropertiesCfg(fixed_base=False),
    )

    restored = RobotCfg.from_dict(cfg.to_dict())

    assert isinstance(restored.attrs, RigidBodyPhysicsCfg)
    assert isinstance(restored.attrs.collision_props, NewtonCollisionPropertiesCfg)
    assert isinstance(restored.attrs.material_props, NewtonRigidBodyMaterialCfg)
    assert isinstance(restored.joint_drive_props, NewtonJointDrivePropertiesCfg)
    assert type(restored.root_props) is ArticulationRootPropertiesCfg


def test_rigid_physics_from_dict_rejects_unknown_fields() -> None:
    with pytest.raises((KeyError, TypeError)):
        RigidBodyPhysicsCfg.from_dict({"collision_props": {"margn": 0.01}})


def test_robot_cfg_merge_preserves_grouped_overrides() -> None:
    base = RobotCfg(
        attrs=RigidBodyPhysicsCfg(
            material_props=RigidBodyMaterialCfg(dynamic_friction=0.8)
        )
    )

    merged = merge_robot_cfg(base, {"attrs": {"mass_props": {"mass": 2.0}}})

    assert isinstance(merged.attrs, RigidBodyPhysicsCfg)
    assert merged.attrs.mass_props.mass == 2.0
    assert merged.attrs.material_props.dynamic_friction == 0.8


@pytest.mark.parametrize("contact_distance", [0.01, 0.037])
def test_newton_physics_inherits_common_gravity_and_collision_config(
    contact_distance: float,
) -> None:
    cfg = NewtonPhysicsCfg(
        solver_cfg=None,
        gravity=[0.0, 0.0, -1.5],
        collision_cfg=NewtonCollisionPipelineCfg(
            broad_phase="sap",
            rigid_contact_max=1234,
            update_interval=4,
            soft_contact_margin=contact_distance,
        ),
    )

    assert isinstance(cfg, PhysicsBackendCfg)
    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=0)
    assert dexsim_cfg.gravity == [0.0, 0.0, -1.5]
    assert dexsim_cfg.collision_pipeline_cfg.broad_phase == "sap"
    assert dexsim_cfg.collision_pipeline_cfg.rigid_contact_max == 1234
    assert dexsim_cfg.collision_pipeline_cfg.update_interval == 4
    contact_fields = {
        item.name for item in fields(dexsim_cfg.collision_pipeline_cfg)
    } & {"soft_contact_gap", "soft_contact_margin"}
    assert len(contact_fields) == 1
    assert (
        getattr(dexsim_cfg.collision_pipeline_cfg, contact_fields.pop())
        == contact_distance
    )


def test_newton_physics_normalizes_mapping_collision_config() -> None:
    cfg = NewtonPhysicsCfg(
        collision_cfg={"broad_phase": "sap", "rigid_contact_max": 12}
    )

    assert isinstance(cfg.collision_cfg, NewtonCollisionPipelineCfg)
    assert cfg.collision_cfg.broad_phase == "sap"
    assert cfg.collision_cfg.rigid_contact_max == 12


@pytest.mark.parametrize("update_interval", [0, -1, True, 1.5])
def test_newton_collision_pipeline_rejects_invalid_update_interval(
    update_interval: int | float | bool,
) -> None:
    with pytest.raises(ValueError, match="update_interval must be a positive integer"):
        NewtonCollisionPipelineCfg(update_interval=update_interval)


def test_newton_physics_can_disable_the_external_collision_pipeline() -> None:
    cfg = NewtonPhysicsCfg(collision_cfg=None)

    dexsim_cfg = cfg.to_dexsim_cfg(gpu_id=0)

    assert dexsim_cfg.collision_pipeline_cfg is None
    assert not hasattr(cfg, "enable_collision_pipeline")
    assert not hasattr(cfg, "collision_pipeline_update_interval")


def test_newton_physics_forwards_sync_and_capture_options() -> None:
    defaults = NewtonPhysicsCfg().to_dexsim_cfg(gpu_id=0)
    assert defaults.async_sync is False
    assert defaults.rigid_transform_sync_mode == "all"
    assert defaults.capture_acquire_timeout is None
    assert defaults.capture_wait_log_interval == 10.0

    dexsim_cfg = NewtonPhysicsCfg(
        async_sync=True,
        rigid_transform_sync_mode="dynamic",
        capture_acquire_timeout=2.5,
        capture_wait_log_interval=None,
    ).to_dexsim_cfg(gpu_id=0)

    assert dexsim_cfg.async_sync is True
    assert dexsim_cfg.rigid_transform_sync_mode == "dynamic"
    assert dexsim_cfg.capture_acquire_timeout == 2.5
    assert dexsim_cfg.capture_wait_log_interval is None


@pytest.mark.parametrize(
    ("field_name", "value", "message"),
    [
        ("rigid_transform_sync_mode", "static", "rigid_transform_sync_mode"),
        ("capture_acquire_timeout", -1.0, "capture_acquire_timeout"),
        ("capture_acquire_timeout", float("inf"), "capture_acquire_timeout"),
    ],
)
def test_newton_physics_rejects_invalid_sync_and_capture_options(
    field_name: str,
    value: str | float,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        NewtonPhysicsCfg(**{field_name: value})


@pytest.mark.parametrize(
    ("field_name", "value"),
    [("broad_phase", "sap"), ("visualizer_enabled", True)],
)
def test_newton_physics_rejects_removed_top_level_fields(
    field_name: str,
    value: str | bool,
) -> None:
    with pytest.raises(TypeError, match=field_name):
        NewtonPhysicsCfg(**{field_name: value})


def test_default_physics_accepts_the_same_gravity_input_shape() -> None:
    cfg = DefaultPhysicsCfg(gravity=[0.0, 0.0, -1.5])

    assert cfg.to_dexsim_args()["gravity"] == [0.0, 0.0, -1.5]
    assert DefaultPhysicsCfg().to_dexsim_args()["gravity"] == [0.0, 0.0, -9.81]

    with pytest.raises(ValueError, match="three finite values"):
        DefaultPhysicsCfg(gravity=[0.0, -9.81]).to_dexsim_args()


def test_default_physics_cfg_does_not_expose_fixed_solver_options() -> None:
    """Fixed solver implementation details are not part of the public config."""
    physics_cfg = DefaultPhysicsCfg()

    assert not hasattr(physics_cfg, "enable_enhanced_determinism")
    assert not hasattr(physics_cfg, "enable_friction_every_iteration")


def test_default_physics_cfg_applies_fixed_solver_defaults() -> None:
    """Removed solver options retain the Default backend's established values."""
    physics_args = DefaultPhysicsCfg(enable_ccd=True).to_dexsim_args()

    assert physics_args["enable_ccd"] is True
    assert physics_args["enable_enhanced_determinism"] is False
    assert physics_args["enable_friction_every_iteration"] is True


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("apply_display_srgb", [False, True])
def test_gaussian_render_preset_applies_native_configuration(
    serialized: bool, apply_display_srgb: bool
) -> None:
    cfg = (
        RenderCfg.from_dict(
            {
                "preset": "gaussian",
                "spp": 4,
                "gaussian": {"apply_display_srgb": apply_display_srgb},
            }
        )
        if serialized
        else RenderCfg.for_gaussian(
            spp=4, gaussian={"apply_display_srgb": apply_display_srgb}
        )
    )
    assert cfg.renderer == "hybrid"
    assert cfg.gaussian.enabled is True
    assert cfg.denoising.window == "off"
    assert cfg.denoising.offscreen == "optix"
    world_config = dexsim.WorldConfig()
    cfg.apply_to_dexsim_config(world_config)
    assert world_config.renderer == Renderer.HYBRID
    assert world_config.gaussian_config.enabled is True
    assert world_config.raytrace_config.output_srgb is apply_display_srgb
    assert world_config.rt_pipeline_config.window.mode == RTRenderMode.RAW
    assert world_config.rt_pipeline_config.offscreen.mode == RTRenderMode.OPTIX_DENOISE
    assert world_config.raytrace_config.render_iterations_per_frame == 4


def test_gaussian_preset_overrides_roundtrip_without_changing_legacy_defaults() -> None:
    data = {
        "preset": "gaussian",
        "renderer": "fast-rt",
        "gaussian": {"workspace_memory_budget_mb": 64, "apply_display_srgb": False},
        "denoising": {"offscreen": "off"},
        "dlss": {"tiled_enabled": False},
        "nrd": {"max_indirect_bounces": 2},
    }
    cfg = RenderCfg.from_dict(data)
    restored = RenderCfg.from_dict(cfg.to_dict())
    assert restored.renderer == "fast-rt"
    assert restored.gaussian.enabled is True
    assert restored.gaussian.workspace_memory_budget_mb == 64
    assert restored.gaussian.apply_display_srgb is False
    assert restored.denoising.window == restored.denoising.offscreen == "off"
    assert restored.dlss.tiled_enabled is False
    assert restored.nrd.max_indirect_bounces == 2
    cfg.gaussian.workspace_memory_budget_mb = 128
    assert restored.gaussian.workspace_memory_budget_mb == 64
    assert data["gaussian"] == {
        "workspace_memory_budget_mb": 64,
        "apply_display_srgb": False,
    }
    assert data["denoising"] == {"offscreen": "off"}
    legacy = RenderCfg.from_dict(RenderCfg().to_dict())
    assert legacy.gaussian.enabled is False
    assert legacy.gaussian.apply_display_srgb is True
    assert RenderCfg.for_gaussian().gaussian.apply_display_srgb is True
    assert legacy.denoising.window == legacy.denoising.offscreen == "dlss"


def test_gaussian_preset_preserves_explicit_nested_objects() -> None:
    resource = sim_cfg.GaussianRenderCfg(enabled=True, workspace_memory_budget_mb=64)
    denoising = sim_cfg.DenoisingCfg(window="off", offscreen="nrd")
    cfg = RenderCfg.for_gaussian(
        renderer="fast-rt", gaussian=resource, denoising=denoising
    )
    assert cfg.gaussian.workspace_memory_budget_mb == 64
    assert cfg.denoising.offscreen == "nrd"
    cfg.gaussian.workspace_memory_budget_mb = 128
    cfg.denoising.offscreen = "off"
    assert resource.workspace_memory_budget_mb == 64
    assert denoising.offscreen == "nrd"
    assert RenderCfg.for_gaussian().denoising.offscreen == "optix"


@pytest.mark.parametrize(
    "data,message",
    [
        ({"preset": "unknown"}, "preset"),
        ({"preset": "gaussian", "gaussian": {"enabled": False}}, "enabled"),
        ({"preset": "gaussian", "renderer": "no-render"}, "renderer"),
        ({"preset": "gaussian", "denoising": {"window": "nrd"}}, "NRD"),
        (
            {
                "preset": "gaussian",
                "gaussian": {"approach": "ray_tracing"},
                "denoising": {"offscreen": "nrd"},
            },
            "NRD",
        ),
        (
            {
                "preset": "gaussian",
                "renderer": "hybrid",
                "gaussian": {"approach": "hybrid_ray_tracing"},
                "denoising": {"offscreen": "optix"},
            },
            "Hybrid RTX",
        ),
    ],
)
def test_gaussian_preset_rejects_explicit_conflicts(data, message) -> None:
    with pytest.raises(ValueError, match=message):
        RenderCfg.from_dict(data)


def test_gaussian_rtx_render_cfg_applies_v07_fields_and_roundtrips() -> None:
    cfg = RenderCfg.for_gaussian(
        spp=2,
        gaussian={
            "approach": "ray_tracing",
            "shading_mode": "approximate_lambert",
            "indirect_lighting_enabled": True,
            "depth_opacity_threshold": 0.35,
            "min_projected_radius_px": 0.25,
            "capture_memory_limit_bytes": 16 * 1024 * 1024,
            "relighting_intensity": 1.5,
            "relighting_ambient": 0.1,
            "relighting_blend": 0.8,
            "use_normal_confidence": False,
            "relighting_min_confidence": 0.4,
            "proxy_sigma_scale": 1.25,
            "proxy_min_opacity": 0.08,
            "split_glass_paths": False,
            "use_shadow_threshold": True,
            "num_shadow_bounce": 3,
            "use_trace_threshold": False,
            "num_primary_bounce": 4,
            "num_secondary_bounce": 2,
            "use_first_splat_ray_origin": True,
        },
    )
    assert cfg.renderer == "fast-rt"
    assert cfg.denoising.window == "off"
    assert cfg.denoising.offscreen == "dlss"
    restored = RenderCfg.from_dict(cfg.to_dict())
    assert restored.gaussian.approach == "ray_tracing"
    assert restored.gaussian.shading_mode == "approximate_lambert"
    assert restored.gaussian.depth_opacity_threshold == pytest.approx(0.35)
    assert restored.gaussian.use_first_splat_ray_origin is True

    world_config = dexsim.WorldConfig()
    cfg.apply_to_dexsim_config(world_config)
    native = world_config.gaussian_config
    assert native.enabled is True
    assert native.approach == dexsim.GaussianRenderApproach.RAY_TRACING
    assert native.shading_mode == dexsim.GaussianShadingMode.APPROXIMATE_LAMBERT
    assert native.indirect_lighting_enabled is True
    assert native.depth_opacity_threshold == pytest.approx(0.35)
    assert native.min_projected_radius_px == pytest.approx(0.25)
    assert native.capture_memory_limit_bytes == 16 * 1024 * 1024
    assert native.relighting_intensity == pytest.approx(1.5)
    assert native.relighting_ambient == pytest.approx(0.1)
    assert native.relighting_blend == pytest.approx(0.8)
    assert native.use_normal_confidence is False
    assert native.relighting_min_confidence == pytest.approx(0.4)
    assert native.proxy_sigma_scale == pytest.approx(1.25)
    assert native.proxy_min_opacity == pytest.approx(0.08)
    assert native.split_glass_paths is False
    assert native.use_shadow_threshold is True
    assert native.num_shadow_bounce == 3
    assert native.use_trace_threshold is False
    assert native.num_primary_bounce == 4
    assert native.num_secondary_bounce == 2
    assert native.use_first_splat_ray_origin is True


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"approach": "unknown"}, "approach"),
        ({"shading_mode": "unknown"}, "shading_mode"),
        ({"depth_opacity_threshold": 0.0}, "depth_opacity_threshold"),
        ({"depth_opacity_threshold": 1.0}, "depth_opacity_threshold"),
        ({"shading_mode": "approximate_lambert"}, "approximate_lambert"),
        ({"indirect_lighting_enabled": True}, "indirect_lighting_enabled"),
        (
            {"approach": "ray_tracing", "lod_mode": "dynamic_hierarchy"},
            "lod_mode",
        ),
        (
            {"approach": "ray_tracing", "raster_proxy_fraction": 0.5},
            "raster_proxy_fraction",
        ),
        (
            {"approach": "hybrid_ray_tracing", "use_first_splat_ray_origin": True},
            "use_first_splat_ray_origin",
        ),
    ],
)
def test_gaussian_render_cfg_validates_v07_constraints(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        sim_cfg.GaussianRenderCfg(enabled=True, **kwargs)


@pytest.mark.parametrize("substeps", [0, True, 1.5])
def test_default_physics_rejects_invalid_integration_substeps(substeps) -> None:
    with pytest.raises(ValueError, match="num_substeps"):
        DefaultPhysicsCfg(num_substeps=substeps)


def test_render_cfg_defaults_to_dlss_rr_without_tone_mapping() -> None:
    """Default rendering enables DLSS RR and bypasses tone mapping."""
    world_config = dexsim.WorldConfig()
    world_config.raytrace_config.output_srgb = False

    RenderCfg(renderer="hybrid").apply_to_dexsim_config(world_config)

    assert world_config.rt_pipeline_config.window.mode == RTRenderMode.DLSS_RR
    assert world_config.rt_pipeline_config.offscreen.mode == RTRenderMode.DLSS_RR
    assert world_config.postprocess_config.tone_mapping_enabled is False
    assert world_config.raytrace_config.output_srgb is False


@pytest.mark.parametrize(
    ("mode", "native_mode"),
    [
        ("off", RTRenderMode.RAW),
        ("optix", RTRenderMode.OPTIX_DENOISE),
        ("dlss", RTRenderMode.DLSS_RR),
        ("nrd", RTRenderMode.NRD_RELAX),
    ],
)
def test_render_cfg_maps_public_denoising_modes(
    mode: str, native_mode: RTRenderMode
) -> None:
    """Every public mode maps to one mutually exclusive DexSim pipeline."""
    world_config = dexsim.WorldConfig()
    denoising = sim_cfg.DenoisingCfg(window=mode, offscreen="off")

    RenderCfg(denoising=denoising).apply_to_dexsim_config(world_config)

    assert world_config.rt_pipeline_config.window.mode == native_mode
    assert world_config.rt_pipeline_config.offscreen.mode == RTRenderMode.RAW


@pytest.mark.parametrize(
    "mode", ["dlss-rr", "nrd-sr", "nrd-relax", "nrd-reblur", "raw"]
)
def test_denoising_cfg_rejects_modes_outside_the_public_contract(mode: str) -> None:
    """Native implementation details cannot leak into public mode values."""
    with pytest.raises(ValueError, match="DenoisingCfg.window"):
        sim_cfg.DenoisingCfg(window=mode)


def test_render_cfg_keeps_window_and_offscreen_modes_independent() -> None:
    """Window and offscreen cameras can choose different reconstruction paths."""
    world_config = dexsim.WorldConfig()
    render_cfg = RenderCfg(
        denoising=sim_cfg.DenoisingCfg(window="optix", offscreen="nrd")
    )

    render_cfg.apply_to_dexsim_config(world_config)

    assert world_config.rt_pipeline_config.window.mode == RTRenderMode.OPTIX_DENOISE
    assert world_config.rt_pipeline_config.offscreen.mode == RTRenderMode.NRD_RELAX


@pytest.mark.parametrize("enabled", [False, True])
def test_render_cfg_applies_tone_mapping_and_fixed_exposure(enabled: bool) -> None:
    """Tone mapping forwards its explicit switch and fixed exposure to DexSim."""
    expected_exposure = 1.25
    world_config = dexsim.WorldConfig()
    render_cfg = RenderCfg(
        renderer="rt",
        tone_mapping_enabled=enabled,
        tone_mapping_exposure=expected_exposure,
    )

    render_cfg.apply_to_dexsim_config(world_config)

    assert world_config.renderer == Renderer.OFFLINERT
    assert world_config.postprocess_config.tone_mapping_enabled is enabled
    assert (
        world_config.postprocess_config.tone_mapping_type
        == ToneMappingType.MODIFIED_REINHARD
    )
    assert world_config.postprocess_config.tone_mapping_exposure == expected_exposure


def test_render_cfg_applies_renderer_and_sample_count() -> None:
    """The consolidated conversion preserves existing renderer settings."""
    expected_spp = 8
    world_config = dexsim.WorldConfig()

    RenderCfg(renderer="fast-rt", spp=expected_spp).apply_to_dexsim_config(world_config)

    assert world_config.renderer == Renderer.FASTRT
    assert world_config.raytrace_config.render_iterations_per_frame == expected_spp


@pytest.mark.parametrize(
    ("curve", "enum_attr"),
    [
        ("aces", "ACES"),
        ("agx", "AGX"),
        ("agx-medium-high-contrast", "AGX_MEDIUM_HIGH_CONTRAST"),
    ],
)
def test_render_cfg_mapping_selects_tone_mapping_curve(
    curve: str, enum_attr: str
) -> None:
    """Serialized settings select supported curves without changing exposure."""
    expected = getattr(ToneMappingType, enum_attr, None)
    world_config = dexsim.WorldConfig()
    config = RenderCfg.from_dict(
        {"tone_mapping_enabled": True, "tone_mapping_type": curve}
    )

    if expected is None:
        with pytest.raises(NotImplementedError, match="DexSim 0.7.1"):
            config.apply_to_dexsim_config(world_config)
        return

    config.apply_to_dexsim_config(world_config)

    assert world_config.postprocess_config.tone_mapping_enabled is True
    assert world_config.postprocess_config.tone_mapping_type == expected
    assert world_config.postprocess_config.tone_mapping_exposure == 1.0


def test_render_cfg_agx_requires_supporting_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selecting AgX raises NotImplementedError on SDKs without AgX enum members."""
    from types import SimpleNamespace

    from embodichain.lab.sim.cfg import rendering as rendering_mod

    monkeypatch.setattr(
        rendering_mod,
        "ToneMappingType",
        SimpleNamespace(
            MODIFIED_REINHARD=ToneMappingType.MODIFIED_REINHARD,
            ACES=ToneMappingType.ACES,
        ),
    )
    config = RenderCfg(tone_mapping_enabled=True, tone_mapping_type="agx")
    with pytest.raises(NotImplementedError, match="DexSim 0.7.1"):
        config.apply_to_dexsim_config(dexsim.WorldConfig())


@pytest.mark.parametrize("mode", ["disabled", "camera", "surface"])
def test_render_cfg_forwards_optix_temporal_mode(mode: str) -> None:
    """OfflineRT OptiX temporal mode forwards to WorldConfig.raytrace_config."""
    world_config = dexsim.WorldConfig()
    config = RenderCfg.from_dict({"renderer": "rt", "optix_temporal_mode": mode})
    temporal_enum = getattr(dexsim.types, "OptixTemporalMode", None)
    if (
        not hasattr(world_config.raytrace_config, "optix_temporal_mode")
        or temporal_enum is None
    ):
        if mode == "disabled":
            config.apply_to_dexsim_config(world_config)
        else:
            with pytest.raises(NotImplementedError, match="DexSim 0.7.1"):
                config.apply_to_dexsim_config(world_config)
        return

    config.apply_to_dexsim_config(world_config)
    assert world_config.raytrace_config.optix_temporal_mode == getattr(
        temporal_enum, mode.upper()
    )


def test_render_cfg_optix_temporal_mode_validation_and_sdk_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid temporal modes fail validation; older SDKs reject non-default modes."""
    for invalid in ("unknown", None, True):
        with pytest.raises(ValueError, match="optix_temporal_mode"):
            RenderCfg(optix_temporal_mode=invalid)  # type: ignore[arg-type]

    world_config = dexsim.WorldConfig()
    monkeypatch.setattr(dexsim.types, "OptixTemporalMode", None, raising=False)
    RenderCfg(optix_temporal_mode="disabled").apply_to_dexsim_config(world_config)
    with pytest.raises(NotImplementedError, match="DexSim 0.7.1"):
        RenderCfg(optix_temporal_mode="surface").apply_to_dexsim_config(world_config)


def test_render_cfg_default_bounce_limits_preserve_native_defaults() -> None:
    """Existing callers retain the native path budget when limits are omitted."""
    world_config = dexsim.WorldConfig()
    native_limits = (
        world_config.raytrace_config.min_bounces,
        world_config.raytrace_config.max_bounces,
    )
    config = RenderCfg()

    assert (config.min_bounces, config.max_bounces) == native_limits == (4, 8)
    config.apply_to_dexsim_config(world_config)
    assert (
        world_config.raytrace_config.min_bounces,
        world_config.raytrace_config.max_bounces,
    ) == native_limits


@pytest.mark.parametrize("renderer", ["hybrid", "fast-rt", "rt"])
@pytest.mark.parametrize("mode", ["off", "optix", "dlss", "nrd"])
def test_render_cfg_forwards_bounce_limits_independently_of_pipeline(
    renderer: str, mode: str
) -> None:
    """The ray budget reaches all backends without replacing NRD's own budget."""
    world_config = dexsim.WorldConfig()
    config = RenderCfg(
        renderer=renderer,
        min_bounces=1,
        max_bounces=4,
        denoising=sim_cfg.DenoisingCfg(window=mode, offscreen=mode),
        nrd=sim_cfg.NRDCfg(max_indirect_bounces=2),
    )

    config.apply_to_dexsim_config(world_config)

    assert world_config.raytrace_config.min_bounces == 1
    assert world_config.raytrace_config.max_bounces == 4
    assert world_config.nrd_config.max_indirect_bounces == 2


@pytest.mark.parametrize("limits", [(0, 1), (1, 1), (8, 8)])
def test_render_cfg_accepts_bounce_limit_boundaries(limits: tuple[int, int]) -> None:
    """Immediate roulette and equal limits are supported native configurations."""
    world_config = dexsim.WorldConfig()
    config = RenderCfg(min_bounces=limits[0], max_bounces=limits[1])

    config.apply_to_dexsim_config(world_config)

    assert (
        world_config.raytrace_config.min_bounces,
        world_config.raytrace_config.max_bounces,
    ) == limits


@pytest.mark.parametrize(
    ("settings", "error_field"),
    [
        ({"min_bounces": -1}, "min_bounces"),
        ({"max_bounces": 0}, "max_bounces"),
        ({"max_bounces": -1}, "max_bounces"),
        ({"min_bounces": 9, "max_bounces": 8}, "min_bounces"),
        ({"min_bounces": True}, "min_bounces"),
        ({"max_bounces": False}, "max_bounces"),
        ({"min_bounces": 1.5}, "min_bounces"),
        ({"max_bounces": "8"}, "max_bounces"),
        ({"min_bounces": None}, "min_bounces"),
    ],
)
def test_render_cfg_rejects_invalid_bounce_limits_at_construction_and_conversion(
    settings: dict[str, object], error_field: str
) -> None:
    """Direct construction and mutable edits fail before native config is written."""
    with pytest.raises(ValueError, match=error_field):
        RenderCfg(**settings)

    config = RenderCfg()
    for name, value in settings.items():
        setattr(config, name, value)
    world_config = dexsim.WorldConfig()
    with pytest.raises(ValueError, match=error_field):
        config.apply_to_dexsim_config(world_config)
    assert world_config.raytrace_config.min_bounces == 4
    assert world_config.raytrace_config.max_bounces == 8


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("tone_mapping_exposure", -0.1),
        ("tone_mapping_type", "unknown"),
        ("tone_mapping_type", None),
        ("spp", 0),
    ],
)
def test_render_cfg_rejects_invalid_image_processing_settings(
    field_name: str, invalid_value: object
) -> None:
    """Invalid image-processing values fail at configuration construction."""
    with pytest.raises(ValueError):
        RenderCfg(**{field_name: invalid_value})
    config = RenderCfg()
    setattr(config, field_name, invalid_value)
    with pytest.raises(ValueError):
        config.apply_to_dexsim_config(dexsim.WorldConfig())


def test_dlss_defaults_preserve_native_quality_resolution() -> None:
    """Quality and resolution retain native defaults."""
    native = dexsim.DLSSConfig()
    converted = DLSSCfg().to_dexsim_cfg(1920, 1080)

    for name, value in DLSSCfg().to_dict().items():
        if name != "upsample_ratio" and value is not None:
            assert getattr(converted, name) == getattr(native, name), name
    if hasattr(native, "tiled_overscan_pixels"):
        assert converted.tiled_overscan_pixels == native.tiled_overscan_pixels
    assert converted.render_width == converted.render_height == 0
    assert converted.dlss_quality == 2


@pytest.mark.parametrize("tiled_enabled", [False, True])
def test_dlss_tiled_switch_survives_conversion(tiled_enabled: bool) -> None:
    """Multi-camera tiled execution is a DLSS algorithm setting, not a mode."""
    converted = DLSSCfg(tiled_enabled=tiled_enabled).to_dexsim_cfg(1920, 1080)

    assert converted.tiled_enabled is tiled_enabled


def test_dlss_atlas_and_render_cadence_survive_mapping_conversion() -> None:
    """The throughput settings reach native DLSS without resizing public outputs."""
    config = RenderCfg.from_dict(
        {
            "dlss": {
                "tiled_gutter_pixels": 0,
                "tiled_overscan_pixels": 0,
                "frame_time_delta_ms": 1000 / 240,
            }
        }
    )
    native = config.dlss.to_dexsim_cfg(640, 480)

    assert native.tiled_gutter_pixels == 0
    assert getattr(native, "tiled_overscan_pixels", 0) == 0
    assert native.frame_time_delta_ms == pytest.approx(1000 / 240)
    assert native.target_width == native.target_height == 0


@pytest.mark.parametrize("supported", [False, True])
def test_dlss_overscan_respects_sdk_capability(monkeypatch, supported: bool) -> None:
    """New SDKs receive overscan; older SDKs retain their no-overscan behavior."""
    from types import SimpleNamespace

    monkeypatch.setattr(
        dexsim,
        "DLSSConfig",
        lambda: SimpleNamespace(**({"tiled_overscan_pixels": 8} if supported else {})),
    )
    default = DLSSCfg().to_dexsim_cfg(640, 480)
    assert getattr(default, "tiled_overscan_pixels", None) == (8 if supported else None)
    disabled = DLSSCfg(tiled_overscan_pixels=0).to_dexsim_cfg(640, 480)
    assert getattr(disabled, "tiled_overscan_pixels", 0) == 0
    config = DLSSCfg(tiled_overscan_pixels=4)
    if supported:
        assert config.to_dexsim_cfg(640, 480).tiled_overscan_pixels == 4
    else:
        with pytest.raises(NotImplementedError, match="overscan support"):
            config.to_dexsim_cfg(640, 480)


@pytest.mark.parametrize("quality", range(-1, 6))
def test_dlss_quality_presets_keep_automatic_render_dimensions(quality: int) -> None:
    """EmbodiChain forwards quality instead of hard-coding an internal scale."""
    converted = DLSSCfg(dlss_quality=quality).to_dexsim_cfg(1920, 1080)

    assert converted.dlss_quality == quality
    assert converted.render_width == converted.render_height == 0


@pytest.mark.parametrize(
    ("render_size", "expected_size"),
    [
        ((0, 0), (960, 540)),
        ((1280, 0), (1280, 540)),
        ((0, 720), (960, 720)),
        ((1280, 720), (1280, 720)),
    ],
)
def test_dlss_ratio_uses_window_size_and_preserves_explicit_dimensions(
    render_size: tuple[int, int], expected_size: tuple[int, int]
) -> None:
    """The ratio fills only zero dimensions using the actual window target."""
    converted = DLSSCfg(
        upsample_ratio=2.0,
        render_width=render_size[0],
        render_height=render_size[1],
        target_width=3840,
        target_height=2160,
        exposure_compensation=1.5,
    ).to_dexsim_cfg(1920, 1080)

    assert (converted.render_width, converted.render_height) == expected_size
    assert (converted.target_width, converted.target_height) == (3840, 2160)
    assert converted.exposure_compensation == pytest.approx(1.5)


def test_dlss_ratio_clamps_small_internal_dimensions() -> None:
    """An explicit ratio cannot produce an invalid zero-pixel render target."""
    converted = DLSSCfg(upsample_ratio=8.0).to_dexsim_cfg(4, 2)

    assert converted.render_width == converted.render_height == 1


def test_render_cfg_instances_do_not_share_image_processing_settings() -> None:
    """Changing nested settings on one config does not alter another."""
    first, second = RenderCfg(), RenderCfg()
    first.denoising.window = "off"
    first.dlss.tiled_enabled = False
    first.nrd.max_accumulated_frame_num = 12

    assert second.denoising.window == "dlss"
    assert second.dlss.tiled_enabled is True
    assert second.nrd.max_accumulated_frame_num == 30


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("dlss_quality", -2),
        ("dlss_quality", 6),
        ("dlss_quality", 2.5),
        ("render_width", -1),
        ("render_height", -1),
        ("target_width", -1),
        ("target_height", -1),
        ("render_width", 1.5),
        ("tiled_gutter_pixels", -1),
        ("tiled_gutter_pixels", True),
        ("tiled_overscan_pixels", -1),
        ("tiled_overscan_pixels", 1.5),
        ("tiled_overscan_pixels", False),
        ("frame_time_delta_ms", -1.0),
        ("frame_time_delta_ms", float("nan")),
        ("frame_time_delta_ms", float("inf")),
        ("frame_time_delta_ms", "4.167"),
        ("frame_time_delta_ms", True),
        ("upsample_ratio", 0.5),
        ("upsample_ratio", float("inf")),
        ("upsample_ratio", float("nan")),
        ("upsample_ratio", "2.0"),
        ("upsample_ratio", True),
        ("upsample_ratio", []),
        ("upsample_ratio", {}),
        ("exposure_compensation", 0.0),
        ("exposure_compensation", -1.0),
        ("exposure_compensation", float("inf")),
        ("exposure_compensation", float("nan")),
        ("exposure_compensation", "1.0"),
        ("exposure_compensation", True),
        ("exposure_compensation", None),
        ("exposure_compensation", []),
        ("exposure_compensation", {}),
    ],
)
def test_dlss_rejects_invalid_settings(field_name: str, invalid_value: object) -> None:
    """Invalid DLSS values fail before native configuration or rendering."""
    with pytest.raises(ValueError, match=field_name):
        DLSSCfg(**{field_name: invalid_value})


@pytest.mark.parametrize(
    "field_name",
    [
        "tiled_enabled",
    ],
)
@pytest.mark.parametrize("invalid_value", ["false", 0, 1, None])
def test_dlss_rejects_non_boolean_switches(
    field_name: str, invalid_value: object
) -> None:
    """Switches require booleans instead of silently coercing task config values."""
    with pytest.raises(ValueError, match=field_name):
        DLSSCfg(**{field_name: invalid_value})


@pytest.mark.parametrize("value", [2, 2.0])
def test_dlss_accepts_integer_and_float_numeric_settings(value: int | float) -> None:
    """Both JSON/YAML numeric representations remain valid for real-valued settings."""
    converted = DLSSCfg(
        upsample_ratio=value, exposure_compensation=value
    ).to_dexsim_cfg(1920, 1080)

    assert (converted.render_width, converted.render_height) == (960, 540)
    assert converted.exposure_compensation == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("upsample_ratio", 0.0),
        ("upsample_ratio", "2.0"),
        ("exposure_compensation", "1.0"),
        ("tiled_enabled", "false"),
        ("tiled_gutter_pixels", -1),
        ("tiled_overscan_pixels", -1),
        ("frame_time_delta_ms", float("nan")),
    ],
)
def test_dlss_conversion_revalidates_mutated_settings(
    field_name: str, invalid_value: object
) -> None:
    """Mutable config edits are checked before entering the native binding."""
    config = DLSSCfg()
    setattr(config, field_name, invalid_value)

    with pytest.raises(ValueError, match=field_name):
        config.to_dexsim_cfg(1920, 1080)


def test_nrd_settings_survive_native_conversion() -> None:
    """EmbodiChain forwards NRD tuning without exposing native mode selection."""
    converted = sim_cfg.NRDCfg(
        max_accumulated_frame_num=24,
        sh_mode_enabled=True,
        taa_min_current_weight=0.125,
        taa_sigma_scale=1.75,
    ).to_dexsim_cfg()

    assert converted.max_accumulated_frame_num == 24
    assert converted.sh_mode_enabled is True
    assert converted.taa_min_current_weight == pytest.approx(0.125)
    assert converted.taa_sigma_scale == pytest.approx(1.75)


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("max_indirect_bounces", -1),
        ("history_confidence_probe_stride", 0),
        ("denoising_range", 0.0),
        ("taa_min_current_weight", 1.1),
        ("min_blur_radius", -0.1),
        ("sh_mode_enabled", 1),
    ],
)
def test_nrd_rejects_invalid_settings(field_name: str, invalid_value: object) -> None:
    """Malformed NRD values fail before entering the native renderer."""
    with pytest.raises(ValueError, match=field_name):
        sim_cfg.NRDCfg(**{field_name: invalid_value})


@pytest.mark.parametrize("constructor", [None, "sah", "cubql"])
def test_newton_mesh_bvh_constructor_round_trip(constructor: str | None) -> None:
    cfg = NewtonPhysicsCfg(mesh_bvh_constructor=constructor)
    assert cfg.to_dict()["mesh_bvh_constructor"] == constructor
    assert cfg.to_dexsim_cfg(gpu_id=0).mesh_bvh_constructor == constructor


def test_urdf_cfg_preserves_positional_constructor_with_keyword_mounting_flag():
    from embodichain.lab.sim.cfg import URDFCfg

    cfg = URDFCfg(
        None, None, None, None, "/tmp", True, "robot_base", force_assembly=True
    )
    assert cfg.base_link_name == "robot_base"
    assert cfg.force_assembly is True


@configclass
class _DexUniRobotPresetCfg(RobotPresetCfg):
    default: RobotCfg = RobotCfg(uid="portable", control_parts={"arm": ["joint"]})
    newton_dexuni: RobotCfg | None = RobotCfg(
        uid="dexuni", control_parts={"arm": ["joint"]}
    )
    newton_mujoco_warp: RobotCfg | None = RobotCfg(
        uid="mujoco", control_parts={"arm": ["joint"]}
    )
    newton_mjwarp: RobotCfg | None = RobotCfg(
        uid="mjwarp", control_parts={"arm": ["joint"]}
    )


@pytest.mark.parametrize(
    "missing,expected",
    [
        ((), "dexuni"),
        (("newton_dexuni",), "mujoco"),
        (("newton_dexuni", "newton_mujoco_warp"), "mjwarp"),
        (("newton_dexuni", "newton_mujoco_warp", "newton_mjwarp"), "portable"),
    ],
)
@pytest.mark.parametrize(
    "solver_mapping",
    [None, {}, {"solver_type": "dexuni"}],
)
def test_dexuni_preset_priority_and_isolation(
    missing, expected, solver_mapping
) -> None:
    preset = _DexUniRobotPresetCfg()
    for field in missing:
        setattr(preset, field, None)
    physics = NewtonPhysicsCfg(solver_cfg=solver_mapping)
    resolved = preset.resolve(physics)
    assert resolved.uid == expected
    resolved.control_parts["probe"] = ["joint"]
    assert "probe" not in preset.resolve(physics).control_parts


@pytest.mark.parametrize("cfg_type", [RigidObjectCfg, ArticulationCfg])
def test_from_dict_pose_matches_spawn_pose_for_tilted_init_rot(cfg_type) -> None:
    from embodichain.lab.sim.spawn.descriptors import _pose_from_cfg

    # A tilted root, where the intrinsic and extrinsic angle orders disagree.
    position, angles = (0.1, 0.2, 0.3), (90.7, -46.3, -0.8)
    loaded = cfg_type.from_dict(
        {"uid": "obj", "init_pos": list(position), "init_rot": list(angles)}
    )
    direct = cfg_type(uid="obj", init_pos=position, init_rot=angles)
    assert direct.init_local_pose is None
    # A config loaded from a dict is placed where spawning places a directly
    # built config, or a robot, with the same angles.
    np.testing.assert_allclose(
        loaded.init_local_pose, _pose_from_cfg(direct), atol=1e-6
    )
    # Angles recovered from a given pose spawn that same pose.
    recovered = cfg_type.from_dict(
        {"uid": "obj", "init_local_pose": np.asarray(loaded.init_local_pose).tolist()}
    )
    respawned = cfg_type(
        uid="obj", init_pos=recovered.init_pos, init_rot=recovered.init_rot
    )
    np.testing.assert_allclose(
        _pose_from_cfg(respawned), loaded.init_local_pose, atol=1e-5
    )
