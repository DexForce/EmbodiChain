# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for core declarative spatial constraints and multi-modal sampling."""

from __future__ import annotations

import math

import pytest

from embodichain.lab.sim.cfg import ArticulationCfg, RigidBodyPhysicsCfg, RigidObjectCfg
from embodichain.lab.sim.scene import SceneFragment
from embodichain.lab.sim.scene.expansion import (
    ConstrainedExpansionSpec,
    EntityPlacementSpec,
    MinPairwiseClearance,
    PlanarBoxExclusion,
    PlanarCircleExclusion,
    PlanarRegionConstraint,
    apply_scene_variant_to_fragment,
    sample_constrained_variants,
)
from embodichain.lab.sim.shapes import CubeCfg

pytestmark = pytest.mark.no_sim


def test_sample_constrained_variants_enforces_exclusions_clearance_height_and_multimodal() -> (
    None
):
    """Core constrained sampler enforces static/dynamic exclusions, clearance, Z-fn, and ranges."""
    spec = ConstrainedExpansionSpec(
        scene_id="synthetic-workcell",
        placements=(
            EntityPlacementSpec(
                entity_uid="fixture",
                nominal_pos=(0.0, 0.30, 0.75),
                region=PlanarRegionConstraint((-0.05, 0.25), (0.05, 0.35)),
                yaw_range_rad=(-0.2, 0.2),
                ignore_global_exclusions=True,
                dynamic_exclusion_half_extents_xy=(0.10, 0.10),
                participates_in_pairwise_clearance=False,
            ),
            EntityPlacementSpec(
                entity_uid="part_a",
                nominal_pos=(-0.25, 0.05, 0.75),
                half_extents_xy=(0.02, 0.02),
                height_fn=lambda x, y: 0.75 + 0.1 * x,
            ),
            EntityPlacementSpec(
                entity_uid="part_b",
                nominal_pos=(0.25, 0.05, 0.75),
                half_extents_xy=(0.02, 0.02),
                height_fn=lambda x, y: 0.75 + 0.1 * x,
            ),
        ),
        default_region=PlanarRegionConstraint(
            bounds_min_xy=(-0.40, -0.10),
            bounds_max_xy=(0.40, 0.45),
            margin_m=0.02,
        ),
        exclusions=(
            PlanarBoxExclusion((-0.40, 0.20), (-0.15, 0.45), margin_m=0.01),
            PlanarCircleExclusion((0.0, -0.05), radius_m=0.08),
        ),
        pairwise_clearance=MinPairwiseClearance(0.05, metric="euclidean"),
        physics_ranges={
            "part_a": {"mass": (0.05, 0.20), "static_friction": (0.4, 0.9)}
        },
        joint_init_ranges={"drawer": {"slide_joint": (0.0, 0.25)}},
        asset_swap_slots={"part_b": ("hex_nut", "round_peg")},
        metadata=(("preset_id", "unit_test"),),
    )

    first = sample_constrained_variants(spec, seed=19, candidate_count=10)
    second = sample_constrained_variants(spec, seed=19, candidate_count=10)
    assert len(first) == 10
    assert [v.variant_id for v in first] == [v.variant_id for v in second]

    for variant in first:
        poses = {c.entity_uid: c.arena_pose for c in variant.pose_changes}
        fx, fy = poses["fixture"][0][3], poses["fixture"][1][3]
        assert -0.05 <= fx <= 0.05 and 0.25 <= fy <= 0.35

        part_positions: list[tuple[float, float]] = []
        for uid in ("part_a", "part_b"):
            x, y, z = poses[uid][0][3], poses[uid][1][3], poses[uid][2][3]
            assert z == pytest.approx(0.75 + 0.1 * x, abs=1e-9)
            # Must avoid dynamic exclusion box around sampled fixture position.
            assert (
                x + 0.02 < fx - 0.10
                or x - 0.02 > fx + 0.10
                or y + 0.02 < fy - 0.10
                or y - 0.02 > fy + 0.10
            )
            # Must avoid circle exclusion around (0, -0.05).
            assert math.hypot(x - 0.0, y + 0.05) >= 0.08 + 0.02 - 1e-9
            part_positions.append((x, y))

        # Euclidean pairwise clearance >= 0.02 + 0.02 + 0.05 = 0.09 m.
        assert (
            math.hypot(
                part_positions[0][0] - part_positions[1][0],
                part_positions[0][1] - part_positions[1][1],
            )
            >= 0.09 - 1e-9
        )

        assert len(variant.physics_changes) == 1
        phys = variant.physics_changes[0]
        assert phys.entity_uid == "part_a"
        assert phys.mass is not None and 0.05 <= phys.mass <= 0.20
        assert phys.static_friction is not None and 0.4 <= phys.static_friction <= 0.9

        assert len(variant.joint_init_changes) == 1
        jchange = variant.joint_init_changes[0]
        assert jchange.entity_uid == "drawer"
        assert 0.0 <= dict(jchange.joint_qpos)["slide_joint"] <= 0.25

        assert len(variant.asset_swaps) == 1
        assert variant.asset_swaps[0].selected_asset in {"hex_nut", "round_peg"}


def test_apply_scene_variant_to_fragment_updates_pose_physics_and_joints() -> None:
    """apply_scene_variant_to_fragment mutates a detached copy across all three channels."""
    part = RigidObjectCfg(
        uid="peg",
        shape=CubeCfg(size=[0.04, 0.04, 0.08]),
        body_type="dynamic",
        init_pos=(0.0, 0.0, 0.75),
        attrs=RigidBodyPhysicsCfg.from_dict(
            {"mass_props": {"mass": 0.10}, "material_props": {"static_friction": 0.5}}
        ),
    )
    drawer = ArticulationCfg(
        uid="drawer",
        fpath="/tmp/fake_drawer.urdf",
        init_pos=(0.5, 0.0, 0.0),
    )
    frag = SceneFragment([part, drawer])

    spec = ConstrainedExpansionSpec(
        scene_id="frag-apply-test",
        placements=(
            EntityPlacementSpec(
                entity_uid="peg",
                nominal_pos=(0.1, 0.2, 0.75),
                region=PlanarRegionConstraint((0.1, 0.2), (0.1, 0.2)),
                yaw_range_rad=(math.pi * 0.5, math.pi * 0.5),
            ),
        ),
        physics_ranges={"peg": {"mass": (0.25, 0.25), "static_friction": (0.85, 0.85)}},
        joint_init_ranges={"drawer": {"slide_joint": (0.18, 0.18)}},
    )
    variant = sample_constrained_variants(spec, seed=0, candidate_count=1).variants[0]

    # Without joint_order_by_uid or init_qpos_joint_names, partial joint patch fails closed.
    with pytest.raises(ValueError, match="init_qpos_joint_names"):
        apply_scene_variant_to_fragment(frag, variant)

    updated = apply_scene_variant_to_fragment(
        frag,
        variant,
        joint_order_by_uid={"drawer": ("slide_joint", "latch_joint")},
    )
    by_uid = {cfg.uid: cfg for cfg in updated.entities}
    assert by_uid["peg"].init_pos == pytest.approx((0.1, 0.2, 0.75))
    assert by_uid["peg"].init_rot[2] == pytest.approx(90.0, abs=1e-4)
    assert by_uid["peg"].attrs.mass_props.mass == pytest.approx(0.25)
    assert by_uid["peg"].attrs.material_props.static_friction == pytest.approx(0.85)
    assert by_uid["drawer"].init_qpos == pytest.approx([0.18, 0.0])
    assert list(by_uid["drawer"].init_qpos_joint_names) == [
        "slide_joint",
        "latch_joint",
    ]
    # Original fragment remains untouched.
    assert part.init_pos == (0.0, 0.0, 0.75)
    assert drawer.init_qpos is None


def test_rotated_footprint_and_fallback_constraints_are_enforced() -> None:
    """Sampler checks yaw-rotated bounds, validates fallback, and preserves fallback Z."""
    # A (0.20, 0.01) bar in a [-0.20, 0.20] x [-0.01, 0.01] region cannot fit at 90 deg yaw.
    impossible_yaw_spec = ConstrainedExpansionSpec(
        scene_id="rotated-bar-test",
        placements=(
            EntityPlacementSpec(
                entity_uid="bar",
                nominal_pos=(0.0, 0.0, 0.5),
                half_extents_xy=(0.20, 0.01),
                region=PlanarRegionConstraint((-0.20, -0.01), (0.20, 0.01)),
                yaw_range_rad=(math.pi * 0.5, math.pi * 0.5),
            ),
        ),
        max_attempts_per_entity=8,
    )
    with pytest.raises(RuntimeError, match="exhausted"):
        sample_constrained_variants(impossible_yaw_spec, seed=0, candidate_count=1)

    # Overlapping fallback poses must NOT be silently emitted when pairwise clearance fails.
    overlap_fallback_spec = ConstrainedExpansionSpec(
        scene_id="overlap-fallback-test",
        placements=(
            EntityPlacementSpec(
                entity_uid="a",
                nominal_pos=(0.0, 0.0, 0.4),
                half_extents_xy=(0.18, 0.18),
                region=PlanarRegionConstraint((-0.20, -0.20), (0.20, 0.20)),
                yaw_range_rad=(0.0, 0.0),
                fallback_pos=(0.0, 0.0, 0.4),
            ),
            EntityPlacementSpec(
                entity_uid="b",
                nominal_pos=(0.0, 0.0, 0.4),
                half_extents_xy=(0.18, 0.18),
                region=PlanarRegionConstraint((-0.20, -0.20), (0.20, 0.20)),
                yaw_range_rad=(0.0, 0.0),
                fallback_pos=(0.0, 0.0, 0.4),
            ),
        ),
        pairwise_clearance=MinPairwiseClearance(0.95, metric="euclidean"),
        max_attempts_per_entity=8,
    )
    with pytest.raises(RuntimeError, match="exhausted"):
        sample_constrained_variants(overlap_fallback_spec, seed=0, candidate_count=1)

    # When fallback is valid and height_fn is omitted, fallback Z is preserved.
    fb_z_spec = ConstrainedExpansionSpec(
        scene_id="fallback-z-test",
        placements=(
            EntityPlacementSpec(
                entity_uid="box",
                nominal_pos=(0.0, 0.0, 0.25),
                half_extents_xy=(0.05, 0.05),
                region=PlanarRegionConstraint((-0.5, -0.5), (0.5, 0.5)),
                exclusions=(PlanarBoxExclusion((-0.5, -0.5), (0.40, 0.5)),),
                fallback_pos=(0.45, 0.0, 1.25),
                yaw_range_rad=(0.0, 0.0),
            ),
        ),
        max_attempts_per_entity=2,
    )
    # Exclude almost everything except fallback area (0.45, 0.0); Z must be 1.25 if fallback triggers.
    res = sample_constrained_variants(
        ConstrainedExpansionSpec(
            scene_id="fallback-z-exact",
            placements=(
                EntityPlacementSpec(
                    entity_uid="box",
                    nominal_pos=(0.0, 0.0, 0.25),
                    half_extents_xy=(0.0, 0.0),
                    region=PlanarRegionConstraint((-1.0, -1.0), (1.0, 1.0)),
                    exclusions=(PlanarBoxExclusion((-1.0, -1.0), (0.99999, 1.0)),),
                    fallback_pos=(1.0, 0.0, 1.25),
                    yaw_range_rad=(0.0, 0.0),
                ),
            ),
            max_attempts_per_entity=2,
        ),
        seed=0,
        candidate_count=1,
    )
    assert res.variants[0].pose_changes[0].arena_pose[2][3] == pytest.approx(1.25)
    del fb_z_spec


def test_apply_scene_variant_to_fragment_initializes_none_physics_groups() -> None:
    """Mass-only and friction-only variants work on default RigidBodyPhysicsCfg()."""
    from embodichain.lab.sim.scene.expansion import (
        ScenePhysicsChange,
        SceneVariant,
    )

    default_part = RigidObjectCfg(
        uid="block",
        shape=CubeCfg(size=[0.05, 0.05, 0.05]),
        body_type="dynamic",
        init_pos=(0.0, 0.0, 0.5),
        attrs=RigidBodyPhysicsCfg(),
    )
    frag = SceneFragment([default_part])

    mass_only = SceneVariant(
        "s", 0, 0, (), physics_changes=(ScenePhysicsChange("block", mass=0.33),)
    )
    updated_mass = apply_scene_variant_to_fragment(frag, mass_only)
    assert updated_mass.entities[0].attrs.mass_props.mass == pytest.approx(0.33)

    fric_only = SceneVariant(
        "s",
        0,
        1,
        (),
        physics_changes=(ScenePhysicsChange("block", static_friction=0.72),),
    )
    updated_fric = apply_scene_variant_to_fragment(frag, fric_only)
    assert updated_fric.entities[
        0
    ].attrs.material_props.static_friction == pytest.approx(0.72)
    assert updated_fric.entities[0].attrs.material_props.dynamic_friction is None

    # Existing properties in the group are preserved when patching one field.
    part_with_dyn = RigidObjectCfg(
        uid="block",
        shape=CubeCfg(size=[0.05, 0.05, 0.05]),
        body_type="dynamic",
        init_pos=(0.0, 0.0, 0.5),
        attrs=RigidBodyPhysicsCfg.from_dict(
            {"material_props": {"dynamic_friction": 0.4, "restitution": 0.2}}
        ),
    )
    preserved = apply_scene_variant_to_fragment(
        SceneFragment([part_with_dyn]), fric_only
    )
    assert preserved.entities[0].attrs.material_props.static_friction == pytest.approx(
        0.72
    )
    assert preserved.entities[0].attrs.material_props.dynamic_friction == pytest.approx(
        0.4
    )
    assert preserved.entities[0].attrs.material_props.restitution == pytest.approx(0.2)


def test_apply_scene_variant_extras_preflights_all_targets_and_unsupported_physics() -> (
    None
):
    """apply_scene_variant_extras validates every channel before any write."""
    from types import SimpleNamespace
    import torch

    from embodichain.lab.sim.scene.expansion import (
        SceneAssetSwapChange,
        SceneJointInitChange,
        ScenePhysicsChange,
        SceneVariant,
        apply_scene_variant_extras,
    )

    writes: list[tuple[str, str]] = []

    class _FakeRigid:
        body_type = "dynamic"

        def __init__(self) -> None:
            self.mass = torch.tensor([4.0, 4.0, 4.0, 4.0])
            self.inertia = torch.ones(4, 3)
            self.friction = torch.tensor([0.5, 0.5, 0.5, 0.5])
            self.body_data = SimpleNamespace(
                mass=self.mass,
                inertia=self.inertia,
                body_view=SimpleNamespace(is_ready=True),
            )

        def get_mass(self, *, env_ids: list[int]) -> torch.Tensor:
            return self.mass[env_ids]

        def get_inertia(self, *, env_ids: list[int]) -> torch.Tensor:
            return self.inertia[env_ids]

        def get_friction(self, *, env_ids: list[int]) -> torch.Tensor:
            return self.friction[env_ids]

        def set_mass(self, values: torch.Tensor, *, env_ids: list[int]) -> None:
            writes.append(("mass", str(env_ids)))
            self.mass[env_ids] = values

        def set_inertia(self, values: torch.Tensor, *, env_ids: list[int]) -> None:
            writes.append(("inertia", str(env_ids)))
            self.inertia[env_ids] = values

        def set_friction(self, values: torch.Tensor, *, env_ids: list[int]) -> None:
            writes.append(("friction", str(env_ids)))
            self.friction[env_ids] = values

    class _FakeArtic:
        joint_names = ("door_hinge",)

        def __init__(self) -> None:
            self.qpos = torch.zeros(4, 1)

        def get_qpos(self) -> torch.Tensor:
            return self.qpos

        def set_qpos(
            self,
            qpos: torch.Tensor,
            *,
            env_ids: list[int],
            joint_ids=None,
            target: bool = False,
        ) -> None:
            del target
            writes.append(("qpos", str(env_ids)))
            if joint_ids is None:
                self.qpos[env_ids] = qpos
            else:
                self.qpos[env_ids, joint_ids] = qpos

    class _FakeSim:
        device = torch.device("cpu")
        physics_backend = "default"
        num_envs = 4

        def __init__(self) -> None:
            self.rigid = {"a": _FakeRigid()}
            self.artic = {"drawer": _FakeArtic()}

        def get_rigid_object_uid_list(self) -> list[str]:
            return list(self.rigid)

        def get_articulation_uid_list(self) -> list[str]:
            return list(self.artic)

        def get_robot_uid_list(self) -> list[str]:
            return []

        def get_rigid_object(self, uid: str):
            return self.rigid.get(uid)

        def get_articulation(self, uid: str):
            return self.artic.get(uid)

    sim = _FakeSim()

    # Unknown joint must fail BEFORE mass write mutates row 3.
    bad_joint = SceneVariant(
        "s",
        0,
        0,
        (),
        physics_changes=(ScenePhysicsChange("a", mass=0.3),),
        joint_init_changes=(SceneJointInitChange("drawer", {"missing_joint": 0.2}),),
    )
    with pytest.raises(ValueError, match="missing_joint"):
        apply_scene_variant_extras(sim, [bad_joint], env_ids=[3])
    assert writes == []
    assert float(sim.rigid["a"].mass[3]) == pytest.approx(4.0)

    # Restitution-only or distinct static/dynamic friction must fail closed before writes.
    restitution_only = SceneVariant(
        "s", 0, 1, (), physics_changes=(ScenePhysicsChange("a", restitution=0.8),)
    )
    with pytest.raises(ValueError, match="restitution"):
        apply_scene_variant_extras(sim, [restitution_only], env_ids=[3])
    assert writes == []

    split_friction = SceneVariant(
        "s",
        0,
        2,
        (),
        physics_changes=(
            ScenePhysicsChange("a", static_friction=0.9, dynamic_friction=0.4),
        ),
    )
    with pytest.raises(ValueError, match="distinct static_friction"):
        apply_scene_variant_extras(sim, [split_friction], env_ids=[3])
    assert writes == []

    # Asset swaps fail closed before any write.
    swap_var = SceneVariant(
        "s",
        0,
        3,
        (),
        physics_changes=(ScenePhysicsChange("a", mass=0.3),),
        asset_swaps=(SceneAssetSwapChange("a", "slot", "alt_mesh"),),
    )
    with pytest.raises(ValueError, match="asset_swaps"):
        apply_scene_variant_extras(sim, [swap_var], env_ids=[3])
    assert writes == []

    # Valid physics + joint patch succeeds and reports applied UIDs.
    good = SceneVariant(
        "s",
        0,
        4,
        (),
        physics_changes=(ScenePhysicsChange("a", mass=0.3, static_friction=0.7),),
        joint_init_changes=(SceneJointInitChange("drawer", {"door_hinge": 0.5}),),
    )
    applied = apply_scene_variant_extras(sim, [good], env_ids=[3])
    assert applied == {"physics": ("a",), "joints": ("drawer",)}
    assert float(sim.rigid["a"].mass[3]) == pytest.approx(0.3)
    assert float(sim.rigid["a"].friction[3]) == pytest.approx(0.7)
    assert float(sim.artic["drawer"].qpos[3, 0]) == pytest.approx(0.5)


def test_min_pairwise_clearance_checks_full_oriented_box_footprints() -> None:
    """MinPairwiseClearance rejects diagonal corner violations with and without explicit yaw."""
    import math

    from embodichain.lab.sim.scene.expansion import MinPairwiseClearance

    rule = MinPairwiseClearance(0.95, metric="euclidean")
    half = (0.18, 0.18)
    # Two axis-aligned 0.36 m squares placed diagonally at center distance 1.32 m:
    # max(hx, hy) radius gives 1.32 >= 0.18 + 0.18 + 0.95 = 1.31 (false pass),
    # while true corner-to-corner distance is 1.32 - 2 * 0.18 * sqrt(2) ~= 0.811 m < 0.95 m.
    d = 1.32 / math.sqrt(2.0)
    assert rule.violates(0.0, 0.0, half, d, d, half, yaw_rad_1=0.0, yaw_rad_2=0.0)
    assert rule.violates(0.0, 0.0, half, d, d, half)

    # Once corner-to-corner distance exceeds 0.95 m, exact OBB check passes.
    d_clear = (0.95 + 2.0 * math.hypot(*half) + 0.02) / math.sqrt(2.0)
    assert not rule.violates(
        0.0, 0.0, half, d_clear, d_clear, half, yaw_rad_1=0.0, yaw_rad_2=0.0
    )
    assert not rule.violates(0.0, 0.0, half, d_clear, d_clear, half)

    # Zero clearance must reject interior overlap while still allowing exact edge contact.
    from embodichain.lab.sim.scene.expansion import (
        ConstrainedExpansionSpec,
        EntityPlacementSpec,
        PlanarRegionConstraint,
        sample_constrained_variants,
    )

    sq = (0.125, 0.125)
    for metric in ("euclidean", "aabb"):
        zero_rule = MinPairwiseClearance(0.0, metric=metric)
        assert zero_rule.violates(
            0.0, 0.0, sq, 0.0, 0.0, sq, yaw_rad_1=0.0, yaw_rad_2=0.0
        )
        assert zero_rule.violates(
            0.0, 0.0, sq, 0.20, 0.0, sq, yaw_rad_1=0.0, yaw_rad_2=0.0
        )
        assert not zero_rule.violates(
            0.0, 0.0, sq, 0.25, 0.0, sq, yaw_rad_1=0.0, yaw_rad_2=0.0
        )

    # Euclidean sampler at clearance=0 rejects forced complete overlap, accepts edge contact.
    pin_a = PlanarRegionConstraint(
        bounds_min_xy=(-0.125, -0.125), bounds_max_xy=(0.125, 0.125)
    )
    overlap_spec = ConstrainedExpansionSpec(
        scene_id="zero-clearance-overlap",
        placements=(
            EntityPlacementSpec("a", (0.0, 0.0, 0.0), half_extents_xy=sq, region=pin_a),
            EntityPlacementSpec("b", (0.0, 0.0, 0.0), half_extents_xy=sq, region=pin_a),
        ),
        pairwise_clearance=MinPairwiseClearance(0.0, metric="euclidean"),
        max_attempts_per_entity=4,
    )
    with pytest.raises(RuntimeError, match="exhausted"):
        sample_constrained_variants(overlap_spec, seed=0, candidate_count=1)

    pin_b_touch = PlanarRegionConstraint(
        bounds_min_xy=(0.125, -0.125), bounds_max_xy=(0.375, 0.125)
    )
    contact_spec = ConstrainedExpansionSpec(
        scene_id="zero-clearance-contact",
        placements=(
            EntityPlacementSpec("a", (0.0, 0.0, 0.0), half_extents_xy=sq, region=pin_a),
            EntityPlacementSpec(
                "b", (0.25, 0.0, 0.0), half_extents_xy=sq, region=pin_b_touch
            ),
        ),
        pairwise_clearance=MinPairwiseClearance(0.0, metric="euclidean"),
        max_attempts_per_entity=4,
    )
    contact_src = sample_constrained_variants(contact_spec, seed=0, candidate_count=1)
    assert len(contact_src) == 1
