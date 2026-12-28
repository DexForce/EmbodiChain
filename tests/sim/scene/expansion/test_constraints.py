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
