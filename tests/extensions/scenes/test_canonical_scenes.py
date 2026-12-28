# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Compliance and geometric-invariant tests for the three canonical domain scenes."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch

from embodichain.extensions.scenes.assembly._parts import (
    VALID_HOLE_SHAPES,
    build_fixture_plate_mesh,
    build_peg_mesh,
)
from embodichain.extensions.scenes.household._robocasa_convert import (
    strip_robot_from_mjcf,
)
from embodichain.extensions.scenes.locomotion._terrain_gen import (
    VALID_TERRAIN_TYPES,
    generate_locomotion_terrain,
)
from embodichain.extensions.tasks.locomotion.velocity.rough.curriculum import (
    TerrainCurriculum,
)
from embodichain.lab.sim.scene.expansion_bridge import prepare_scene_expansion
from embodichain.lab.sim.scene.gym_adapter import resolve_scene_for_gym
from embodichain.lab.sim.scene.provider import (
    ExpandableSceneProvider,
    GenSimEditableSceneProvider,
    ProceduralSceneProvider,
    SceneBuildOptions,
    resolve_scene_provider,
)
from embodichain.scene_registry import get_scene_spec

pytestmark = pytest.mark.no_sim


def test_robocasa_strip_robot_from_mjcf_preserves_kitchen_fixtures_and_spawn_pose() -> (
    None
):
    """Stripping robot subtrees removes robot0/mobilebase0/gripper0 and preserves fixtures."""
    synthetic_mjcf = ET.fromstring("""<mujoco model="TestKitchen">
  <asset>
    <mesh name="robot0_arm_mesh" file="/tmp/robosuite/models/assets/robots/panda/link0.stl"/>
    <mesh name="microwave_door_mesh" file="/tmp/robocasa/models/assets/fixtures/microwave.obj"/>
  </asset>
  <worldbody>
    <body name="mobilebase0_base" pos="0.35 -1.15 0.0" quat="0.7071068 0 0 0.7071068">
      <joint name="mobilebase0_joint_forward" type="slide"/>
      <body name="robot0_base" pos="0 0 0.5">
        <joint name="robot0_joint1" type="hinge"/>
        <body name="gripper0_right_eef">
          <joint name="gripper0_finger_joint1" type="slide"/>
        </body>
      </body>
    </body>
    <body name="microwave_main" pos="-0.4 0.5 0.9">
      <body name="microwave_door">
        <joint name="microwave_microjoint" type="hinge" range="-1.57 0.0"/>
      </body>
    </body>
    <body name="bowl1_main" pos="0.4 0.4 0.95">
      <joint name="bowl1_free" type="free"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="robot0_torq1" joint="robot0_joint1"/>
    <motor name="mobilebase0_vel" joint="mobilebase0_joint_forward"/>
  </actuator>
  <sensor>
    <jointpos name="robot0_jpos" joint="robot0_joint1"/>
  </sensor>
  <contact>
    <exclude body1="robot0_base" body2="gripper0_right_eef"/>
  </contact>
</mujoco>""")

    cleaned, summary = strip_robot_from_mjcf(synthetic_mjcf)
    remaining_body_names = [b.get("name") for b in cleaned.iter("body")]
    assert "microwave_main" in remaining_body_names
    assert "bowl1_main" in remaining_body_names
    assert not any(
        n and n.startswith(("robot0", "mobilebase0", "gripper0"))
        for n in remaining_body_names
    )
    for section in ("actuator", "sensor", "contact"):
        elem = cleaned.find(section)
        assert elem is not None and len(elem) == 0
    assert summary["robot_spawn_pos"] == pytest.approx([0.35, -1.15, 0.0])
    assert any(j["name"] == "microwave_microjoint" for j in summary["remaining_joints"])
    assert any(b["uid"] == "bowl1_main" for b in summary["remaining_free_bodies"])


@pytest.mark.parametrize("hole_shape", VALID_HOLE_SHAPES)
@pytest.mark.parametrize("clearance_mm", [0.5, 2.0, 4.0])
def test_industrial_assembly_parametric_socket_and_peg_geometry(
    hole_shape: str, clearance_mm: float
) -> None:
    """Parametric fixture plate and peg stay Z-up on Z=0 with exact radial clearance."""
    peg_radius = 0.015
    plate_v, plate_f = build_fixture_plate_mesh(
        hole_shape=hole_shape, peg_radius_m=peg_radius, clearance_mm=clearance_mm
    )
    peg_v, peg_f = build_peg_mesh(hole_shape=hole_shape, peg_radius_m=peg_radius)

    assert np.isfinite(plate_v).all() and len(plate_f) > 0
    assert np.isfinite(peg_v).all() and len(peg_f) > 0
    assert plate_v[:, 2].min() == pytest.approx(0.0, abs=1e-5)
    assert peg_v[:, 2].min() == pytest.approx(0.0, abs=1e-5)

    # Inner cavity wall vertices lie strictly above base_thickness=0.012 and inside plate margins.
    upper = plate_v[plate_v[:, 2] > 0.02]
    radii = np.hypot(upper[:, 0], upper[:, 1])
    inner_radii = radii[radii < 0.06]
    expected_min_r = peg_radius + clearance_mm * 1e-3
    assert len(inner_radii) > 0
    # For round/hex/square, minimum vertex radius of the inner cavity >= expected_min_r.
    assert float(inner_radii.min()) >= expected_min_r - 1e-4


@pytest.mark.parametrize("terrain_type", VALID_TERRAIN_TYPES)
def test_locomotion_terrain_generator_normals_and_curriculum_contract(
    terrain_type: str,
) -> None:
    """Every terrain archetype has +Z upward normals and works with TerrainCurriculum."""
    terrain = generate_locomotion_terrain(
        terrain_type=terrain_type,
        difficulty=0.65,
        tile_size_m=6.0,
        num_rows=2,
        num_cols=3,
        horizontal_scale=0.3,
        seed=7,
    )
    assert terrain.vertices.ndim == 2 and terrain.vertices.shape[1] == 3
    assert terrain.triangles.ndim == 2 and terrain.triangles.shape[1] == 3
    assert np.isfinite(terrain.vertices).all()

    # Check upward +Z face normals on sampled triangles.
    v0 = terrain.vertices[terrain.triangles[:200, 0]]
    v1 = terrain.vertices[terrain.triangles[:200, 1]]
    v2 = terrain.vertices[terrain.triangles[:200, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    assert bool((normals[:, 2] > 0.0).all())

    expected_rows, expected_cols = (
        (2, 3) if terrain_type == "curriculum_grid" else (1, 1)
    )
    assert terrain.origins.shape == (expected_rows, expected_cols, 3)

    # Directly verify compatibility with TerrainCurriculum.
    gen = torch.Generator().manual_seed(0)
    curriculum = TerrainCurriculum(
        origins=torch.from_numpy(terrain.origins),
        num_envs=8,
        max_init_level=expected_rows - 1,
        terrain_length=terrain.tile_size_m,
        episode_length_s=20.0,
        generator=gen,
    )
    assert curriculum.env_origins.shape == (8, 3)


def test_locomotion_expansion_enforces_spawn_pad_clearance(tmp_path: Path) -> None:
    """Locomotion corridor expansion keeps every obstacle strictly outside all tile spawn pads."""
    spec = get_scene_spec("locomotion-terrain-course")
    provider = resolve_scene_provider(spec)
    assert isinstance(provider, ProceduralSceneProvider)
    assert isinstance(provider, ExpandableSceneProvider)
    assert isinstance(provider, GenSimEditableSceneProvider)

    artifacts = provider.prepare(spec, offline=True)
    build = provider.build_scene(
        spec, artifacts=artifacts, options=SceneBuildOptions(seed=0)
    )
    assert build.terrain_data is not None
    origins_xy = build.terrain_data.origins.reshape(-1, 3)[:, :2]

    bundle = prepare_scene_expansion(
        spec, preset_id="obstacle_corridor", seed=42, candidate_count=8, offline=True
    )
    for variant in bundle.candidate_source:
        for change in variant.pose_changes:
            ox, oy = change.arena_pose[0][3], change.arena_pose[1][3]
            for sx, sy in origins_xy:
                assert math.hypot(ox - float(sx), oy - float(sy)) >= 1.25 - 1e-6

    gym_scene = resolve_scene_for_gym(
        spec, physics_backend="newton", num_envs=8, offline=True
    )
    assert gym_scene.terrain_data is not None
    assert "background" in gym_scene.simulation

    exported = provider.export_editable_gensim(
        spec,
        artifacts=artifacts,
        options=SceneBuildOptions(seed=0),
        output_dir=tmp_path / "locomotion_gensim",
    )
    assert (exported / "terrain.npz").is_file()
    assert (exported / "scene_config.json").is_file()


@pytest.mark.parametrize(
    ("scene_id", "preset_id"),
    [
        ("robocasa-kitchen", "counter_clutter"),
        ("industrial-assembly-workbench", "parts_tray_randomization"),
        ("industrial-assembly-workbench", "fixture_and_parts"),
    ],
)
def test_cached_canonical_manipulation_scenes_enforce_domain_constraints(
    scene_id: str, preset_id: str, tmp_path: Path
) -> None:
    """Household and industrial assembly scenes satisfy full protocols and domain clearances."""
    spec = get_scene_spec(scene_id)
    provider = resolve_scene_provider(spec)
    status = provider.artifact_status(spec)
    if not status.ready:
        pytest.skip(
            f"Local data assets for {scene_id} are not cached: {status.missing}"
        )

    assert isinstance(provider, ProceduralSceneProvider)
    assert isinstance(provider, ExpandableSceneProvider)
    assert isinstance(provider, GenSimEditableSceneProvider)

    artifacts = provider.prepare(spec, offline=True)
    bundle = prepare_scene_expansion(
        spec, preset_id=preset_id, seed=7, candidate_count=6, offline=True
    )
    assert len(bundle.candidate_source) == 6

    if scene_id == "robocasa-kitchen":
        excl = spec.region_map()["door_sweep_clearance"]
        for variant in bundle.candidate_source:
            for change in variant.pose_changes:
                x, y = change.arena_pose[0][3], change.arena_pose[1][3]
                in_excl = (
                    excl.bounds_min[0] <= x <= excl.bounds_max[0]
                    and excl.bounds_min[1] <= y <= excl.bounds_max[1]
                )
                assert (
                    not in_excl
                ), f"Prop {change.entity_uid} violated microwave door sweep!"
            joint_map = {
                jc.entity_uid: dict(jc.joint_qpos) for jc in variant.joint_init_changes
            }
            assert "microwave" in joint_map
            assert 0.0 <= joint_map["microwave"]["door_hinge"] <= 1.05
            assert "cabinet_drawer" in joint_map
            assert 0.0 <= joint_map["cabinet_drawer"]["cabinet_to_drawer"] <= 0.16
    elif preset_id == "parts_tray_randomization":
        fixture_pad = spec.region_map()["fixture_mount_pad"]
        for variant in bundle.candidate_source:
            for change in variant.pose_changes:
                x, y = change.arena_pose[0][3], change.arena_pose[1][3]
                in_pad = (
                    fixture_pad.bounds_min[0] <= x <= fixture_pad.bounds_max[0]
                    and fixture_pad.bounds_min[1] <= y <= fixture_pad.bounds_max[1]
                )
                assert not in_pad, f"Part {change.entity_uid} overlapped fixture_plate!"
            phys_map = {pc.entity_uid: pc for pc in variant.physics_changes}
            assert "target_peg" in phys_map
            assert 0.05 <= float(phys_map["target_peg"].mass) <= 0.15
            assert 0.4 <= float(phys_map["target_peg"].static_friction) <= 1.0

    exported = provider.export_editable_gensim(
        spec,
        artifacts=artifacts,
        options=SceneBuildOptions(seed=0),
        output_dir=tmp_path / f"{scene_id}_gensim",
    )
    assert (exported / "scene_config.json").is_file()
    assert (exported / "scene_graph.json").is_file()
