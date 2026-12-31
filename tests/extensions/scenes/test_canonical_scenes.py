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


def test_locomotion_zero_obstacle_oriented_footprint_and_ground_plane_export(
    tmp_path: Path,
) -> None:
    """Locomotion rejects zero-obstacle expansion, enforces oriented box clearance, and keeps ground plane False."""
    from embodichain.lab.sim.scene.providers import load_gensim_scene_spec

    spec = get_scene_spec("locomotion-terrain-course")
    provider = resolve_scene_provider(spec)
    artifacts = provider.prepare(spec, offline=True)

    # Zero obstacle density must fail closed on expansion / layout export (no absent UIDs).
    zero_opts = SceneBuildOptions(
        params={"terrain_type": "flat", "obstacle_density": 0.0}
    )
    with pytest.raises(ValueError, match="zero movable corridor obstacles"):
        provider.build_expansion_source(
            spec, artifacts=artifacts, options=zero_opts, preset_id="obstacle_corridor"
        )
    with pytest.raises(ValueError, match="zero movable corridor obstacles"):
        provider.export_layout_input(
            spec, artifacts=artifacts, options=zero_opts, preset_id="obstacle_corridor"
        )

    # Full 0.36x0.36 m oriented box footprint stays >= 1.25 m outside every spawn pad.
    build = provider.build_scene(
        spec, artifacts=artifacts, options=SceneBuildOptions(seed=0)
    )
    assert build.terrain_data is not None and build.fragment is not None
    origins_xy = build.terrain_data.origins.reshape(-1, 3)[:, :2]
    hx = hy = 0.18

    def _obb_point_dist(
        cx: float, cy: float, yaw: float, px: float, py: float
    ) -> float:
        dx, dy = px - cx, py - cy
        c, s = math.cos(yaw), math.sin(yaw)
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        return math.hypot(max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0))

    for cfg in build.fragment.entities:
        if cfg.uid.startswith("corridor_obstacle_"):
            for sx, sy in origins_xy:
                assert (
                    _obb_point_dist(
                        float(cfg.init_pos[0]),
                        float(cfg.init_pos[1]),
                        0.0,
                        float(sx),
                        float(sy),
                    )
                    >= 1.25 - 1e-6
                )

    bundle = prepare_scene_expansion(
        spec, preset_id="obstacle_corridor", seed=0, candidate_count=6, offline=True
    )
    from embodichain.lab.sim.scene.expansion.constraints import _obb_distance_2d

    # Check both seed=0 and regression seed=166 (8 candidates) for full OBB edge-to-edge clearance >= 0.95 m.
    for test_seed, cand_count in ((0, 6), (166, 8)):
        exp_bundle = (
            bundle
            if test_seed == 0
            else prepare_scene_expansion(
                spec,
                preset_id="obstacle_corridor",
                seed=test_seed,
                candidate_count=cand_count,
                offline=True,
            )
        )
        for variant in exp_bundle.candidate_source:
            placed_boxes: list[tuple[float, float, float]] = []
            for change in variant.pose_changes:
                ox, oy = float(change.arena_pose[0][3]), float(change.arena_pose[1][3])
                yaw = math.atan2(
                    float(change.arena_pose[1][0]), float(change.arena_pose[0][0])
                )
                for sx, sy in origins_xy:
                    assert (
                        _obb_distance_2d(
                            ox, oy, hx, hy, yaw, float(sx), float(sy), 0.0, 0.0, 0.0
                        )
                        >= 1.25 - 1e-6
                    )
                for px, py, pyaw in placed_boxes:
                    assert (
                        _obb_distance_2d(ox, oy, hx, hy, yaw, px, py, hx, hy, pyaw)
                        >= 0.95 - 1e-6
                    )
                placed_boxes.append((ox, oy, yaw))

    # Single-tile flat and slope terrains update BOTH robot_spawn_origin and goal_pad inside tile bounds.
    from embodichain.lab.sim.scene import resolve_scene_for_gym

    for terrain_type in ("flat", "slope"):
        tile_params = {"terrain_type": terrain_type, "obstacle_density": 0.0}
        tile_build = provider.build_scene(
            spec,
            artifacts=artifacts,
            options=SceneBuildOptions(seed=0, params=tile_params),
        )
        tile_gym = resolve_scene_for_gym(
            "locomotion-terrain-course",
            physics_backend="newton",
            params=tile_params,
            seed=0,
            offline=True,
        )
        assert tile_build.terrain_data is not None
        verts = tile_build.terrain_data.vertices
        xmin, xmax = float(verts[:, 0].min()), float(verts[:, 0].max())
        ymin, ymax = float(verts[:, 1].min()), float(verts[:, 1].max())
        for anchor_name in ("robot_spawn_origin", "goal_pad"):
            b_pos = tile_build.anchors[anchor_name].pos
            g_pos = tile_gym.anchors[anchor_name].pos
            assert g_pos == pytest.approx(b_pos, abs=1e-5)
            assert xmin <= g_pos[0] <= xmax
            assert ymin <= g_pos[1] <= ymax
            assert g_pos[:2] == pytest.approx((0.0, 0.0), abs=1e-5)

    # Rough heightfield expansion with params.seed=314 must sample obstacle Z on
    # Gym's seed-314 terrain rather than rebuilding terrain with expansion seed=0.
    from embodichain.compute.geometry.terrain import sample_heightfield_elevation

    rough_params = {"terrain_type": "rough_heightfield", "seed": 314}
    rough_gym = resolve_scene_for_gym(
        "locomotion-terrain-course",
        physics_backend="newton",
        params=rough_params,
        offline=True,
    )
    rough_td = rough_gym.terrain_data
    assert rough_td is not None and rough_td.heightfield is not None
    rough_bundle = prepare_scene_expansion(
        "locomotion-terrain-course",
        preset_id="obstacle_corridor",
        seed=0,
        candidate_count=4,
        params=rough_params,
        offline=True,
    )
    rough_bundle_314 = prepare_scene_expansion(
        "locomotion-terrain-course",
        preset_id="obstacle_corridor",
        seed=0,
        scene_seed=314,
        candidate_count=4,
        params=rough_params,
        offline=True,
    )
    rough_bundle_0 = prepare_scene_expansion(
        "locomotion-terrain-course",
        preset_id="obstacle_corridor",
        seed=0,
        scene_seed=0,
        candidate_count=4,
        params=rough_params,
        offline=True,
    )
    rough_gym_0 = resolve_scene_for_gym(
        "locomotion-terrain-course",
        physics_backend="newton",
        seed=0,
        params=rough_params,
        offline=True,
    )
    assert rough_bundle.fingerprint == rough_bundle_314.fingerprint
    assert rough_bundle.fingerprint == rough_gym.fingerprint
    assert rough_bundle.fingerprint != rough_bundle_0.fingerprint
    assert rough_bundle_0.fingerprint == rough_gym_0.fingerprint
    x_orig = float(rough_td.vertices[:, 0].min())
    y_orig = float(rough_td.vertices[:, 1].min())
    for variant in rough_bundle.candidate_source:
        for change in variant.pose_changes:
            ox = float(change.arena_pose[0][3])
            oy = float(change.arena_pose[1][3])
            oz = float(change.arena_pose[2][3])
            ground_z = sample_heightfield_elevation(
                rough_td.heightfield,
                x=ox,
                y=oy,
                x_origin=x_orig,
                y_origin=y_orig,
                horizontal_scale=0.25,
            )
            assert oz == pytest.approx(ground_z + 0.21, abs=1e-5)

    # Reopened stepping_stones export preserves enable_ground_plane=False.
    stepping_dir = provider.export_editable_gensim(
        spec,
        artifacts=artifacts,
        options=SceneBuildOptions(
            seed=0, params={"terrain_type": "stepping_stones", "obstacle_density": 0.0}
        ),
        output_dir=tmp_path / "stepping_export",
    )
    reopened = load_gensim_scene_spec(stepping_dir)
    assert reopened.runtime.enable_ground_plane is False
    assert reopened.supports_editable_gensim is False

    # Reopened single-tile slope export preserves resolved spawn anchor and bounds
    # instead of falling back to the default curriculum_grid anchor (-6, -9, 0.85).
    slope_opts = SceneBuildOptions(
        seed=0, params={"terrain_type": "slope", "obstacle_density": 0.0}
    )
    slope_build = provider.build_scene(spec, artifacts=artifacts, options=slope_opts)
    slope_dir = provider.export_editable_gensim(
        spec,
        artifacts=artifacts,
        options=slope_opts,
        output_dir=tmp_path / "slope_export",
    )
    reopened_slope = load_gensim_scene_spec(slope_dir)
    reopened_spawn = reopened_slope.anchor_map()["robot_spawn_origin"]
    expected_spawn = slope_build.anchors["robot_spawn_origin"]
    assert reopened_spawn.pos == pytest.approx(expected_spawn.pos, abs=1e-5)
    assert reopened_spawn.pos[:2] != pytest.approx((-6.0, -9.0), abs=0.5)
    reopened_bounds = reopened_slope.region_map()["curriculum_grid_bounds"]
    expected_bounds = slope_build.regions["curriculum_grid_bounds"]
    assert reopened_bounds.bounds_min == pytest.approx(
        expected_bounds.bounds_min, abs=1e-5
    )
    assert reopened_bounds.bounds_max == pytest.approx(
        expected_bounds.bounds_max, abs=1e-5
    )
    reopened_pad = reopened_slope.region_map()["start_pad"]
    expected_pad = slope_build.regions["start_pad"]
    assert reopened_pad.bounds_min == pytest.approx(expected_pad.bounds_min, abs=1e-5)
    assert reopened_pad.bounds_max == pytest.approx(expected_pad.bounds_max, abs=1e-5)


def test_microwave_joint_names_workbench_6_parts_tabletop_children_and_robocasa_bridges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify microwave joint names, workbench 6-part solve, tabletop expansion/export, and RoboCasa bridges."""
    import json

    from embodichain.extensions.scenes.household import _robocasa_convert as rc_conv
    from embodichain.extensions.scenes.household.kitchen import (
        RobocasaKitchenSceneProvider,
    )
    from embodichain.extensions.scenes.prefabs._furniture import (
        make_microwave_articulation,
    )
    from embodichain.lab.sim.scene.provider import PreparedSceneArtifacts

    # 1. Microwave binds opening angle by explicit joint name.
    mw = make_microwave_articulation(
        tmp_path / "microwave.urdf", door_open_rad=math.radians(55.0)
    )
    assert mw.init_qpos == pytest.approx([math.radians(55.0), 0.0, 0.0, 0.0])
    assert tuple(mw.init_qpos_joint_names) == (
        "door_hinge",
        "turntable_joint",
        "knob_joint",
        "button_joint",
    )

    # 2. _find_examples_robocasa_dir() delegates to installed-aware _examples_root().
    fake_examples = tmp_path / "installed_share" / "examples"
    rc_dir = fake_examples / "sim" / "robocasa365"
    rc_dir.mkdir(parents=True)
    (rc_dir / "_sources.py").write_text("# stub\n", encoding="utf-8")
    (rc_dir / "_prepare.py").write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(
        "embodichain.cli.run_example._examples_root", lambda: fake_examples
    )
    assert rc_conv._find_examples_robocasa_dir() == rc_dir

    # 3. Converted RoboCasa branch exposes measured anchors to Gym and fails closed on export_editable_gensim.
    rc_spec = get_scene_spec("robocasa-kitchen")
    rc_provider = RobocasaKitchenSceneProvider()
    fake_usd = tmp_path / "KitchenScene.usdc"
    fake_usd.write_bytes(b"PXR-USDC")
    fake_artifacts = PreparedSceneArtifacts(
        data_root=tmp_path,
        paths={"usd": fake_usd},
        metadata={
            "task_preset": "open_microwave",
            "robocasa_meta": {
                "anchors": {
                    "robot_mount_mobile": {
                        "pos": [1.25, -2.35, 0.0],
                        "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                        "role": "robot_mount",
                    }
                },
                "camera_eye": [1.0, -3.0, 2.0],
                "camera_target": [1.0, -1.0, 0.9],
            },
        },
    )
    built_rc = rc_provider.build_scene(
        rc_spec,
        artifacts=fake_artifacts,
        options=SceneBuildOptions(params={"task_preset": "open_microwave"}),
    )
    assert built_rc.anchors["robot_mount_mobile"].pos == pytest.approx(
        (1.25, -2.35, 0.0)
    )
    with pytest.raises(ValueError, match="cannot be exported"):
        rc_provider.export_editable_gensim(
            rc_spec,
            artifacts=fake_artifacts,
            options=SceneBuildOptions(params={"task_preset": "open_microwave"}),
            output_dir=tmp_path / "rc_export",
        )

    # 4. Industrial assembly workbench solves 6-part seeded layout without double-subtracting margins.
    wb_spec = get_scene_spec("industrial-assembly-workbench")
    wb_provider = resolve_scene_provider(wb_spec)
    if wb_provider.artifact_status(wb_spec).ready:
        wb_arts = wb_provider.prepare(wb_spec, offline=True)
        wb_base = wb_provider.build_scene(
            wb_spec,
            artifacts=wb_arts,
            options=SceneBuildOptions(
                seed=0, params={"part_count": 6, "hole_shape": "hex"}
            ),
        )
        wb_seeded = wb_provider.build_scene(
            wb_spec,
            artifacts=wb_arts,
            options=SceneBuildOptions(
                seed=7, params={"part_count": 6, "hole_shape": "hex"}
            ),
        )
        assert wb_seeded.metadata.get("layout_status") == "solved"
        base_pos = {c.uid: c.init_pos for c in wb_base.fragment.entities}
        seed_pos = {c.uid: c.init_pos for c in wb_seeded.fragment.entities}
        assert any(
            not np.allclose(base_pos[uid], seed_pos[uid])
            for uid in base_pos
            if uid in {"target_peg", "spare_pin_a", "spare_pin_b", "hex_block"}
        )

    # 5. TabletopFourBases: children follow moved bases in expansion AND export honors seed + SceneExportImporter.
    tb_spec = get_scene_spec("tabletop-four-bases")
    tb_provider = resolve_scene_provider(tb_spec)
    if tb_provider.artifact_status(tb_spec).ready:
        from embodichain.gen_sim.scene_engine.pipeline.utils.scene_importer import (
            SceneExportImporter,
        )

        tb_arts = tb_provider.prepare(tb_spec, offline=True)
        tb_orig, _, _, children_by_parent = tb_provider._load_tabletop_entities(
            tb_arts, needs_rendering=False
        )
        tb_bundle = prepare_scene_expansion(
            tb_spec,
            preset_id="four_bases_layout",
            seed=12,
            candidate_count=3,
            offline=True,
        )
        for variant in tb_bundle.candidate_source:
            by_uid = {c.entity_uid: c.arena_pose for c in variant.pose_changes}
            for base_uid in children_by_parent.get("table", ()):
                assert base_uid in by_uid
                dx = float(by_uid[base_uid][0][3]) - float(
                    tb_orig[base_uid].init_pos[0]
                )
                dy = float(by_uid[base_uid][1][3]) - float(
                    tb_orig[base_uid].init_pos[1]
                )
                for child_uid in children_by_parent.get(base_uid, ()):
                    assert child_uid in by_uid
                    assert float(by_uid[child_uid][0][3]) == pytest.approx(
                        float(tb_orig[child_uid].init_pos[0]) + dx, abs=1e-6
                    )
                    assert float(by_uid[child_uid][1][3]) == pytest.approx(
                        float(tb_orig[child_uid].init_pos[1]) + dy, abs=1e-6
                    )

        # Seeded export reflects build_scene poses and passes SceneExportImporter.
        seeded_build = tb_provider.build_scene(
            tb_spec, artifacts=tb_arts, options=SceneBuildOptions(seed=42)
        )
        tb_export = tb_provider.export_editable_gensim(
            tb_spec,
            artifacts=tb_arts,
            options=SceneBuildOptions(seed=42),
            output_dir=tmp_path / "tb_seeded_export",
        )
        SceneExportImporter(
            output_root=tb_export.parent, scene_export_root=tb_export
        ).read_scene_and_graph()
        exported_cfg = json.loads(
            (tb_export / "scene_config.json").read_text(encoding="utf-8")
        )
        exported_pos = {
            item["uid"]: item["init_pos"]
            for sec in ("background", "rigid_object")
            for item in exported_cfg.get(sec, ())
        }
        for cfg in seeded_build.fragment.entities:
            assert exported_pos[cfg.uid] == pytest.approx(list(cfg.init_pos), abs=1e-6)


def test_robocasa_modular_kitchen_counter_height_updates_anchors_through_gym(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """modular_kitchen updates robot_mount_tabletop and countertop_prep_center at both counter_height_m limits."""
    import trimesh

    from embodichain.extensions.scenes.household.kitchen import (
        RobocasaKitchenSceneProvider,
    )
    from embodichain.lab.sim.scene import resolve_scene_for_gym
    from embodichain.lab.sim.scene.provider import (
        PreparedSceneArtifacts,
        SceneArtifactStatus,
        clear_scene_provider_cache,
    )

    dummy_urdf = tmp_path / "dummy.urdf"
    dummy_urdf.write_text(
        '<robot name="d"><link name="base"/></robot>', encoding="utf-8"
    )
    dummy_ply = tmp_path / "cup.ply"
    trimesh.creation.box(extents=[0.06, 0.06, 0.08]).export(dummy_ply)
    dummy_glb = tmp_path / "tray.glb"
    trimesh.creation.box(extents=[0.30, 0.20, 0.04]).export(dummy_glb)

    fake_paths = {
        "microwave": dummy_urdf,
        "cabinet": dummy_urdf,
        "drawer": dummy_urdf,
        "kitchen_tray": dummy_glb,
        "coffee_cup": dummy_ply,
        "paper_cup": dummy_ply,
    }
    monkeypatch.setattr(
        RobocasaKitchenSceneProvider,
        "artifact_status",
        lambda self, spec, *, data_root=None: SceneArtifactStatus(
            ready=True, data_root=tmp_path, paths=fake_paths
        ),
    )
    monkeypatch.setattr(
        RobocasaKitchenSceneProvider,
        "prepare",
        lambda self, spec, *, data_root=None, offline=False, **kw: PreparedSceneArtifacts(
            data_root=tmp_path,
            paths=fake_paths,
            metadata={"task_preset": "modular_kitchen"},
        ),
    )
    clear_scene_provider_cache()
    try:
        from embodichain.lab.gym.utils.composition import (
            resolve_gym_components,
        )

        emb_file = tmp_path / "franka_tabletop.yaml"
        emb_file.write_text(
            """embodiment_id: franka_tabletop
sensor: []
simulation:
  class_type: Franka
  arm_model: fr3
  uid: FrankaPanda
""",
            encoding="utf-8",
        )
        spec = get_scene_spec("robocasa-kitchen")
        provider = resolve_scene_provider(spec)
        artifacts = provider.prepare(spec, offline=True)
        for counter_h in (0.70, 0.95):
            params = {
                "task_preset": "modular_kitchen",
                "counter_height_m": counter_h,
            }
            built = provider.build_scene(
                spec,
                artifacts=artifacts,
                options=SceneBuildOptions(params=params, needs_rendering=False),
            )
            gym_scene = resolve_scene_for_gym(
                "robocasa-kitchen",
                physics_backend="newton",
                params=params,
                offline=True,
            )
            composed = resolve_gym_components(
                {
                    "id": "UnitKitchenCounterMount-v1",
                    "physics": "newton",
                    "scene": {
                        "id": "robocasa-kitchen",
                        "params": params,
                        "offline": True,
                    },
                    "embodiment": {
                        "component": "./franka_tabletop.yaml",
                        "anchor": "robot_mount_tabletop",
                    },
                    "env": {"events": {}},
                },
                base_dir=tmp_path,
            )
            assert composed.config["robot"]["init_pos"][2] == pytest.approx(counter_h)
            for anchor_name in ("robot_mount_tabletop", "countertop_prep_center"):
                assert built.anchors[anchor_name].pos[2] == pytest.approx(counter_h)
                assert built.fragment is not None
                assert float(
                    built.fragment.anchors[anchor_name][2][3]
                ) == pytest.approx(counter_h)
                assert gym_scene.anchors[anchor_name].pos[2] == pytest.approx(counter_h)
    finally:
        clear_scene_provider_cache()
