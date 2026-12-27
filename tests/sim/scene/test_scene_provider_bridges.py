# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for policy-free SceneProvider filters, Gym adapter, Expansion bridge, and GenSim I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from embodichain.lab.gym.utils.composition import resolve_gym_components
from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg, RigidObjectCfg
from embodichain.lab.sim.scene import SceneFragment
from embodichain.lab.sim.scene.expansion import FixedSceneCandidateSource
from embodichain.lab.sim.scene.expansion_bridge import prepare_scene_expansion
from embodichain.lab.sim.scene.gym_adapter import resolve_scene_for_gym
from embodichain.lab.sim.scene.provider import (
    SceneBuildOptions,
    apply_scene_entity_filters,
    export_fragment_to_gensim,
    resolve_scene_provider,
)
from embodichain.lab.sim.scene.providers import (
    GenSimSceneProvider,
    load_gensim_scene_spec,
)
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.scene_registry import get_scene_spec

pytestmark = pytest.mark.no_sim


def test_apply_scene_entity_filters_excludes_overrides_and_fails_closed() -> None:
    """Entity filters drop excluded UIDs, merge nested physics attrs, and reject unknown UIDs."""
    table = RigidObjectCfg(
        uid="table",
        shape=CubeCfg(size=[1.0, 0.8, 0.5]),
        body_type="static",
        init_pos=(0.0, 0.0, 0.25),
    )
    block = RigidObjectCfg(
        uid="block",
        shape=CubeCfg(size=[0.05, 0.05, 0.05]),
        body_type="dynamic",
        init_pos=(0.1, 0.2, 0.525),
        attrs=RigidBodyPhysicsCfg.from_dict(
            {"mass_props": {"mass": 0.1}, "material_props": {"static_friction": 0.5}}
        ),
    )
    extra = RigidObjectCfg(
        uid="extra",
        shape=CubeCfg(size=[0.04, 0.04, 0.04]),
        body_type="dynamic",
        init_pos=(-0.1, 0.2, 0.52),
    )
    frag = SceneFragment([table, block, extra])

    filtered = apply_scene_entity_filters(
        frag,
        exclude_uids=("extra",),
        entity_overrides={
            "block": {
                "init_pos": [0.25, 0.15, 0.525],
                "attrs": {"mass_props": {"mass": 0.35}},
            }
        },
    )
    uids = [e.uid for e in filtered.entities]
    assert uids == ["table", "block"]
    updated_block = filtered.entities[1]
    assert updated_block.init_pos == pytest.approx((0.25, 0.15, 0.525))
    assert updated_block.attrs.mass_props.mass == pytest.approx(0.35)
    assert updated_block.attrs.material_props.static_friction == pytest.approx(0.5)

    with pytest.raises(ValueError, match="unknown scene entities"):
        apply_scene_entity_filters(frag, exclude_uids=("missing_uid",))

    with pytest.raises(ValueError, match="unknown or excluded entities"):
        apply_scene_entity_filters(
            frag,
            exclude_uids=("extra",),
            entity_overrides={"extra": {"init_pos": [0.0, 0.0, 0.5]}},
        )


def test_gym_scene_id_composition_anchor_resolution_and_uid_merge(
    tmp_path: Path,
) -> None:
    """Gym deployment resolves scene.id + embodiment.anchor while keeping file-owned physics."""
    emb_file = tmp_path / "simple_arm.yaml"
    emb_file.write_text(
        """embodiment_id: simple_arm
sensor: []
simulation:
  robot:
    class_type: FrankaPanda
    uid: arm_robot
    init_pos: [0.0, 0.0, 0.0]
    init_rot: [0.0, 0.0, 0.0]
""",
        encoding="utf-8",
    )

    deployment: dict[str, Any] = {
        "id": "TestSceneConsumption-v1",
        "physics": "newton",
        "scene": {
            "id": "locomotion-terrain-course",
            "params": {"terrain_type": "slope", "obstacle_density": 0.0},
            "seed": 5,
            "include_presentation": False,
            "offline": True,
        },
        "embodiment": {
            "component": "./simple_arm.yaml",
            "anchor": "robot_spawn_origin",
        },
        "rigid_object": [
            {
                "uid": "task_marker",
                "body_type": "dynamic",
                "shape": {"shape_type": "Cube", "size": [0.05, 0.05, 0.05]},
                "init_pos": [0.0, 0.0, 1.0],
            }
        ],
    }

    resolved = resolve_gym_components(deployment, base_dir=tmp_path)
    cfg = resolved.config
    assert cfg["physics"] == "newton"
    bg_uids = [item["uid"] for item in cfg["background"]]
    assert "terrain_mesh" in bg_uids
    rigid_uids = [item["uid"] for item in cfg["rigid_object"]]
    assert "task_marker" in rigid_uids
    # Anchor position from locomotion-terrain-course robot_spawn_origin: (-6.0, -9.0, 0.85)
    assert cfg["robot"]["init_pos"] == pytest.approx([-6.0, -9.0, 0.85])

    # Combining embodiment.anchor with overrides.init_pos fails closed.
    deployment_override = {
        **deployment,
        "embodiment": {
            "component": "./simple_arm.yaml",
            "anchor": "robot_spawn_origin",
            "overrides": {"init_pos": [1.0, 2.0, 0.5]},
        },
    }
    with pytest.raises(ValueError, match="cannot be combined"):
        resolve_gym_components(deployment_override, base_dir=tmp_path)

    # Duplicate UID between scene and task-level background must fail closed.
    deployment_dup = {
        **deployment,
        "background": [
            {
                "uid": "terrain_mesh",
                "body_type": "static",
                "shape": {"shape_type": "Cube", "size": [1.0, 1.0, 0.1]},
            }
        ],
    }
    with pytest.raises(ValueError, match="duplicate"):
        resolve_gym_components(deployment_dup, base_dir=tmp_path)

    # Unknown anchor fails closed.
    deployment_bad_anchor = {
        **deployment,
        "embodiment": {
            "component": "./simple_arm.yaml",
            "anchor": "nonexistent_anchor",
        },
    }
    with pytest.raises(ValueError, match="not found in the selected scene anchors"):
        resolve_gym_components(deployment_bad_anchor, base_dir=tmp_path)

    # Visual-only scene cannot be consumed by Gym.
    with pytest.raises(ValueError, match="visual-only"):
        resolve_scene_for_gym("robosplatter-office-gs", physics_backend="default")


def test_prepare_scene_expansion_returns_bounded_candidate_source() -> None:
    """prepare_scene_expansion builds a deterministic FixedSceneCandidateSource."""
    bundle = prepare_scene_expansion(
        "locomotion-terrain-course",
        preset_id="obstacle_corridor",
        seed=11,
        candidate_count=6,
        offline=True,
    )
    assert isinstance(bundle.candidate_source, FixedSceneCandidateSource)
    assert len(bundle.candidate_source) == 6
    repeat = prepare_scene_expansion(
        "locomotion-terrain-course",
        preset_id="obstacle_corridor",
        seed=11,
        candidate_count=6,
        offline=True,
    )
    assert [v.variant_id for v in bundle.candidate_source] == [
        v.variant_id for v in repeat.candidate_source
    ]

    with pytest.raises(ValueError, match="expansion preset"):
        prepare_scene_expansion(
            "locomotion-terrain-course",
            preset_id="unknown_preset",
            offline=True,
        )


def test_gensim_export_and_reimport_preserves_zup_extents_and_unverified_evidence(
    tmp_path: Path,
) -> None:
    """GenSim export -> load_gensim_scene_spec -> GenSimSceneProvider roundtrip preserves Z-up bounds."""
    spec = get_scene_spec("locomotion-terrain-course")
    box_support = RigidObjectCfg(
        uid="bench",
        shape=CubeCfg(size=[1.2, 0.6, 0.4]),
        body_type="static",
        init_pos=(0.0, 0.0, 0.2),
    )
    box_part = RigidObjectCfg(
        uid="peg",
        shape=CubeCfg(size=[0.04, 0.06, 0.12]),
        body_type="dynamic",
        init_pos=(0.2, -0.1, 0.46),
        attrs=RigidBodyPhysicsCfg.from_dict({"mass_props": {"mass": 0.15}}),
    )
    out_dir = export_fragment_to_gensim(
        spec,
        SceneFragment([box_support, box_part]),
        output_dir=tmp_path / "exported_scene",
        support_uid="bench",
        parent_by_uid={"peg": "bench"},
    )
    assert (out_dir / "scene_config.json").is_file()
    assert (out_dir / "scene_graph.json").is_file()

    reloaded_spec = load_gensim_scene_spec(out_dir)
    assert reloaded_spec.supports_editable_gensim is True
    # Imported GenSim bundles must honestly keep all 5 evidence axes unverified.
    ev = reloaded_spec.evidence
    assert (
        ev.rendering,
        ev.physical_stepping,
        ev.robot_interaction,
        ev.task_execution,
        ev.rl_readiness,
    ) == ("unverified",) * 5

    provider = GenSimSceneProvider()
    artifacts = provider.prepare(reloaded_spec, offline=True)
    built = provider.build_scene(
        reloaded_spec,
        artifacts=artifacts,
        options=SceneBuildOptions(needs_rendering=False),
    )
    assert built.fragment is not None
    by_uid = {cfg.uid: cfg for cfg in built.fragment.entities}
    assert set(by_uid) == {"bench", "peg"}
    peg_verts = np.asarray(by_uid["peg"].shape.vertices, dtype=np.float64)
    extents = peg_verts.max(axis=0) - peg_verts.min(axis=0)
    assert extents == pytest.approx([0.04, 0.06, 0.12], abs=1e-4)
