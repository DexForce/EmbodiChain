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
    # Single-tile slope spawn anchor is centered on tile (0, 0) within the mesh footprint
    # and sits at sampled terrain height + 0.85 m (NOT stale catalog (-6, -9, 0.85)).
    terrain_bg = next(
        item for item in cfg["background"] if item["uid"] == "terrain_mesh"
    )
    verts = np.asarray(terrain_bg["shape"]["vertices"], dtype=np.float64)
    spawn_pos = cfg["robot"]["init_pos"]
    assert float(verts[:, 0].min()) < spawn_pos[0] < float(verts[:, 0].max())
    assert float(verts[:, 1].min()) < spawn_pos[1] < float(verts[:, 1].max())
    assert spawn_pos[:2] == pytest.approx([0.0, 0.0], abs=1e-6)
    from embodichain.extensions.scenes.locomotion._terrain_gen import (
        sample_heightfield_elevation,
    )

    flat_scene = resolve_scene_for_gym(
        "locomotion-terrain-course",
        physics_backend="newton",
        params={"terrain_type": "flat", "obstacle_density": 0.0},
        offline=True,
    )
    flat_spawn = flat_scene.anchors["robot_spawn_origin"].pos
    assert flat_spawn == pytest.approx((0.0, 0.0, 0.85), abs=1e-5)
    slope_scene = resolve_scene_for_gym(
        "locomotion-terrain-course",
        physics_backend="newton",
        params={"terrain_type": "slope", "obstacle_density": 0.0},
        seed=5,
        offline=True,
    )
    slope_td = slope_scene.terrain_data
    assert slope_td is not None and slope_td.heightfield is not None
    slope_z = sample_heightfield_elevation(
        slope_td.heightfield,
        x=0.0,
        y=0.0,
        x_origin=float(slope_td.vertices[:, 0].min()),
        y_origin=float(slope_td.vertices[:, 1].min()),
        horizontal_scale=0.25,
    )
    assert spawn_pos == pytest.approx([0.0, 0.0, slope_z + 0.85], abs=1e-5)

    # Cross-section duplicate UID (background vs rigid_object) must fail closed.
    deployment_cross_dup = {
        **deployment,
        "rigid_object": [
            {
                "uid": "terrain_mesh",
                "body_type": "dynamic",
                "shape": {"shape_type": "Cube", "size": [0.1, 0.1, 0.1]},
            }
        ],
    }
    with pytest.raises(ValueError, match="duplicate"):
        resolve_gym_components(deployment_cross_dup, base_dir=tmp_path)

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

    # Component resolver passes effective deployment num_envs into multi-env validation.
    from dataclasses import replace as dc_replace
    from embodichain import scene_registry as sr

    base_terrain = sr.get_scene_spec("locomotion-terrain-course")
    single_only = dc_replace(
        base_terrain,
        scene_id="unit-single-env-terrain",
        supports_multi_env=False,
    )
    sr.register_scene_spec(single_only, override=True)
    try:
        multi_deployment = {
            **deployment,
            "num_envs": 2,
            "scene": {
                "id": "unit-single-env-terrain",
                "params": {"terrain_type": "flat", "obstacle_density": 0.0},
                "offline": True,
            },
        }
        with pytest.raises(ValueError, match="multi-environment"):
            resolve_gym_components(multi_deployment, base_dir=tmp_path)
    finally:
        sr.unregister_scene_spec("unit-single-env-terrain")

    # Applying embodiment.anchor clears component init_local_pose so Spawn honors the anchor.
    from embodichain.lab.gym.utils.gym_utils import _robot_cfg_from_dict
    from embodichain.lab.sim.spawn.descriptors import _pose_from_cfg

    emb_with_matrix = tmp_path / "franka_matrix.yaml"
    emb_with_matrix.write_text(
        """embodiment_id: franka_matrix
sensor: []
simulation:
  class_type: Franka
  arm_model: fr3
  uid: FrankaPanda
  init_local_pose:
    - [1.0, 0.0, 0.0, 0.0]
    - [0.0, 1.0, 0.0, 0.0]
    - [0.0, 0.0, 1.0, 0.0]
    - [0.0, 0.0, 0.0, 1.0]
""",
        encoding="utf-8",
    )
    anchor_deployment = {
        "id": "TestAnchorMatrixClear-v1",
        "physics": "newton",
        "scene": {
            "id": "locomotion-terrain-course",
            "params": {"terrain_type": "flat", "obstacle_density": 0.0},
            "offline": True,
        },
        "embodiment": {
            "component": "./franka_matrix.yaml",
            "anchor": "robot_spawn_origin",
        },
    }
    resolved_anchor = resolve_gym_components(anchor_deployment, base_dir=tmp_path)
    assert "init_local_pose" not in resolved_anchor.config["robot"]
    robot_cfg = _robot_cfg_from_dict(resolved_anchor.config["robot"])
    spawn_pose = _pose_from_cfg(robot_cfg)
    assert spawn_pose[:3, 3] == pytest.approx([0.0, 0.0, 0.85], abs=1e-5)


def test_gym_config_to_cfg_registers_and_reregisters_mesh_scene_and_honors_params_seed(
    tmp_path: Path,
) -> None:
    """Full config_to_cfg registration works with array-backed meshes, params.seed, and overrides."""
    from gymnasium.envs.registration import registry as gym_registry

    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
    from embodichain.lab.sim.cfg import RigidObjectCfg

    # params.seed takes precedence when top-level seed is omitted.
    s0 = resolve_scene_for_gym(
        "locomotion-terrain-course",
        physics_backend="newton",
        params={
            "terrain_type": "rough_heightfield",
            "seed": 0,
            "obstacle_density": 0.0,
        },
        offline=True,
    )
    s314 = resolve_scene_for_gym(
        "locomotion-terrain-course",
        physics_backend="newton",
        params={
            "terrain_type": "rough_heightfield",
            "seed": 314,
            "obstacle_density": 0.0,
        },
        offline=True,
    )
    assert s0.metadata["seed"] == 0
    assert s314.metadata["seed"] == 314
    v0 = np.asarray(s0.simulation["background"][0]["shape"]["vertices"])
    v314 = np.asarray(s314.simulation["background"][0]["shape"]["vertices"])
    assert not np.allclose(v0, v314)

    # Supported entity overrides (render_enabled, init_local_pose) round-trip through Gym decoding.
    shifted_pose = np.eye(4, dtype=np.float64)
    shifted_pose[2, 3] = 12.0
    overridden = resolve_scene_for_gym(
        "locomotion-terrain-course",
        physics_backend="newton",
        params={"terrain_type": "flat", "obstacle_density": 0.0},
        entity_overrides={
            "terrain_mesh": {
                "render_enabled": False,
                "init_local_pose": shifted_pose.tolist(),
            }
        },
        offline=True,
    )
    decoded_terrain = RigidObjectCfg.from_dict(overridden.simulation["background"][0])
    assert decoded_terrain.render_enabled is False
    assert decoded_terrain.init_pos[2] == pytest.approx(12.0)

    # Full config_to_cfg registration and idempotent re-registration with array-backed mesh scene.
    env_id = "UnitMeshSceneRegTest-v1"
    emb_file = tmp_path / "franka_emb.yaml"
    emb_file.write_text(
        """embodiment_id: franka_emb
sensor: []
simulation:
  class_type: Franka
  arm_model: fr3
  uid: FrankaPanda
""",
        encoding="utf-8",
    )
    cfg_dict: dict[str, Any] = {
        "id": env_id,
        "physics": "newton",
        "max_episode_steps": 100,
        "scene": {
            "id": "locomotion-terrain-course",
            "params": {"terrain_type": "flat", "obstacle_density": 0.0},
            "seed": 3,
            "offline": True,
        },
        "embodiment": {"component": "./franka_emb.yaml"},
        "env": {"events": {}},
        "rl_task": {},
    }
    try:
        first_cfg = config_to_cfg(
            cfg_dict, source_path=tmp_path / "task.yaml", _register_env=True
        )
        assert first_cfg is not None
        assert env_id in REGISTERED_ENVS
        # Re-registering the exact same mesh declaration is idempotent.
        second_cfg = config_to_cfg(
            cfg_dict, source_path=tmp_path / "task.yaml", _register_env=True
        )
        assert second_cfg is not None
        # Mutating the mesh scene declaration under the same ID fails closed.
        changed = {
            **cfg_dict,
            "scene": {
                "id": "locomotion-terrain-course",
                "params": {"terrain_type": "slope", "obstacle_density": 0.0},
                "seed": 3,
                "offline": True,
            },
        }
        with pytest.raises(ValueError, match="already has a different declaration"):
            config_to_cfg(
                changed, source_path=tmp_path / "task.yaml", _register_env=True
            )
    finally:
        REGISTERED_ENVS.pop(env_id, None)
        gym_registry.pop(env_id, None)


def test_prepare_scene_expansion_returns_bounded_candidate_source() -> None:
    """prepare_scene_expansion returns a source consumable by ExpansionEngine."""
    from types import SimpleNamespace
    import torch

    from embodichain.lab.expansion.scene import apply_joint_scene_candidates
    from embodichain.lab.sim.scene import SceneView
    from embodichain.lab.sim.scene.expansion_bridge import SceneExpansionCandidateSource
    from embodichain.lab.sim.scene.feasibility.contracts import JointSceneCandidate

    bundle = prepare_scene_expansion(
        "locomotion-terrain-course",
        preset_id="obstacle_corridor",
        seed=11,
        candidate_count=6,
        offline=True,
    )
    assert isinstance(bundle.candidate_source, FixedSceneCandidateSource)
    assert isinstance(bundle.candidate_source, SceneExpansionCandidateSource)
    assert callable(getattr(bundle.candidate_source, "candidate", None))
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

    # Exercise ExpansionEngine's candidate(ordinal) -> JointSceneCandidate + apply_joint_scene_candidates.
    joint = bundle.candidate_source.candidate(0)
    assert isinstance(joint, JointSceneCandidate)
    assert joint.deployment.poses == {}

    applied_poses: dict[str, torch.Tensor] = {}

    class _FakeRigid:
        body_type = "static"

        def __init__(self, uid: str) -> None:
            self.uid = uid
            self.pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])

        @property
        def body_state(self) -> torch.Tensor:
            return torch.cat([self.pose, torch.zeros(1, 6)], dim=1)

        def set_local_pose(self, value: torch.Tensor, *, env_ids: list[int]) -> None:
            applied_poses[self.uid] = value.clone()

        def clear_dynamics(self, *, env_ids: list[int]) -> None:
            pass

    class _FakeSim:
        device = torch.device("cpu")
        physics_backend = "default"
        num_envs = 1

        def __init__(self, uids: list[str]) -> None:
            self._rigid = {u: _FakeRigid(u) for u in uids}
            self.synced = False

        def get_rigid_object_uid_list(self) -> list[str]:
            return list(self._rigid)

        def get_articulation_uid_list(self) -> list[str]:
            return []

        def get_robot_uid_list(self) -> list[str]:
            return []

        def get_rigid_object(self, uid: str):
            return self._rigid.get(uid)

        def sync_render_state(self) -> None:
            self.synced = True

    uids = [c.entity_uid for c in joint.scene.pose_changes]
    fake_sim = _FakeSim(uids)
    view = SceneView(fake_sim, env_ids=(0,))
    apply_joint_scene_candidates(view, {0: joint})
    assert fake_sim.synced is True
    assert set(applied_poses) == set(uids)

    with pytest.raises(ValueError, match="expansion preset"):
        prepare_scene_expansion(
            "locomotion-terrain-course",
            preset_id="unknown_preset",
            offline=True,
        )


def test_apply_joint_scene_candidates_applies_variant_physics_and_joints() -> None:
    """apply_joint_scene_candidates applies sampled physics_changes and joint_init_changes and preflights swaps."""
    from types import SimpleNamespace
    import numpy as np
    import torch

    from embodichain.lab.expansion.scene import apply_joint_scene_candidates
    from embodichain.lab.sim.scene import SceneView
    from embodichain.lab.sim.scene.expansion import (
        SceneAssetSwapChange,
        SceneJointInitChange,
        ScenePhysicsChange,
        ScenePoseChange,
        SceneVariant,
    )
    from embodichain.lab.sim.scene.feasibility.contracts import (
        JointSceneCandidate,
        RobotDeploymentCandidate,
    )

    class _FakeDynamicRigid:
        body_type = "dynamic"

        def __init__(self, uid: str) -> None:
            self.uid = uid
            self.pose_mat = torch.eye(4, dtype=torch.float32).unsqueeze(0)
            self.mass = torch.tensor([0.10], dtype=torch.float32)
            self.inertia = torch.tensor([[0.01, 0.01, 0.01]], dtype=torch.float32)
            self.friction = torch.tensor([0.50], dtype=torch.float32)
            self.body_data = SimpleNamespace(
                mass=self.mass,
                inertia=self.inertia,
                body_view=SimpleNamespace(is_ready=True),
            )

        def set_local_pose(self, value: torch.Tensor, *, env_ids: list[int]) -> None:
            self.pose_mat[env_ids] = value

        def clear_dynamics(self, *, env_ids: list[int]) -> None:
            pass

        def get_mass(self, *, env_ids: list[int] | None = None) -> torch.Tensor:
            return self.mass if env_ids is None else self.mass[env_ids]

        def get_inertia(self, *, env_ids: list[int] | None = None) -> torch.Tensor:
            return self.inertia if env_ids is None else self.inertia[env_ids]

        def get_friction(self, *, env_ids: list[int] | None = None) -> torch.Tensor:
            return self.friction if env_ids is None else self.friction[env_ids]

        def set_mass(self, value: torch.Tensor, *, env_ids: list[int]) -> None:
            self.mass[env_ids] = value.reshape(-1)

        def set_inertia(self, value: torch.Tensor, *, env_ids: list[int]) -> None:
            self.inertia[env_ids] = value

        def set_friction(self, value: torch.Tensor, *, env_ids: list[int]) -> None:
            self.friction[env_ids] = value.reshape(-1)

    class _FakeArticulation:
        def __init__(self, uid: str) -> None:
            self.uid = uid
            self.joint_names = ("drawer_slide",)
            self.qpos = torch.tensor([[0.0]], dtype=torch.float32)

        def set_qpos(
            self,
            qpos: torch.Tensor,
            *,
            joint_ids: list[int],
            env_ids: list[int],
            target: bool = False,
        ) -> None:
            del target
            for row_i, env_id in enumerate(env_ids):
                for j_i, jid in enumerate(joint_ids):
                    self.qpos[env_id, jid] = qpos[row_i, j_i]

    class _FakeSim:
        device = torch.device("cpu")
        physics_backend = "default"
        num_envs = 1

        def __init__(self) -> None:
            self.peg = _FakeDynamicRigid("peg")
            self.drawer = _FakeArticulation("tool_drawer")
            self.synced = False

        def get_rigid_object_uid_list(self) -> list[str]:
            return ["peg"]

        def get_articulation_uid_list(self) -> list[str]:
            return ["tool_drawer"]

        def get_robot_uid_list(self) -> list[str]:
            return []

        def get_rigid_object(self, uid: str):
            return self.peg if uid == "peg" else None

        def get_articulation(self, uid: str):
            return self.drawer if uid == "tool_drawer" else None

        def sync_render_state(self) -> None:
            self.synced = True

    sim = _FakeSim()
    view = SceneView(sim, env_ids=(0,))

    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = [0.12, -0.05, 0.86]
    variant = SceneVariant(
        parent_scene_id="industrial-assembly-workbench",
        seed=5,
        ordinal=0,
        pose_changes=(ScenePoseChange("peg", pose),),
        physics_changes=(
            ScenePhysicsChange(
                "peg", mass=0.22, static_friction=0.72, dynamic_friction=0.72
            ),
        ),
        joint_init_changes=(
            SceneJointInitChange("tool_drawer", {"drawer_slide": 0.14}),
        ),
    )
    cand = JointSceneCandidate(
        request_id="workbench:peg_insertion_clearance",
        scene=variant,
        deployment=RobotDeploymentCandidate(poses={}),
        mode_id="scene_expansion",
        parameters=(),
    )
    apply_joint_scene_candidates(view, {0: cand})
    assert sim.synced is True
    assert float(sim.peg.pose_mat[0, 0, 3]) == pytest.approx(0.12)
    assert float(sim.peg.mass[0]) == pytest.approx(0.22)
    assert float(sim.peg.friction[0]) == pytest.approx(0.72)
    assert float(sim.drawer.qpos[0, 0]) == pytest.approx(0.14)

    # Unsupported asset_swaps must fail closed BEFORE mutating peg pose or physics.
    pose_other = np.eye(4, dtype=np.float64)
    pose_other[:3, 3] = [0.99, 0.99, 0.86]
    bad_cand = JointSceneCandidate(
        request_id="workbench:bad_swap",
        scene=SceneVariant(
            parent_scene_id="industrial-assembly-workbench",
            seed=5,
            ordinal=1,
            pose_changes=(ScenePoseChange("peg", pose_other),),
            asset_swaps=(SceneAssetSwapChange("peg", "peg_pool", "hex_peg"),),
        ),
        deployment=RobotDeploymentCandidate(poses={}),
        mode_id="scene_expansion",
        parameters=(),
    )
    with pytest.raises(ValueError, match="asset_swaps"):
        apply_joint_scene_candidates(view, {0: bad_cand})
    assert float(sim.peg.pose_mat[0, 0, 3]) == pytest.approx(0.12)


def test_gym_yaml_articulation_mapping_overrides_and_gensim_init_local_pose_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YAML root_props/joint_drive_props overrides decode into Gym cfgs, and GenSim export honors init_local_pose."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from embodichain import scene_registry as sr
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import REGISTERED_ENVS
    from embodichain.lab.sim.cfg import (
        ArticulationCfg,
        ArticulationRootPropertiesCfg,
        RigidObjectCfg,
    )
    from embodichain.lab.sim.scene import (
        GenSimSceneProvider,
        SceneBuildOptions,
        SceneBuildResult,
        SceneFragment,
        export_fragment_to_gensim,
        load_gensim_scene_spec,
    )
    from embodichain.lab.sim.scene.provider import (
        PreparedSceneArtifacts,
        SceneArtifactStatus,
        apply_scene_entity_filters,
        clear_scene_provider_cache,
    )
    from embodichain.lab.sim.shapes import CubeCfg
    from embodichain.lab.sim.spawn.descriptors import _pose_from_cfg
    from embodichain.scene_registry import (
        SceneAnchorSpec,
        SceneArtifactSpec,
        SceneEntityDecl,
        SceneRuntimeSpec,
        SceneSpec,
    )
    from embodichain.utils.utility import load_config
    from gymnasium.envs.registration import registry as gym_registry

    # --- Part A: YAML entity_overrides with plain root_props & joint_drive_props mappings ---
    dummy_urdf = tmp_path / "drawer.urdf"
    dummy_urdf.write_text(
        '<robot name="d"><link name="base"/></robot>', encoding="utf-8"
    )

    class _DrawerSceneProvider:
        def artifact_status(
            self, spec: SceneSpec, *, data_root: Path | None = None
        ) -> SceneArtifactStatus:
            return SceneArtifactStatus(ready=True, data_root=data_root or tmp_path)

        def prepare(
            self,
            spec: SceneSpec,
            *,
            data_root: Path | None = None,
            offline: bool = False,
        ) -> PreparedSceneArtifacts:
            del spec, offline
            return PreparedSceneArtifacts(data_root=data_root or tmp_path)

        def build_scene(
            self,
            spec: SceneSpec,
            *,
            artifacts: PreparedSceneArtifacts,
            options: SceneBuildOptions,
        ) -> SceneBuildResult:
            del artifacts
            frag = SceneFragment(
                [
                    ArticulationCfg(
                        uid="tool_drawer",
                        fpath=str(dummy_urdf),
                        init_pos=(0.0, 0.0, 0.0),
                        root_props=ArticulationRootPropertiesCfg(fixed_base=True),
                    )
                ],
                anchors={a.name: a.to_matrix() for a in spec.anchors},
            )
            if options.exclude_uids or options.entity_overrides:
                frag = apply_scene_entity_filters(
                    frag,
                    exclude_uids=options.exclude_uids,
                    entity_overrides=options.entity_overrides,
                )
            return SceneBuildResult(fragment=frag, anchors=spec.anchor_map())

    spec = SceneSpec(
        scene_id="unit-drawer-override-scene",
        title="Unit Drawer Override Scene",
        description="Tests YAML mapping overrides for articulation root_props and joint_drive_props.",
        kind="fragment",
        provider_path="tests.sim.scene.test_scene_provider_bridges:_DrawerSceneProvider",
        runtime=SceneRuntimeSpec(
            physics_backends=("newton",), default_physics_backend="newton"
        ),
        anchors=(SceneAnchorSpec(name="robot_mount", pos=(0.0, -0.6, 0.0)),),
        entities=(SceneEntityDecl(uid="tool_drawer", kind="articulation"),),
        artifacts=SceneArtifactSpec(source="unit-test", license="Apache-2.0"),
    )
    sr.register_scene_spec(spec, override=True)
    monkeypatch.setattr(
        "embodichain.lab.sim.scene.gym_adapter.resolve_scene_provider",
        lambda _spec: _DrawerSceneProvider(),
    )
    emb_file = tmp_path / "franka_emb.yaml"
    emb_file.write_text(
        """embodiment_id: franka_emb
sensor: []
simulation:
  class_type: Franka
  arm_model: fr3
  uid: FrankaPanda
""",
        encoding="utf-8",
    )
    env_id = "UnitYamlArticOverride-v1"
    task_yaml = tmp_path / "drawer_override_task.yaml"
    task_yaml.write_text(
        f"""id: {env_id}
physics: newton
max_episode_steps: 50
scene:
  id: unit-drawer-override-scene
  offline: true
  entity_overrides:
    tool_drawer:
      root_props:
        fixed_base: false
      joint_drive_props:
        friction: 0.25
embodiment:
  component: ./franka_emb.yaml
env:
  events: {{}}
rl_task: {{}}
""",
        encoding="utf-8",
    )
    try:
        raw_cfg = load_config(task_yaml)
        env_cfg = config_to_cfg(raw_cfg, source_path=task_yaml, _register_env=False)
        drawer_cfg = next(a for a in env_cfg.articulation if a.uid == "tool_drawer")
        assert drawer_cfg.root_props is not None
        assert drawer_cfg.root_props.fixed_base is False
        assert drawer_cfg.joint_drive_props is not None
        assert drawer_cfg.joint_drive_props.friction == pytest.approx(0.25)

        # Unknown nested override keys must fail closed.
        with pytest.raises(ValueError, match="Unsupported root_props"):
            resolve_scene_for_gym(
                spec,
                physics_backend="newton",
                entity_overrides={"tool_drawer": {"root_props": {"no_such_key": True}}},
                offline=True,
            )
        with pytest.raises(ValueError, match="Unsupported joint_drive_props"):
            resolve_scene_for_gym(
                spec,
                physics_backend="newton",
                entity_overrides={
                    "tool_drawer": {"joint_drive_props": {"no_such_key": 1.0}}
                },
                offline=True,
            )
    finally:
        sr.unregister_scene_spec("unit-drawer-override-scene")
        REGISTERED_ENVS.pop(env_id, None)
        gym_registry.pop(env_id, None)
        clear_scene_provider_cache()

    # --- Part B: GenSim export & reload preserves init_local_pose precedence (translation + rotation) ---
    expected_rot = Rotation.from_euler("XYZ", [25.0, -35.0, 40.0], degrees=True)
    pose_mat = np.eye(4, dtype=np.float64)
    pose_mat[:3, :3] = expected_rot.as_matrix()
    pose_mat[:3, 3] = [1.0, 2.0, 3.0]

    cube_with_matrix = RigidObjectCfg(
        uid="posed_cube",
        shape=CubeCfg(size=[0.1, 0.1, 0.1]),
        body_type="dynamic",
        init_pos=(0.0, 0.0, 0.0),
        init_rot=(0.0, 0.0, 0.0),
        init_local_pose=pose_mat,
    )
    export_spec = SceneSpec(
        scene_id="unit-pose-precedence",
        title="Unit Pose Precedence",
        description="Tests init_local_pose precedence during GenSim export and reload.",
        kind="fragment",
        provider_path="embodichain.lab.sim.scene.providers:GenSimSceneProvider",
        anchors=(SceneAnchorSpec(name="origin", pos=(0.0, 0.0, 0.0)),),
        entities=(
            SceneEntityDecl(uid="posed_cube", kind="rigid", body_type="dynamic"),
        ),
        artifacts=SceneArtifactSpec(source="unit-test", license="Apache-2.0"),
    )
    export_dir = export_fragment_to_gensim(
        export_spec,
        SceneFragment([cube_with_matrix]),
        output_dir=tmp_path / "pose_export",
    )
    reloaded_spec = load_gensim_scene_spec(export_dir)
    gs_provider = GenSimSceneProvider()
    gs_arts = gs_provider.prepare(reloaded_spec, offline=True)
    gs_build = gs_provider.build_scene(
        reloaded_spec,
        artifacts=gs_arts,
        options=SceneBuildOptions(physics_backend="newton", needs_rendering=False),
    )
    assert gs_build.fragment is not None
    reloaded_cube = next(
        cfg for cfg in gs_build.fragment.entities if cfg.uid == "posed_cube"
    )
    reloaded_pose = _pose_from_cfg(reloaded_cube)
    assert reloaded_pose[:3, 3] == pytest.approx([1.0, 2.0, 3.0], abs=1e-5)
    assert reloaded_pose[:3, :3] == pytest.approx(expected_rot.as_matrix(), abs=1e-5)


def test_gensim_export_and_reimport_preserves_zup_extents_and_unverified_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GenSim export -> SceneExportImporter / GenSimSceneProvider roundtrip preserves geometry, joints, ground plane, and relative paths."""
    import json
    import zipfile

    from embodichain.gen_sim.scene_engine.pipeline.utils.scene_importer import (
        SceneExportImporter,
    )
    from embodichain.lab.sim.cfg import (
        ArticulationCfg,
        ArticulationRootPropertiesCfg,
        JointDrivePropertiesCfg,
    )

    spec = get_scene_spec("locomotion-terrain-course")

    # 1. Tabletop layout with uid="table" passes GenSim SceneExportImporter AND preserves body_scale=(2,3,4) once.
    table_support = RigidObjectCfg(
        uid="table",
        shape=CubeCfg(size=[1.2, 0.6, 0.4]),
        body_type="static",
        init_pos=(0.0, 0.0, 0.2),
    )
    scaled_box = RigidObjectCfg(
        uid="scaled_cube",
        shape=CubeCfg(size=[1.0, 1.0, 1.0]),
        body_scale=(2.0, 3.0, 4.0),
        body_type="dynamic",
        init_pos=(0.2, -0.1, 2.4),
        attrs=RigidBodyPhysicsCfg.from_dict({"mass_props": {"mass": 0.15}}),
    )
    table_dir = export_fragment_to_gensim(
        spec,
        SceneFragment([table_support, scaled_box]),
        output_dir=tmp_path / "editable_table_scene",
        support_uid="table",
        parent_by_uid={"scaled_cube": "table"},
        enable_ground_plane=False,
    )
    assert (table_dir / "scene_config.json").is_file()
    assert (table_dir / "scene_graph.json").is_file()

    # GenSim editor importer must accept this tabletop layout cleanly.
    imported_scene, imported_graph = SceneExportImporter(
        output_root=table_dir.parent, scene_export_root=table_dir
    ).read_scene_and_graph()
    assert {obj.id for obj in imported_scene.objects} == {"table", "scaled_cube"}
    assert set(imported_graph.node_by_id()) == {"table", "scaled_cube"}

    reloaded_spec = load_gensim_scene_spec(table_dir)
    assert reloaded_spec.supports_editable_gensim is True
    assert reloaded_spec.runtime.enable_ground_plane is False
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
    assert set(by_uid) == {"table", "scaled_cube"}
    cube_verts = np.asarray(by_uid["scaled_cube"].shape.vertices, dtype=np.float64)
    extents = cube_verts.max(axis=0) - cube_verts.min(axis=0)
    assert extents == pytest.approx([2.0, 3.0, 4.0], abs=1e-4)
    cfg_json = json.loads((table_dir / "scene_config.json").read_text(encoding="utf-8"))
    assert cfg_json["metadata"]["extents_zup_by_uid"]["scaled_cube"] == pytest.approx(
        [2.0, 3.0, 4.0], abs=1e-4
    )

    # 2. Non-table bundle with URDF articulation is portable (supports_editable_gensim=False),
    # bundles relative URDF path (resolving from another cwd), and round-trips joint init & drives.
    src_urdf_dir = tmp_path / "src_urdf"
    src_urdf_dir.mkdir()
    urdf_file = src_urdf_dir / "mini_oven.urdf"
    urdf_file.write_text(
        '<robot name="mini_oven"><link name="base"/><link name="door"/>'
        '<joint name="door_hinge" type="revolute"><parent link="base"/><child link="door"/>'
        '<limit lower="0" upper="1.5" effort="5" velocity="1"/></joint></robot>',
        encoding="utf-8",
    )
    bench = RigidObjectCfg(
        uid="bench",
        shape=CubeCfg(size=[1.2, 0.6, 0.4]),
        body_type="static",
        init_pos=(0.0, 0.0, 0.2),
    )
    oven = ArticulationCfg(
        uid="microwave",
        fpath=str(urdf_file),
        init_pos=(-0.2, 0.1, 0.4),
        init_rot=(0.0, 0.0, 0.0),
        root_props=ArticulationRootPropertiesCfg(fixed_base=True),
        init_qpos=[0.95993],
        init_qpos_joint_names=("door_hinge",),
        joint_drive_props=JointDrivePropertiesCfg(drive_type="none"),
    )
    portable_dir = export_fragment_to_gensim(
        spec,
        SceneFragment([bench, oven]),
        output_dir=tmp_path / "portable_workcell",
        support_uid="bench",
        parent_by_uid={"microwave": "bench"},
    )
    portable_cfg = json.loads(
        (portable_dir / "scene_config.json").read_text(encoding="utf-8")
    )
    artic_fpath = portable_cfg["articulation"][0]["fpath"]
    assert not Path(artic_fpath).is_absolute()
    assert (portable_dir / artic_fpath).is_file()

    # Load from a completely different working directory.
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)
    portable_spec = load_gensim_scene_spec(portable_dir)
    assert portable_spec.supports_editable_gensim is False
    p_arts = provider.prepare(portable_spec, offline=True)
    p_built = provider.build_scene(
        portable_spec,
        artifacts=p_arts,
        options=SceneBuildOptions(needs_rendering=False),
    )
    assert p_built.fragment is not None
    p_by_uid = {cfg.uid: cfg for cfg in p_built.fragment.entities}
    reloaded_oven = p_by_uid["microwave"]
    assert Path(reloaded_oven.fpath).is_file()
    assert reloaded_oven.init_qpos == pytest.approx([0.95993], abs=1e-5)
    assert tuple(reloaded_oven.init_qpos_joint_names) == ("door_hinge",)
    assert reloaded_oven.joint_drive_props is not None
    assert reloaded_oven.joint_drive_props.drive_type == "none"

    # 3. AssetRevision scene_package.zip with asset.json selecting asset.usda prepares cleanly.
    from embodichain.gen_sim.scene_engine.pipeline.utils.scene_package import (
        _export_scene_package,
    )

    usda_src = tmp_path / "kitchen.usda"
    usda_src.write_text(
        '#usda 1.0\n(\n  upAxis = "Z"\n  metersPerUnit = 1\n)\ndef Xform "World" {}\n',
        encoding="utf-8",
    )
    pkg_zip = tmp_path / "scene_package.zip"
    _export_scene_package(scene_usd_path=usda_src, destination=pkg_zip)
    with zipfile.ZipFile(pkg_zip, "r") as zf:
        assert "asset.json" in zf.namelist()
    pkg_spec = load_gensim_scene_spec(pkg_zip)
    pkg_arts = provider.prepare(pkg_spec, offline=True)
    assert pkg_arts.paths["usd"] == pkg_zip.resolve()
    assert pkg_arts.metadata["package_entrypoint"].endswith(".usda")
