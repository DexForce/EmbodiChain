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

from dataclasses import FrozenInstanceError, replace
import math

import pytest

from embodichain.lab.sim.scene.expansion import (
    FixedSceneCandidateSource,
    SceneAssetSwapChange,
    SceneExpansionCfg,
    SceneJointInitChange,
    ScenePhysicsChange,
    ScenePoseChange,
    SceneVariant,
)


def _pose(x: float = 0.0) -> list[list[float]]:
    # Non-symmetric yaw detects row/column transposition and reflections.
    angle = math.pi / 3
    return [
        [math.cos(angle), -math.sin(angle), 0.0, x],
        [math.sin(angle), math.cos(angle), 0.0, 0.2],
        [0.0, 0.0, 1.0, 0.5],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _variant(**changes: object) -> SceneVariant:
    fields = dict(
        parent_scene_id="scene:revision-1",
        seed=7,
        ordinal=0,
        pose_changes=(ScenePoseChange("cube", _pose()),),
        metadata=(("source", "handwritten"),),
    )
    fields.update(changes)
    return SceneVariant(**fields)


def test_pose_is_copied_into_immutable_arena_frame_matrix() -> None:
    matrix = _pose(0.3)
    change = ScenePoseChange("cube", matrix)
    matrix[0][3] = 9.0

    assert change.arena_pose[0][3] == pytest.approx(0.3)
    assert change.arena_pose[0][1] == pytest.approx(-math.sin(math.pi / 3))
    with pytest.raises(TypeError):
        change.arena_pose[0][3] = 2.0
    with pytest.raises(FrozenInstanceError):
        change.entity_uid = "different"


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0] * 3 for _ in range(3)],
        [[0.0] * 4 for _ in range(4)],
        [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[1, 0.2, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[1, 0, 0, math.inf], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[1, 0, 0, math.nan], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[True, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[1, 0, 0, "0"], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0.1, 0, 0, 1]],
    ],
)
def test_pose_rejects_nonrigid_or_nonfinite_matrices(matrix: object) -> None:
    with pytest.raises(ValueError, match="arena_pose"):
        ScenePoseChange("cube", matrix)


@pytest.mark.parametrize("uid", ["", " cube", "cube ", None])
def test_pose_requires_stable_nonempty_entity_uid(uid: object) -> None:
    with pytest.raises(ValueError, match="entity_uid"):
        ScenePoseChange(uid, _pose())


def test_variant_identity_is_canonical_and_metadata_is_detached() -> None:
    changes = [ScenePoseChange("z", _pose()), ScenePoseChange("a", _pose(0.4))]
    metadata = [["revision", "v1"], ["source", "fixed"]]
    first = _variant(pose_changes=changes, metadata=metadata)
    equivalent = _variant(pose_changes=reversed(changes), metadata=reversed(metadata))
    changes.clear()
    metadata[0][1] = "changed"

    assert first.variant_id == equivalent.variant_id
    assert tuple(change.entity_uid for change in first.pose_changes) == ("a", "z")
    assert first.metadata == (("revision", "v1"), ("source", "fixed"))
    with pytest.raises(FrozenInstanceError):
        first.ordinal = 4


@pytest.mark.parametrize(
    "changes",
    [
        {"parent_scene_id": "scene:revision-2"},
        {"seed": 8},
        {"ordinal": 1},
        {"pose_changes": (ScenePoseChange("cube", _pose(0.1)),)},
        {"metadata": (("source", "generated"),)},
    ],
)
def test_variant_identity_captures_proposal_inputs(changes: dict[str, object]) -> None:
    original = _variant()
    assert replace(original, **changes).variant_id != original.variant_id


@pytest.mark.parametrize(
    "changes",
    [
        {"parent_scene_id": ""},
        {"seed": True},
        {"seed": -1},
        {"ordinal": -1},
        {"ordinal": 0.5},
        {"pose_changes": ("cube",)},
        {"pose_changes": (ScenePoseChange("cube", _pose()),) * 2},
        {"metadata": (("source", "a"), ("source", "b"))},
        {"metadata": (("source", []),)},
        {"metadata": ("ab",)},
        {"metadata": (("source",),)},
    ],
)
def test_variant_rejects_ambiguous_or_mutable_inputs(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        _variant(**changes)


def test_nominal_variant_has_explicit_proposal_identity() -> None:
    nominal = _variant(pose_changes=())
    assert nominal.pose_changes == ()
    assert nominal.variant_id != _variant().variant_id


def test_multimodal_variant_changes_are_canonical_and_preserve_pose_only_hash() -> None:
    base = _variant()
    # Explicit empty multi-modal channels must produce the exact same v1 variant_id.
    explicit_empty = _variant(physics_changes=(), joint_init_changes=(), asset_swaps=())
    assert explicit_empty.variant_id == base.variant_id

    phys_a = ScenePhysicsChange("peg", mass=0.12, static_friction=0.7)
    phys_b = ScenePhysicsChange("cup", dynamic_friction=0.5, restitution=0.1)
    joint_a = SceneJointInitChange(
        "microwave", {"turntable_joint": 0.25, "door_hinge": 0.6}
    )
    swap_a = SceneAssetSwapChange("cup", "kitchen_cups", "paper_cup")

    first = _variant(
        physics_changes=[phys_a, phys_b],
        joint_init_changes=[joint_a],
        asset_swaps=[swap_a],
    )
    reordered = _variant(
        physics_changes=[phys_b, phys_a],
        joint_init_changes=[
            SceneJointInitChange(
                "microwave", (("door_hinge", 0.6), ("turntable_joint", 0.25))
            )
        ],
        asset_swaps=[swap_a],
    )
    assert first.variant_id == reordered.variant_id
    assert first.variant_id != base.variant_id
    assert tuple(c.entity_uid for c in first.physics_changes) == ("cup", "peg")
    assert first.joint_init_changes[0].joint_qpos == (
        ("door_hinge", 0.6),
        ("turntable_joint", 0.25),
    )

    source = FixedSceneCandidateSource.from_variants(
        SceneExpansionCfg(seed=7, max_candidates=1, movable_entity_ids=("cube",)),
        "scene:revision-1",
        [first, reordered],
        metadata=(("preset_id", "demo"),),
    )
    assert len(source) == 1
    assert source.variants[0].physics_changes == first.physics_changes
    assert source.variants[0].joint_init_changes == first.joint_init_changes
    assert source.variants[0].asset_swaps == first.asset_swaps
    assert dict(source.variants[0].metadata)["preset_id"] == "demo"


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ScenePhysicsChange("peg"),
        lambda: ScenePhysicsChange("peg", mass=0.0),
        lambda: ScenePhysicsChange("peg", mass=True),  # type: ignore[arg-type]
        lambda: ScenePhysicsChange("peg", static_friction=-0.1),
        lambda: ScenePhysicsChange("peg", restitution=1.2),
        lambda: SceneJointInitChange("microwave", ()),
        lambda: SceneJointInitChange("microwave", (("door", 0.1), ("door", 0.2))),
        lambda: SceneJointInitChange("microwave", (("door", math.nan),)),
        lambda: SceneAssetSwapChange("cup", "", "paper_cup"),
    ],
)
def test_multimodal_change_contracts_reject_invalid_values(factory: object) -> None:
    with pytest.raises(ValueError):
        factory()  # type: ignore[operator]


def test_pre_pr_feasibility_atlas_preserves_candidate_id_and_rejects_mismatch(
    tmp_path: Path,
) -> None:
    """Pose-only SceneVariant keeps exact pre-PR JointSceneCandidate.candidate_id."""
    import json
    from pathlib import Path as _Path

    from embodichain.lab.sim.scene.feasibility import (
        CandidateEvaluation,
        FeasibilityAtlas,
        FeasibilityCheck,
        FeasibilityObservation,
        JointSceneCandidate,
        PhaseTarget,
        PoseSearchVariable,
        RobotDeploymentCandidate,
        SceneRobotFeasibilityCfg,
        TaskFeasibilityRequest,
        TaskOperationMode,
        TaskPhase,
        load_feasibility_atlas,
        prepare_feasibility,
        save_feasibility_atlas,
    )
    from embodichain.utils._scene_config.values import digest, plain

    eye = (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
    request = TaskFeasibilityRequest(
        task_id="legacy-task",
        robot_profile_id="franka",
        policy_id="expert",
        validator_id="v1",
        parent_scene_id="scene:legacy",
        entity_poses={"cube": eye, "robot": eye},
        variables=(
            PoseSearchVariable(
                name="cube_xy",
                kind="scene",
                reference_pose=eye,
                lower=(-0.1, -0.1, 0.0),
                upper=(0.1, 0.1, 0.0),
                members={"cube": eye},
            ),
            PoseSearchVariable(
                name="robot_mount",
                kind="robot",
                reference_pose=eye,
                lower=(0.0, 0.0, 0.0),
                upper=(0.0, 0.0, 0.0),
                members={"robot": eye},
            ),
        ),
        modes=(
            TaskOperationMode(
                mode_id="pick",
                phases=(
                    TaskPhase(
                        phase_id="reach",
                        targets=(PhaseTarget(control_part="arm", pose=eye),),
                    ),
                ),
            ),
        ),
    )
    cfg = SceneRobotFeasibilityCfg(device="cpu")
    prepared = prepare_feasibility(request, cfg)
    candidate = prepared.candidate(
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), mode_id="pick", ordinal=0
    )

    # Compute exact pre-PR 5-key payload digest (no physics/joint/swap keys).
    legacy_scene_dict = {
        "parent_scene_id": candidate.scene.parent_scene_id,
        "seed": candidate.scene.seed,
        "ordinal": candidate.scene.ordinal,
        "pose_changes": plain(candidate.scene.pose_changes),
        "metadata": plain(candidate.scene.metadata),
    }
    legacy_candidate_dict = {
        "request_id": candidate.request_id,
        "scene": legacy_scene_dict,
        "deployment": plain(candidate.deployment),
        "mode_id": candidate.mode_id,
        "parameters": plain(candidate.parameters),
    }
    assert plain(candidate) == legacy_candidate_dict
    assert candidate.candidate_id == digest(legacy_candidate_dict)

    evaluation = CandidateEvaluation(
        candidate_id=candidate.candidate_id,
        checks=(FeasibilityCheck("kinematics", "passed"),),
    )
    atlas = FeasibilityAtlas(
        request=request,
        cfg=cfg,
        regions=(),
        observations=(
            FeasibilityObservation(candidate=candidate, evaluation=evaluation),
        ),
        stop_reason="completed",
    )
    atlas_path = _Path(tmp_path) / "legacy_atlas.json"
    save_feasibility_atlas(atlas, atlas_path)

    # Reload exact legacy payload (strictly 5 keys in scene dict).
    saved = json.loads(atlas_path.read_text(encoding="utf-8"))
    saved_scene = saved["atlas"]["observations"][0]["candidate"]["scene"]
    assert set(saved_scene) == {
        "parent_scene_id",
        "seed",
        "ordinal",
        "pose_changes",
        "metadata",
    }
    reloaded = load_feasibility_atlas(atlas_path)
    assert reloaded.observations[0].candidate.candidate_id == candidate.candidate_id

    # Mismatched evaluation candidate_id is still rejected on reload.
    saved["atlas"]["observations"][0]["evaluation"]["candidate_id"] = "0" * 64
    saved["content_id"] = digest(saved["atlas"])
    bad_path = _Path(tmp_path) / "mismatch_atlas.json"
    bad_path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(
        ValueError, match="evaluation does not identify its exact candidate"
    ):
        load_feasibility_atlas(bad_path)
