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

"""Check the coordinate, observation and row-alignment contracts of grasp labels."""

from __future__ import annotations

import math

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from embodichain.lab.sim.affordance.grasp import labeling as labels
from embodichain.compute.geometry.gripper import solve_gripper_opening


def _linear_hand(validator):
    """Two 40 mm fingers close symmetrically down to a 2 mm stop."""
    validator.cfg = SimpleNamespace(
        control_parts={"eef": ["left", "right"]},
        joint_commands={"grasp": {"left": 0.003, "right": 0.003}},
    )
    gaps = torch.tensor([0.080, 0.002])
    validator.calibration = SimpleNamespace(
        is_hinged=False,
        joint_names=("left", "right"),
        fingerprint="linear",
        gaps=gaps,
        solve=lambda widths, ratio: solve_gripper_opening(
            gaps, gaps[:, None].expand(-1, 2) / 2, widths, ratio
        ),
    )


def test_hinged_half_turn_keeps_the_contact_point_with_an_offset_tcp() -> None:
    contact = torch.eye(4)
    contact[0, 3] = 0.4
    tcp = torch.eye(4)
    tcp[0, 3] = 0.03
    delta = torch.eye(4)
    delta[:3, :3] = torch.tensor([[0.8, 0, 0.6], [0, 1, 0], [-0.6, 0, 0.8]])
    cal = SimpleNamespace(
        is_hinged=True,
        contact_from_tcp=tcp,
        contact_offsets=lambda widths: delta.expand(len(widths), -1, -1),
    )
    group = dict(poses=(contact @ tcp)[None], widths=torch.tensor([0.025]))
    paired = labels._paired_trials(group, cal)
    torch.testing.assert_close(
        paired["contact_pose"][:, :, 3], contact[:, 3].expand(2, -1)
    )
    # Flipping the offset TCP directly would place both tools on the same side.
    torch.testing.assert_close(paired["poses"][:, 0, 3], torch.tensor([0.424, 0.376]))
    torch.testing.assert_close(paired["poses"][:, 0, 2], torch.tensor([0.6, -0.6]))

    # A 10 mm HandOver backoff is purely axial in each corrected TCP.
    backed_off = labels._paired_trials(group, cal, retract=0.01)
    torch.testing.assert_close(backed_off["contact_pose"], paired["contact_pose"])
    local = torch.linalg.inv(paired["poses"]) @ backed_off["poses"]
    torch.testing.assert_close(local[:, :3, 3], torch.tensor([[0.0, 0.0, -0.01]] * 2))


def test_label_file_formats_and_completed_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embodichain.cli.main import main

    # A displaced target makes its world-frame TCP distinct from its saved TCP.
    placement = torch.eye(4)[None]
    placement[0, 0, 3] = 0.5
    local_tcp = torch.eye(4)[None]
    local_tcp[0, 2, 3] = 0.02
    validator = Mock()
    _linear_hand(validator)
    validator.sim.num_envs = 1
    validator.root_tcp = torch.eye(4)
    validator.obj.get_semantic_mesh.return_value = ([torch.eye(3)], [[[0, 1, 2]]])
    validator.drop_objects.return_value = (placement, torch.zeros(1, 3))
    validator._validate_targets.return_value = [
        dict(status="ok", success=True, failure_stage=None, hold=None, disturbance=None)
    ]
    generator = Mock()
    generator.get_grasp_candidates.return_value = [
        (placement @ local_tcp, torch.tensor([0.03]), torch.zeros(1))
    ]
    monkeypatch.setattr(labels, "GraspValidator", Mock(return_value=validator))
    monkeypatch.setattr(labels, "_generator", Mock(return_value=generator))

    mesh, hand = tmp_path / "target.obj", tmp_path / "hand.urdf"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    hand.write_text('<robot name="hand"><link name="root"/></robot>')
    config = tmp_path / "config.yaml"
    config.write_text(
        "gripper: {model: FrankaPandaHand}\nmesh: target.obj\ngripper_urdf: hand.urdf\n"
        "num_envs: 1\nsampling: {stable_poses: 1, max_drops: 1, directions: 1}\n"
    )
    args = ["label-grasps", "--config", str(config), "--output"]
    compact = tmp_path / "compact.pt"
    main([*args, str(compact)])
    saved = torch.load(compact, weights_only=True)
    assert saved["target_digest"]
    paired_tcp = torch.cat(
        (local_tcp, local_tcp @ torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0])))
    )
    assert "trials" not in saved
    assert saved["joint_names"] == ["left", "right"]
    assert saved["calibration_fingerprint"] == "linear"
    torch.testing.assert_close(saved["open_length"], torch.full((2,), 0.030))
    # A 30 mm object with 8 mm preload leaves 11 mm on each side.
    torch.testing.assert_close(saved["target_gap"], torch.full((2,), 0.022))
    torch.testing.assert_close(saved["close_qpos"], torch.full((2, 2), 0.011))
    torch.testing.assert_close(
        validator._validate_targets.call_args.args[1], saved["close_qpos"][-1:]
    )
    assert saved["authored_mask"].tolist() == [True, False]
    assert saved["variant_pairs"].tolist() == [[0, 1]]
    torch.testing.assert_close(saved["grasp_pose"], paired_tcp)
    main([*args, str(compact), "--resume"])
    with pytest.raises(ValueError, match="changed"):
        main([*args, str(compact), "--resume", "--preload-ratio", "0.2"])
    fixed = tmp_path / "fixed.pt"
    main([*args, str(fixed), "--closing-mode", "fixed"])
    fixed_data = torch.load(fixed, weights_only=True)
    assert "target_gap" not in fixed_data
    torch.testing.assert_close(fixed_data["close_qpos"], torch.full((2, 2), 0.003))
    with pytest.raises(FileExistsError):
        main([*args, str(compact), "--resume", "--save-evidence"])

    evidence = tmp_path / "evidence.pt"
    main(["affordance", *args, str(evidence), "--save-evidence"])
    api_output = tmp_path / "api.pt"
    labels.label_grasps(
        {"gripper": {"model": "FrankaPandaHand"}},
        labels.GraspSamplingCfg(stable_poses=1, max_drops=1, directions=1),
        mesh,
        hand,
        api_output,
        tmp_path / "api.checkpoints",
        1,
    )
    for path in (evidence, api_output):
        full = torch.load(path, weights_only=True)
        assert full["target_digest"]
        torch.testing.assert_close(full["grasp_pose"], paired_tcp)
        torch.testing.assert_close(full["open_length"], torch.tensor([0.03, 0.03]))
        torch.testing.assert_close(full["object_pose"], placement)
        assert full["trials"]["success"].tolist() == [True, True]

    # Both orientations must pass through the validator in final calibrated TCP
    # coordinates. Here only the half-turn survives, so it is a singleton on side 1.
    calibration = torch.eye(4)
    calibration[:3, :3] = torch.tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    calibration[0, 3] = 0.03
    original = local_tcp @ calibration
    half_turn = original @ torch.diag(torch.tensor([-1.0, -1.0, 1.0, 1.0]))

    def judge(poses, commands):
        torch.testing.assert_close(commands, torch.full((1, 2), 0.011))
        passed = bool(poses[0, 0, 0] < 0)
        return [
            dict(
                status="ok",
                success=passed,
                failure_stage=None if passed else "lift",
                hold=None,
                disturbance=None,
            )
        ]

    validator._validate_targets.side_effect = judge
    for full in (False, True):
        destination = tmp_path / f"paired-{full}.pt"
        kwargs = dict(
            config={"gripper": {"model": "FrankaPandaHand"}},
            sampling=labels.GraspSamplingCfg(stable_poses=1, max_drops=1, directions=1),
            mesh_path=mesh,
            urdf=hand,
            output=destination,
            checkpoints=tmp_path / f"paired-{full}",
            num_envs=1,
            save_evidence=full,
            tcp_symmetry="none" if full else "z_roll_180",
            candidate_transform=lambda poses: poses @ calibration,
        )
        validator._validate_targets.reset_mock()
        labels.label_grasps(**kwargs)
        tested = torch.from_numpy(
            np.concatenate(
                [call.args[0] for call in validator._validate_targets.call_args_list]
            )
        )
        torch.testing.assert_close(tested, torch.cat((original, half_turn)))
        saved = torch.load(destination, weights_only=True)
        torch.testing.assert_close(saved["grasp_pose"], half_turn)
        assert saved["variant_pairs"].tolist() == [[-1, 0]]
        assert saved["authored_mask"].tolist() == [False]
        if full:
            assert saved["trials"]["success"].tolist() == [False, True]
        labels.label_grasps(**kwargs, resume=True)
        labels.label_grasps(**(kwargs | {"tcp_symmetry": "none", "resume": True}))
        assert validator._validate_targets.call_count == 2


def test_replay_rejects_changed_tcp_before_restoring_placement() -> None:
    from scripts.tools.gripper_open_length import _placement

    validator = Mock(root_tcp=torch.eye(4))
    _linear_hand(validator)
    saved = dict(
        calibration_fingerprint="linear",
        joint_names=["left", "right"],
        root_from_tcp=torch.eye(4),
        preload_ratio=0.1,
        target_gap=torch.tensor([0.022]),
        close_qpos=torch.tensor([[0.011, 0.011]]),
        grasp_pose=torch.eye(4)[None],
        object_pose=torch.eye(4)[None],
        object_pose_index=torch.tensor([0]),
    )
    validator.root_tcp[2, 3] = 0.01
    with pytest.raises(ValueError, match="root_from_tcp"):
        _placement(validator, saved, 0, {"open_length_m": 0.03})
    validator.restore_placement.assert_not_called()
    validator.root_tcp[2, 3] = 0
    _placement(validator, saved, 0, {"open_length_m": 0.03})
    validator.restore_placement.assert_called_once()


def test_label_commands_require_matching_policy_order_and_physical_travel(
    tmp_path: Path,
) -> None:
    from embodichain.lab.sim.affordance.grasp.cache import (
        _target_digest,
        _validate_targets,
    )

    urdf = tmp_path / "hand.urdf"
    urdf.write_text(
        '<robot name="hand">'
        '<joint name="left" type="prismatic"><limit lower="0" upper="0.04"/></joint>'
        '<joint name="right" type="prismatic"><limit lower="0" upper="0.04"/>'
        '<mimic joint="left"/></joint></robot>'
    )
    config = {
        "closing_mode": "open_length",
        "preload_ratio": 0.1,
        "gripper": {"open_qpos": {"left": 0.04, "right": 0.04}, "description": {}},
    }
    table = dict(
        grasp_pose=torch.eye(4)[None],
        variant_pairs=torch.tensor([[0, -1]]),
        authored_mask=torch.tensor([True]),
        joint_names=["left", "right"],
        open_length=torch.tensor([0.03]),
        close_qpos=torch.tensor([[0.011, 0.011]]),
        target_gap=torch.tensor([0.022]),
        gap_range=[0.0, 0.08],
        saturated=torch.tensor([False]),
        calibration_fingerprint="linear",
        closing_mode="open_length",
        preload_ratio=0.1,
    )
    path = tmp_path / "hand.pt"
    table["target_digest"] = _target_digest(path.stem, table)
    _validate_targets(table, path, config, urdf)
    for change, message in (
        ({"preload_ratio": 0.2}, "policy"),
        ({"joint_names": ["right", "left"]}, "joint_names"),
        ({"target_gap": torch.tensor([0.014])}, "target_gap"),
        ({"close_qpos": torch.tensor([[0.05, 0.05]])}, "travel"),
        ({"close_qpos": torch.tensor([[0.01, 0.02]])}, "mimic"),
    ):
        with pytest.raises(ValueError, match=message):
            _validate_targets(table | change, path, config, urdf)
    with pytest.raises(ValueError, match="exported grasp rows or job"):
        _validate_targets(table, tmp_path / "other.pt", config, urdf)
    del table["close_qpos"]
    with pytest.raises(ValueError, match="Regenerate"):
        _validate_targets(table, path, config, urdf)

    # JSON sorts command keys, but limit rows follow the hand subtree, including
    # its implicit follower and excluding both the arm and the fixed mount.
    urdf.write_text(
        '<robot name="arm"><link name="hand"/>'
        '<joint name="arm" type="revolute"><parent link="arm"/><child link="hand"/></joint>'
        '<joint name="mount" type="fixed"><parent link="hand"/><child link="palm"/></joint>'
        '<joint name="right" type="prismatic"><parent link="palm"/><child link="r"/>'
        '<mimic joint="left" multiplier="-1"/></joint>'
        '<joint name="follower" type="prismatic"><parent link="palm"/><child link="f"/>'
        '<mimic joint="left"/></joint>'
        '<joint name="left" type="prismatic"><parent link="palm"/><child link="l"/></joint>'
        "</robot>"
    )
    config["gripper"] = {
        "open_qpos": {"left": 0.04, "right": -0.04},
        "description": {"qpos_limits": [[-0.04, 0.0], [0.0, 0.04], [0.0, 0.04]]},
    }
    table["close_qpos"] = torch.tensor([[0.011, -0.011]])
    table["target_digest"] = _target_digest(path.stem, table)
    _validate_targets(table, path, config, urdf, subtree_root="hand")


def test_external_label_rejects_swapped_in_range_commands(tmp_path: Path) -> None:
    from embodichain.lab.sim.affordance.grasp.cache import (
        _read_external_labels,
        _target_digest,
        _validate_targets,
    )

    urdf = tmp_path / "hand.urdf"
    urdf.write_text(
        '<robot name="hand"><joint name="finger" type="prismatic">'
        '<limit lower="0" upper="0.04"/></joint></robot>'
    )
    path = tmp_path / "key.pt"
    policy = dict(closing_mode="open_length", preload_ratio=0.1)
    config = dict(policy, gripper=dict(open_qpos={"finger": 0.0}, description={}))
    table = dict(
        policy,
        grasp_pose=torch.eye(4).repeat(2, 1, 1),
        variant_pairs=torch.tensor([[0, -1], [1, -1]]),
        authored_mask=torch.tensor([True, True]),
        joint_names=["finger"],
        open_length=torch.tensor([0.02, 0.05]),
        close_qpos=torch.tensor([[0.034], [0.019]]),
        target_gap=torch.tensor([0.012, 0.042]),
        gap_range=[0.0, 0.08],
        saturated=torch.tensor([False, False]),
        calibration_fingerprint="linear",
    )
    table["grasp_pose"][1, 0, 3] = 0.03
    table["target_digest"] = _target_digest(path.stem, table)
    torch.save(table, path)
    _validate_targets(_read_external_labels(path), path, config, urdf)
    torch.save(table | {"close_qpos": table["close_qpos"].flip(0)}, path)
    with pytest.raises(ValueError, match="exported grasp rows or job"):
        _validate_targets(_read_external_labels(path), path, config, urdf)


def test_object_frame_nms_keeps_width_and_verification_placement(
    tmp_path: Path,
) -> None:
    from embodichain.lab.sim.affordance.grasp.visualization import _video_rows

    placements = torch.eye(4).repeat(2, 1, 1)
    placements[1, :3, 3] = torch.tensor([0.4, -0.2, 0.1])
    placements[1, :2, :2] = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    local = torch.eye(4).repeat(3, 1, 1)
    local[:, 0, 3] = torch.tensor([0.0, 0.01, 0.02])
    directions = torch.tensor([[0.0, 0.0, -1.0], [0.6, 0.0, -0.8]])
    lower = dict(
        poses=local[:1],
        widths=torch.tensor([0.02]),
        costs=torch.tensor([2.0]),
        tested=torch.tensor([True]),
        success=torch.tensor([True]),
        arena_index=torch.tensor([0]),
        failure_stage=torch.tensor([0], dtype=torch.int8),
        hold=torch.tensor([[6.0, 2.0, 1.0]]),
        disturbance=torch.tensor([[3.0, 1.0, 0.94]]),
    )
    generator = SimpleNamespace(
        get_grasp_candidates=lambda **_: [
            (
                placements[1] @ local,
                torch.tensor([0.03, 0.04, 0.05]),
                torch.tensor([0.0, 1.0, torch.inf]),
            )
        ]
    )
    higher = labels._candidates(
        generator, (torch.zeros(2, 3), None), placements[1], directions[1]
    )
    higher["tested"][:] = True
    higher["success"][0] = True
    higher["failure_stage"][:] = torch.tensor([0, 1])
    higher["hold"][0] = torch.tensor([2.0, 1.0, 1.0])
    lower, higher = labels._paired_trials(lower), labels._paired_trials(higher)
    validator = SimpleNamespace()
    _linear_hand(validator)
    labels._trial_targets(
        validator,
        [(0, 0, lower, None), (1, 1, higher, None)],
        dict(closing_mode="open_length", preload_ratio=0.1),
    )
    for group in (lower, higher):
        group["success"][1::2] = False
        group["failure_stage"][1::2] = 1
        group["hold"][1::2] = torch.nan
    result = labels._labels(
        [(0, 0, lower, None), (1, 1, higher, None)],
        placements,
        directions,
        labels.GraspSamplingCfg(),
        "default",
    )
    torch.testing.assert_close(result["grasp_pose"], local[:1])
    torch.testing.assert_close(result["open_length"], torch.tensor([0.03]))
    assert result["object_pose_index"].tolist() == [1]
    evidence = tmp_path / "validated.pt"
    torch.save(result, evidence)
    replay, replay_placement = _video_rows(evidence)
    torch.testing.assert_close(replay["grasp_pose"], local[:1])
    torch.testing.assert_close(replay["close_qpos"], torch.tensor([[0.011, 0.011]]))
    torch.testing.assert_close(replay_placement, placements[1:])
    torch.testing.assert_close(result["approach_direction_world"], directions[1:])
    assert result["physics"] == "default"
    assert result["representative_trial_index"].tolist() == [2]
    trials = result["trials"]
    assert trials["label_index"].tolist() == [0, -1, 0, -1, -1, -1]
    assert trials["object_pose_index"].tolist() == [0, 0, 1, 1, 1, 1]
    assert trials["candidate_index"].tolist() == [0, 0, 0, 0, 1, 1]
    assert trials["hold"][:4:2, 0].tolist() == [6.0, 2.0]
    assert trials["hold"][4].isnan().all()
    lower["success"][:] = False
    empty = labels._labels(
        [(0, 0, lower, None)],
        placements,
        directions,
        labels.GraspSamplingCfg(),
        "newton",
    )
    assert empty["grasp_pose"].shape == (0, 4, 4) and empty["open_length"].shape == (0,)


def test_paired_nms_prefers_complete_sources_and_maps_successful_sides() -> None:
    def rotated(angle: float) -> torch.Tensor:
        # The calibrated local Z axis is horizontal in the object frame.
        pose = torch.eye(4, dtype=torch.float64)
        pose[:3, :3] = torch.tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        roll = torch.eye(4, dtype=pose.dtype)
        roll[:2, :2] = torch.tensor([[c, -s], [s, c]], dtype=pose.dtype)
        return pose @ roll

    # A cheap singleton and a reversed complete group both overlap group 2.
    # Group 3 is just outside its 5 degree radius. At the second location,
    # complementary singletons have different translations and cannot form
    # a new validated pair; group 6 supplies a reversed duplicate of group 4.
    originals = torch.stack([rotated(yaw) for yaw in (180, 176, 0, 5.2, 0, 180, 180)])
    originals[:, 0, 3] = torch.tensor([0.001, 0.001, 0, 0, 0.02, 0.021, 0.021])
    half_turn = torch.diag(originals.new_tensor([-1, -1, 1, 1]))
    poses = torch.stack((originals, originals @ half_turn), dim=1).flatten(0, 1)
    passed = torch.tensor(
        [[1, 0], [1, 1], [1, 1], [1, 1], [1, 0], [1, 0], [0, 1]], dtype=torch.bool
    )
    trials = dict(
        poses=poses,
        success=passed.flatten(),
        candidate_index=torch.arange(len(poses)),
        costs=torch.tensor([0.0, 3.0, 2.0, 4.0, 0.5, 0.6, 0.7]).repeat_interleave(2),
    )
    kept, labels_by_trial, pairs = labels._label_representatives(
        trials, labels.GraspSamplingCfg()
    )
    authored = labels._authored_label_mask(
        {
            "grasp_pose": poses[kept],
            "variant_pairs": pairs,
            "trials": {
                "label_index": labels_by_trial,
                "tcp_variant": torch.arange(len(poses)) % 2,
            },
        }
    )
    assert authored.tolist() == [True, True, True, True, True, False]
    assert kept.tolist() == [8, 10, 4, 5, 6, 7]
    assert pairs.tolist() == [[0, -1], [1, -1], [2, 3], [4, 5]]
    assert labels_by_trial.reshape(-1, 2).tolist() == [
        [3, -1],
        [3, 2],
        [2, 3],
        [4, 5],
        [0, -1],
        [1, -1],
        [-1, 0],
    ]


def test_partial_batch_retries_only_missing_observations(tmp_path: Path) -> None:
    calls, restores = [], []
    passed = dict(
        status="ok",
        success=True,
        failure_stage=None,
        hold=dict(slip_mm=5.0, rotation_deg=2.0, bilateral_fraction=0.9),
        disturbance=None,
    )

    def validate(batch, commands):
        # These per-row targets identify the pose they belong to through padding
        # and retry. Row 2's 5 mm width bottoms out at the 2 mm physical stop.
        expected = torch.tensor([0.011, 0.016, 0.001])[batch[:, 0, 3].astype(int)]
        torch.testing.assert_close(commands, expected[:, None].expand(-1, 2))
        calls.append(batch[:, 0, 3].tolist())
        if len(calls) == 1:
            return [
                dict(
                    status="ok",
                    success=False,
                    failure_stage="lift",
                    hold=None,
                    disturbance=None,
                ),
                dict(status="missing"),
            ]
        return [passed] * 2

    v = SimpleNamespace(
        sim=SimpleNamespace(num_envs=2),
        restore_placement=lambda p: restores.append(p[:, 1, 3].tolist()),
        _validate_targets=validate,
    )
    _linear_hand(v)
    poses = torch.eye(4).repeat(4, 1, 1)
    poses[:, 0, 3] = torch.arange(4)
    group = dict(
        poses=poses,
        widths=torch.tensor([0.030, 0.040, 0.005, 0.081]),
        tested=torch.zeros(4, dtype=torch.bool),
        success=torch.zeros(4, dtype=torch.bool),
        arena_index=torch.full((4,), -1),
        failure_stage=torch.full((4,), -1, dtype=torch.int8),
        hold=torch.full((4, 3), torch.nan),
        disturbance=torch.full((4, 3), torch.nan),
    )
    placements = torch.eye(4).repeat(2, 1, 1)
    placements[1, 1, 3] = 0.25
    groups = [
        (0, 2, {key: value[:1] for key, value in group.items()}, tmp_path / "first.pt"),
        (
            1,
            3,
            {key: value[1:] for key, value in group.items()},
            tmp_path / "second.pt",
        ),
    ]
    labels._trial_targets(
        v, groups, dict(closing_mode="open_length", preload_ratio=0.1)
    )
    assert labels._validate_groups(v, placements, groups) == dict(
        missing=1, real_trials=3, arena_slots=4
    )
    loaded = [
        (p, d, torch.load(path, weights_only=True), path) for p, d, _, path in groups
    ]
    assert labels._validate_groups(v, placements, loaded) == dict(
        missing=0, real_trials=1, arena_slots=2
    )
    assert calls == [[0, 1], [2, 2], [1, 1]]
    assert restores == [[0, 0.25], [0.25, 0.25], [0.25, 0.25]]
    assert loaded[0][2]["failure_stage"].tolist() == [1]
    assert loaded[1][2]["success"].tolist() == [True, True, False]
    assert loaded[1][2]["arena_index"].tolist() == [0, 0, -1]
    assert loaded[1][2]["saturated"].tolist() == [False, True, False]
    assert loaded[1][2]["hold"][:2, 0].tolist() == [5.0, 5.0]


def test_stable_orientations_ignore_translation_and_nearby_rotations() -> None:
    cfg = labels.GraspSamplingCfg(stable_poses=2, max_drops=5)
    poses = torch.eye(4).repeat(4, 1, 1)
    poses[1, 0, 3] = 0.5
    angle = np.deg2rad(10)
    poses[2, :2, :2] = torch.tensor(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    poses[3, :2, :2] = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    v = SimpleNamespace(
        obj=SimpleNamespace(get_semantic_mesh=lambda _: ([torch.eye(3)], None)),
        sim=SimpleNamespace(num_envs=5),
        drop_objects=lambda *args, **kwargs: (poses, torch.zeros(len(poses), 3)),
    )
    actual = labels._placements(v, cfg, np.random.default_rng(3))
    torch.testing.assert_close(actual["placements"], poses[[0, 3]])
    assert actual["drop_attempts"] == 5 and actual["settled_drops"] == 4
    assert actual["support_region"].tolist() == [0, 0]
    directions = labels._directions(np.random.default_rng(8), 24)
    assert (directions[:, 2] <= 0).all()
    torch.testing.assert_close(directions.norm(dim=1), torch.ones(24))
    requested = labels._directions(np.random.default_rng(8), 24, [[0.0, 0.0, -2.0]])
    torch.testing.assert_close(requested, torch.tensor([[0.0, 0.0, -1.0]]))


def test_label_cache_key_uses_effective_validation_directions(tmp_path: Path) -> None:
    from embodichain.lab.sim.affordance.grasp.cache import (
        ValidatedGraspCache,
        _cache_key,
    )
    from embodichain.toolkits.graspkit.pg_grasp import ParallelJawGraspCollisionCfg

    hand = tmp_path / "hand.urdf"
    hand.write_text('<robot name="hand"><link name="jaw"/></robot>', encoding="utf-8")
    cache = ValidatedGraspCache(
        dict(
            fpath=str(hand),
            joint_commands={"open": {"jaw": 0.04}, "grasp": {"jaw": 0.0}},
            default_root_from_tcp=torch.eye(4).tolist(),
        ),
        {},
        ParallelJawGraspCollisionCfg(),
        SimpleNamespace(
            provenance=dict(
                point_spacing_m=0.01, points_sha256="points", files_sha256={}
            )
        ),
    )
    mesh = torch.eye(3), torch.tensor([[0, 1, 2]])
    keys = []
    for direction in ((0.0, 0.0, -1.0), (-0.0, 0.0, -2.0), (0.0, 0.0, 1.0)):
        cache.validation_approach_directions = (direction,)
        key, _, signature, _ = cache._label_job(*mesh, None, None)
        assert signature["sampling"]["support_up_axis"] is None
        keys.append(key)
    assert keys[0] == keys[1]
    assert keys[0] != keys[2]
    # Revision 12 generated physical evidence with only four substeps.
    assert keys[-1] != _cache_key(hand, *mesh, signature | {"schema": 12})

    # The same world approach on a reoriented handle needs fresh physical trials.
    cache.validation_support_up_axis = (0.0, -1.0, 0.0)
    key, _, signature, _ = cache._label_job(*mesh, None, None)
    assert signature["sampling"]["support_up_axis"] == [0.0, -1.0, 0.0]
    assert key != keys[-1]
    cache.validation_support_up_axis = (-0.0, -2.0, 0.0)
    assert cache._label_job(*mesh, None, None)[0] == key

    # Implicit and explicit MuJoCo selection share evidence. Older Newton
    # signatures omitted the solver and used two-way coupling.
    assert "validation_physics_config" not in signature["config"]
    cache.physics = "newton"
    implicit, _, signature, _ = cache._label_job(*mesh, None, None)
    previous = signature["config"].copy()
    previous.pop("validation_physics_config", None)
    assert implicit != _cache_key(hand, *mesh, signature | {"config": previous})
    cache.validation_physics_config = {
        "solver_cfg": {"solver_type": "dexuni", "coupling": "auto"}
    }
    assert cache._label_job(*mesh, None, None)[0] == implicit


def test_placement_budget_covers_support_modes_before_extra_yaws() -> None:
    poses = torch.eye(4).repeat(5, 1, 1)
    poses[1, :2, :2] *= -1  # Same upright support under a different yaw.
    poses[2, :3, :3] = torch.tensor(
        [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    )
    poses[3, :3, :3] = poses[1, :3, :3] @ poses[2, :3, :3]
    poses[4, 1, 1] = poses[4, 2, 2] = -1
    corners = torch.cartesian_prod(*[torch.tensor([-0.03, 0.03])] * 3)
    validator = SimpleNamespace(
        sim=SimpleNamespace(num_envs=5),
        obj=SimpleNamespace(get_semantic_mesh=lambda _: ([corners], None)),
        drop_objects=lambda *args, **kwargs: (poses, -0.03 * poses[:, 2, :3]),
    )
    cfg = labels.GraspSamplingCfg(
        stable_poses=3, max_drops=5, support_up_axis=[0, 0, 1]
    )
    chosen = labels._placements(validator, cfg, np.random.default_rng(0))
    assert set(chosen["support_mode"]) == {"upright", "inverted", "side_lying"}
    # Two equal normals can rest on different regions of a nonconvex underside.
    centers = torch.tensor([[0.02, 0.0, -0.03], [-0.02, 0.0, -0.03]])
    modes, regions = labels._support_modes(poses[:2], centers, corners, up_axis=None)
    assert len(set(modes)) == len(set(regions)) == 2
    torch.testing.assert_close(
        chosen["support_center_object"], -0.03 * chosen["support_normal_object"]
    )


def test_validated_pickup_cache_identity(tmp_path: Path) -> None:
    from embodichain.lab.sim.affordance.grasp.cache import _cache_key
    import hashlib

    hand = tmp_path / "hand.urdf"
    hand.write_bytes(b"hand")
    vertices = torch.eye(3)
    triangles = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    policy = {"seed": 0, "directions": 64}
    expected = hashlib.md5(
        vertices.numpy().tobytes()
        + triangles.numpy().tobytes()
        + b'{"directions":64,"seed":0}'
    ).hexdigest()
    key = _cache_key(hand, vertices, triangles, policy)
    assert key == f"{hashlib.md5(b'hand').hexdigest()}-{expected}"
    assert key != _cache_key(hand, vertices + 1, triangles, policy)
    assert key != _cache_key(hand, vertices, triangles.flip(1), policy)
    assert key != _cache_key(hand, vertices, triangles, policy | {"seed": 1})
    hand.write_bytes(b"different hand")
    assert key != _cache_key(hand, vertices, triangles, policy)


def test_labels_follow_the_target_collision_shape_and_keep_older_labels(
    tmp_path: Path,
) -> None:
    from embodichain.lab.sim.affordance.grasp.cache import (
        _DEFAULT_VALIDATION_COLLISION,
        _MissingLabelKey,
        _cache_key,
        _external_label_resolver,
        _resolve_label_key,
        _validation_collision,
    )

    decomposed = {"approximation": "convex_decomposition", "max_hulls": 16}
    assert _validation_collision(decomposed) == decomposed | {"acd_method": "visacd"}
    assert _validation_collision(
        {"approximation": "convex_hull", "max_hulls": None}
    ) == {"approximation": "convex_hull"}
    assert _validation_collision(None) == _DEFAULT_VALIDATION_COLLISION

    hand = tmp_path / "hand.urdf"
    hand.write_bytes(b"hand")
    vertices = torch.eye(3)
    triangles = torch.tensor([[0, 1, 2]], dtype=torch.int32)

    def signature(collision: dict) -> dict:
        return {"config": {"rigid": {"attrs": {}, "shape": {"collision": collision}}}}

    own = signature(_validation_collision(decomposed))
    key = _cache_key(hand, vertices, triangles, own)
    older = _cache_key(
        hand, vertices, triangles, signature(_DEFAULT_VALIDATION_COLLISION)
    )

    def resolve_from(available: set[str]):
        def resolve(candidate: str) -> str:
            if candidate not in available:
                raise _MissingLabelKey(candidate)
            return candidate

        return resolve

    # Labels for the target's own shape win; older labels remain usable.
    for available, expected in (({key, older}, key), ({older}, older)):
        resolved, _ = _resolve_label_key(
            key, resolve_from(available), hand, vertices, triangles, own, None
        )
        assert resolved == expected
    with pytest.raises(_MissingLabelKey):
        _resolve_label_key(
            key, resolve_from(set()), hand, vertices, triangles, own, None
        )
    # A miss explains what a key covers and how to prepare matching labels.
    labels = tmp_path / "labels"
    labels.mkdir()
    with pytest.raises(_MissingLabelKey, match="env_variants replacement") as missed:
        _resolve_label_key(
            key,
            _external_label_resolver([labels]),
            hand,
            vertices,
            triangles,
            own,
            None,
        )
    assert "precompute-grasp-cache --gym-config" in str(missed.value)


@pytest.mark.parametrize(
    ("payload", "field"),
    [
        (torch.eye(4), "grasp_pose"),
        ({"grasp_pose": torch.eye(4)}, "grasp_pose"),
        ({"grasp_pose": torch.eye(4)[None].int()}, "grasp_pose"),
        ({"grasp_pose": torch.full((1, 4, 4), torch.nan)}, "grasp_pose"),
        ({"grasp_pose": torch.diag(torch.tensor([1.0, 1, 1, 2]))[None]}, "grasp_pose"),
        ({"grasp_pose": torch.diag(torch.tensor([-1.0, 1, 1, 1]))[None]}, "grasp_pose"),
        (
            {"grasp_pose": torch.diag(torch.tensor([2.0, 0.5, 1, 1]))[None]},
            "grasp_pose",
        ),
        (
            {"grasp_pose": torch.eye(4)[None], "open_length": torch.ones(2)},
            "open_length",
        ),
        (
            {"grasp_pose": torch.eye(4)[None], "variant_pairs": torch.tensor([[0, 0]])},
            "variant_pairs",
        ),
        (
            {
                "grasp_pose": torch.eye(4).repeat(2, 1, 1),
                "variant_pairs": torch.tensor([[0, 1]]),
            },
            "local-Z",
        ),
    ],
)
def test_external_labels_reject_invalid_pose_or_width_data(
    tmp_path: Path, payload, field: str
) -> None:
    from embodichain.lab.sim.affordance.grasp.cache import _read_external_labels

    path = tmp_path / "labels.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match=field):
        _read_external_labels(path)


def test_grouped_labels_filter_each_side_and_preserve_legacy_command_rows(
    tmp_path: Path,
) -> None:
    from embodichain.lab.sim.affordance.grasp.cache import (
        ValidatedGraspCache,
        _cache_key,
        _external_grasp_label_files,
    )
    from embodichain.toolkits.graspkit.pg_grasp import ParallelJawGraspCollisionCfg

    class LegacyPoseCache(ValidatedGraspCache):
        """Replay a historical pose-only query, never a width-driven command."""

        def _label_job(self, vertices, triangles, attrs, pose_adjustment):
            _, path, signature, algorithm = super()._label_job(
                vertices, triangles, attrs, pose_adjustment
            )
            signature["schema"] = 6
            signature.pop("joint_names")
            for field in ("closing_mode", "preload_ratio"):
                signature["config"].pop(field)
            return (
                _cache_key(path, vertices, triangles, signature),
                path,
                signature,
                algorithm,
            )

    hand_file = tmp_path / "hand.urdf"
    hand_file.write_text('<robot name="hand"><link name="jaw"/></robot>')
    tcp = torch.eye(4)
    geometry = SimpleNamespace(
        points=torch.zeros(1, 3),
        provenance=dict(
            grasp_from_tcp=tcp.tolist(),
            point_spacing_m=0.01,
            points_sha256="points",
            files_sha256={"mesh": "mesh"},
        ),
    )
    cache = LegacyPoseCache(
        dict(
            fpath=str(hand_file),
            control_parts={"eef": ["jaw"]},
            joint_commands={"open": {"jaw": 0.04}, "grasp": {"jaw": 0.0}},
            default_root_from_tcp=tcp.tolist(),
        ),
        {},
        ParallelJawGraspCollisionCfg(filter_ground_collision=False),
        geometry,
        tcp_symmetry="z_roll_180",
        qualify=lambda world, widths: (world[:, 0, 0] < 0) | (world[:, 0, 3] > 0),
    )
    mesh = torch.zeros(2, 3), torch.empty(0, 3, dtype=torch.long)
    poses = tcp.repeat(3, 1, 1)
    poses[1, :2, :2] *= -1
    poses[2, 0, 3] = 0.01
    commands = torch.tensor([[0.04], [0.04]]), torch.tensor([[0.0], [0.02]])
    paired_key = cache._label_job(*mesh, None, None)[0]
    torch.save(
        dict(
            grasp_pose=poses,
            variant_pairs=torch.tensor([[0, 1], [2, -1]]),
            open_length=torch.ones(3),
        ),
        tmp_path / f"{paired_key}.pt",
    )
    second = cache.with_commands(torch.stack([part[1] for part in commands]))
    second_key, urdf, signature, _ = second._label_job(*mesh, None, None)
    legacy_signature = {
        k: v for k, v in signature.items() if k not in {"tcp_symmetry", "group_nms"}
    }
    legacy_key = _cache_key(urdf, *mesh, legacy_signature)
    second.tcp_symmetry = "none"
    assert second._label_job(*mesh, None, None)[0] == second_key
    torch.save(
        dict(grasp_pose=poses[2:], open_length=torch.ones(1)),
        tmp_path / f"{legacy_key}.pt",
    )
    with _external_grasp_label_files([tmp_path]):
        pools, order, key = cache(
            *mesh,
            None,
            tcp.repeat(2, 1, 1),
            torch.tensor([0.0, 0.0, 1.0]),
            group_variants=True,
            hand_commands=commands,
        )
    torch.testing.assert_close(pools, torch.cat((poses, poses[2:])))
    assert order.tolist() == [[[-1, 1], [2, -1]], [[3, -1], [-1, -1]]]
    assert key == f"{paired_key}+{legacy_key}"

    # Use the identical file but never offer its mirrored-only eligible grasp.
    cache.tcp_symmetry = "none"
    with _external_grasp_label_files([tmp_path]):
        for grouped in (False, True):
            _, original, key = cache(
                *mesh,
                None,
                tcp[None],
                torch.tensor([0.0, 0.0, 1.0]),
                group_variants=grouped,
            )
            assert key == paired_key
            assert original.tolist() == [[2]]

    # A successful reversed authored trial maps to side 1 of this pair. Only
    # that side passes the live qualifier. Both original-only policies must see it.
    torch.save(
        dict(
            grasp_pose=poses[:2],
            variant_pairs=torch.tensor([[0, 1]]),
            open_length=torch.ones(2),
            authored_mask=torch.tensor([True, True]),
        ),
        tmp_path / f"{paired_key}.pt",
    )
    for mode, adjustment in (("none", None), ("z_roll_180", {"mirrored": False})):
        cache.tcp_symmetry = mode
        with _external_grasp_label_files([tmp_path]):
            _, original, key = cache(
                *mesh,
                None,
                tcp[None],
                torch.tensor([0.0, 0.0, 1.0]),
                pose_adjustment=adjustment,
                group_variants=True,
            )
        assert key == paired_key
        assert original.tolist() == [[1]]

    # Direct callers on the base revision included explicit False (and all
    # remaining TCP calibration fields) verbatim in their filename.
    adjustment = {"retract": 0.015, "mirrored": False}
    canonical, urdf, signature, _ = second._label_job(*mesh, None, adjustment)
    old_key = _cache_key(
        urdf, *mesh, legacy_signature | {"pose_adjustment": adjustment}
    )
    assert old_key != canonical
    torch.save(
        dict(grasp_pose=poses[2:], open_length=torch.ones(1)),
        tmp_path / f"{old_key}.pt",
    )
    with _external_grasp_label_files([tmp_path]):
        loaded, key, _ = second._lookup(*mesh, None, adjustment)
        assert key == old_key
        torch.testing.assert_close(loaded["grasp_pose"], poses[2:])

    torch.save(dict(grasp_pose=poses), tmp_path / f"{paired_key}.pt")
    with (
        _external_grasp_label_files([tmp_path]),
        pytest.raises(ValueError, match="variant_pairs"),
    ):
        cache._lookup(*mesh, None, None)


def test_partial_cache_honors_requested_tcp_tolerance(monkeypatch) -> None:
    from functools import partial
    from embodichain.lab.sim.affordance.grasp.cache import (
        ValidatedGraspCache,
        validated_label_provider,
    )
    from embodichain.lab.sim.atomic_skills._grasp_selection import (
        external_label_direction,
    )
    from embodichain.toolkits.graspkit.pg_grasp import (
        AntipodalGraspPoseGeneratorCfg,
        ParallelJawGraspCollisionCfg,
    )

    tcp = torch.eye(4)
    geometry = SimpleNamespace(
        provenance={"grasp_from_tcp": tcp.tolist()}, points=torch.zeros(1, 3)
    )
    cache = ValidatedGraspCache(
        {}, {}, ParallelJawGraspCollisionCfg(filter_ground_collision=False), geometry
    )
    poses = tcp.repeat(2, 1, 1)
    c, s = math.cos(math.radians(15)), math.sin(math.radians(15))
    poses[1, 1:3, 1:3] = torch.tensor([[c, -s], [s, c]])
    monkeypatch.setattr(
        ValidatedGraspCache,
        "_lookup",
        lambda *args: ({"grasp_pose": poses}, "test", AntipodalGraspPoseGeneratorCfg()),
    )
    direction = torch.tensor([0.0, 0.0, 1.0])
    for source in (cache, partial(cache, on_support=False, tcp_tolerance_deg=20)):
        for angle, expected in ((10, [[0]]), (20, [[0, 1]])):
            provider = validated_label_provider(
                SimpleNamespace(validated_labels=source), tcp_tolerance_deg=angle
            )
            assert external_label_direction(provider, direction) is None
            if isinstance(source, partial):
                assert provider.keywords["on_support"] is False
            _, order, _ = provider(
                torch.zeros(2, 3),
                torch.empty(0, 3, dtype=torch.long),
                None,
                tcp[None],
                direction,
            )
            assert order.tolist() == expected


def test_live_tcp_cone_and_support_filter_in_each_placement() -> None:
    from embodichain.lab.sim.affordance.grasp.cache import _rank_labels
    from embodichain.toolkits.graspkit.pg_grasp import (
        AntipodalGraspPoseGeneratorCfg,
        ParallelJawGraspCollisionCfg,
    )

    # Candidate 1 points backwards. Candidates 2 and 3 straddle the default cone.
    tcp = torch.eye(4).repeat(4, 1, 1)
    tcp[1, 1, 1] = tcp[1, 2, 2] = -1
    for i, degrees in ((2, 20), (3, 21)):
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        tcp[i, 1:3, 1:3] = torch.tensor([[c, -s], [s, c]])
    obj = torch.eye(4).repeat(2, 1, 1)
    obj[1, 1, 1] = obj[1, 2, 2] = -1
    geom = SimpleNamespace(
        provenance={"grasp_from_tcp": torch.eye(4).tolist()},
        points=torch.tensor([[0.0, 0.0, 0.1]]),
    )
    args = (
        tcp,
        torch.tensor([[-0.03, -0.03, -0.03], [0.03, 0.03, 0.03]]),
        obj,
        torch.tensor([0.0, 0.0, 1.0]),
        geom,
        AntipodalGraspPoseGeneratorCfg(),
    )
    order = _rank_labels(
        *args, ParallelJawGraspCollisionCfg(filter_ground_collision=False), "center"
    )
    assert order.tolist() == [[0, 2], [1, -1]]
    within_cone = _rank_labels(
        *args,
        ParallelJawGraspCollisionCfg(filter_ground_collision=False),
        tcp_tolerance_deg=15,
    )
    assert within_cone.tolist() == [[0], [1]]
    on_table = _rank_labels(
        *args, ParallelJawGraspCollisionCfg(), "center", tcp_tolerance_deg=180
    )
    assert on_table.tolist() == [[0, 2, 3], [1, -1, -1]]


def test_validated_pickup_scores_the_contact_axis_in_a_calibrated_hand() -> None:
    from embodichain.lab.sim.affordance.grasp.cache import _rank_labels
    from embodichain.toolkits.graspkit.pg_grasp import (
        AntipodalGraspPoseGeneratorCfg,
        ParallelJawGraspCollisionCfg,
    )

    tcp = torch.eye(4).repeat(3, 1, 1)
    # Calibrated contact X is TCP Y, and contact Z is TCP X.
    tcp[0, :3, :3] = torch.tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    tcp[1, :3, :3] = torch.tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    grasp_from_tcp = [[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]
    geom = SimpleNamespace(
        provenance={"grasp_from_tcp": grasp_from_tcp}, points=torch.zeros(1, 3)
    )
    args = (
        tcp,
        torch.zeros(1, 3),
        torch.eye(4)[None],
        torch.tensor([0.0, 0.0, 1.0]),
        geom,
        AntipodalGraspPoseGeneratorCfg(
            angle_weight=1, center_weight=0, approach_deviation_angle=math.radians(20)
        ),
        ParallelJawGraspCollisionCfg(filter_ground_collision=False),
        "center",
    )
    assert _rank_labels(*args).tolist() == [[2]]
    # With a wider TCP cone, the closing-axis check still rejects candidate 0.
    assert _rank_labels(*args, tcp_tolerance_deg=100).tolist() == [[1, 2]]


@pytest.mark.parametrize(
    ("contact_angle", "tcp_tolerance_deg", "selected"),
    [
        (None, None, [0, 2]),
        (None, 25.0, [0, 2]),
        (None, 0.0, [0]),
        (math.radians(30), 25.0, []),
    ],
)
def test_grasp_video_checks_contact_and_tcp_axes_in_each_replayed_placement(
    contact_angle: float | None, tcp_tolerance_deg: float | None, selected: list[int]
) -> None:
    from embodichain.lab.sim.affordance.grasp._video import _VideoFilter
    from embodichain.lab.sim.atomic_skills._grasp_selection import _GraspApproach

    # All labels have identical local TCPs. The calibrated contact frame is a
    # quarter turn from the TCP. The original tests used three object orientations.
    local_tcp = torch.eye(4).repeat(3, 1, 1)
    placement = local_tcp.clone()
    quarter_turn = torch.tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    placement[1, :3, :3] = quarter_turn
    angle = math.radians(20)
    c, s = math.cos(angle), math.sin(angle)
    placement[2, :3, :3] = torch.tensor([[1, 0, 0], [0, c, -s], [0, s, c]])
    calibration = torch.eye(4)
    calibration[:3, :3] = quarter_turn
    query = _GraspApproach(torch.tensor([[0.0, 0.0, 1.0]]), tcp_tolerance_deg)
    video_filter = _VideoFilter(calibration, math.radians(30), contact_angle, [query])

    assert video_filter.select(local_tcp, placement, 64).tolist() == selected


def test_grasp_video_filters_pivot_contacts_but_keeps_the_corrected_tcp_cone() -> None:
    from embodichain.lab.sim.affordance.grasp._video import _VideoFilter
    from embodichain.lab.sim.atomic_skills._grasp_selection import _GraspApproach

    contacts = torch.eye(4).repeat(2, 1, 1)
    tcp = contacts.clone()
    for row, degrees in enumerate((4, 6)):
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        tcp[row, :3, :3] = torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    placement = torch.eye(4)
    placement[:3, :3] = torch.tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    query = _GraspApproach(torch.tensor([[0.0, -1.0, 0.0]]), 5.0)
    video_filter = _VideoFilter(torch.eye(4), 0.035, 0.035, [query])
    assert video_filter.select(tcp, placement, 64).tolist() == []
    selected = video_filter.select(tcp, placement, 64, contact_pose=contacts)
    assert selected.tolist() == [0]


def _video_queries(skill, goal, hands=("eef",)):
    from embodichain.lab.sim.atomic_skills._grasp_selection import _preview_approaches

    context = SimpleNamespace(
        batch_size=1, robot=SimpleNamespace(qpos=torch.zeros(1, 1))
    )
    request = SimpleNamespace(
        skill_id=skill.skill_id, skill_options=skill.default_options, goal=goal
    )
    endpoints = [
        SimpleNamespace(endpoint_id="grasp", target=SimpleNamespace(target_id=hand))
        for hand in hands
    ]
    return _preview_approaches(
        skill, request, context, endpoints, handover_from_held=False
    )


@pytest.mark.parametrize("skill_id", ["slide", "open_door"])
def test_articulation_video_rotates_approach_with_each_replay_link(
    skill_id: str,
) -> None:
    from embodichain.lab.sim.affordance.grasp._video import _VideoFilter
    from embodichain.lab.sim.atomic_skills import OpenDoor, Slide

    # Both the prismatic push axis and the opposite opening tangent point along local +X.
    affordance = SimpleNamespace(
        translation_axis=torch.tensor([1.0, 0.0, 0.0]),
        rotation_axis=torch.tensor([0.0, 0.0, 1.0]),
        axis_origin=(0.0, 0.0, 0.0),
        opening_direction=1,
        mesh_vertices=torch.tensor([[0.0, 1.0, 0.0]]),
    )
    goal = SimpleNamespace(
        target_pose=torch.eye(4), semantics=SimpleNamespace(affordance=affordance)
    )
    skill = Slide() if skill_id == "slide" else OpenDoor()
    query = _video_queries(skill, goal)["eef"]
    video_filter = _VideoFilter(torch.eye(4), math.radians(10), None, [query])
    tcp = torch.eye(4).repeat(3, 1, 1)
    tcp[[0, 2], :3, :3] = tcp.new_tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])  # +X
    tcp[1, :3, :3] = tcp.new_tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])  # -Y
    placements = torch.eye(4).repeat(3, 1, 1)
    placements[:2, :3, :3] = tcp.new_tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    assert video_filter.select(tcp, placements, 64).tolist() == [0, 2]


def test_axis_align_video_uses_only_runtime_angular_constraints() -> None:
    from embodichain.lab.sim.affordance.grasp._video import _VideoFilter
    from embodichain.lab.sim.atomic_skills import AxisAlign, AxisAlignOptions

    skill = AxisAlign(
        AxisAlignOptions(
            approach_direction=torch.tensor([0.0, 0.0, 1.0]),
            approach_alignment_max_angle=math.radians(5),
        )
    )
    query = _video_queries(skill, None)["eef"]
    tcp = torch.eye(4).repeat(2, 1, 1)
    c, s = math.cos(math.radians(20)), math.sin(math.radians(20))
    # The first label passes the closing-axis check but tilts beyond the requested 5°.
    tcp[0, :3, :3] = tcp.new_tensor([[1, 0, 0], [0, c, -s], [0, s, c]])
    tcp[1, :3, :3] = tcp.new_tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    video_filter = _VideoFilter(torch.eye(4), math.radians(10), None, [query])
    assert video_filter.select(tcp, torch.eye(4), 64).tolist() == []
    tcp[0] = torch.eye(4)
    assert video_filter.select(tcp, torch.eye(4), 64).tolist() == [0]


def test_coordinated_video_accepts_lateral_fallback_for_both_hands() -> None:
    from embodichain.lab.sim.affordance.grasp._video import _VideoFilter
    from embodichain.lab.sim.atomic_skills import (
        CoordinatedPickment,
        CoordinatedPickmentOptions,
    )

    skill = CoordinatedPickment(
        CoordinatedPickmentOptions(
            approach_direction=torch.tensor([0.0, 0.0, -1.0]),
            left_to_right_arm_direction=torch.tensor([0.0, 1.0, 0.0]),
        )
    )
    skill._bind(SimpleNamespace(env_ids=(0,), device=torch.device("cpu")))
    goal = SimpleNamespace(
        object_initial_pose=torch.eye(4),
        semantics=SimpleNamespace(
            affordance=SimpleNamespace(mesh_vertices=torch.eye(3))
        ),
    )
    hands = ("left_eef", "right_eef")
    queries = _video_queries(skill, goal, hands)
    tcp = torch.eye(4)[None]
    tcp[0, :3, :3] = tcp.new_tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])  # +X
    for hand in hands:
        video_filter = _VideoFilter(
            torch.eye(4), math.radians(10), math.radians(10), [queries[hand]]
        )
        assert video_filter.select(tcp, torch.eye(4), 64).tolist() == [0]


def test_validated_grasps_partition_contact_centers_per_arm_in_the_live_frame() -> None:
    from embodichain.lab.sim.affordance.grasp.cache import _rank_labels
    from embodichain.toolkits.graspkit.pg_grasp import (
        AntipodalGraspPoseGeneratorCfg,
        ParallelJawGraspCollisionCfg,
    )

    tcp = torch.eye(4).repeat(5, 1, 1)
    tcp[:, 0, 3] = torch.tensor([-0.9, -0.1, 0.0, 0.2, 0.8])
    objects = torch.eye(4).repeat(2, 1, 1)
    objects[1, :2, :2] *= -1
    args = (
        tcp,
        torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        objects,
        torch.tensor([0.0, 0.0, 1.0]),
        SimpleNamespace(
            provenance={"grasp_from_tcp": torch.eye(4).tolist()},
            points=torch.zeros(1, 3),
        ),
        AntipodalGraspPoseGeneratorCfg(),
        ParallelJawGraspCollisionCfg(),
    )
    params = dict(axis=torch.tensor([1.0, 0.0, 0.0]), on_support=False)
    assert _rank_labels(*args, **params, positive=True, middle_gap=0.5).tolist() == [
        [4],
        [0],
    ]
    assert _rank_labels(
        *args, **params, positive=torch.tensor([False, True]), middle_gap=0.5
    ).tolist() == [[0], [0]]
    assert _rank_labels(*args, **params, middle_only=True).tolist() == [
        [2, 1, 3],
        [2, 1, 3],
    ]

    # The pivot correction can move a TCP across a HandOver region boundary.
    # Region checks still use the sampled point, clearance uses the actual hand.
    sampled = tcp.clone()
    tcp[:, 0, 3] *= 0.5
    order = _rank_labels(
        *args,
        **params,
        positive=True,
        middle_gap=0.5,
        contact_pose=sampled,
        qualify=lambda placed, ids: placed[:, 0, 3].abs() < 0.5,
    )
    assert order.tolist() == [[4], [0]]


def test_physical_label_adjustments_apply_in_local_tcp_axes_before_validation() -> None:
    from embodichain.lab.sim.affordance.grasp.cache import _adjust_candidates

    pose = torch.eye(4)[None]
    adjustment = dict(mirrored=True, rotate_upright=math.pi / 2, upright_axis=[0, 1, 0])
    adjusted = _adjust_candidates(pose, adjustment)
    torch.testing.assert_close(
        adjusted[0, :3, 0], torch.tensor([-1.0, 0.0, 0.0]), atol=1e-6, rtol=0.0
    )
    torch.testing.assert_close(
        adjusted[0, :3, 2], torch.tensor([0.0, -1.0, 0.0]), atol=1e-6, rtol=0.0
    )
    calibration = torch.eye(4)
    calibration[0, 3] = 0.05
    calibrated = _adjust_candidates(
        pose, adjustment | {"grasp_frame_to_eef": calibration.tolist()}
    )
    torch.testing.assert_close(calibrated, adjusted @ calibration)
    paired = labels._paired_trials({"poses": calibrated}, retract=0.01)
    torch.testing.assert_close(
        paired["poses"][:, :3, 3],
        torch.tensor([[-0.05, 0.01, 0.0]] * 2),
        atol=1e-6,
        rtol=0.0,
    )
    assert torch.equal(pose[0], torch.eye(4))
