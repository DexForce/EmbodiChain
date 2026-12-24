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

"""Grasp metric contracts for fixed attempt budgets and physical retention."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from embodichain.lab.sim.affordance.grasp import grasp_validation
from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.lab.sim.affordance.grasp.grasp_validation import (
    GraspValidator,
    _result,
)
from embodichain.robot_registry import resolve_gripper_defaults


def _trace(length=421):
    row = np.zeros((length, 19))
    row[:, 3:12] = np.eye(3).reshape(9)
    row[:, 12:15] = [0.09, 1, 1]
    return row


def test_grasp_video_tiles_follow_arena_order_and_blank_padding() -> None:
    from embodichain.lab.sim.affordance.grasp._video import _tile_frame

    # Each camera carries its own ID, local row, local column, and opaque alpha.
    colors = torch.empty(64, 128, 128, 4, dtype=torch.uint8)
    colors[..., 0] = torch.arange(1, 65)[:, None, None]
    colors[..., 1] = torch.arange(128)[None, :, None]
    colors[..., 2] = torch.arange(128)
    colors[..., 3] = 255
    active = 10  # One full tile row and two tiles on the following row.
    frame = _tile_frame(colors, active)
    assert frame.shape == (1024, 1024, 3)
    for index in range(active):
        row, column = divmod(index, 8)
        tile = frame[row * 128 : (row + 1) * 128, column * 128 : (column + 1) * 128]
        torch.testing.assert_close(tile, colors[index, ..., :3])
    assert not frame[128:256, 256:].any()
    assert not frame[256:].any()


def test_headless_recording_selects_sdl_driver_for_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.lab.sim.affordance.grasp._video_output import (
        headless_video_environment,
    )

    monkeypatch.setattr(sys, "platform", "linux")
    for key in ("DISPLAY", "WAYLAND_DISPLAY", "SDL_VIDEODRIVER"):
        monkeypatch.delenv(key, raising=False)
    assert headless_video_environment()["SDL_VIDEODRIVER"] == "offscreen"
    assert "SDL_VIDEODRIVER" not in os.environ
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    assert headless_video_environment()["SDL_VIDEODRIVER"] == "dummy"
    monkeypatch.delenv("SDL_VIDEODRIVER")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert "SDL_VIDEODRIVER" not in headless_video_environment()


def test_grasp_video_publishes_repeated_multibyte_names(tmp_path: Path) -> None:
    from embodichain.lab.sim.affordance.grasp._video_output import publish_video

    key = "a" * 32 + "-" + "b" * 32
    stage = tmp_path / "staged.mp4"
    stage.write_bytes(b"first")
    first = publish_video(stage, tmp_path, "eef", "物" * 64, key)
    stage.unlink()
    stage.write_bytes(b"second")
    second = publish_video(stage, tmp_path, "eef", "物" * 64, key)
    assert first.name.startswith("eef_物") and first.name.endswith(f"_{key}.mp4")
    assert second.name.startswith("eef_物") and second.name.endswith(f"_{key}_1.mp4")
    assert first.read_bytes() == b"first" and second.read_bytes() == b"second"


def test_disturbance_precedes_hold_and_loss_is_final():
    row = _trace()
    row[65:, 3:12] = np.diag([-1, -1, 1]).reshape(9)
    kept = _result(row, True, False)
    assert kept["success"] and kept["disturbance"]["rotation_deg"] == 180
    assert kept["hold"]["rotation_deg"] == 0

    # Briefly lose the object in the Y leg, then regain both pad contacts.
    row[95, 13:15] = 0
    lost = _result(row, True, False)
    assert not lost["success"] and lost["failure_stage"] == "disturbance"
    assert lost["disturbance"]["drop_s"] == pytest.approx(0.95)
    assert lost["hold"] is None and not any(lost["retention"].values())
    assert _result(row, True, True)["status"] == "missing"
    partial = _result(row[:-1], True, False)
    assert partial["status"] == "missing"
    assert partial["disturbance"]["drop_s"] == pytest.approx(0.95)

    # Loss after the completed return belongs to the following hold window.
    row = _trace()
    row[120 + 70 :, 13:15] = 0
    lost = _result(row, True, False)
    assert lost["disturbance"]["success"] and lost["failure_stage"] == "hold"
    assert lost["hold"]["drop_s"] == pytest.approx(0.70)
    assert lost["retention"] == {"0.5": True, "1.0": False, "3.0": False}


def test_dexuni_contact_evidence_uses_distance_only_for_unmeasured_rows():
    validator = GraspValidator.__new__(GraspValidator)
    validator._geometry_contacts = True
    validator.target_id = torch.tensor([[1]])
    validator.pad_ids = torch.tensor([[2, 3]])
    validator.support_id = torch.tensor([[4]])
    data = dict(
        user_ids=torch.tensor([[[1, 2], [3, 1], [1, 4]]]),
        is_valid=torch.ones(1, 3, dtype=torch.bool),
        impulse_valid=torch.tensor([[True, False, False]]),
        impulse=torch.tensor([[0.0, 0.0, 0.0]]),
        distance=torch.tensor([[-0.001, 0.0, 0.001]]),
    )
    validator.sensor = SimpleNamespace(
        update=lambda: None,
        get_data=lambda: data,
        get_latest_contact_loss_mask=lambda: torch.tensor([False]),
    )
    fingers, support, lost = validator._contacts()
    assert fingers.tolist() == [[False, True]]
    assert not support.item() and not lost.item()
    data["distance"][0, 1] = float("nan")
    assert validator._contacts()[2].item()


@pytest.mark.parametrize("keeps_tipping", [False, True])
def test_targets_settle_in_the_same_half_second(keeps_tipping: bool) -> None:
    validator = GraspValidator.__new__(GraspValidator)
    elapsed = 0

    def advance(step: int) -> None:
        nonlocal elapsed
        elapsed += step

    def poses(*, to_matrix: bool) -> torch.Tensor:
        result = torch.eye(4).repeat(2, 1, 1)
        # Each arena moves and returns within a different observation window.
        if elapsed == 120:
            result[0, 0, 3] = 0.01
        if elapsed == 170 or (keeps_tipping and elapsed % 50 == 20):
            result[1, 1:3, 1:3] = torch.tensor([[0, -1], [1, 0]])
        return result

    validator.sim = SimpleNamespace(num_envs=2, device="cpu", update=advance)
    validator.obj = SimpleNamespace(get_local_pose=poses)
    if keeps_tipping:
        with pytest.raises(ValueError, match="did not settle"):
            validator._settled_pose()
        assert elapsed == 500
    else:
        torch.testing.assert_close(validator._settled_pose(), torch.eye(4))
        assert 220 <= elapsed <= 250


def test_rotation_shift_composes_in_arena_axes_and_clears_table() -> None:
    validator = GraspValidator.__new__(GraspValidator)
    validator.sim = SimpleNamespace(device="cpu", num_envs=2, update=Mock())
    poses = torch.eye(4).repeat(2, 1, 1)
    # Arena 0 starts at Rz(90°) and arena 1 at Ry(90°).
    poses[0, :3, :3] = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    poses[1, :3, :3] = torch.tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    poses[:, :3, 3] = torch.tensor([[0.3, 0.1, 0.4], [-0.2, 0.2, 0.6]])
    validator.obj = Mock()
    validator.obj.get_local_pose.return_value = poses.clone()
    shape_pose = torch.eye(4)
    shape_pose[:2, 3] = torch.tensor([0.01, -0.03])
    validator.shapes = [
        SimpleNamespace(
            shape_type=SimpleNamespace(name="BOX"),
            local_pose=shape_pose,
            half_extents=torch.tensor([0.02, 0.04, 0.07]),
        )
    ]
    rotation = grasp_validation._rotation_shift_matrix([90, 0, 90])
    validator._place_rotated_target(rotation)
    placed = validator.obj.set_local_pose.call_args.args[0]
    torch.testing.assert_close(placed[:, :2, 3], poses[:, :2, 3])
    # After turns about arena X then Z, local +X and +Y point up, respectively.
    expected_rot = torch.tensor(
        [[[0, 0, 1], [0, -1, 0], [1, 0, 0]], [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(placed[:, :3, :3], expected_rot)
    torch.testing.assert_close(placed[:, 2, 3], torch.tensor([0.01, 0.07]))
    separated = validator.obj.set_local_pose.call_args_list[0].args[0]
    assert (validator._clearance(separated) > 0).all()
    validator.sim.update.assert_called_once()
    linear, angular = validator.obj.set_velocity.call_args.args
    assert not linear.any() and not angular.any()


def test_rotation_shift_requires_three_finite_angles() -> None:
    for invalid in ([0, 90], [0, float("nan"), 0]):
        with pytest.raises(ValueError, match="rotation_shift_deg"):
            grasp_validation._rotation_shift_matrix(invalid)


@pytest.fixture
def trial_validator() -> GraspValidator:
    validator = GraspValidator.__new__(GraspValidator)
    validator._show_trials = False
    validator.enable_disturbance = True
    validator.disturbance_leg_steps = 30
    validator.hold_steps = 300
    validator.close_wait_steps = 20
    validator.initial = validator.root_tcp = validator.root_contact = torch.eye(4)
    validator.axes = [0, 1, 2]
    validator.opened = torch.tensor([0.0, 0.0, 0.0, 0.2])
    validator.closed = torch.tensor([0.0, 0.0, 0.0, 1.0])
    validator.hand, validator.obj, validator.sensor = Mock(), Mock(), Mock()
    validator.cfg = SimpleNamespace(root_link="hand")
    validator.com = torch.zeros(3)
    validator.hand.get_link_pose.return_value = validator.initial[None]
    validator.obj.get_local_pose.return_value = validator.initial[None]
    validator._clearance = lambda pose: torch.ones(1)
    no_contact = torch.zeros(1, dtype=torch.bool)
    validator._contacts = lambda: (
        torch.ones(1, 2, dtype=torch.bool),
        no_contact,
        no_contact,
    )
    validator.sim = Mock(
        num_envs=1,
        device="cpu",
        viewer=None,
        arena_offsets=torch.zeros(1, 3),
        is_viewer_open=False,
    )
    return validator


def test_fixed_mount_offset_places_calibrated_root_at_pregrasp(
    trial_validator: GraspValidator,
) -> None:
    mount_from_root = torch.tensor(
        [
            [0.0, -1.0, 0.0, 0.03],
            [1.0, 0.0, 0.0, -0.01],
            [0.0, 0.0, 1.0, 0.02],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    trial_validator._root_from_mount = torch.linalg.inv(mount_from_root)
    tcp = torch.eye(4)
    tcp[:3, 3] = torch.tensor([0.1, 0.2, 0.3])
    trial_validator.validate(tcp[None].numpy())
    (mount_pose,) = trial_validator.hand.set_local_pose.call_args.args
    expected = tcp.clone()
    expected[2, 3] -= 0.08
    torch.testing.assert_close(mount_pose[0] @ mount_from_root, expected)


@pytest.mark.parametrize(
    ("enabled", "leg_steps", "hold_steps"),
    [(True, 30, 300), (False, 30, 300), (True, 20, 40), (False, 20, 40)],
)
def test_close_wait_then_lift_and_optional_world_xy_round_trips(
    trial_validator: GraspValidator,
    enabled: bool,
    leg_steps: int,
    hold_steps: int,
) -> None:
    validator = trial_validator
    commands = []
    validator.sim.update.side_effect = lambda step, after_substep: after_substep(
        grasp_validation.DT
    )

    validator.enable_disturbance = enabled
    validator.disturbance_leg_steps = leg_steps
    validator.hold_steps = hold_steps
    # The hand is rotated 90° around world Z. Its local stage axes differ from
    # the world X and Y translation directions requested by the protocol.
    pose = np.eye(4)
    pose[:2, :2] = [[0, -1], [1, 0]]
    (trial,) = validator.validate(
        pose[None],
        after_substep=lambda _dt: commands.append(
            validator.hand.set_qpos.call_args.args[0][0]
        ),
    )
    # Each row is the three local stage positions followed by the finger command.
    assert commands[80 - 1].tolist() == pytest.approx([0, 0, 0.08, 0.6])
    np.testing.assert_allclose(
        torch.stack(commands[100 - 1 : 120]), np.tile([0, 0, 0.08, 1], (21, 1))
    )
    assert commands[160 - 1].tolist() == pytest.approx([0, 0, 0.13, 1])
    world_xy = torch.stack(commands).numpy()[:, :2] @ pose[:2, :2].T
    # Lift ends at step 200, before either world-axis round trip.
    if enabled:
        np.testing.assert_allclose(
            world_xy[199 + leg_steps * np.arange(5)],
            [[0, 0], [0.03, 0], [0, 0], [0, 0.03], [0, 0]],
            atol=1e-7,
        )
        assert len(commands) == 200 + 4 * leg_steps + hold_steps
        assert trial["disturbance"]["duration_s"] == pytest.approx(4 * leg_steps * 0.01)
    else:
        np.testing.assert_allclose(world_xy, 0)
        assert len(commands) == 200 + hold_steps and trial["disturbance"] is None
        assert trial["peak_acceleration_m_s2"] is None
    np.testing.assert_allclose(world_xy[-hold_steps:], 0)
    assert trial["hold"]["duration_s"] == pytest.approx(hold_steps * 0.01)
    if hold_steps == 40:
        assert trial["retention"] == {
            "0.4": True,
            "0.5": None,
            "1.0": None,
            "3.0": None,
        }
    validator.sim.open_viewer.assert_not_called()


def test_hinged_offset_applies_once_to_width_trials_only(
    trial_validator: GraspValidator,
) -> None:
    trial = trial_validator
    trial.cfg.control_parts = {"eef": ["pivot"]}
    trial.hand.joint_names = ["stage_0", "stage_1", "stage_2", "pivot"]
    correction = torch.eye(4)[None]
    correction[0, 0, 3] = 0.005
    trial.calibration = SimpleNamespace(
        is_hinged=True,
        solve=lambda widths, ratio: (torch.tensor([[0.2]]), widths, widths > 0),
        tcp_offsets=lambda widths: correction,
    )
    nominal = np.eye(4)[None]
    nominal[0, :2, :2] = [[0, -1], [1, 0]]
    trial.validate(nominal, open_length=[0.025])
    (start,) = trial.hand.set_local_pose.call_args.args
    torch.testing.assert_close(start[0, :3, 3], torch.tensor([0.0, 0.005, -0.08]))
    trial.validate(
        nominal @ correction.numpy(), open_length=[0.025], poses_are_corrected=True
    )
    torch.testing.assert_close(trial.hand.set_local_pose.call_args.args[0], start)
    trial.validate(nominal)
    (fixed,) = trial.hand.set_local_pose.call_args.args
    torch.testing.assert_close(fixed[0, :3, 3], torch.tensor([0.0, 0.0, -0.08]))


def test_width_targets_follow_native_joint_order_and_hold_through_lift(
    trial_validator: GraspValidator,
) -> None:
    from embodichain.compute.geometry.gripper import solve_gripper_opening

    trial = trial_validator
    trial.sim.num_envs = 2
    trial.initial = torch.eye(4).repeat(2, 1, 1)
    trial.cfg.control_parts = {"eef": ["right", "left"]}
    trial.hand.joint_names = ["stage_0", "stage_1", "stage_2", "left", "right"]
    trial.opened = torch.tensor([0.0, 0.0, 0.0, 0.04, -0.04])
    trial.hand.get_link_pose.return_value = trial.initial
    trial.obj.get_local_pose.return_value = trial.initial
    trial._clearance = lambda pose: torch.ones(2)
    trial._contacts = lambda: (
        torch.ones(2, 2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.bool),
    )
    trial.calibration = SimpleNamespace(
        is_hinged=False,
        solve=lambda widths, ratio: solve_gripper_opening(
            torch.tensor([0.08, 0.0]),
            torch.tensor([[-0.04, 0.04], [0.0, 0.0]]),
            widths,
            ratio,
        ),
    )
    poses = trial.initial.numpy()
    with pytest.raises(ValueError, match="open_length"):
        trial.validate(poses, open_length=[0.05, 0.09])
    trial.hand.set_qpos.assert_not_called()
    trial.validate(poses, open_length=[0.05, 0.03])
    # Each command subtracts 8 mm from the total width before dividing by two.
    commands = torch.stack(
        [call.args[0] for call in trial.hand.set_qpos.call_args_list[2:]]
    )
    held = commands[99:, :, 3:]
    expected = torch.tensor([[0.021, -0.021], [0.011, -0.011]])
    torch.testing.assert_close(held, expected.expand_as(held))
    torch.testing.assert_close(commands[:, 0, :3], commands[:, 1, :3])
    torch.testing.assert_close(commands[-1, :, 2], torch.full((2,), 0.18))


@pytest.fixture
def dexterous_trial(
    tmp_path: Path, trial_validator: GraspValidator
) -> tuple[GraspValidator, dict]:
    """Permute input, simulator and URDF joint orders independently."""
    source = tmp_path / "hand.urdf"
    source.write_text("""<robot name="hand">
        <link name="palm"/><link name="thumb"/><link name="prox"/><link name="tip"/>
        <joint name="thumb_joint" type="revolute">
            <parent link="palm"/><child link="thumb"/><limit lower="0" upper="1"/>
        </joint>
        <joint name="finger_joint" type="revolute">
            <parent link="palm"/><child link="prox"/><limit lower="0" upper="1"/>
        </joint>
        <joint name="follower" type="revolute">
            <parent link="prox"/><child link="tip"/><limit lower="0" upper="1.5"/>
            <mimic joint="finger_joint" multiplier="2" offset="0.1"/>
        </joint></robot>""")
    v = trial_validator
    v.root_tcp = torch.eye(4)
    v.root_tcp[0, 3] = 0.02
    v._dex = grasp_validation._DexterousHand(
        source,
        "palm",
        ("thumb_joint", "finger_joint"),
        v.root_tcp,
        np.eye(4),
        (("thumb",), ("prox", "tip")),
        3.0,
        0.06,
        0.4,
        0.8,
    )
    v.hand.joint_names = [
        "stage_0",
        "stage_1",
        "stage_2",
        "follower",
        "thumb_joint",
        "finger_joint",
    ]
    # Two real trials and a padded arena. Simulate the same planned TCP with
    # distinct measured hand configurations and a moving object.
    v.sim.num_envs = 3
    v.initial = torch.eye(4).repeat(3, 1, 1)
    palm = v.initial.clone()
    palm[:, 0, 3] = 0.01
    obj = v.initial.clone()
    obj[:, 0, 3] = 0.025
    v.hand.get_link_pose.return_value = palm
    v.obj.get_local_pose.return_value = obj
    v._clearance = lambda _: torch.full((3,), 0.09)
    v.hand.get_qpos.return_value = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.7, 0.25, 0.30],
            [0.0, 0.0, 0.0, 0.9, 0.35, 0.40],
            [0.0, 0.0, 0.0, 0.9, 0.35, 0.40],
        ]
    )

    v._geometry_contacts = False
    v.target_id = torch.full((3, 1), 1)
    v.support_id = torch.full((3, 1), 2)
    v.pad_ids = torch.tensor([[3, 4, 5, 6]]).expand(3, -1)
    # Target pairs for thumb, prox, tip, palm and support. Leave a stale
    # hand/support pair in the final slot until marked valid by a test.
    data = dict(
        user_ids=torch.tensor(
            [[[3, 1], [1, 4], [1, 5], [6, 1], [1, 2], [6, 2]]]
        ).repeat(3, 1, 1),
        is_valid=torch.zeros(3, 6, dtype=torch.bool),
        impulse_valid=torch.ones(3, 6, dtype=torch.bool),
        impulse=torch.ones(3, 6),
        distance=torch.zeros(3, 6),
    )

    def contacts() -> None:
        step = v.sim.update.call_count
        # Transfer contact from the tip to the proximal link after lift.
        touching = step > 60
        data["is_valid"][:, :4] = torch.tensor(
            [
                [touching, step > 200, touching and step <= 200, False],
                [True, False, step <= 320, True],
                [False, False, False, False],
            ]
        )
        data["is_valid"][:, 4] = step <= 120

    v.sensor.update.side_effect = contacts
    v.sensor.get_data.return_value = data
    v.sensor.get_latest_contact_loss_mask.return_value = torch.zeros(
        3, dtype=torch.bool
    )
    inputs = dict(
        object_from_tcp=v.initial[:2],
        joint_names=["finger_joint", "thumb_joint"],
        pregrasp_qpos=[[0.1, 0.2], [0.2, 0.1]],
        contact_qpos=[[0.35, 0.4], [0.45, 0.5]],
        target_qpos=[[0.4, 0.45], [0.5, 0.6]],
    )
    return v, inputs


def test_dexterous_targets_and_state_stay_paired_through_partial_batch(
    dexterous_trial: tuple[GraspValidator, dict],
) -> None:
    v, inputs = dexterous_trial
    # The finger itself can reach 0.8, but its coupled follower cannot.
    with pytest.raises(ValueError, match="finger_joint"):
        v.validate_joint_targets(**dict(inputs, target_qpos=[[0.8, 0.45], [0.5, 0.6]]))
    v.hand.set_state.assert_not_called()
    first, second = v.validate_joint_targets(**inputs, record_trajectory=True)
    reset = v.hand.set_state.call_args.kwargs["qpos"]
    torch.testing.assert_close(
        reset[:2, 3:], torch.tensor([[0.3, 0.2, 0.1], [0.5, 0.1, 0.2]])
    )
    # Followers must be reset but never receive a drive command.
    # The 60-step approach is followed by 32 steps to contact, then preload.
    closure = v.hand.set_qpos.call_args_list[60 + 32 - 1]
    assert closure.kwargs["joint_ids"] == [0, 1, 2, 5, 4]
    torch.testing.assert_close(
        closure.args[0][:2, 3:], torch.tensor(inputs["contact_qpos"])
    )
    torch.testing.assert_close(
        v.hand.set_qpos.call_args.args[0][:2, 3:], torch.tensor(inputs["target_qpos"])
    )
    assert first["success"] and not first["approach_contact"]
    assert not first["hand_support_contact"] and first["hand_support_stage"] is None
    assert second["approach_contact"] and second["failure_stage"] == "hold"
    hold = first["measured"]["hold"]
    np.testing.assert_allclose(hold["measured_qpos"], [0.30, 0.25])
    np.testing.assert_allclose(hold["measured_qpos_full"], [0.25, 0.30, 0.7])
    assert hold["object_from_tcp"][0][3] == pytest.approx(0.005)
    assert second["measured"]["hold"]["palm_contact"]
    assert second["measured"]["hold"]["group_contacts"] == [True, False]
    assert first["trajectory"]["phase"][199] == "lift"
    assert first["trajectory"]["measured_qpos"][-1] == hold["measured_qpos"]


@pytest.mark.parametrize("geometry", [False, True])
def test_dexterous_transient_hand_support_disqualifies_an_airborne_grasp(
    dexterous_trial: tuple[GraspValidator, dict], geometry: bool
) -> None:
    v, inputs = dexterous_trial
    v._geometry_contacts = geometry
    data = v.sensor.get_data.return_value
    if geometry:
        data["impulse_valid"][:, -1] = False
        data["impulse"][:, -1] = 0.0
    # A palm hits the table during approach. In the other row a finger touches
    # only at the close endpoint, with the opposite contact actor order.
    data["user_ids"][1, -1] = torch.tensor([2, 5])

    def read_contacts() -> dict[str, torch.Tensor]:
        step = v.sim.update.call_count
        data["is_valid"][0, -1] = step == 11
        data["is_valid"][1, -1] = step == 120
        return data

    v.sensor.get_data.side_effect = read_contacts
    first, second = v.validate_joint_targets(**inputs, record_trajectory=geometry)
    assert first["lift_success"] and first["hold"]["success"]
    assert not first["success"] and first["failure_stage"] == "hand_support"
    assert first["hand_support_contact"] and first["hand_support_stage"] == "approach"
    assert not first["approach_contact"]
    assert not first["measured"]["close"]["hand_support_contact"]
    assert second["hand_support_stage"] == "close"
    assert second["measured"]["close"]["hand_support_contact"]
    if geometry:
        assert np.flatnonzero(first["trajectory"]["hand_support_contact"]).tolist() == [
            10
        ]


def test_dexterous_missing_observation_between_endpoints_disqualifies_only_its_row(
    dexterous_trial: tuple[GraspValidator, dict],
) -> None:
    v, inputs = dexterous_trial
    v.sensor.get_latest_contact_loss_mask.side_effect = lambda: torch.tensor(
        [v.sim.update.call_count == 10, False, False]
    )
    missing, complete = v.validate_joint_targets(**inputs)
    assert missing["status"] == "missing" and not missing["success"]
    assert complete["status"] == "ok" and "trajectory" not in complete
    assert complete["measured"]["hold"]["group_contacts"] == [True, False]


@pytest.mark.parametrize("missing_stage", [None, "close", "lift", "shake_end", "hold"])
def test_contact_at_close_is_independent_of_lift_and_later_evidence(
    trial_validator: GraspValidator, missing_stage: str | None
) -> None:
    validator = trial_validator
    # The fixture has a 20-step dwell after the 60 approach and 40 closing steps.
    close_step = 120
    lift_end = close_step + 80
    shake_end = lift_end + 120
    missing_step = {
        "close": close_step,
        "lift": lift_end,
        "shake_end": shake_end,
        "hold": shake_end + 1,
    }

    def contacts() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        step = validator.sim.update.call_count
        on_table = step == close_step
        return (
            torch.tensor([[not on_table, True]]),
            torch.tensor([on_table]),
            torch.tensor([step == missing_step.get(missing_stage)]),
        )

    validator._contacts = contacts
    (trial,) = validator.validate(np.eye(4)[None])
    assert trial["close_left_contact"] is (None if missing_stage == "close" else False)
    assert trial["close_right_contact"] is (None if missing_stage == "close" else True)
    assert trial["lift_success"] is (None if missing_stage == "lift" else True)
    if missing_stage in ("lift", "shake_end", "hold"):
        assert trial["status"] == "missing"
        assert trial.get("hold") is None
    else:
        assert trial["status"] == "ok" and trial["success"]
    if missing_stage in ("lift", "shake_end"):
        assert trial.get("disturbance") is None
    else:
        assert trial["disturbance"]["success"] and trial["disturbance"]["censored"]


def test_window_opens_at_first_pregrasp_and_is_reused(
    trial_validator: GraspValidator, monkeypatch: pytest.MonkeyPatch
) -> None:
    validator = trial_validator
    validator._show_trials = True
    viewer = Mock()

    def open_viewer() -> bool:
        # The first visible frame has the hand open, 8 cm before the candidate.
        (hand_pose,) = validator.hand.set_local_pose.call_args.args
        torch.testing.assert_close(hand_pose[0, :3, 3], torch.tensor([0, 0, -0.08]))
        (joints,) = validator.hand.set_qpos.call_args.args
        torch.testing.assert_close(joints[0], validator.opened)
        (object_pose,) = validator.obj.set_local_pose.call_args.args
        torch.testing.assert_close(object_pose[0], validator.initial)
        validator.sim.viewer = viewer
        validator.sim.is_viewer_open = True
        return True

    validator.sim.open_viewer.side_effect = open_viewer
    monkeypatch.setattr(grasp_validation.time, "sleep", lambda seconds: None)
    for _ in range(2):
        validator.validate(np.eye(4)[None])
    validator.sim.open_viewer.assert_called_once()
    viewer.set_look_at.assert_called_once()


@pytest.mark.parametrize(
    ("options", "renderer"), [({}, "no-render"), ({"headless": False}, "fast-rt")]
)
def test_validator_starts_without_a_window_and_selects_the_requested_renderer(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, bool], renderer: str
) -> None:
    manager = Mock(side_effect=RuntimeError("stop before native startup"))
    monkeypatch.setattr(grasp_validation, "SimulationManager", manager)
    with pytest.raises(RuntimeError, match="stop before native startup"):
        GraspValidator(RigidObjectCfg(uid="target"), "FrankaPandaHand", **options)
    (cfg,) = manager.call_args.args
    assert cfg.headless
    assert cfg.render_cfg.renderer == renderer


@pytest.mark.parametrize(
    ("field", "targets", "message"),
    [
        ("open_qpos", (0.01, 0.02), "mimic"),
        ("close_qpos", (0.04, 0.03), "mimic"),
        ("close_qpos", (0.041, 0.041), "limits"),
    ],
)
def test_dh_qpos_respects_mimic_and_travel(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    targets: tuple[float, float],
    message: str,
) -> None:
    hand = "DHPGI14080"
    names = resolve_gripper_defaults(hand)["control_parts"]["eef"]
    monkeypatch.setattr(grasp_validation, "SimulationManager", Mock())
    with pytest.raises(ValueError, match=message):
        GraspValidator(
            RigidObjectCfg(uid="target"), hand, **{field: dict(zip(names, targets))}
        )


@pytest.mark.parametrize("scheme", ["relative", "package", "file"])
def test_stage_preserves_relative_meshes_native_limits_and_rounded_pika_opening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheme: str
) -> None:
    import xml.etree.ElementTree as ET
    from embodichain.data import get_data_path
    from embodichain.robot_registry import resolve_robot_cfg

    hand = resolve_robot_cfg("PikaGripper")
    source = Path(get_data_path(resolve_gripper_defaults("PikaGripper")["fpath"]))
    monkeypatch.chdir(tmp_path)
    Path("assets").symlink_to(source.parent, target_is_directory=True)
    derived = Path("derived/hand.urdf")
    derived.parent.mkdir()
    xml = ET.parse(source)
    expected = []
    for mesh in xml.iter("mesh"):
        filename = mesh.attrib["filename"]
        asset = (source.parent / filename).resolve(strict=True)
        expected.append(asset)
        mesh.set(
            "filename",
            {
                "relative": f"../assets/{filename}",
                "package": f"package://assets/{filename}",
                "file": asset.as_uri(),
            }[scheme],
        )
    xml.write(derived)
    stage = tmp_path / "stage"
    stage.mkdir()
    hand.fpath = str(derived)
    joints = [
        j.get("name")
        for j in ET.parse(source).findall("joint")
        if j.get("type") != "fixed"
    ]
    lower = float(np.float32(0.025))
    hand.qpos_limits = np.array([[lower, 0.05], [-0.001, 0.05]])
    hand.joint_drive_props.stiffness = {"eef": 1000.0}
    rounded = {name: float(np.float32(0.05)) for name in joints}
    closed = dict.fromkeys(joints, 0.025)
    grasp_validation._stage(
        hand, stage, "default", close_qpos=closed, open_qpos=rounded
    )
    staged = ET.parse(hand.fpath)
    assert staged.find("joint[@name='stage_mount']/child").get("link") == hand.root_link
    meshes = staged.findall(".//mesh")
    # Native importers normalize parent components before opening a mesh.
    assert (
        meshes
        and [
            Path(os.path.normpath(stage / mesh.attrib["filename"])).resolve(strict=True)
            for mesh in meshes
        ]
        == expected
    )
    assert hand.qpos_limits == dict(zip(joints, [[lower, 0.05], [-0.001, 0.05]]))
    assert hand.joint_commands["open"] == dict.fromkeys(joints, 0.05)
    assert hand.joint_commands["grasp"] == closed
    assert all(hand.joint_drive_props.stiffness[name] == 1000.0 for name in joints)


def test_native_physx_capsule_preserves_long_axis_and_offset() -> None:
    from dexsim.engine import CapsuleGeometry
    from embodichain.lab.sim.objects.backends.collision import (
        collision_shapes_from_entity,
    )

    capsule = CapsuleGeometry()
    local = np.eye(4, dtype=np.float32)
    local[:3, 3] = [0.05, 0.04, 0.01]
    capsule.local_pose = local
    capsule.radius, capsule.half_height = 0.01, 0.05
    body = Mock()
    body.get_shape_count.return_value = 1
    body.get_shape_geometry.return_value = capsule
    validator = GraspValidator.__new__(GraspValidator)
    validator.shapes = collision_shapes_from_entity(
        SimpleNamespace(get_physical_body=lambda: body), object_uid="target"
    )
    axes = validator.shapes[0].local_pose
    torch.testing.assert_close(axes[:3, 2], torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(axes[:3, 3], torch.from_numpy(local[:3, 3]))
    torch.testing.assert_close(validator._clearance(torch.eye(4)[None]), torch.zeros(1))


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_capsule_clearance_uses_authored_usd_axis(tmp_path: Path, axis: str) -> None:
    from dexsim.spawn import objects_from_usd
    from pxr import Usd, UsdGeom, UsdPhysics
    from embodichain.lab.sim.objects.backends.collision import (
        collision_shapes_from_entity,
    )

    path = tmp_path / "compound.usda"
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    body = UsdGeom.Xform.Define(stage, "/Body")
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    capsule = UsdGeom.Capsule.Define(stage, "/Body/Capsule")
    capsule.CreateAxisAttr(axis)
    capsule.CreateRadiusAttr(0.01)
    capsule.CreateHeightAttr(0.1)
    UsdPhysics.CollisionAPI.Apply(capsule.GetPrim())
    cylinder = UsdGeom.Cylinder.Define(stage, "/Body/Cylinder")
    cylinder.CreateRadiusAttr(0.001)
    cylinder.CreateHeightAttr(0.002)
    UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
    stage.GetRootLayer().Save()
    (descriptor,) = objects_from_usd("test", str(path))
    validator = GraspValidator.__new__(GraspValidator)
    validator.shapes = collision_shapes_from_entity(
        SimpleNamespace(object_desc=descriptor), object_uid="target"
    )
    assert len(validator.shapes) == 2
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[:, 2, 3] = 0.06 if axis == "Z" else 0.01
    poses[1, 2, 3] += 0.021
    torch.testing.assert_close(validator._clearance(poses), torch.tensor([0.0, 0.021]))


@pytest.mark.gpu
@pytest.mark.subprocess_sim
@pytest.mark.parametrize("physics", ["default", "newton"])
def test_missed_and_centered_grasps_in_independent_arenas(physics: str) -> None:
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), physics],
        check=True,
        timeout=180,
    )


def _check_native_trials(physics: str) -> None:
    target = RigidObjectCfg.from_dict(
        {
            "uid": "block",
            "shape": {"shape_type": "Cube", "size": [0.065, 0.065, 0.12]},
            "init_pos": [0.0, 0.0, 0.061],
            "attrs": {
                "mass_props": {"mass": 0.015},
                "material_props": {"static_friction": 0.99, "dynamic_friction": 0.97},
            },
        }
    )
    poses = np.tile(np.diag([1.0, -1.0, -1.0, 1.0]), (3, 1, 1))
    poses[:, 0, 3] = [0.15, -0.15, 0.0]
    poses[:, 2, 3] = 0.035
    validator = GraspValidator(target, "FrankaPandaHand", num_envs=3, physics=physics)
    try:
        placements = validator.initial.repeat(3, 1, 1)
        settled, centers = validator.drop_objects(
            np.eye(3)[None], 0.02, return_support_centers=True
        )
        assert settled.shape == (1, 4, 4)
        contact = settled[0, :3, :3] @ centers[0] + settled[0, :3, 3]
        assert abs(contact[2].item()) < 0.01
        assert abs(centers[0, 2].item() + 0.06) < 0.01
        placements[:, 1, 3] += torch.tensor(
            [-0.06, 0.03, 0.06], device=placements.device
        )
        validator.restore_placement(placements)
        torch.testing.assert_close(validator.initial, placements)
        # The missed rows close freely at two different target widths while
        # the centered hand is physically blocked by the 65 mm cube.
        first, second, centered = validator.validate(
            poses, open_length=[0.030, 0.050, 0.065]
        )
        fingers = [
            validator.hand.joint_names.index(name)
            for name in validator.calibration.joint_names
        ]
        measured = validator.hand.get_qpos()[:, fingers]
        torch.testing.assert_close(
            measured[1] - measured[0],
            torch.full_like(measured[0], 0.010),
            atol=0.0005,
            rtol=0,
        )
        assert (measured[2] > measured[1]).all()
        assert first["failure_stage"] == second["failure_stage"] == "lift"
        assert first["lift_success"] is second["lift_success"] is False
        assert not first["success"] and not second["success"]
        assert centered["disturbance"]["entered"]
        assert centered["disturbance"]["duration_s"] == pytest.approx(1.2)
        if physics == "default":
            assert centered["success"]
    finally:
        validator.close()


if __name__ == "__main__":
    _check_native_trials(sys.argv[1])
