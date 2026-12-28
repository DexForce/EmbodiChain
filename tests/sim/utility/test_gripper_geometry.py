# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Registered hand geometry, physical calibration and runtime-TCP behavior."""

from __future__ import annotations

from types import SimpleNamespace

_GRIPPER_IDS = {
    "franka_panda_hand": "FrankaPandaHand",
    "dh_pgi_140_80": "DHPGI14080",
    "cobotmagic_v100_gripper": "CobotMagicV100Gripper",
    "pika_gripper": "PikaGripper",
    "tianji_marvin_gripper": "TianjiMarvinGripper",
    "robotiq_2f85": "RobotiqArg2F85",
    "robotiq_arg2f_140": "RobotiqArg2F140",
}

from embodichain.robot_registry import resolve_gripper_defaults
from embodichain.lab.sim.utility.gripper_geometry import (
    GripperOpeningCalibration,
    build_gripper_collision_geometry,
    build_gripper_closing_geometry,
    calibrate_gripper_opening,
)
from embodichain.compute.geometry.gripper import closing_ground_clearance

import numpy as np
import pytest
import torch


class _TwoPadHand:
    """Two boxes on a rotary linkage with signed mimic and an unrelated stage."""

    device = torch.device("cpu")
    body_data = SimpleNamespace(is_newton_backend=False)
    joint_names = ["follower", "stage_0", "master"]
    mimic_ids, mimic_parents = [0], [2]
    mimic_multipliers, mimic_offsets = [-1.0], [0.1]
    contact = torch.tensor(
        [[0.0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0.15], [0, 0, 0, 1]]
    )

    def __init__(self, *, travel=0.8):
        self.travel = travel
        self.cfg = SimpleNamespace(
            control_parts={"eef": ["master", "follower"]},
            joint_commands={
                "open": {"master": 0.0, "follower": 0.1},
                "grasp": {"master": 0.1, "follower": 0.0},
            },
            pad_links=["positive", "negative"],
            root_link="base",
            root_from_contact_frame=self.contact.tolist(),
        )

    def get_qpos_limits(self, env_ids):
        return torch.tensor([[[0.1 - self.travel, 0.1], [-1, 1], [0, 1.5]]])

    def get_link_collision_shapes(self, link, env_id):
        def box(x, z):
            pose = torch.eye(4)
            pose[0, 3], pose[2, 3] = x, z
            return SimpleNamespace(
                local_pose=pose,
                half_extents=torch.tensor([0.005, 0.01, 0.01]),
                vertices=None,
                triangles=None,
            )

        # A single fixed ray misses the distal pad at full aperture. At the
        # proximal block the two X projections actually overlap.
        return [box(0, -0.011), box(-0.05 if link == "positive" else 0.05, -0.06)]

    def compute_fk(self, states, link_names, qpos_joint_names):
        # Positive and negative contact planes translate along an arc, with
        # the pad frames themselves remaining parallel. Distances are in metres.
        right = states[:, qpos_joint_names.index("master")]
        left = 0.1 - states[:, qpos_joint_names.index("follower")]
        poses = torch.eye(4).repeat(len(states), 3, 1, 1)
        poses[:, 1, 0, 3] = 0.045 - 0.06 * right.sin()
        poses[:, 2, 0, 3] = -0.045 + 0.06 * left.sin()
        poses[:, 1:, 2, 3] = 0.06 * (1 - right[:, None].cos())
        poses[:, 1:] = self.contact @ poses[:, 1:]
        return poses

    def get_link_pose(self, link, to_matrix):
        # Contact blocks the motion at 0.2 radians.
        poses = self.compute_fk(torch.tensor([[-0.1, 0, 0.2]]), None, self.joint_names)
        return poses[:, ["base", "positive", "negative"].index(link)]


def test_cooked_pad_gap_drives_nonlinear_mimic_stroke_and_measures_blocked_hand():
    hand = _TwoPadHand()
    calibration = calibrate_gripper_opening(hand, hand.cfg)
    assert calibration.joint_names == ("master", "follower")
    assert calibration.gaps[0].item() == pytest.approx(0.08, abs=1e-7)
    widths = torch.tensor([0.05, 0.02, 0.005])
    positions, target, valid = calibration.solve(widths)
    assert valid.all()
    # Two 60 mm lever arms and an 80 mm unloaded opening, 8 mm total preload.
    expected = torch.tensor([0.042, 0.012, 0.0])
    torch.testing.assert_close(target, expected)
    master = torch.asin((0.08 - expected) / 0.12)
    torch.testing.assert_close(
        positions, torch.stack((master, 0.1 - master), 1), atol=1e-5, rtol=0
    )
    measured, points = calibration.measure(hand, positions)
    torch.testing.assert_close(measured, target, atol=1e-6, rtol=0)
    torch.testing.assert_close(points[:, 1, 1:], points[:, 0, 1:])
    actual, _ = calibration.measure(hand)
    assert actual.item() == pytest.approx(0.08 - 0.12 * np.sin(0.2), abs=1e-7)


def _pivot_hand(gain=1.0):
    # One fixed pad on the hand root and a jaw rotating about +Y 80 mm
    # behind the contact plane. The TCP itself is 30 mm off the centerline.
    hand = _TwoPadHand()
    hand.joint_names = ["pivot"]
    hand.mimic_ids = hand.mimic_parents = []
    hand.mimic_multipliers = hand.mimic_offsets = []
    limits = [[0.0, 0.5 / gain]]
    if gain != 1.0:
        # The master is commanded, but only its implicit follower turns the pad.
        hand.joint_names.append("follower")
        hand.mimic_ids, hand.mimic_parents = [1], [0]
        hand.mimic_multipliers, hand.mimic_offsets = [gain], [0.0]
        limits.append([0.0, 0.5])
    hand.get_qpos_limits = lambda env_ids: torch.tensor([limits])
    tcp = torch.eye(4)
    tcp[0, 3] = 0.03
    hand.cfg = SimpleNamespace(
        root_link="base",
        pad_links=["moving", "base"],
        root_from_contact_frame=torch.eye(4).tolist(),
        default_root_from_tcp=tcp,
        control_parts={"eef": ["pivot"]},
        joint_commands={"open": {"pivot": 0.5 / gain}, "grasp": {"pivot": 0.0}},
    )

    def shapes(link, env_id):
        shape = _TwoPadHand.get_link_collision_shapes(hand, link, env_id)[0]
        shape.local_pose[0, 3] = 0.005 if link == "moving" else -0.005
        shape.local_pose[2, 3] = 0
        return [shape]

    def fk(states, link_names, qpos_joint_names):
        angle = states[:, -1]
        poses = torch.eye(4).repeat(len(angle), 3, 1, 1)
        moving = poses[:, link_names.index("moving")]
        moving[:, 0, 0] = moving[:, 2, 2] = angle.cos()
        moving[:, 0, 2] = angle.sin()
        moving[:, 2, 0] = -angle.sin()
        moving[:, 0, 3] = 0.08 * angle.sin()
        moving[:, 2, 3] = 0.08 * (angle.cos() - 1)
        return poses

    hand.get_link_collision_shapes = shapes
    hand.compute_fk = fk
    return hand


@pytest.mark.parametrize("gain", [1.0, 2.0])
def test_single_pivot_bisects_unloaded_angle_at_displaced_tcp(gain):
    hand = _pivot_hand(gain)
    tcp = hand.cfg.default_root_from_tcp
    cal = calibrate_gripper_opening(hand, hand.cfg)
    widths = torch.tensor([0.012, 0.025])
    contact, _, valid = cal.solve(widths, 0.0)
    assert cal.is_hinged and valid.all()
    assert (cal.solve(widths)[0] < contact).all()
    gaps, points = cal.measure(hand, contact)
    torch.testing.assert_close(gaps, widths, atol=1e-6, rtol=0)
    offset = cal.contact_offsets(widths)
    angle = torch.atan2(offset[:, 0, 2], offset[:, 0, 0])
    torch.testing.assert_close(angle, -gain * contact[:, 0] / 2)
    # The two planar faces intersect at the hinge. In bisector coordinates
    # each half-gap is the distance to that pivot times tan(half-angle).
    rotated = points @ offset[:, :3, :3].transpose(-1, -2)
    depth = rotated[:, 0, 2] + 0.08 * angle.cos()
    torch.testing.assert_close(widths, -2 * depth * angle.tan(), atol=1e-6, rtol=0)
    # The pad ends at local Z = -10 mm. Its inner face must just clear
    # the 12 mm cube at the cube's proximal face and the 25 mm cube at
    # the pad's proximal edge, even while the moving jaw is open.
    pad_end_z = offset[:, 2, 3] - 0.01 * angle.cos()
    closest_z = torch.maximum(pad_end_z, -widths / 2)
    inner_x = offset[:, 0, 3] + (closest_z - offset[:, 2, 3]) * angle.tan()
    torch.testing.assert_close(inner_x, -widths / 2, atol=1e-6, rtol=0)
    torch.testing.assert_close(tcp @ cal.tcp_offsets(widths), offset @ tcp)
    torch.testing.assert_close(cal.tcp_offsets(torch.tensor([0.2]))[0], torch.eye(4))


def test_narrow_pivot_pad_keeps_surface_tracking():
    hand = _pivot_hand()
    shapes = hand.get_link_collision_shapes

    def narrow(link, env_id):
        (pad,) = shapes(link, env_id)
        pad.half_extents[1] = 0.0015  # Too narrow for the 4 mm flat contact patch.
        if link == "base":
            pad.local_pose[0, 3] -= 0.015  # Offset the fixed pad from the pivot.
        return [pad]

    hand.get_link_collision_shapes = narrow
    cal = calibrate_gripper_opening(hand, hand.cfg)
    q = torch.tensor([[0.4], [0.2]])
    gaps, points = cal.measure(hand, q)
    # Surface tracking keeps the segment parallel to the rotating opening axis.
    half = q[:, 0] / 2
    axis = torch.stack((half.cos(), torch.zeros_like(half), -half.sin()), dim=1)
    torch.testing.assert_close(points[:, 1] - points[:, 0], gaps[:, None] * axis)


def test_pivot_tracks_fixed_pad_points_past_protruding_housing(tmp_path):
    from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg

    hand = _pivot_hand()
    # Like the AlohaMini right jaw, the pivot is off the contact centerline.
    # A 1 mm lip covers part of the moving pad at wide openings.
    hand.cfg.root_from_contact_frame[0][3] = -0.0175
    shapes = hand.get_link_collision_shapes

    def with_housing(link, env_id):
        (pad,) = shapes(link, env_id)
        pad.half_extents[2] = 0.032
        if link == "base":
            pad.local_pose[0, 3] = -0.035
            return [pad]
        pad.local_pose[0, 3] = 0
        (lip,) = shapes(link, env_id)
        lip.local_pose[0, 3] = -0.001
        lip.local_pose[2, 3] = -0.013
        return [lip, pad]

    hand.get_link_collision_shapes = with_housing
    source = tmp_path / "hand.urdf"
    source.write_text('<robot name="hand"/>')
    cfg = ParallelJawGripperCfg(uid="hand", fpath=str(source), **vars(hand.cfg))
    cal = calibrate_gripper_opening(hand, cfg, cache_dir=tmp_path)
    # The two neutral inner points are -30 and -5 mm in the base frame.
    # Projection adds the hinge chord to their foreshortened separation.
    q = cal.qpos[:, 0]
    expected = 0.025 * (q / 2).cos() + 0.16 * (q / 2).sin()
    torch.testing.assert_close(cal.gaps, expected, atol=2e-7, rtol=0)
    cached = calibrate_gripper_opening(hand, cfg, cache_dir=tmp_path)
    gaps, points = cached.measure(hand, cal.qpos)
    torch.testing.assert_close(gaps, expected, atol=2e-7, rtol=0)
    poses = cal.pad_poses(hand, cal.qpos)[:, [1, 0]]
    local = poses[..., :3, :3].mT @ (points - poses[..., :3, 3]).unsqueeze(-1)
    anchors = torch.tensor([[-0.03, 0, 0], [-0.005, 0, 0]])
    torch.testing.assert_close(
        local.squeeze(-1), anchors.expand_as(points), atol=2e-7, rtol=0
    )


def test_opening_fingerprint_survives_reordered_convex_pieces():
    hand = _TwoPadHand()
    before = calibrate_gripper_opening(hand, hand.cfg)
    shapes = hand.get_link_collision_shapes
    hand.get_link_collision_shapes = lambda link, env_id: shapes(link, env_id)[::-1]
    after = calibrate_gripper_opening(hand, hand.cfg)
    assert before.fingerprint == after.fingerprint
    hand.travel = 0.5
    assert before.fingerprint != calibrate_gripper_opening(hand, hand.cfg).fingerprint


@pytest.mark.gpu
@pytest.mark.subprocess_sim
def test_cold_calibration_leaves_process_renderer_available(tmp_path, monkeypatch):
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.utility import _gripper_setup

    def unexpected(*args, **kwargs):
        pytest.fail("Standalone calibration initialized a World in the caller")

    monkeypatch.setattr(_gripper_setup, "SimulationManager", unexpected)
    renderer = SimulationManager._get_process_renderer()
    calibration = GripperOpeningCalibration.from_gripper(
        "DHPGI14080", physics="newton", cache_dir=tmp_path
    )
    assert SimulationManager._get_process_renderer() == renderer
    assert calibration.solve(torch.tensor([0.05]))[2].item()


@pytest.mark.parametrize("implicit_follower", [False, True])
def test_calibration_cache_survives_hand_teardown_and_tracks_collision_assets(
    tmp_path, monkeypatch, implicit_follower
):
    from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg
    from embodichain.lab.sim.utility import _gripper_cache, _gripper_setup

    source = tmp_path / "hand.urdf"
    source.write_text(
        '<robot name="hand"><link name="base"/>'
        '<link name="positive"><collision><geometry><mesh filename="pad.obj"/>'
        '</geometry></collision></link><link name="negative"/>'
        '<joint name="master" type="revolute"><parent link="base"/>'
        '<child link="positive"/><limit lower="0" upper="1.5"/></joint>'
        '<joint name="follower" type="revolute"><parent link="base"/>'
        '<child link="negative"/><limit lower="-0.7" upper="0.1"/>'
        '<mimic joint="master" multiplier="-1" offset="0.1"/></joint></robot>'
    )
    mesh = tmp_path / "pad.obj"
    mesh.write_text("v 0 0 0")
    cfg = ParallelJawGripperCfg(
        uid="hand", fpath=str(source), **vars(_TwoPadHand().cfg)
    )
    if implicit_follower:
        cfg.control_parts["eef"].remove("follower")
        for command in cfg.joint_commands.values():
            del command["follower"]
    cache = tmp_path / "cache"
    with monkeypatch.context() as setup:
        setup.setattr(
            _gripper_cache,
            "_standalone_record",
            lambda mounted, *_: GripperOpeningCalibration(
                _TwoPadHand(), mounted
            )._record(),
        )
        first = GripperOpeningCalibration.from_gripper(cfg, cache_dir=cache)

    # A different mounting directory and a fresh validator hand share the
    # detached table. A plain width lookup must not initialize physics or FK.
    def unexpected(*args, **kwargs):
        pytest.fail("Repeated calibration of an unchanged hand")

    monkeypatch.setattr(_gripper_cache, "_standalone_record", unexpected)
    second = GripperOpeningCalibration.from_gripper(cfg, cache_dir=cache)
    assert first.fingerprint == second.fingerprint
    with _gripper_setup._mounted_gripper(cfg, physics="default") as mounted:
        live = _TwoPadHand()
        with monkeypatch.context() as setup:
            setup.setattr(live, "compute_fk", unexpected)
            reused = calibrate_gripper_opening(live, mounted, cache_dir=cache)
            q, gap, valid = reused.solve(torch.tensor([0.04]), preload_ratio=0.05)
        assert valid.item()
        assert gap.item() == pytest.approx(0.036)
        torch.testing.assert_close(reused.measure(live, q)[0], gap, atol=1e-6, rtol=0)

        # Changing runtime travel leaves the mounted configuration untouched.
        width = torch.tensor([0.01])
        assert reused.solve(width)[2].item()
        live.travel = 0.5
        limited = calibrate_gripper_opening(live, mounted, cache_dir=cache)
        assert not limited.solve(width)[2].item()
        assert limited.gaps[-1].item() == pytest.approx(
            0.08 - 0.12 * np.sin(0.5), abs=1e-7
        )
        with monkeypatch.context() as setup:
            setup.setattr(live, "compute_fk", unexpected)
            cached = calibrate_gripper_opening(live, mounted, cache_dir=cache)
        assert cached.fingerprint == limited.fingerprint
        live.travel = 0.8
        standalone = GripperOpeningCalibration.from_gripper(cfg, cache_dir=cache)
        assert standalone.solve(width)[2].item()

        # A change in the referenced file is enough even with identical XML.
        mesh.write_text("v 0.001 0 0")
        shapes = live.get_link_collision_shapes

        def thicker(link, env_id):
            pieces = shapes(link, env_id)
            pieces[0].half_extents[0] += 0.001
            return pieces

        live.get_link_collision_shapes = thicker
        updated = calibrate_gripper_opening(live, mounted, cache_dir=cache)
        assert updated.gaps[0].item() == pytest.approx(0.078)
        assert updated.fingerprint != first.fingerprint


def test_gripper_opening_respects_follower_limits_and_rejects_invalid_rows():
    hand = _TwoPadHand(travel=0.5)
    # Only the master is exposed by this binding.
    hand.cfg.control_parts = {"eef": ["master"]}
    for command in hand.cfg.joint_commands.values():
        del command["follower"]
    calibration = calibrate_gripper_opening(hand, hand.cfg)
    widths = torch.tensor([0.025, 0.01, 0.081, 0.0, torch.nan, torch.inf])
    qpos, gaps, valid = calibration.solve(widths)
    assert valid.tolist() == [True, False, False, False, False, False]
    assert gaps[0].item() == pytest.approx(0.08 - 0.12 * np.sin(0.5), abs=1e-7)
    torch.testing.assert_close(qpos[0], torch.tensor([0.5]))
    torch.testing.assert_close(qpos[1:], torch.zeros(5, 1))
    _, unloaded, _ = calibration.solve(widths[:1], preload_ratio=0.0)
    torch.testing.assert_close(unloaded, widths[:1])


def test_gripper_opening_rejects_reversing_motion_and_absent_pad_coverage():
    hand = _TwoPadHand()
    hand.cfg.root_from_contact_frame[2][3] += 0.1
    with pytest.raises(ValueError, match="opposing collision surfaces"):
        calibrate_gripper_opening(hand, hand.cfg)
    hand = _TwoPadHand()
    hand.cfg.joint_commands["open"], hand.cfg.joint_commands["grasp"] = (
        hand.cfg.joint_commands["grasp"],
        hand.cfg.joint_commands["open"],
    )
    with pytest.raises(ValueError, match="decrease"):
        calibrate_gripper_opening(hand, hand.cfg)


def test_robotiq_closing_arc_rejects_floor_interference_missed_by_open_hand():
    defaults = resolve_gripper_defaults("RobotiqArg2F140")
    opened = build_gripper_collision_geometry(defaults)
    hand = build_gripper_closing_geometry(defaults, sample_count=33)
    poses = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0])).repeat(2, 1, 1)
    poses[:, 2, 3] = torch.tensor([0.027, 0.05])
    # Both poses clear the plane when open. The first is the original low,
    # downward tabletop grasp; its closing arc intersects the floor.
    assert bool((0.027 - opened.points[:, 2].max()) > 0)
    clearance = closing_ground_clearance(
        hand.body,
        hand.pads,
        hand.gaps,
        torch.full((2,), 0.05),
        poses,
        ground_height=0.0,
    )
    assert clearance[0] < 0
    assert clearance[1] > 0.002
    # The independent native command curve closes a roughly 128.5 mm opening.
    assert float(hand.gaps[0]) == pytest.approx(0.12853463, abs=1e-6)
    assert abs(float(hand.gaps[-1])) < 0.0002


@pytest.mark.parametrize(
    "model,side,root,opened,parts",
    [
        ("franka_panda_hand", None, "fr3_hand", 0.04, 3),
        ("dh_pgi_140_80", None, "gripper_base_link_1", 0.0, 3),
        ("cobotmagic_v100_gripper", None, "gripper_base", 0.05, 3),
        ("pika_gripper", None, "GRIPPER_ROOT_LINK", 0.05, 3),
        ("tianji_marvin_gripper", "left", "left_hand_base_link", 0.0, 3),
        ("tianji_marvin_gripper", "right", "right_hand_base_link", 0.0, 3),
        ("robotiq_2f85", None, "robotiq_arg2f_base_link", 0.0, 11),
        ("robotiq_arg2f_140", None, "robotiq_arg2f_base_link", 0.0, 11),
    ],
)
def test_registered_real_hand_assets_are_complete_and_open(
    model, side, root, opened, parts
):
    geometry = build_gripper_collision_geometry(
        resolve_gripper_defaults(_GRIPPER_IDS.get(model, model), variant=side)
    )
    provenance = geometry.provenance
    assert provenance["root_link"] == root
    assert len(provenance["parts"]) == parts
    assert len(provenance["files_sha256"]) >= 3
    assert set(provenance["joint_positions"].values()) == {opened}
    assert len(geometry.points) > 100
    assert torch.isfinite(geometry.points).all()
    # Full link meshes (not fitted scalar boxes) retain exact mesh identities.
    assert all(part["surface_point_count"] > 0 for part in provenance["parts"])
    if model == "cobotmagic_v100_gripper":
        assert (
            len(provenance["mesh_paths"]) == 6
        )  # Exact collision and visual archive-path corrections.


def test_runtime_tcp_override_changes_output_without_moving_hand_geometry():
    default = build_gripper_collision_geometry(resolve_gripper_defaults("DHPGI14080"))
    root_from_tcp = np.eye(4)
    root_from_tcp[2, 3] = 0.17
    overridden = build_gripper_collision_geometry(
        resolve_gripper_defaults("DHPGI14080"), root_from_tcp=root_from_tcp
    )
    torch.testing.assert_close(overridden.points, default.points, rtol=0, atol=1e-8)
    candidate = torch.eye(4).repeat(2, 1, 1)
    candidate[1, :3, 3] = torch.tensor([0.3, -0.2, 0.4])
    result = overridden.canonical_to_tcp_poses(candidate)
    torch.testing.assert_close(
        result[:, :3, 3], candidate[:, :3, 3] + torch.tensor([0, 0, 0.02])
    )
    assert not torch.equal(result, default.canonical_to_tcp_poses(candidate))


def test_native_panda_tcp_uses_y_closing_once_and_retains_contact_origin():
    geometry = build_gripper_collision_geometry(
        resolve_gripper_defaults("FrankaPandaHand")
    )
    canonical = torch.eye(4).unsqueeze(0)
    native = geometry.canonical_to_tcp_poses(canonical)
    torch.testing.assert_close(native[0, :3, 1], torch.tensor([1.0, 0, 0]))
    torch.testing.assert_close(native[0, :3, 2], torch.tensor([0.0, 0, 1]))
    torch.testing.assert_close(native[0, :3, 3], torch.zeros(3))


def test_aloha_right_tcp_keeps_open_fingertips_above_table() -> None:
    defaults = resolve_gripper_defaults("AlohaMini")
    hand = build_gripper_collision_geometry(defaults)
    assert defaults["pad_links"] == ["right_Fixed_Jaw", "right_Moving_Jaw"]
    tcp = np.asarray(defaults["default_root_from_tcp"])
    np.testing.assert_allclose(tcp[:3, :3], np.eye(3))
    np.testing.assert_allclose(tcp[:2, 3], [0.0025, 0.0])
    np.testing.assert_allclose(defaults["root_from_contact_frame"], tcp)
    # Top-down at the center of the smallest qualified cube, the open fingers
    # must extend past its center without reaching the support plane.
    tip_depth = float(hand.points[:, 2].max())
    assert 0 < tip_depth < defaults["min_opening_width"] / 2


@pytest.mark.parametrize(
    "model,side",
    [
        ("tianji_marvin_gripper", None),
        ("tianji_marvin_gripper", "other"),
        ("franka_panda_hand", "left"),
        ("custom", None),
    ],
)
def test_geometry_registry_never_guesses_unknown_hand_or_side(model, side):
    with pytest.raises(ValueError):
        build_gripper_collision_geometry(
            resolve_gripper_defaults(_GRIPPER_IDS.get(model, model), variant=side)
        )


def test_contact_frame_override_preserves_root_surfaces_and_runtime_tcp():
    default = build_gripper_collision_geometry(
        resolve_gripper_defaults("RobotiqArg2F140")
    )
    contact = np.array(
        [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0.21], [0, 0, 0, 1]], dtype=float
    )
    calibrated = build_gripper_collision_geometry(
        resolve_gripper_defaults("RobotiqArg2F140"),
        root_from_tcp=contact,
        root_from_contact_frame=contact,
    )
    # Moving the contact origin by +1cm re-expresses the same mesh at Z-1cm.
    torch.testing.assert_close(
        calibrated.points,
        default.points - torch.tensor([0, 0, 0.01]),
        rtol=0,
        atol=1e-7,
    )
    candidates = torch.eye(4).repeat(2, 1, 1)
    candidates[1, :3, 3] = torch.tensor([0.3, -0.2, 0.4])
    torch.testing.assert_close(
        calibrated.canonical_to_tcp_poses(candidates), candidates
    )
    assert calibrated.provenance["files_sha256"] == default.provenance["files_sha256"]


@pytest.mark.parametrize("limits_form", ["regex", "rows"])
def test_effective_limit_forms_resolve_to_native_geometry_joints(limits_form):
    defaults = resolve_gripper_defaults("RobotiqArg2F85")
    expected = defaults["qpos_limits"]
    defaults["joint_commands"]["open"] = {
        name: value * 0.25
        for name, value in defaults["joint_commands"]["grasp"].items()
    }
    if limits_form == "rows":
        defaults["qpos_limits"] = [
            expected[name] for name in defaults["control_parts"]["eef"]
        ]
    else:
        defaults["qpos_limits"] = {
            "finger_joint": [0.0, 0.8],
            "(?:left|right)_inner_finger_joint": [-0.8, 0.0],
            "(?:left|right)_inner_knuckle_joint": [0.0, 0.8757],
            "right_outer_knuckle_joint": [0.0, 0.81],
        }
    geometry = build_gripper_collision_geometry(defaults)
    assert geometry.provenance["joint_limits"] == expected
    assert geometry.provenance["joint_positions"] == defaults["joint_commands"]["open"]


def test_leader_only_geometry_enforces_mimic_follower_travel():
    defaults = resolve_gripper_defaults("DHPGI14080")
    leader, follower = defaults["control_parts"]["eef"]
    defaults["control_parts"]["eef"] = [leader]
    for command in defaults["joint_commands"].values():
        del command[follower]
    # Both fingers move 1:1. A mounted follower can stop short of the
    # nominal 24 mm grasp even though only its leader receives commands.
    defaults["qpos_limits"][follower] = [0.0, 0.02]
    opened = build_gripper_collision_geometry(defaults)
    assert opened.provenance["joint_limits"][follower] == [0.0, 0.02]
    with pytest.raises(ValueError, match=f"Invalid fixed opening.*{follower}"):
        build_gripper_closing_geometry(defaults, sample_count=2)
