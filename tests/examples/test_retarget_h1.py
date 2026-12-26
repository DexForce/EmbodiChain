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

"""Offline G1 to H1 conversion contracts with synthetic, asset-free inputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from embodichain.data_pipeline.datasets.motion import MotionLibrary, signed_turn_windows
from embodichain.extensions.robots.dexforce.h1.retargeting import (
    retarget_g1_library,
)
from embodichain.extensions.robots.dexforce.h1.retargeting._archive import (
    differentiate,
    load_clips,
    save_library,
)
from embodichain.extensions.robots.dexforce.h1.retargeting._kinematics import (
    ARM,
    LEG,
    solve_limb,
)
from embodichain.extensions.robots._motion import limit_rate


def test_leg_ik_respects_active_bounds() -> None:
    """A flexed knee can reach its goal only in the unconstrained row."""
    seed = np.zeros((2, 6))
    bends = np.array([0.3, 1.1])
    orientation = Rotation.from_euler("y", bends[:, None])
    knees = np.tile([0.0, 0.0, -0.32], (2, 1))
    ankle = knees + orientation.apply(knees)
    limits = np.tile([-0.01, 0.01], (6, 1))
    limits[3] = [0, 0.6]
    angles = solve_limb(LEG, seed, ankle, knees, orientation.as_matrix(), limits)
    # Hip and ankle can share the correction. Check the foot in Cartesian space.
    upper = Rotation.from_euler("YXZ", angles[0, :3])
    lower = upper * Rotation.from_euler("y", angles[0, 3])
    foot = upper.apply(knees[0]) + lower.apply(knees[0])
    assert np.linalg.norm(foot - ankle[0]) < 0.001
    assert angles[1, 3] == pytest.approx(0.6, abs=0.001)
    assert (angles >= limits[:, 0]).all() and (angles <= limits[:, 1]).all()


def test_arm_ik_reaches_wrist_with_a_bent_elbow() -> None:
    """At a 90 degree elbow bend both H1 arm links point down."""
    wrist = np.array([[0.0, 0.0, -0.512]])
    elbow = np.array([[0.0, 0.0, -0.256]])
    goal = Rotation.from_euler("y", [np.pi / 2]).as_matrix()
    seed = np.zeros((1, 7))
    seed[:, 3] = 1.2
    angles = solve_limb(ARM, seed, wrist, elbow, goal, np.tile([-np.pi, np.pi], (7, 1)))
    shoulder = Rotation.from_euler("YXZ", angles[0, :3])
    forearm = shoulder * Rotation.from_euler("y", angles[0, 3])
    hand = shoulder.apply(elbow[0]) + forearm.apply([0.256, 0, 0])
    np.testing.assert_allclose(hand, wrist[0], atol=0.003)


def test_rate_envelope_preserves_static_joints() -> None:
    q = np.array([[0.0, 0.5], [0.1, 0.5], [1.2, 0.5], [0.0, 0.5]])
    filtered = limit_rate(q, 0.38)
    assert abs(np.diff(filtered, axis=0)).max() <= 0.38 + 1e-12
    np.testing.assert_allclose(filtered[:, 1], 0.5)


def test_g1_input_preserves_source_order_and_rejects_misalignment(
    tmp_path: Path,
) -> None:
    path = tmp_path / "motion.npz"
    q = np.zeros((9, 36))
    q[:, 6] = 1
    q[:, 0] = np.arange(9)
    names = tuple(f"g1_{i}" for i in range(29))
    fields = dict(
        qpos=q,
        fps=50.0,
        quaternion_order="xyzw",
        joint_names=names,
        names=["a", "b", "c"],
        lengths=[2, 3, 4],
    )
    np.savez(path, **fields, starts=[0, 2, 5])
    clips = load_clips(path, names, ["c", "a"])
    assert list(clips) == ["a", "c"]
    np.testing.assert_array_equal(clips["c"][:, 0], [5, 6, 7, 8])
    with pytest.raises(ValueError, match="joint order"):
        load_clips(path, names[::-1], None)
    with pytest.raises(ValueError, match="Requested clips"):
        load_clips(path, names, ["missing"])
    np.savez(path, **fields, starts=[0, 1, 5])
    with pytest.raises(ValueError, match="boundaries"):
        load_clips(path, names, None)


def test_retarget_protects_existing_library_and_source_notices(tmp_path: Path) -> None:
    archive = tmp_path / "motion.npz"
    archive.write_bytes(b"already prepared")
    with pytest.raises(ValueError, match="Output must be empty"):
        retarget_g1_library(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="source notices"):
        retarget_g1_library(tmp_path, tmp_path / "sources" / "new")
    assert archive.read_bytes() == b"already prepared"
    assert not (tmp_path / "sources").exists()


def test_h1_archive_converts_angular_frame_and_preserves_signed_turn(
    tmp_path: Path,
) -> None:
    """A full clockwise turn at constant roll has distinct world and body rates."""
    src = tmp_path / "source"
    src.mkdir()
    (src / "motion.npz").write_bytes(b"source identity")
    (src / "SOURCES.md").write_text("source notices", encoding="utf-8")
    joints = tuple(f"joint_{i}" for i in range(31))
    pose = np.zeros((111, 38))
    pose[:, 0] = np.arange(111) * 0.02
    yaw = np.linspace(0, -2 * np.pi, 111)
    rot = Rotation.from_euler("z", yaw[:, None]) * Rotation.from_euler("x", 0.35)
    pose[:, 3:7] = rot.as_quat()[:, [3, 0, 1, 2]]
    still = np.repeat(pose[:1], 2, axis=0)
    states = {"turn": differentiate(pose), "still": differentiate(still)}
    save_library(tmp_path, src, states, {}, joints)
    loaded = MotionLibrary.from_npz(
        tmp_path / "motion.npz", joints, quaternion_order="xyzw"
    )
    assert loaded.names == ("turn", "still") and loaded.starts.tolist() == [0, 111]
    cache = np.load(tmp_path / "sim_states.npy")
    assert cache.shape == (113, 75)
    assert abs(cache[0, 42]) > 0.1
    with np.load(tmp_path / "motion.npz") as data:
        np.testing.assert_allclose(data["qpos"][:111, 3:7], rot.as_quat(), atol=2e-7)
        np.testing.assert_allclose(
            data["qvel"][:111, :6],
            np.tile([1, 0, 0, 0, 0, -2 * np.pi / 0.02 / 110], (111, 1)),
            atol=3e-7,
        )
        np.testing.assert_array_equal(data["qvel"][111:], 0)
    turns = json.loads((tmp_path / "turns.json").read_text())
    assert turns["turn"][0] == pytest.approx([0, 110, -360])
    assert not turns["still"]
    # Evaluation accepts full state rows and must preserve the winding direction.
    assert signed_turn_windows(cache[:111][::-1])[0] == pytest.approx([0, 110, 360])
    assert (tmp_path / "SOURCES.md").read_bytes() == (src / "SOURCES.md").read_bytes()


def test_swept_retry_keeps_original_thresholds_and_only_runs_on_failure(monkeypatch):
    from types import SimpleNamespace
    from embodichain.extensions.robots.dexforce.h1.retargeting import _trajectory as tr

    poses = np.zeros((3, 38))
    poses[:, 3] = 1
    goals = SimpleNamespace(poses=poses, clearance=None)

    def correct(x, gaps, solver, profile):
        x[:, 7] = tr._PROFILES.index(profile) + 1

    monkeypatch.setattr(tr, "_correct", correct)
    monkeypatch.setattr(tr, "_ground", lambda *args: None)
    solver = SimpleNamespace(project=lambda *args: None)

    def score(x, goals, solver):
        return dict(
            penetration_m=x[0, 7] * tr.MAX_PENETRATION * 2,
            clearance_m=0.0,
            peak_speed_rad_s=0.0,
            peak_stance_speed_m_s=0.0,
            cost=0.0,
        )

    monkeypatch.setattr(tr, "_score", score)

    def repair(x, solver, profile):
        assert profile == tr._PROFILES[0]
        x[:, 7] = 0.0

    monkeypatch.setattr(tr, "_swept", repair)
    repaired, stats = tr.refine(goals, solver)
    assert stats["penetration_m"] == 0
    monkeypatch.setattr(tr, "_swept", lambda *args: None)
    with pytest.raises(ValueError, match="No feasible"):
        tr.refine(goals, solver)
    monkeypatch.setattr(tr, "_swept", lambda *args: pytest.fail("unexpected retry"))
    monkeypatch.setattr(tr, "_correct", lambda *args: None)
    ordinary, stats = tr.refine(goals, solver)
    np.testing.assert_array_equal(ordinary, repaired)
