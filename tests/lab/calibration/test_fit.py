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

"""Cross-check geometry with an analytic chain and unseen observations."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from embodichain.cli.calibration import main
from embodichain.compute.calibration.estimation import (
    godambe_covariance,
    project_equivalent,
)
from embodichain.lab.calibration import CalibrationProfile, CalibrationSession
from embodichain.lab.calibration.corners import extract_corners
from embodichain.lab.calibration.fit import (
    fit_calibration,
    verify_calibration,
    select_calibration_poses,
)
from embodichain.lab.calibration.versions import save_version


def _matrix(
    t: list | np.ndarray, r: list | np.ndarray | tuple = (0.0, 0.0, 0.0)
) -> np.ndarray:
    v = np.eye(4)
    v[:3, 3] = t
    v[:3, :3] = Rotation.from_rotvec(r).as_matrix()
    return v


def _survey() -> dict:
    rng = np.random.default_rng(42)
    eye = np.eye(4).tolist()
    probe = dict(
        arm_id="probe",
        robot_uid="native",
        part="arm",
        base_link="base",
        base=eye,
        joint_names=["j4", "j5"],
        camera=dict(
            uid="eye", parent="link6", mount_cv=eye, cov_b=np.zeros((6, 6)).tolist()
        ),
    )
    other = dict(
        arm_id="other",
        robot_uid="aux",
        part="arm",
        base_link="base",
        base=_matrix([0.8, 0, 0]).tolist(),
    )
    urdf = Path(__file__).resolve().parents[2] / "fixtures/kinematics/seven_dof.urdf"
    chain = dict(
        urdf=str(urdf),
        tip="link6",
        intrinsics=[550.0, 550.0, 320.0, 240.0],
        link_offsets=[dict(link="link4", axis=[0, 0, 1])],
    )
    points = np.array([[x, y, 0] for x in [-0.12, 0, 0.12] for y in [-0.1, 0.1]])
    frames = []
    for i, split in enumerate(
        ["fit"] * 40 + ["holdout"] * 10 + ["candidate"] * 7 + ["check"] * 7
    ):
        q = rng.uniform(-0.26, 0.26, 7)
        q[:3] *= 0.2
        origin = np.array([0.003, -0.002, 0.004])
        tool = _matrix(origin, [0.01, 0.005, -0.015])
        aux = _matrix(origin + [0.8, 0, 0], [0.002, -0.004, 0.006])
        translation = _matrix(np.array([0.03, 0.06, 0.09]) + q[:3])
        tool, aux = tool @ translation, aux @ translation
        for j, axis in enumerate(np.eye(3)[[0, 1, 2, 1]], 3):
            tool = tool @ _matrix(
                [0.01, 0.02, 0.03], axis * (q[j] + {4: 0.01, 5: -0.025}.get(j, 0))
            )
            if j == 4:
                tool = tool @ _matrix([0, 0, 0.001])
            aux = aux @ _matrix([0.01, 0.02, 0.03], axis * q[j])
        cam = tool @ _matrix([0.002, -0.003, 0.001], [0.005, 0.01, 0.015])
        xyz = (points + [0, 0, 1.4] - cam[:3, 3]) @ cam[:3, :3]
        pixels = xyz[:, :2] / xyz[:, 2:] * 550 + [320, 240] + rng.normal(0, 0.1, (6, 2))

        def measured(t: np.ndarray) -> dict:
            pose = t @ _matrix(rng.normal(0, 0.0001, 3), rng.normal(0, 0.0003, 3))
            return dict(
                encoder={f"j{j}": v for j, v in enumerate(q)}, tool=pose.tolist()
            )

        frames.append(
            dict(
                id=str(i),
                split=split,
                eligible=i % 2 == 0,
                arms=dict(
                    probe=dict(
                        **measured(tool), points=points.tolist(), pixels=pixels.tolist()
                    ),
                    other=measured(aux),
                ),
            )
        )
    profile = dict(
        schema="embodichain.calibration/1",
        units=["m", "rad"],
        arms=[probe, other],
        constraints=[dict(type="distance", arms=["probe", "other"], meters=0.8)],
    )
    return dict(
        schema="embodichain.calibration-capture/1",
        hardware_id="sim",
        profile=profile,
        chains=dict(probe=chain, other=dict(urdf=str(urdf), tip="link6")),
        frames=frames,
        noise=dict(translation_m=0.0001, rotation_rad=0.0003, pixel_px=0.1),
        board=dict(pose=_matrix([0, 0, 1.4]).tolist()),
        limits={
            "probe/position_mm": 1.0,
            "other/position_mm": 1.0,
            "probe/reprojection_px": 1.0,
            "probe~other/position_mm": 2.0,
        },
    )


def test_joint_fit_projection_version_and_drift(tmp_path: Path) -> None:
    raw = _survey()
    chosen = select_calibration_poses(raw, 3)
    assert len(set(chosen)) == 3 and all(int(k) % 2 == 0 for k in chosen)

    def trace(sign: float) -> dict:
        u = sign * np.tile([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0], 4)[:, None]
        return dict(
            command=u.tolist(),
            filtered=np.roll(u, 1, axis=0).tolist(),
            feedback=np.roll(u, 3, axis=0).tolist(),
        )

    raw["drives"] = {
        "probe": dict(
            joints=["j4"],
            dt=0.01,
            max_delay=2,
            rmse_limit=0.001,
            fit=trace(1),
            holdout=trace(-1),
        )
    }
    p, r = fit_calibration(raw)
    response = r["source"]["experiments"]["drives"]["probe"]
    assert response["prefilter"]["delay_steps"] == [0] and response["servo"][
        "delay_steps"
    ] == [1]
    assert r["passed"] and r["before"]["probe/position_mm"] > 5
    assert r["metrics"]["probe/reprojection_px"] < 0.5
    assert r["metrics"]["probe~other/position_mm"] < 1.2
    assert r["saep"]["weighted_rms_after"] < r["saep"]["weighted_rms_before"]
    assert r["full_model_coverage_95"]["probe/pixels"] > 0.8
    np.testing.assert_allclose(p.arms["probe"].nominal_zero, [0.01, -0.025], atol=0.001)
    assert p.width == 19 and len(r["covariance"]) == 20
    path = save_version(tmp_path, p, r)
    assert save_version(tmp_path, p, r) == path
    assert CalibrationProfile.load(path / "profile.json").digest == p.digest
    assert verify_calibration(p, raw)["passed"]
    assert not verify_calibration(p, _drift(raw))["passed"]
    wrong = copy.deepcopy(raw)
    wrong["frames"][-1]["arms"]["other"]["encoder"]["j0"] += 0.02
    with pytest.raises(ValueError, match="checkpoint"):
        verify_calibration(p, wrong)
    assert r["metrics"]["probe/position_mm"] < 0.6
    changed = p.to_dict()
    changed["arms"][0]["zero"][0] += 0.02
    (path / "profile.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="version directory"):
        CalibrationProfile.load(path / "profile.json")
    raw["hardware_id"] = "other"
    with pytest.raises(ValueError, match="mismatch"):
        verify_calibration(p, raw)
    with pytest.raises(ValueError, match="overwrite"):
        save_version(tmp_path, p, {**r, "passed": False})


def test_portable_fit_reproduces_qualified_center(tmp_path: Path) -> None:
    """Scene names cannot change the survey or the projected center."""
    from embodichain.lab.calibration.fit import _Capture, _Observations

    raw = _survey()
    raw["limits"]["probe/position_mm"] = 0.5
    p, report = fit_calibration(raw)
    assert report["passed"]
    path = save_version(tmp_path, p, report) / "profile.json"
    portable = CalibrationProfile.load(path)
    assert portable.default_binding is None
    robot = SimpleNamespace(
        cfg=SimpleNamespace(
            fpath=raw["chains"]["probe"]["urdf"], body_scale=(1.1,) * 3
        ),
        control_parts={"arm": ["j4", "j5"]},
    )
    with pytest.raises(ValueError, match="unit body scale"):
        CalibrationSession(
            SimpleNamespace(num_envs=1, get_robot=lambda uid: robot),
            portable,
            binding=p.bind(),
        )
    raw["profile"]["arms"][0].update(robot_uid="station", part="joints")
    raw["profile"]["arms"][0]["camera"]["uid"] = "other_camera"
    renamed, renamed_report = fit_calibration(raw)
    assert renamed.digest == p.digest
    assert save_version(tmp_path, renamed, renamed_report) == path.parent
    assert portable.bind(renamed.bind().to_dict()).cameras["probe"] == "other_camera"
    checkpoint = verify_calibration(portable, raw)
    assert checkpoint["passed"]
    raw["profile"] = portable.to_dict()
    raw["profile"].pop("posterior")
    c = _Capture(raw, tmp_path)
    center = portable.sample(
        [(1, 3), (0, 0)], seed=11, distribution="calibrated"
    ).numpy()
    np.testing.assert_array_equal(center[0], center[1])
    assert not center[:, portable.width :].any()
    for split, expected in (("holdout", report), ("check", checkpoint)):
        obs = _Observations(c, split)
        x = np.zeros(c.width)
        assert obs.metrics(x)["probe/position_mm"] > 0.5
        x[: portable.width] = center[0, : portable.width]
        assert obs.metrics(x)["probe/position_mm"] == pytest.approx(
            expected["metrics"]["probe/position_mm"]
        )


def test_verification_keeps_fitted_coverage_and_noise(tmp_path: Path) -> None:
    raw = _survey()
    raw["min_coverage_95"] = {"other/tool": 0.85}
    profile, report = fit_calibration(raw)
    saved = CalibrationProfile.load(
        save_version(tmp_path, profile, report) / "profile.json"
    )
    assert verify_calibration(saved, raw)["passed"]
    raw["min_coverage_95"].clear()
    raw["noise"]["rotation_rad"] = 1.0
    for frame in raw["frames"]:
        if frame["split"] == "check":
            arm = frame["arms"]["other"]
            arm["tool"] = (
                np.asarray(arm["tool"]) @ _matrix([0, 0, 0], [0.02] * 3)
            ).tolist()
    result = verify_calibration(saved, raw)
    assert not result["passed"]
    assert result["violations"] == ["other/tool/coverage_95"]


def test_per_arm_acceptance_requires_an_exact_name() -> None:
    raw = _survey()
    for arm, name in zip(raw["profile"]["arms"], ("cell/probe", "cell"), strict=True):
        old = arm["arm_id"]
        arm["arm_id"] = name
        raw["chains"][name] = raw["chains"].pop(old)
        for frame in raw["frames"]:
            frame["arms"][name] = frame["arms"].pop(old)
    raw["profile"]["constraints"][0]["arms"] = ["cell/probe", "cell"]
    raw["limits"] = {"cell/probe/position_mm": 1.0, "cell/probe/reprojection_px": 1.0}
    with pytest.raises(ValueError, match="Missing acceptance limit for arm cell$"):
        fit_calibration(raw)


def _drift(raw: dict) -> dict:
    changed = copy.deepcopy(raw)
    changed["limits"]["probe/position_mm"] = 1e6
    for f in changed["frames"]:
        if f["split"] == "check":
            f["arms"]["probe"]["tool"][0][3] += 0.01
    return changed


def test_holdout_cannot_move_the_fit_or_override_rejection(tmp_path: Path) -> None:
    raw = _survey()
    raw["profile"]["constraints"] = []
    raw["min_coverage_95"] = {"probe/tool": 0.9}
    raw["distances"] = [dict(arms=["probe", "other"], meters=0.8, sigma_m=0.0002)]
    for frame in raw["frames"]:
        if frame["split"] == "holdout":
            frame["arms"]["probe"]["tool"][0][3] += 0.1
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps(raw))
    with pytest.raises(SystemExit) as result:
        main(["fit", str(capture), "--output", str(tmp_path)])
    assert result.value.code == 1
    output = next(tmp_path.glob("*/profile.json"))
    report = json.loads((output.parent / "report.json").read_text())
    assert "probe/tool/coverage_95" in report["violations"]
    p = CalibrationProfile.load(output)
    np.testing.assert_allclose(
        p.arms["probe"].base[:3, 3], [0.003, -0.002, 0.004], atol=0.0005
    )
    with pytest.raises(ValueError, match="failed qualification"):
        CalibrationSession(None, p)


def test_cluster_covariance_and_saep_propagate_cross_terms() -> None:
    # The first two residuals share an exposure. The three cluster scores are 2, -1, -1.
    j = np.ones((4, 1))
    v, _ = godambe_covariance(
        j, np.array([1.0, 1.0, -1.0, -1.0]), np.array([0, 0, 1, 2])
    )
    np.testing.assert_allclose(v, [[9 / 16]])
    with pytest.raises(ValueError, match="Unobservable"):
        godambe_covariance(np.ones((4, 2)), np.ones(4), np.arange(4))
    shift, cov, _, residual = project_equivalent(
        np.array([[1], [1]]),
        np.array([[1], [5]]),
        np.array([0.1]),
        np.array([[4, 1], [1, 2]]),
        np.array([3, 1]),
    )
    np.testing.assert_allclose(shift, [0.2])
    np.testing.assert_allclose(cov, [[16.0]])
    np.testing.assert_allclose(residual, [[-1], [3]])


def test_charuco_measurement_in_board_metres(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    board = cv2.aruco.CharucoBoard(
        (5, 4), 0.04, 0.03, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    )
    cv2.imwrite(
        str(tmp_path / "board.png"), board.generateImage((600, 500), marginSize=50)
    )
    frame = dict(split="fit", arms=dict(probe=dict(image="board.png")))
    raw = dict(
        frames=[frame],
        chains=dict(probe=dict(intrinsics=[600, 600, 300, 250], width=600, height=500)),
        board=dict(
            charuco=dict(
                squares=[5, 4], square_m=0.04, marker_m=0.03, dictionary="DICT_4X4_50"
            )
        ),
    )
    data = extract_corners(raw, root=tmp_path)["frames"][0]["arms"]["probe"]
    np.testing.assert_allclose(
        np.array(data["points"])[:, :2] * 2500 + 50, data["pixels"], atol=1.0
    )
    assert "image" in frame["arms"]["probe"]


def test_separate_drive_and_contact_experiments() -> None:
    from embodichain.compute.calibration.identification import (
        identify_drive,
        identify_contact,
    )

    # An instantaneous axis and a delayed half-gain axis excited by step inputs.
    u = np.repeat(np.array([0.0, 1.0, -0.5, 0.0, 0.4]), 6)
    y = np.r_[
        0.0, 0.0, 0.0, np.convolve(u, 0.5 ** np.arange(1, len(u) + 1))[: len(u) - 3]
    ]
    u2 = np.column_stack((u, u))
    feedback = np.column_stack((np.r_[0.0, u[:-1]], y))
    drive = identify_drive(u2, feedback, -u2, -feedback, dt=0.1, max_delay=4)
    assert drive["delay_steps"] == [0, 2]
    np.testing.assert_allclose(drive["time_constant_s"], [0, 0.1 / np.log(2)])
    np.testing.assert_allclose(drive["holdout_rmse"], 0, atol=1e-12)
    with pytest.raises(ValueError, match="excited"):
        identify_drive(u2 * 0, feedback, -u2, -feedback, dt=0.1, max_delay=4)
    mass = identify_contact("mass", [[-1, 4], [0, 6], [1, 8]], [[2, 10]])
    assert mass["mass_kg"] == pytest.approx(2.0)
    assert mass["tare_n"] == pytest.approx(6.0)
    friction = identify_contact("friction", [[2, 1], [4, 2]], [[6, 3.1]])
    assert friction["sliding_friction"] == pytest.approx(0.5)
    assert friction["holdout_rmse_n"] == pytest.approx(0.1)
    grip = identify_contact(
        "gripper", [[0.01, 0, 1], [0.01, 0.1, 1.5], [0.02, 0.1, 2.5]], [[0.02, 0, 2]]
    )
    assert grip["stiffness_n_m"] == pytest.approx(100)
    assert grip["damping_ns_m"] == pytest.approx(5)
    with pytest.raises(ValueError, match="Unobservable"):
        identify_contact("gripper", [[1, 1, 2], [2, 2, 4], [3, 3, 6]], [[1, 0, 1]])


def test_intrinsics_from_tilted_charuco_views(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    aruco = cv2.aruco
    board = aruco.CharucoBoard(
        (7, 5), 0.04, 0.03, aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    )
    texture = board.generateImage((700, 500))
    corners = np.float32([[0, 0], [700, 0], [700, 500], [0, 500]])
    xyz = np.column_stack(((corners - [350, 250]) * 0.0004, np.zeros(4)))
    matrix = np.array([[720.0, 0, 400], [0, 740.0, 300], [0, 0, 1]])
    frames = []
    for i, (rx, ry) in enumerate(
        [
            (0.45, 0.1),
            (-0.35, 0.2),
            (0.35, -0.3),
            (-0.2, -0.45),
            (0.1, 0.5),
            (0.3, 0.3),
            (-0.5, 0.1),
            (0.1, -0.35),
        ]
    ):
        points, _ = cv2.projectPoints(
            xyz, np.array([rx, ry, 0.0]), np.array([0.02, -0.01, 0.48]), matrix, None
        )
        transform = cv2.getPerspectiveTransform(
            corners, points.reshape(-1, 2).astype(np.float32)
        )
        image = cv2.warpPerspective(texture, transform, (800, 600), borderValue=255)
        path = tmp_path / f"{i}.png"
        cv2.imwrite(str(path), image)
        frames.append(dict(split="fit", arms=dict(probe=dict(image=path.name))))
    raw = dict(
        frames=frames,
        chains=dict(probe=dict(width=800, height=600)),
        board=dict(
            charuco=dict(
                squares=[7, 5], square_m=0.04, marker_m=0.03, dictionary="DICT_4X4_50"
            )
        ),
    )
    calibrated = extract_corners(raw, root=tmp_path)
    np.testing.assert_allclose(
        calibrated["chains"]["probe"]["intrinsics"], [720, 740, 400, 300], atol=15
    )
    assert calibrated["intrinsic_fit_rmse_px"]["probe"] < 0.8
