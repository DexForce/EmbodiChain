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

"""Geometry and sampling contracts independent of a simulator installation."""

from __future__ import annotations

from math import pi
from pathlib import Path

import pytest
import torch

from embodichain.compute.calibration import factor_covariance, pose_delta
from embodichain.lab.calibration.profile import CalibrationProfile


def _profile() -> dict:
    arms = []
    for name, y in (("left", 0.4), ("right", -0.4)):
        matrix = torch.eye(4, dtype=torch.float64)
        matrix[1, 3] = y
        arms.append(
            dict(
                arm_id=name,
                robot_uid=name,
                part="arm",
                base_link="base",
                base=matrix.tolist(),
                joint_names=["elbow"],
            )
        )
    return dict(schema="embodichain.calibration/1", units=["m", "rad"], arms=arms)


def test_fixed_distance_keeps_relative_rotation_free() -> None:
    data = _profile()
    data["constraints"] = [dict(type="distance", arms=["left", "right"], meters=0.8)]
    profile = CalibrationProfile(data)
    assert profile.width == 13
    draws = profile.sample([(0, 0), (1, 0)], seed=1, distribution="nominal")
    draws[1, 5] = pi / 2
    draws[1, 6] = 0.05
    draws[1, 9] = 0.2
    bases = profile.bases(draws)
    a, b = bases["left"], bases["right"]
    assert torch.linalg.vector_norm(
        a[:, :3, 3] - b[:, :3, 3], dim=-1
    ).tolist() == pytest.approx([0.8, 0.8])
    assert b[1, 1, 0].item() == pytest.approx(1.0)
    assert (a[1, 0, 3] + b[1, 0, 3]).item() == pytest.approx(0.1)
    assert not torch.equal(a[1, 1:3, 3], a[0, 1:3, 3])


def test_common_transform_and_free_arm_have_distinct_blocks() -> None:
    data = _profile()
    data["constraints"] = [dict(type="fixed", arms=["left", "right"])]
    data["arms"].append(
        dict(data["arms"][0], arm_id="third", robot_uid="third", joint_names=[])
    )
    profile = CalibrationProfile(data)
    draws = torch.zeros((1, 14), dtype=torch.float64)
    draws[0, 2] = pi / 2
    draws[0, 3] = 1
    draws[0, 11] = 0.01
    bases = profile.bases(draws)
    assert [
        bases[k][0, 0, 3].item() for k in ("left", "right", "third")
    ] == pytest.approx([0.6, 1.4, 0.01])
    # Translation is direct, not the translational component of a screw motion.
    assert pose_delta(draws[:, :6])[0, :3, 3].tolist() == [1, 0, 0]


def test_joint_covariance_gamma_and_reordered_rows() -> None:
    data = _profile()
    data["arms"][0]["camera"] = dict(
        uid="wrist",
        parent="tool",
        mount_cv=torch.eye(4).tolist(),
        cov_b=(torch.eye(6) * 4).tolist(),
    )
    cov = torch.eye(20, dtype=torch.float64)
    cov[0, 19] = cov[19, 0] = 0.6
    data["posterior"] = dict(kind="gaussian", shift=[1.0] * 20, cov_theta=cov.tolist())
    profile = CalibrationProfile(data)
    values = profile.transform(torch.ones((1, 26)), gamma=0.5)[0]
    assert values[19].item() == pytest.approx(1 + 0.5 * (0.6 + 0.8))
    assert values[20:].tolist() == [2] * 6
    first = profile.sample([(3, 1), (1, 2)], seed=11)
    second = profile.sample([(1, 2), (3, 1)], seed=11)
    torch.testing.assert_close(first, second.flip(0))
    torch.testing.assert_close(first[:1], profile.sample([(3, 1)], seed=11))
    assert not torch.equal(first[:1], profile.sample([(3, 2)], seed=11))
    assert (
        torch.count_nonzero(profile.sample([(1, 2)], seed=11, distribution="nominal"))
        == 0
    )


def test_end_effector_routes_are_separate_from_calibration_parameters() -> None:
    """Hands retain their native names without consuming geometric parameters."""
    data = _profile()
    for arm in data["arms"]:
        arm["eef"] = {"id": arm["arm_id"] + "_jaw", "part": "tool"}
    profile = CalibrationProfile(data)
    assert profile.width == 14
    assert list(profile.routes.items()) == [
        ("left", ("left", "arm")),
        ("left_jaw", ("left", "tool")),
        ("right", ("right", "arm")),
        ("right_jaw", ("right", "tool")),
    ]
    data["arms"][0]["eef"]["id"] = "right"
    with pytest.raises(ValueError, match="duplicate logical"):
        CalibrationProfile(data)


def test_constraint_and_covariance_validation() -> None:
    data = _profile()
    data["constraints"] = [dict(type="distance", arms=["left", "right"], meters=0.7)]
    with pytest.raises(ValueError, match="separation"):
        CalibrationProfile(data)
    data["constraints"][0]["meters"] = 0.8
    data["posterior"] = dict(
        kind="gaussian", shift=[0.0] * 14, cov_theta=torch.eye(14).tolist()
    )
    with pytest.raises(ValueError, match="shift"):
        CalibrationProfile(data)
    with pytest.raises(ValueError, match="symmetric"):
        factor_covariance(torch.tensor([[1.0, 2.0], [0.0, 1.0]]), 2)
    with pytest.raises(ValueError, match="positive definite"):
        factor_covariance(torch.tensor([[1.0, 2.0], [2.0, 1.0]]), 2)


def test_main5_profile_roundtrip_and_independent_wrist_residuals() -> None:
    nominal = _profile()
    # Only use synthetic calibration factors. A unit input distinguishes arm
    # order, placement of the residual blocks and the scope of gamma.
    rows = {}
    for i, arm in enumerate(nominal["arms"], start=1):
        arm.update(
            joint_names=["j2", "j3", "j4", "j5"],
            camera=dict(
                uid=arm["arm_id"], parent="flange", mount_cv=torch.eye(4).tolist()
            ),
        )
        rows[arm["arm_id"]] = dict(
            kind="gaussian",
            shift=[0.25] * 16,
            cov_theta=(torch.eye(16) * i**2).tolist(),
            cov_b=(torch.eye(6) * (i + 2) ** 2).tolist(),
        )
    export = dict(
        schema="c2_dr/main5/1",
        order="[base rotvec(3) rad, base trans(3) m, zero J2..J5 (4) rad, cam rotvec(3) rad, cam trans(3) m]",
        groups={"G5": rows},
    )
    profile = CalibrationProfile.from_roboras(nominal, export)
    loaded = CalibrationProfile(profile.to_dict())
    assert loaded.digest == profile.digest
    draws = loaded.transform(torch.ones((1, 44)), gamma=0.5)
    assert draws[0].tolist() == [0.75] * 16 + [1.25] * 16 + [3.0] * 6 + [4.0] * 6
    assert "cov_b" not in nominal["arms"][0]["camera"]


def test_layered_import_binds_the_corrected_chain_and_supports_uniform_sampling(
    tmp_path: Path,
) -> None:
    import json
    from types import SimpleNamespace

    from embodichain.lab.calibration.roboras import load_roboras_package
    from embodichain.lab.calibration.session import CalibrationSession

    eye = torch.eye(4).tolist()
    joints = [f"joint{i}" for i in range(6)]
    links = [f"link{i}" for i in range(7)]
    spec = dict(
        side="left",
        part="arm",
        arm_id="supply",
        robot_uid="dev",
        camera_uid="wrist",
        joint_names=joints,
        links=links,
    )
    binding = dict(arms=[spec], hardware_id="synthetic", to_world=eye)
    model = dict(
        schema="ras/piper-layered-model/1",
        units=dict(length="m", angle="rad"),
        layer_frozen=dict(
            arms=dict(
                left=dict(layout=dict(zero=[0, 4]), x=[0.01] * 4, T_link_camera=eye)
            ),
            intrinsics=dict(
                left=dict(
                    K=[[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                    width=640,
                    height=480,
                    D=[0.0] * 5,
                )
            ),
        ),
        baseline=dict(
            arms=dict(left=dict(offset=[0, -0.02, 0, 0, 0, 0], posture=[0, 0])),
            joints=dict(left=[dict(kind="revolute", axis=[0, 0, 1])] * 6),
        ),
        zero_indices=dict(left=[1, 2, 3, 4]),
        candidate_origins=dict(left=[eye] * 6),
        candidate_bases=dict(left=eye),
    )
    config = dict(
        schema="c2_dr/main5/1",
        order="[base rotvec(3) rad, base trans(3) m, zero J2..J5 (4) rad, cam rotvec(3) rad, cam trans(3) m]",
        groups=dict(
            G3=dict(left=dict(kind="uniform", shift=[0.0] * 16, half_width=[0.02] * 16))
        ),
    )
    for name, data in (
        ("scene/assembly.json", dict(profile=dict(to_nominal=eye), revision=1)),
        ("scene/calibration/runtime_model.json", model),
        ("config/dr_main5_config.json", config),
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    p = load_roboras_package(tmp_path, binding, group="G3")
    physical = {
        key: value
        for key, value in spec.items()
        if key not in ("robot_uid", "camera_uid", "part")
    }
    offline = load_roboras_package(tmp_path, dict(binding, arms=[physical]), group="G3")
    assert offline.digest == p.digest and offline.default_binding is None
    assert p.arms["supply"].nominal_zero.tolist() == pytest.approx(
        [-0.01, 0.01, 0.01, 0.01]
    )
    assert p.transform(torch.ones((1, 22)))[0, 0].item() == pytest.approx(0.01365378984)
    path = tmp_path / "wrong_axis.urdf"
    path.write_text(
        '<robot><joint name="joint0" type="revolute"><parent link="link0"/><child link="link1"/><axis xyz="0 0 -1"/></joint></robot>'
    )
    robot = SimpleNamespace(
        control_parts={"arm": joints}, cfg=SimpleNamespace(fpath=str(path))
    )
    with pytest.raises(ValueError, match="axis differs"):
        CalibrationSession(SimpleNamespace(num_envs=1, get_robot=lambda uid: robot), p)
