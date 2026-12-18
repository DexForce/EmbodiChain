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

"""Paired pose and joint results across preshapes, frames and contact regions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from embodichain.toolkits.graspkit.dex_grasp import (
    DexterousFingerCfg,
    DexterousGraspPoseGenerator,
    DexterousGraspPoseGeneratorCfg,
    DexterousHandCfg,
    DexterousPreshapeCfg,
)

pytest.importorskip("coal")
pytest.importorskip("open3d")


@pytest.fixture
def sliders(tmp_path: Path) -> tuple[Path, DexterousHandCfg]:
    # Asymmetric distances to the two sides of a 20 mm object. Reverse
    # command order and one closing direction to catch positional binding.
    path = tmp_path / "hand.urdf"
    link = '<link name="{}"><collision><geometry><box size=".002 .002 .002"/></geometry></collision></link>'
    path.write_text(
        f"""<robot name="hand"><link name="root"/>{link.format('left')}{link.format('right')}
    <joint name="a" type="prismatic"><parent link="root"/><child link="left"/>
        <origin xyz="-.04 0 0"/><axis xyz="1 0 0"/><limit lower="0" upper=".05"/></joint>
    <joint name="b" type="prismatic"><parent link="root"/><child link="right"/>
        <origin xyz=".03 0 0"/><axis xyz="1 0 0"/><limit lower="-.05" upper="0"/></joint>
    </robot>"""
    )
    cfg = DexterousHandCfg(
        palm_link="root",
        joint_names=("b", "a"),
        fingers=(
            DexterousFingerCfg(joints=("a",), links=("left",), tip="left"),
            DexterousFingerCfg(joints=("b",), links=("right",), tip="right"),
        ),
        preshapes=tuple(
            DexterousPreshapeCfg(
                pregrasp_qpos={"a": q, "b": -q},
                closing_direction={"a": 0.04, "b": -0.04},
            )
            for q in (0.0, 0.002)
        ),
        palm_from_tcp=(
            (1.0, 0.0, 0.0, 0.007),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        ),
        min_span_m=0.019,
        max_span_m=0.021,
    )
    return path, cfg


def _generator(
    sliders: tuple[Path, DexterousHandCfg], **options: object
) -> DexterousGraspPoseGenerator:
    path, hand = sliders
    return DexterousGraspPoseGenerator(
        hand_urdf=path,
        hand_cfg=hand,
        algorithm_cfg=DexterousGraspPoseGeneratorCfg(
            sample_count=128,
            proposal_count=6,
            ray_deviation_angle=0.0,
            nms_distance_m=0.0,
            **options,
        ),
    )


def _query() -> dict[str, torch.Tensor]:
    mesh = trimesh.creation.box(extents=(0.02, 0.04, 0.05))
    world = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    world[1, :3, 3] = torch.tensor([0.5, 1.0, 2.0])
    world[1, :3, :3] = torch.tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    return dict(
        mesh_vertices=torch.tensor(mesh.vertices),
        mesh_triangles=torch.tensor(mesh.faces),
        obj_poses=world,
        approach_direction=torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
    )


def test_aligned_postures_and_world_from_tcp(
    sliders: tuple[Path, DexterousHandCfg],
) -> None:
    g = _generator(sliders)
    query = _query()
    a, b = g.get_grasp_candidates(**query)
    assert set(a.preshape_id.tolist()) == {0, 1}
    assert a.joint_names == ("b", "a") and a.full_joint_names == ("a", "b")
    # Account for the 1 mm half thickness of each tip.
    np.testing.assert_allclose(
        a.qpos.numpy(), np.tile([-0.019, 0.029], (len(a.qpos), 1)), atol=1e-6
    )
    torch.testing.assert_close(a.qpos_full, a.qpos.flip(1))
    torch.testing.assert_close(a.pregrasp_qpos[:, 1], a.preshape_id.double() * 0.002)
    torch.testing.assert_close(b.object_from_palm, a.object_from_palm)
    torch.testing.assert_close(
        b.poses,
        query["obj_poses"][1]
        @ a.object_from_palm
        @ torch.tensor(sliders[1].palm_from_tcp, dtype=torch.float64),
    )
    torch.testing.assert_close(
        a.contact_points - a.contact_hand_points,
        a.contact_normals * a.contact_gaps[..., None],
        rtol=1e-6,
        atol=1e-10,
    )
    torch.testing.assert_close(g.preload_targets(a, ratio=0.0), a.qpos)
    torch.testing.assert_close(
        g.preload_targets(a, ratio=1.0),
        a.pregrasp_qpos + torch.tensor([-0.04, 0.04], dtype=torch.float64),
    )
    success, pose, q = g.get_best_grasp_poses(**query)
    assert success.all()
    torch.testing.assert_close(pose[1], b.poses[0])
    torch.testing.assert_close(q[1], b.qpos[0])


def test_blocked_hand_keeps_aligned_empty_rows(
    sliders: tuple[Path, DexterousHandCfg],
) -> None:
    # A support plane above both objects blocks every pregrasp.
    query = _query()
    g = _generator(sliders, support_plane=(0.0, 0.0, 1.0, -3.0))
    for poses, qpos, costs in g.get_valid_grasp_poses(**query):
        assert (poses.shape, qpos.shape, costs.shape) == ((0, 4, 4), (0, 2), (0,))
    success, _, _ = g.get_best_grasp_poses(**query)
    assert not success.any()


def test_invalid_finger_direction_and_region(
    sliders: tuple[Path, DexterousHandCfg],
) -> None:
    hand = sliders[1]
    hand.fingers[0].pad_normal = (0.0, 0.0, 1.0)
    result = _generator(sliders).get_grasp_candidates(**_query())[0]
    assert not len(result.qpos) and result.diagnostics["off_tip:left"] > 0
    hand.preshapes[0].closing_direction["b"] = 0.0
    with pytest.raises(ValueError, match="nonzero travel"):
        _generator(sliders)
