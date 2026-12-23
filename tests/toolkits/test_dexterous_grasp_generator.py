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


def test_mixed_approaches_share_budget_across_preshapes(
    sliders: tuple[Path, DexterousHandCfg],
) -> None:
    hand = sliders[1]
    # A 2 mm move of the pair midpoint along the closing axis increases
    # left travel and decreases right travel by the same distance.
    hand.preshapes[1].offset_m = (0.002, 0.0, 0.0)
    generator = _generator(
        sliders,
        side_axis=(0.0, 0.0, 1.0),
        include_top_down=True,
        approach_tolerance_deg=180.0,
    )
    rows = generator.get_grasp_candidates(**_query())[0]
    assert rows.diagnostics["proposed"] == 6
    assert len(rows.candidate_ids.unique()) == 6
    for top in (True, False):
        mask = rows.top_down == top
        assert set(rows.preshape_id[mask].tolist()) == {0, 1}
        np.testing.assert_allclose(
            rows.object_from_palm[mask, 2, 2], -float(top), atol=1e-6
        )
    shifted = rows.qpos[rows.preshape_id == 1]
    np.testing.assert_allclose(
        shifted, np.tile([-0.017, 0.031], (len(shifted), 1)), atol=1e-6
    )


def test_optional_tip_stays_open_without_preload(
    sliders: tuple[Path, DexterousHandCfg],
) -> None:
    hand = sliders[1]
    for template in hand.preshapes:
        template.closing_direction["a"] = 0.005
    # The left tip cannot reach. Its pad restriction must not be applied
    # to the right contact when the witnesses are packed.
    hand.fingers[0].pad_normal = (0.0, 0.0, 1.0)
    hand.required_tip_groups = (("left",), ("right",))
    rejected = _generator(sliders).get_grasp_candidates(**_query())[0]
    assert not len(rejected.qpos) and rejected.diagnostics["unreachable:left"] == 6
    hand.required_tip_groups = (("left", "right"),)
    generator = _generator(sliders)
    rows = generator.get_grasp_candidates(**_query())[0]
    assert len(rows.qpos) == 6
    assert (rows.contact_mask.sum(dim=1) == 1).all()
    assert (
        rows.contact_link_ids[rows.contact_mask] == rows.link_names.index("right")
    ).all()
    torch.testing.assert_close(rows.qpos[:, 1], rows.pregrasp_qpos[:, 1])
    targets = generator.preload_targets(rows)
    torch.testing.assert_close(targets[:, 1], rows.pregrasp_qpos[:, 1])
    assert (targets[:, 0] < rows.qpos[:, 0]).all()


def test_revo1_thumb_sweep_with_registered_collision_meshes() -> None:
    from embodichain.extensions.robots.brainco.revo1.grasp import revo1_right_hand_cfg
    from embodichain.robot_registry import resolve_robot_cfg

    robot = resolve_robot_cfg("BrainCoRevo1", variant="right")
    generator = DexterousGraspPoseGenerator(
        hand_urdf=robot.fpath, hand_cfg=revo1_right_hand_cfg(open_preshapes=2)
    )
    # The palm and thumb hulls overlap at the pivot throughout the quarter turn.
    # Both limits must remain usable. The URDF rounds pi/2 to 1.5708 radians.
    angles = {p.pregrasp_qpos["RIGHT_HAND_THUMB2"] for p in generator.preshapes}
    assert sorted(angles) == pytest.approx([0.0, np.pi / 2], abs=1e-5)


def test_sample_joint_opens_by_sign_and_stays_fixed(
    sliders: tuple[Path, DexterousHandCfg],
) -> None:
    path, hand = sliders
    # A bounded base rotation for the left slider. Both prismatic
    # coordinates must start at zero despite opposite closing directions.
    path.write_text(
        path.read_text().replace(
            '<joint name="a" type="prismatic"><parent link="root"/>',
            """<link name="pivot"/>
            <joint name="spread" type="revolute"><parent link="root"/><child link="pivot"/>
                <axis xyz="1 0 0"/><limit lower="-.5" upper=".5"/></joint>
            <joint name="a" type="prismatic"><parent link="pivot"/>""",
        )
    )
    hand.joint_names = ("b", "a", "spread")
    recipe = DexterousPreshapeCfg(
        pregrasp_qpos={},
        closing_direction={"a": 0.04, "b": -0.04, "spread": 0.0},
        sample_joint="spread",
        sample_count=3,
    )
    hand.preshapes = (recipe,)
    hand.required_tip_groups = (("left",), ("right",))
    hand.fingers[0].pad_normal = (1.0, 0.0, 0.0)
    hand.fingers[1].pad_normal = (-1.0, 0.0, 0.0)
    generator = _generator(sliders)
    templates = generator.preshapes
    assert len(templates) == 6
    assert recipe.pregrasp_qpos == {}
    for i, angle in enumerate((-0.5, 0.0, 0.5)):
        palm, pads = templates[2 * i : 2 * i + 2]
        assert (
            palm.pregrasp_qpos
            == pads.pregrasp_qpos
            == {"a": 0.0, "b": 0.0, "spread": angle}
        )
        # Midpoint between asymmetric sliders is at X = -5 mm.
        assert pads.offset_m[0] == pytest.approx(-0.005)
    rows = generator.get_grasp_candidates(**_query())[0]
    assert set(rows.preshape_id.tolist()) == set(range(6))
    assert (rows.pregrasp_qpos[:, :2] == 0).all()
    targets = generator.preload_targets(rows)
    torch.testing.assert_close(rows.qpos[:, 2], rows.pregrasp_qpos[:, 2])
    torch.testing.assert_close(targets[:, 2], rows.pregrasp_qpos[:, 2])

    recipe.closing_direction["spread"] = 0.1
    with pytest.raises(ValueError, match="zero-stroke"):
        _generator(sliders)


def test_rolls_pivot_the_same_hand_around_each_pair_in_world_directions(
    sliders: tuple[Path, DexterousHandCfg],
) -> None:
    hand = sliders[1]
    # An off-axis anchor makes rotation about the palm origin observably wrong.
    hand.preshapes = (hand.preshapes[1],)
    hand.preshapes[0].offset_m = (0.0, 0.0, 0.0005)
    hand.preshapes[0].jitter = {"a": 0.0001}
    generator = _generator(
        sliders,
        approach_direction_samples=3,
        side_axis=(0.0, 0.0, 1.0),
        include_top_down=True,
    )
    query = _query()
    pairs = generator.prepare_mesh(
        mesh_vertices=query["mesh_vertices"], mesh_triangles=query["mesh_triangles"]
    )
    # The same local +Z and +Y approaches for both object poses.
    query["approach_direction"] = query["obj_poses"][:, :3, [2, 1]].transpose(1, 2)
    first, rotated = generator.get_grasp_candidates(**query)
    assert first.diagnostics["base_proposals"] == 6
    assert first.diagnostics["proposed"] == 36
    assert len(first.candidate_ids.unique()) == 36
    torch.testing.assert_close(
        first.object_from_palm[first.candidate_ids.argsort()],
        rotated.object_from_palm[rotated.candidate_ids.argsort()],
    )
    for pair_id in first.pair_id.unique():
        mask = first.pair_id == pair_id
        poses = first.object_from_palm[mask]
        assert len(poses) == 6
        assert len(first.pregrasp_qpos[mask].unique(dim=0)) == 1
        anchor = poses[:, :3, 3] + 0.0005 * poses[:, :3, 2]
        torch.testing.assert_close(anchor, pairs[pair_id].mean(0).expand_as(anchor))
        axis = pairs[pair_id, 1] - pairs[pair_id, 0]
        torch.testing.assert_close(
            poses[:, :3, 0], (axis / axis.norm()).expand_as(anchor)
        )
        for j, column in enumerate((2, 1)):
            selected = mask & (first.approach_id == j)
            angles = first.roll_rad[selected]
            torch.testing.assert_close(
                angles.sort().values, angles.new_tensor([-np.pi / 6, 0.0, np.pi / 6])
            )
            torch.testing.assert_close(
                first.object_from_palm[selected, column, 2], angles.cos()
            )


def test_full_turn_about_a_shared_direction_has_no_repeated_endpoint(
    sliders: tuple[Path, DexterousHandCfg],
) -> None:
    generator = _generator(
        sliders,
        approach_direction_samples=4,
        approach_deviation_angle=np.pi,
        approach_tolerance_deg=180,
    )
    query = _query()
    query["approach_direction"] = torch.tensor([[[0.0, 1.0, 0.0]]])
    for rows in generator.get_grasp_candidates(**query):
        assert rows.diagnostics["proposed"] == 24
        angles, counts = rows.roll_rad.unique(return_counts=True)
        torch.testing.assert_close(
            angles, torch.arange(4, dtype=angles.dtype) * (np.pi / 2)
        )
        assert counts.tolist() == [6] * 4


def test_projected_duplicates_use_best_alignment_and_check_each_approach(
    sliders: tuple[Path, DexterousHandCfg],
) -> None:
    query = _query()
    query["obj_poses"] = query["obj_poses"][:1]
    # X is parallel to every pair. The next two directions both project to
    # -Z but only the third aligns. +Z would approach from below the support.
    query["approach_direction"] = torch.tensor(
        [[1.0, 0.0, 0.0], [10.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]
    )
    g = _generator(
        sliders,
        approach_distance_m=0.08,
        support_plane=(0.0, 0.0, 1.0, 0.03),
        max_candidates=3,
    )
    rows = g.get_grasp_candidates(**query)[0]
    assert rows.diagnostics["proposed"] == 12
    assert rows.diagnostics["geometric"] == 6
    assert sum(v for k, v in rows.diagnostics.items() if k.startswith("support:")) == 6
    assert rows.approach_id.tolist() == [2] * 3
    assert (rows.object_from_palm[:, 2, 2] == -1).all()
    query["approach_direction"][0] = 0
    with pytest.raises(ValueError, match="nonzero"):
        g.get_grasp_candidates(**query)
