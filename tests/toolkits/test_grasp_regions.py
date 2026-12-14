# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

from __future__ import annotations


from unittest.mock import Mock
from types import SimpleNamespace

import pytest
import torch


from embodichain.toolkits.graspkit.pg_grasp._antipodal_backend import (
    _AntipodalMeshBackend,
)
from embodichain.toolkits.graspkit.pg_grasp.pose_generator import (
    AntipodalGraspPoseGenerator,
)
from embodichain.toolkits.graspkit.pg_grasp.fixed_geometry import (
    FixedGripperCollisionGeometry,
)
from embodichain.toolkits.graspkit.pg_grasp.regions import (
    for_axis_region,
    select_supported_end,
)


def backend(*, center_mode="centroid", body=None):
    result = object.__new__(_AntipodalMeshBackend)
    result._closing_geometry = None
    result._ranking_weights = (0.5, 0.5)
    result.device = torch.device("cpu")
    result.vertices = torch.tensor(
        [[-0.1, -0.1, 0.0], [0.1, 0.1, 0.0], [-0.1, 0.1, 1.0], [0.1, -0.1, 1.0]]
    )
    result._center_mode = center_mode
    values = torch.linspace(0.4, 0.6, 9) if body is None else torch.tensor(body)
    centers = torch.zeros(len(values) + 2, 3)
    centers[:, 2] = torch.cat((values, torch.tensor([0.95, 0.95])))
    offset = torch.tensor([0.05, 0.0, 0.0])
    result._hit_point_pairs = torch.stack((centers - offset, centers + offset), 1)
    result._max_deviation_angle = 0.35
    result._approach_alignment_angle = None
    result._approach_direction_samples = 4
    result._max_candidates = 500
    result._filter_ground_collision = False
    result._collision_threshold = 0.0
    result._collision_checker = Mock()
    result._collision_checker.query.side_effect = lambda _object, poses, **kwargs: (
        poses[:, 2, 3] > 0.9,
        torch.zeros(len(poses)),
    )
    result._antipodal_sampler = Mock()
    result._antipodal_sampler.sample.side_effect = AssertionError(
        "Do not annotate again."
    )
    return result


def query(instance, policy="mesh_extent", *, positive=True, axis=True):
    return instance.get_valid_grasp_poses(
        torch.eye(4),
        torch.tensor([0.0, 0.0, -1.0]),
        obj_longest_axis=torch.tensor([0.0, 0.0, 1.0]) if axis else None,
        is_positive_part=positive,
        axis_region_selector=(
            select_supported_end if policy == "supported_end" else None
        ),
    )


@pytest.mark.parametrize("positive", [True, False])
def test_empty_mesh_end_can_use_only_static_qualified_cached_support(positive):
    instance = backend()
    before = instance._hit_point_pairs.clone()
    assert query(instance, positive=positive)[0] is False
    valid, poses, widths, costs = query(instance, "supported_end", positive=positive)
    assert valid is True and torch.isfinite(costs).all()
    assert (widths > 0).all()
    if positive:
        assert (poses[:, 2, 3] > 0.53).all() and (poses[:, 2, 3] <= 0.6).all()
    else:
        assert (poses[:, 2, 3] < 0.47).all() and (poses[:, 2, 3] >= 0.4).all()
    assert torch.equal(instance._hit_point_pairs, before)
    instance._antipodal_sampler.sample.assert_not_called()


@pytest.mark.parametrize("center_mode", ["bounds", "centroid"])
def test_existing_legal_region_is_exact_fast_return_with_same_rng(center_mode):
    instance = backend(center_mode=center_mode, body=[0.75, 0.8, 0.85])
    torch.manual_seed(19)
    initial = torch.random.get_rng_state().clone()
    original = query(instance)
    expected_rng = torch.random.get_rng_state().clone()
    instance._collision_checker.query.reset_mock()
    torch.random.set_rng_state(initial)
    selected = query(instance, "supported_end")
    assert original[0] is selected[0] is True
    for left, right in zip(original[1:], selected[1:], strict=True):
        assert torch.equal(left, right)
    assert torch.equal(torch.random.get_rng_state(), expected_rng)
    instance._collision_checker.query.assert_called_once()
    assert not hasattr(instance, "last_diagnostics")


def test_collision_empty_original_reuses_exact_single_direction_draw_budget():
    instance = backend()
    torch.manual_seed(31)
    initial = torch.random.get_rng_state().clone()
    assert query(instance)[0] is False
    expected = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(initial)
    assert query(instance, "supported_end")[0] is True
    assert torch.equal(torch.random.get_rng_state(), expected)


def test_angle_empty_original_still_uses_at_most_one_declared_direction_group():
    instance = backend()
    torch.manual_seed(7)
    initial = torch.random.get_rng_state().clone()
    query(instance, axis=False)
    expected = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(initial)
    assert query(instance, "supported_end", positive=False)[0] is True
    assert torch.equal(torch.random.get_rng_state(), expected)


def test_support_domain_is_computed_before_top_k():
    instance = backend()
    instance._max_candidates = 1
    valid, poses, _, _ = query(instance, "supported_end")
    assert valid is True and len(poses) == 1
    assert poses[0, 2, 3] > 0.53


def test_all_static_rejected_never_reinterprets_invalid_pairs():
    instance = backend()
    instance._collision_checker.query.side_effect = lambda _object, poses, **kwargs: (
        torch.ones(len(poses), dtype=torch.bool),
        torch.zeros(len(poses)),
    )
    assert query(instance, "supported_end")[0] is False
    assert instance._collision_checker.query.call_count == 2


def test_multiple_direction_variants_of_one_support_center_are_degenerate():
    instance = backend(body=[0.5])
    assert query(instance, "supported_end")[0] is False


def test_unpartitioned_call_does_not_change_geometry_or_rng():
    instance = backend()
    torch.manual_seed(29)
    state = torch.random.get_rng_state().clone()
    original = query(instance, axis=False)
    expected = torch.random.get_rng_state().clone()
    torch.random.set_rng_state(state)
    selected = query(instance, "supported_end", axis=False)
    assert selected[0] is original[0]
    assert all(
        torch.equal(x, y) for x, y in zip(original[1:], selected[1:], strict=True)
    )
    assert torch.equal(torch.random.get_rng_state(), expected)


@pytest.mark.parametrize("policy", ["", "whole_mesh", True, None])
def test_unknown_policy_fails_before_candidate_processing(policy):
    instance = backend()
    with pytest.raises(ValueError, match="axis_region_policy"):
        for_axis_region(Mock(), policy)
    instance._collision_checker.query.assert_not_called()


@pytest.mark.parametrize("method", ["get_valid_grasp_poses", "get_grasp_candidates"])
@pytest.mark.parametrize("policy", ["mesh_extent", "supported_end"])
def test_service_policy_is_per_call_and_default_preserves_legacy_keyword_shape(
    method, policy
):
    generator = AntipodalGraspPoseGenerator(
        model_id="parallel_jaw",
        min_opening_width=0.001,
        max_opening_width=0.1,
        collision_geometry=FixedGripperCollisionGeometry(
            torch.zeros(1, 3), {"grasp_from_tcp": torch.eye(4).tolist()}
        ),
    )
    prepared = Mock(device=torch.device("cpu"))
    prepared.get_valid_grasp_poses.return_value = (
        True,
        torch.eye(4)[None],
        torch.tensor([0.04]),
        torch.zeros(1),
    )
    generator._backend = Mock(return_value=prepared)
    getattr(generator, method)(
        mesh_vertices=torch.zeros(3, 3),
        mesh_triangles=torch.tensor([[0, 1, 2]], dtype=torch.int32),
        obj_poses=torch.eye(4)[None],
        approach_direction=torch.tensor([0.0, 0.0, -1.0]),
        axis_region_selector=(
            select_supported_end if policy == "supported_end" else None
        ),
    )
    forwarded = prepared.get_valid_grasp_poses.call_args.kwargs
    if policy == "mesh_extent":
        assert "axis_region_selector" not in forwarded
    else:
        assert forwarded["axis_region_selector"] is select_supported_end
    assert not hasattr(generator.algorithm_cfg, "axis_region_selector")


def test_region_selector_sees_only_collision_qualified_candidates_before_top_k():
    instance = backend()
    instance._max_candidates = 1
    observed = []

    def selector(**values):
        centers = values["centers"]
        assert len(centers) > 1
        assert (centers[:, 2] <= 0.6).all()
        observed.append(centers.clone())
        return select_supported_end(**values)

    success, poses, _, _ = instance.get_valid_grasp_poses(
        torch.eye(4),
        torch.tensor([0.0, 0.0, -1.0]),
        obj_longest_axis=torch.tensor([0.0, 0.0, 1.0]),
        axis_region_selector=selector,
    )
    assert success and len(poses) == 1
    assert len(observed) == 1


def test_candidate_counts_cover_nms_collision_and_ranking_for_each_object_pose():
    # Three body pairs plus two identical pairs above the collision boundary.
    prepared = backend(body=[0.3, 0.5, 0.7])
    prepared._approach_direction_samples = 1
    prepared._max_candidates = 1
    generator = AntipodalGraspPoseGenerator(
        model_id="parallel_jaw",
        min_opening_width=0.001,
        max_opening_width=0.1,
        collision_geometry=FixedGripperCollisionGeometry(
            torch.zeros(1, 3), {"grasp_from_tcp": torch.eye(4).tolist()}
        ),
    )
    generator._backend = Mock(return_value=prepared)
    placements = torch.eye(4).repeat(3, 1, 1)
    placements[1, 2, 3] = 1.0  # All four NMS representatives collide.
    placements[2, :3, :3] = torch.tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    inputs = dict(
        mesh_vertices=prepared.vertices,
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        obj_poses=placements,
        approach_direction=torch.tensor([0.0, 0.0, -1.0]),
    )
    baseline = generator.get_grasp_candidates(**inputs)
    counts = []
    rows = generator.get_grasp_candidates(**inputs, diagnostics=counts)
    assert counts == [
        dict(sampled_poses=5, collision_tested=4, collision_passed=3, eligible_poses=3),
        dict(sampled_poses=5, collision_tested=4, collision_passed=0, eligible_poses=0),
        dict(sampled_poses=0, collision_tested=0, collision_passed=0, eligible_poses=0),
    ]
    # Only one pose fits the return budget. Failure sentinels do not add a pose.
    assert [costs.isfinite().sum().item() for _, _, costs in rows] == [1, 0, 0]
    for before, after in zip(baseline, rows, strict=True):
        torch.testing.assert_close(before, after)


def test_hard_alignment_preserves_contact_pair_identity_for_region_selection(
    monkeypatch,
):
    instance = backend()
    instance._approach_alignment_angle = 0.05
    instance._approach_direction_samples = 1

    def proposals(_axes, _approach, centers):
        poses = torch.eye(4).repeat(len(centers), 1, 1)
        poses[:, :3, 3] = centers
        downward = centers[:, 2] >= 0.5
        poses[downward, 1, 1] = -1
        poses[downward, 2, 2] = -1
        return poses

    monkeypatch.setattr(
        _AntipodalMeshBackend,
        "_grasp_pose_from_approach_direction",
        staticmethod(proposals),
    )
    observed = []

    def selector(**values):
        # Each surviving pose must still identify its own original contacts,
        # even when hard eligibility removed earlier candidate rows.
        torch.testing.assert_close(
            values["centers"], values["pair_centers"][values["pair_ids"]]
        )
        observed.append(values["centers"])
        return select_supported_end(**values)

    success, poses, _, _ = instance.get_valid_grasp_poses(
        torch.eye(4),
        torch.tensor([0.0, 0.0, -1.0]),
        obj_longest_axis=torch.tensor([0.0, 0.0, 1.0]),
        axis_region_selector=selector,
    )
    assert success and len(observed) == 1
    assert (poses[:, 2, 3] > 0.55).all()


@pytest.mark.parametrize("invalid", ["mask_shape", "mask_dtype", "center_nonfinite"])
def test_region_selector_rejects_invalid_selection(invalid):
    instance = backend()

    def selector(**values):
        mask, center = select_supported_end(**values)
        if invalid == "mask_shape":
            mask = mask[:-1]
        elif invalid == "mask_dtype":
            mask = mask.float()
        else:
            center = center * float("nan")
        return mask, center

    with pytest.raises(ValueError, match="Region selector"):
        instance.get_valid_grasp_poses(
            torch.eye(4),
            torch.tensor([0.0, 0.0, -1.0]),
            obj_longest_axis=torch.tensor([0.0, 0.0, 1.0]),
            axis_region_selector=selector,
        )


def test_opening_envelope_filters_after_ranking_and_owns_selected_rows():
    from embodichain.toolkits.graspkit import ParallelJawGraspPoseGenerator
    from embodichain.toolkits.graspkit.pg_grasp.opening import (
        OpeningEnvelopeGraspPoseGenerator,
    )

    delegate = Mock(spec=ParallelJawGraspPoseGenerator)
    delegate.gripper_data = {
        "model_id": "test",
        "max_opening_width": 0.08,
        "min_opening_width": 0.001,
    }
    poses = torch.eye(4).expand(3, 4, 4).clone()
    poses[:, 0, 3] = torch.tensor([0.0, 0.05, 0.01])
    costs = torch.tensor([3.0, 1.0, 2.0])
    delegate.get_valid_grasp_poses.return_value = [(poses, costs)]
    wrapped = OpeningEnvelopeGraspPoseGenerator(delegate)
    inputs = dict(
        mesh_vertices=torch.tensor([[-0.01, 0.0, 0.0], [0.01, 0.0, 0.0]]),
        mesh_triangles=torch.tensor([[0, 1, 1]]),
        obj_poses=torch.eye(4)[None],
        approach_direction=torch.tensor([0.0, 0.0, -1.0]),
    )
    actual = wrapped.get_valid_grasp_poses(**inputs)[0]
    assert actual[1].tolist() == [3.0, 2.0]
    assert torch.equal(actual[0], poses[[0, 2]])
    poses[:, 0, 3] = 1.0
    costs.fill_(9.0)
    assert actual[1].tolist() == [3.0, 2.0]
    failed = wrapped.get_valid_grasp_poses(**inputs)[0]
    assert failed[0].shape == (1, 4, 4) and torch.isfinite(failed[0]).all()
    assert torch.isinf(failed[1]).all()
