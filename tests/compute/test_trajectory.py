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

"""Tests for distance-based trajectory interpolation utilities."""

from __future__ import annotations

import pytest
import torch
import warp as wp

from embodichain.compute.trajectory import (
    interpolate_minimum_jerk,
    interpolate_with_distance,
    resample_with_distance,
)


@pytest.mark.parametrize("batch_size", [1, 8, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_torch_distance_resampling_preserves_dtype_and_duplicate_endpoints(
    monkeypatch: pytest.MonkeyPatch, batch_size: int, dtype: torch.dtype
) -> None:
    def reject_warp(*args, **kwargs):
        pytest.fail("The Torch backend must not enter Warp.")

    monkeypatch.setattr(wp, "from_torch", reject_warp)
    # A very short segment must still interpolate across its full distance.
    # Float64 also keeps an offset that would disappear in a float32 cast.
    offset = 1.0 if dtype == torch.float64 else 0.0
    path = torch.tensor(
        [
            [
                [offset, 0.0],
                [offset, 0.0],
                [offset + 1.0e-9, 0.0],
                [offset + 1.0e-9, 0.0],
            ]
        ],
        dtype=dtype,
    ).expand(batch_size, -1, -1)
    path = path.transpose(1, 2).contiguous().transpose(1, 2)

    result = resample_with_distance(path, 5, device="cpu", backend="torch")

    assert result.dtype == dtype
    expected = torch.linspace(offset, offset + 1.0e-9, 5, dtype=dtype)
    torch.testing.assert_close(
        result[..., 0], expected.expand(batch_size, -1), rtol=0, atol=1.0e-15
    )
    assert torch.equal(result[:, 0], path[:, 0])
    assert torch.equal(result[:, -1], path[:, -1])


@pytest.mark.parametrize("point_count", [1, 3])
def test_torch_distance_resampling_repeats_stationary_paths(point_count: int) -> None:
    path = torch.tensor([[[1.0, 2.0]]], dtype=torch.float64).expand(2, point_count, -1)

    result = resample_with_distance(path, 5, device="cpu", backend="torch")

    torch.testing.assert_close(result, path[:, :1].expand(-1, 5, -1))
    result[0, 0, 0] = 9.0
    assert path[0, 0, 0] == 1.0


@pytest.mark.parametrize("shape, count", [((0, 3, 2), 5), ((2, 0, 3), 0)])
def test_torch_distance_resampling_preserves_empty_axes(shape, count: int) -> None:
    path = torch.empty(shape, dtype=torch.float64)
    result = resample_with_distance(path, count, device="cpu", backend="torch")
    assert result.shape == (shape[0], count, shape[2])
    assert result.dtype == path.dtype


def test_minimum_jerk_expands_sample_count_and_preserves_limits() -> None:
    keyframes = torch.tensor([[[0.0], [1.0], [0.5]]])
    step_dt = 0.05

    result = interpolate_minimum_jerk(
        keyframes,
        minimum_sample_count=5,
        step_dt=step_dt,
        velocity_limit=0.5,
        acceleration_limit=1.0,
    )

    assert result.shape[1] > 5
    assert torch.equal(result[:, :1], keyframes[:, :1])
    assert torch.equal(result[:, -1:], keyframes[:, -1:])
    assert any(
        torch.equal(result[:, index], keyframes[:, 1])
        for index in range(1, result.shape[1] - 1)
    )
    interval_velocity = result.diff(dim=1) / step_dt
    interval_acceleration = interval_velocity.diff(dim=1) / step_dt
    assert interval_velocity.abs().max() <= 0.5 + 1.0e-5
    assert interval_acceleration.abs().max() <= 1.0 + 1.0e-4


def test_minimum_jerk_uses_sample_count_as_a_lower_bound() -> None:
    result = interpolate_minimum_jerk(
        torch.tensor([[[0.0], [0.01]]]),
        minimum_sample_count=20,
        step_dt=0.1,
        velocity_limit=1.0,
        acceleration_limit=2.0,
    )

    assert result.shape == (1, 20, 1)


def test_minimum_jerk_validates_dense_float32_output_derivatives() -> None:
    step_dt = 0.001
    velocity_limit = 0.2
    acceleration_limit = 0.5

    result = interpolate_minimum_jerk(
        torch.tensor([[[0.0], [1.0]]], dtype=torch.float32),
        minimum_sample_count=3,
        step_dt=step_dt,
        velocity_limit=velocity_limit,
        acceleration_limit=acceleration_limit,
    )

    interval_velocity = result.diff(dim=1) / step_dt
    boundary_acceleration = (
        torch.cat(
            [
                interval_velocity[:, :1],
                interval_velocity.diff(dim=1),
                -interval_velocity[:, -1:],
            ],
            dim=1,
        )
        / step_dt
    )
    assert torch.all(result.diff(dim=1) >= 0.0)
    assert interval_velocity.abs().max() <= velocity_limit * (1.0 + 1.0e-5)
    assert boundary_acceleration.abs().max() <= acceleration_limit * (1.0 + 1.0e-5)


def test_minimum_jerk_allows_only_stationary_zero_speed_joints() -> None:
    keyframes = torch.tensor([[[0.0, 0.0], [0.0, 1.0]]])

    result = interpolate_minimum_jerk(
        keyframes,
        minimum_sample_count=3,
        step_dt=0.05,
        velocity_limit=torch.tensor([0.0, 0.2]),
        acceleration_limit=0.5,
    )

    assert torch.equal(result[..., 0], torch.zeros_like(result[..., 0]))
    with pytest.raises(ValueError, match="zero-velocity joint"):
        interpolate_minimum_jerk(
            torch.tensor([[[0.0, 0.0], [0.1, 1.0]]]),
            minimum_sample_count=3,
            step_dt=0.05,
            velocity_limit=torch.tensor([0.0, 0.2]),
            acceleration_limit=0.5,
        )


def test_minimum_jerk_rejects_unbounded_interval_requests() -> None:
    with pytest.raises(ValueError, match="exceeding the safety limit"):
        interpolate_minimum_jerk(
            torch.tensor([[[0.0], [1.0]]]),
            minimum_sample_count=3,
            step_dt=0.01,
            velocity_limit=1.0e-12,
            acceleration_limit=1.0,
        )


def test_minimum_jerk_rejects_oversized_requested_sample_count() -> None:
    with pytest.raises(ValueError, match="exceeding the safety limit"):
        interpolate_minimum_jerk(
            torch.tensor([[[0.0], [0.0]]]),
            minimum_sample_count=10_002,
            step_dt=0.01,
            velocity_limit=1.0,
            acceleration_limit=1.0,
        )


def test_interpolate_with_distance_preserves_intermediate_keyframe() -> None:
    keyframes = torch.tensor([[[0.0], [1.0], [3.0]]])

    result = interpolate_with_distance(keyframes, interp_num=5, device="cpu")

    # One interval is reserved per segment; the two remaining intervals are
    # split evenly by largest remainder for segment lengths one and two.
    expected = torch.tensor([[[0.0], [0.5], [1.0], [2.0], [3.0]]])
    assert torch.equal(result, expected)


def test_interpolate_with_distance_allocates_each_batch_independently() -> None:
    keyframes = torch.tensor(
        [
            [[0.0], [1.0], [4.0]],
            [[0.0], [3.0], [4.0]],
        ]
    )

    result = interpolate_with_distance(keyframes, interp_num=6, device="cpu")

    expected = torch.tensor(
        [
            [[0.0], [0.5], [1.0], [2.0], [3.0], [4.0]],
            [[0.0], [1.0], [2.0], [3.0], [3.5], [4.0]],
        ]
    )
    assert torch.equal(result, expected)


def test_interpolate_with_distance_retains_duplicate_keyframes() -> None:
    keyframes = torch.tensor([[[0.0], [0.0], [1.0]]])

    result = interpolate_with_distance(keyframes, interp_num=4, device="cpu")

    expected = torch.tensor([[[0.0], [0.0], [0.5], [1.0]]])
    assert torch.equal(result, expected)


def test_interpolate_with_distance_rejects_insufficient_samples() -> None:
    keyframes = torch.tensor([[[0.0], [1.0], [3.0]]])

    with pytest.raises(ValueError, match="at least the number of keyframes"):
        interpolate_with_distance(keyframes, interp_num=2, device="cpu")


def test_interpolate_with_distance_repeats_single_keyframe() -> None:
    keyframes = torch.tensor([[[2.0, 3.0]]])

    result = interpolate_with_distance(keyframes, interp_num=3, device="cpu")

    expected = keyframes.expand(-1, 3, -1)
    assert torch.equal(result, expected)


@pytest.mark.gpu
def test_interpolate_with_distance_preserves_keyframes_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    keyframes = torch.tensor([[[0.0], [1.0], [3.0]]], device="cuda:0")

    result = interpolate_with_distance(keyframes, interp_num=5, device="cuda:0")

    expected = torch.tensor([[[0.0], [0.5], [1.0], [2.0], [3.0]]], device="cuda:0")
    assert torch.equal(result, expected)


def test_resample_with_distance_allows_path_downsampling() -> None:
    wp.init()
    path = torch.tensor([[[0.0], [1.0], [3.0]]])

    result = resample_with_distance(path, interp_num=2, device="cpu")

    expected = torch.tensor([[[0.0], [3.0]]])
    assert torch.equal(result, expected)


def test_resample_with_distance_falls_back_when_warp_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]])

    def fail_from_torch(_trajectory: torch.Tensor) -> None:
        raise RuntimeError("Warp runtime unavailable")

    monkeypatch.setattr(wp, "from_torch", fail_from_torch)

    result = resample_with_distance(path, interp_num=3, device="cpu")

    expected = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]])
    assert torch.equal(result, expected)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)]
)
def test_warp_trajectory_preserves_endpoints_and_applies_batched_keyframes(
    device: str,
) -> None:
    from embodichain.compute.trajectory import warp_trajectory_qpos

    wp.init()
    trajectory = torch.tensor([[0.0], [1.0], [2.0]])
    indices = torch.tensor([1])
    keyframes = torch.tensor([[[3.0]], [[5.0]]])
    result = warp_trajectory_qpos(trajectory, indices, keyframes, device=device)

    expected = torch.tensor(
        [[[0.0], [3.0], [2.0]], [[0.0], [5.0], [2.0]]], device=device
    )
    assert torch.equal(result, expected)


def test_interpolate_with_nums_preserves_zero_sample_segment_endpoints() -> None:
    from embodichain.compute.trajectory import interpolate_with_nums

    keyframes = torch.tensor([[[0.0], [2.0], [4.0]]])
    result = interpolate_with_nums(keyframes, [0, 2], device="cpu")
    assert torch.equal(result, torch.tensor([[[0.0], [2.0], [3.0], [4.0]]]))


def test_velocity_grid_keeps_ordered_endpoints_and_rejects_short_duration():
    from embodichain.compute.trajectory.interpolation import interpolate_velocity_grid

    keys = torch.tensor([[[0.0, 0.0], [0.5, 0.1], [0.5, 0.5]]])
    limits = torch.tensor([[1.0, 2.0]])
    values, intervals = interpolate_velocity_grid(keys, 11, limits, 0.1)
    # Required edge intervals are 5 and 2; three spare intervals split 2 then 1.
    assert intervals.tolist() == [7, 3]
    assert torch.equal(values[:, [0, 7, 10]], keys)
    assert bool((values.diff(dim=1).abs() <= limits[:, None] * 0.1 + 1e-7).all())
    with pytest.raises(ValueError, match="cannot fit"):
        interpolate_velocity_grid(keys, 7, limits, 0.1)


def test_joint_velocity_diagnostics_keep_worst_row_operands_without_accepting_it():
    from embodichain.compute.trajectory.limits import (
        joint_velocity_diagnostics,
        joint_velocity_validity,
    )

    positions = torch.tensor(
        [[[0.0, 0.0], [0.3, 0.2], [0.5, 0.4]], [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]]]
    )
    intervals = torch.tensor([[0.0, 0.1, 0.2], [0.0, 0.0, 1.0]])
    limits = torch.ones((2, 2))
    first, second = joint_velocity_diagnostics(positions, intervals, limits)
    assert (first["env_id"], first["frame"], first["control_joint_index"]) == (0, 1, 0)
    assert first["previous_qpos"] == 0.0
    assert first["next_qpos"] == pytest.approx(0.3)
    assert first["dt"] == pytest.approx(0.1)
    assert first["speed_ratio"] == pytest.approx(3.0)
    assert (second["env_id"], second["frame"], second["control_joint_index"]) == (
        1,
        1,
        1,
    )
    assert second["dt"] == 0.0 and second["speed_ratio"] is None
    assert joint_velocity_validity(positions, intervals, limits).tolist() == [
        False,
        False,
    ]


def test_trapezoidal_batch_stops_at_reversals_and_preserves_stationary_axes() -> None:
    """One time grid covers triangular and cruising moves, even at a reversal."""
    from embodichain.compute.trajectory.interpolation import _interpolate_joint_segments

    path = torch.tensor(
        [
            [[0.0, 1.0, 1.0, 0.97], [0.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.3, 0.3, 0.2], [1.0, 1.0, 1.0, 1.0]],
        ],
        dtype=torch.float64,
    ).transpose(1, 2)
    dt = 0.02
    result = _interpolate_joint_segments(
        path,
        4,
        dt,
        torch.tensor([1.0, 0.0]),
        torch.tensor([2.0, 1.0]),
        trapezoidal=True,
    )
    torch.testing.assert_close(result[:, 0], path[:, 0])
    torch.testing.assert_close(result[:, -1], path[:, -1])
    assert (result == path[:, 1:2]).all(dim=2).all(dim=0).sum() >= 2
    velocity = (
        torch.cat((result[:, :1], result, result[:, -1:]), dim=1).diff(dim=1) / dt
    )
    assert velocity.abs().max() <= 1.0 + 1.0e-9
    assert (velocity[:, :, 1] == 0.0).all()
    assert velocity.diff(dim=1).abs().max() / dt <= 2.0 + 1.0e-9
