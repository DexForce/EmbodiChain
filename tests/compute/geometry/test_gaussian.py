# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Known-point and numerical gradient checks for Gaussian placement."""

from __future__ import annotations

import pytest
import torch

from embodichain.compute.geometry.gaussian import transform_gaussian_geometry
from embodichain.compute.geometry.lie import se3_exp


def test_rigid_placement_scales_once_and_uses_wxyz():
    xyz = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    scales = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float64)
    q = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    t = torch.tensor(
        [
            [0.0, -1.0, 0.0, 5.0],
            [1.0, 0.0, 0.0, 7.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )
    x, s, r = transform_gaussian_geometry(xyz, scales, q, t, xyz.new_tensor(2.0))
    torch.testing.assert_close(x, xyz.new_tensor([[5.0, 9.0, 2.0]]))
    torch.testing.assert_close(s, scales * 2)
    torch.testing.assert_close(r, xyz.new_tensor([[2**-0.5, 0.0, 0.0, 2**-0.5]]))
    t[0, 0] = 0.2
    with pytest.raises(ValueError, match="rigid"):
        transform_gaussian_geometry(xyz, scales, q, t, xyz.new_tensor(1.0))


def test_pose_scale_and_point_gradients_match_central_differences():
    xyz = torch.tensor(
        [[0.1, -0.2, 0.3], [-0.2, 0.1, 0.2]], dtype=torch.float64, requires_grad=True
    )
    scales = torch.tensor(
        [[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]], dtype=torch.float64, requires_grad=True
    )
    q = torch.tensor(
        [[1.0, 0.1, 0.2, -0.1], [0.9, -0.2, 0.1, 0.3]],
        dtype=torch.float64,
        requires_grad=True,
    )
    twist = torch.tensor(
        [0.1, 0.2, -0.1, 0.2, -0.1, 0.3], dtype=torch.float64, requires_grad=True
    )
    scale = torch.tensor(1.2, dtype=torch.float64, requires_grad=True)

    def forward(x, s, rotation, delta, uniform):
        return transform_gaussian_geometry(x, s, rotation, se3_exp(delta), uniform)

    assert torch.autograd.gradcheck(forward, (xyz, scales, q, twist, scale))
