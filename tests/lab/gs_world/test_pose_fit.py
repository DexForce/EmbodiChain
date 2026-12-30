# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Optimizer contracts using a CPU differentiable pose-observation oracle."""

from __future__ import annotations

from dataclasses import replace
import json

import pytest
import torch

from embodichain.compute.geometry.lie import se3_exp
from embodichain.lab.gs_world import StateFrame, PinholeViews
from embodichain.lab.gs_world.gaussian_types import (
    GaussianImages,
    GaussianRenderState,
    GaussianViews,
)
from embodichain.lab.gs_world.pose_fit import fit_object_pose, apply_visual_poses


class PoseOracle:
    def render(self, frame, cameras, channels):
        matrix = frame.value.object_to_world
        rgb = matrix[:, :3, :].transpose(1, 2)[:, None]
        return frame.with_value(
            GaussianImages(
                {"rgb": rgb, "alpha": rgb.new_ones((2, 1, 4, 1))},
                cameras.cameras.view_ids,
                cameras.env_ids,
            )
        )


def test_fit_preserves_inputs_fixed_rows_and_final_diagnostics():
    initial = torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    initial.requires_grad_()
    truth = initial.detach().clone()
    truth[0] = se3_exp(initial.new_tensor([0.04, -0.02, 0.03, 0.05, -0.03, 0.02]))
    views = GaussianViews(
        PinholeViews(
            torch.eye(3).repeat(2, 1, 1),
            torch.eye(4).repeat(2, 1, 1),
            4,
            1,
            view_ids=("a", "b"),
        ),
        (0, 1),
    )
    frame = StateFrame("oracle", 4, 0.2, GaussianRenderState(initial))
    renderer = PoseOracle()
    reference = renderer.render(
        frame.with_value(GaussianRenderState(truth)), views, ("rgb", "alpha")
    )
    result = fit_object_pose(
        renderer,
        frame,
        views,
        reference,
        fit_rows=[0],
        steps=160,
        learning_rate=0.02,
        loss_tolerance=1e-10,
    )
    torch.testing.assert_close(
        initial.detach(), torch.eye(4, dtype=torch.float64).repeat(2, 1, 1)
    )
    torch.testing.assert_close(result.object_to_world[1], initial.detach()[1])
    assert initial.grad is None and result.object_to_world.grad_fn is None
    assert result.diagnostics["final_loss"] < result.diagnostics["initial_loss"]
    expected = (result.object_to_world[:, :3] - truth[:, :3]).square().mean().item()
    assert result.diagnostics["final_loss"] == pytest.approx(expected)
    assert (result.stream, result.step, result.time_s) == ("oracle", 4, 0.2)
    assert result.targets == ()
    json.dumps(result.to_dict(), allow_nan=False)
    with pytest.raises(ValueError, match="binding"):
        apply_visual_poses(object(), result, targets=[])
    with pytest.raises(ValueError, match="source frame"):
        fit_object_pose(renderer, frame, views, replace(reference, stream="other"))
    invalid = initial.detach().clone()
    invalid[0, 0, 0] = 2
    with pytest.raises(ValueError, match="non_rigid"):
        fit_object_pose(
            renderer, frame.with_value(GaussianRenderState(invalid)), views, reference
        )
