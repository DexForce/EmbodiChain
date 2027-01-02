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

"""AutoMate travel, plug-frame semantics, and missed penetration regression."""

from __future__ import annotations

from math import cos, sin
import os
from pathlib import Path

import pytest
import torch

from examples.learning.diff_mujoco_rl.tasks.p0_automate import (
    _stroke,
    automate_pose_test,
    _fit_contact,
)
from examples.learning.diff_mujoco_rl.tasks.assembly_contact import PartBatch
from examples.learning.diff_mujoco_rl.tasks.lift_models import ASSETS

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize("removal", [True, False])
def test_stroke_leaves_hold_time_and_zero_request_never_advances(removal: bool) -> None:
    travel = torch.tensor([0.07, 0.07, 0.007])
    start = torch.zeros_like(travel) if removal else travel + 0.0012
    cmd = torch.stack((start, torch.zeros_like(start)), 1)
    action = torch.zeros(3, 5)
    action[0, 2] = -0.9 if removal else 0.9
    action[2, 2] = action[0, 2]
    for t in range(143):
        z, yaw = _stroke(cmd, action, travel, removal)
        cmd = torch.stack((z, yaw), 1)
        if t == 0:
            # Short stroke retains the original 0.06 + 0.40 mm gain.
            assert abs((z[2] - start[2]).item()) == pytest.approx(
                0.9 * 0.00046, abs=1.0e-7
            )
    assert z[1] == start[1]
    assert z[0] >= travel[0] if removal else abs(z[0]) < 0.0008


def test_reference_uses_tilted_plug_origin_and_strict_height_bounds() -> None:
    # A tilted plug whose physical base is centered at 5 mm. Rotating
    # about the carrier instead would put the base ~17 mm off axis.
    q = torch.zeros(5, 4, dtype=torch.float64)
    q[:, 0] = 1.0
    q[0, 0] = cos(0.125)
    q[0, 2] = sin(0.125)
    offset = q.new_tensor([0.0, 0.0, 0.068])
    carrier = q.new_zeros((5, 3))
    carrier[:, 2] = q.new_tensor([0.005, 0.0, 0.010, 0.005, 0.011])
    carrier[0] += q.new_tensor([0.068 * sin(0.25), 0.0, 0.068 * (cos(0.25) - 1)])
    carrier[3, 0] = 0.016
    travel = q.new_full((5,), 0.010)
    assembly, height, error = automate_pose_test(
        carrier, q, offset, travel, removal=False
    )
    assert assembly.tolist() == [True, False, False, False, False]
    assert height[0].item() == pytest.approx(0.005)
    assert 0.012 < error[0] < 0.015
    remove, _, _ = automate_pose_test(carrier, q, offset, travel, removal=True)
    assert remove.tolist() == [False, False, True, False, True]


def test_supplement_detects_remote_shoulder_without_vetoing_aligned_pose() -> None:
    pack = Path(
        os.environ.get("P0_AUTOMATE_ASSET", ASSETS / "contact" / "automate_p0.npz")
    )
    if not pack.is_file():
        pytest.skip("Requires the AutoMate packs and the prepared P0 supplement")
    batch = PartBatch(ASSETS / "contact", "disassemble", 100, torch.device("cpu"))
    i = batch.names.index("00470")
    pose = torch.zeros(100, 7)
    pose[:, 3] = 1
    pose[i, :3] = torch.tensor([-0.00005, 0.000235, 0.00208])
    pose[i, 3:] = torch.tensor([0.999954, -0.00004, 0.001353, 0.009447])
    velocity = torch.zeros(100, 6)
    goal = torch.zeros(3)
    old = batch.contact(pose, velocity, goal)[2]
    assert old[i] < 0.0008
    _fit_contact(batch, pack)
    new = batch.contact(pose, velocity, goal)[2]
    assert new[i] > 0.0008
    pose[i] = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert batch.contact(pose, velocity, goal)[2][i] < 0.0008


def test_dtw_reference_interval_and_current_gradient() -> None:
    """Check both a repeated waypoint and a nontrivial exclusive stop index."""
    from examples.learning.diff_mujoco_rl.tasks.p0_automate_score import _imitation
    import warp as wp

    wp.init()
    ref = torch.zeros(2, 9, 3)
    ref[:, :, 0] = torch.arange(9) * 0.01
    history = torch.zeros(2, 10, 3)
    history[:, :, 0] = 0.03
    current = torch.tensor(
        [[0.028, 0.002, 0.003], [0.069, 0.002, 0.003]], requires_grad=True
    )
    score = _imitation(ref, history, current)
    actual = torch.autograd.grad(score.sum(), current)[0]
    targets = []
    for k, length in enumerate([0, 4]):
        trajectory = torch.cat([history[k, 1:], current[k, None]], 0)
        segment = ref[k, 3 : 3 + length] if length else ref[k, 3:4].expand(2, 3)
        inf = ref.new_tensor(float("inf"))
        row = [ref.new_tensor(0.0)] + [inf] * len(segment)
        for x in trajectory:
            nxt = [inf]
            for j, y in enumerate(segment):
                prev = torch.stack([row[j], row[j + 1], nxt[-1]])
                nxt.append(
                    (x - y).square().sum() - 0.01 * torch.logsumexp(-prev / 0.01, 0)
                )
            row = nxt
        targets.append((1 - torch.tanh(row[-1])) * (1 - 3 / 9))
    expected = torch.stack(targets)
    adj = torch.autograd.grad(expected.sum(), current)[0]
    torch.testing.assert_close(score, expected, rtol=0, atol=1e-6)
    torch.testing.assert_close(actual, adj, rtol=0, atol=1e-6)


def test_goal_surface_exterior_gradient_and_floor(tmp_path: Path) -> None:
    """The score is bounded inside and follows -log(distance) outside."""
    import trimesh
    import numpy as np
    from examples.learning.diff_mujoco_rl.tasks.p0_automate_score import AutoMateScore

    cube = trimesh.creation.box([0.01] * 3)
    path = tmp_path / "test.npz"
    np.savez(
        path,
        pointsA=cube.vertices.astype("f"),
        facesA=cube.faces.ravel().astype("i"),
        samplesA=np.array([[0.005, 0.0, 0.0]], dtype="f"),
        pathA=np.zeros((128, 3), "f"),
    )
    m = AutoMateScore(path, ["A"], torch.tensor([0, 0]))
    roots = torch.tensor([[0.01, 0, 0], [-0.005, 0, 0]], requires_grad=True)
    out = m.surface(roots, torch.eye(3).repeat(2, 1, 1))
    grad = torch.autograd.grad(out.sum(), roots)[0]
    torch.testing.assert_close(out, -torch.tensor([0.01, 1.0e-6]).log())
    torch.testing.assert_close(
        grad, torch.tensor([[-100.0, 0, 0], [0.0, 0, 0]]), atol=1.0e-4, rtol=1.0e-6
    )


def test_random_carrier_target_needs_clearance_and_feedback() -> None:
    """A straight lift can clear the socket while missing the requested endpoint."""
    from examples.learning.diff_mujoco_rl.tasks.refined_automate import _carry_terms

    goal = torch.tensor([[0.00045, 0.0]]).expand(4, -1)
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.012],
            [0.00045, 0.0, 0.009],
            [0.00045, 0.0, 0.012],
            [0.00080, 0.0, 0.012],
        ],
        requires_grad=True,
    )
    bonus, valid = _carry_terms(pos, torch.full((4,), 0.010), goal)
    assert valid.tolist() == [False, False, True, False]
    assert bonus[1] == 0 and bonus[2] == 8
    dz = torch.autograd.grad(bonus.sum(), pos)[0]
    assert dz[0, 0] > 0 and dz[3, 0] < 0
    assert torch.count_nonzero(dz[1]) == 0
