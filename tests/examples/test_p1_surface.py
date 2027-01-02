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

"""CPU checks for AutoMate contact, independent of the production mesh pack."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import trimesh

from examples.learning.diff_mujoco_rl.tasks.assembly_contact import PartBatch
from examples.learning.diff_mujoco_rl.tasks.p1_surface import P1Surface

pytestmark = pytest.mark.no_sim


def _fixture(
    tmp_path: Path, points: list[list[float]], *, cavity: bool = False
) -> tuple[PartBatch, Path]:
    outer = trimesh.creation.box(extents=[0.010] * 3)
    if cavity:
        outer.invert()
        outer = trimesh.util.concatenate(
            [trimesh.creation.box(extents=[0.018] * 3), outer]
        )
    bank = np.asarray(points, dtype=np.float32)[None, None, :, :]
    pack = tmp_path / "fixture.npz"
    np.savez(
        pack,
        points=bank,
        names=["socket"],
        closed=[True],
        vsocket=outer.vertices.astype("f"),
        fsocket=outer.faces.astype("i").ravel(),
    )
    part = object.__new__(PartBatch)
    part.names = ["socket"]
    part.smooth = False
    part.offset = torch.zeros(3)
    part.index = torch.zeros(1, dtype=torch.long)
    part.points = torch.from_numpy(bank[:, :, 0].copy())
    return part, pack


def test_extra_witness_catches_a_missed_wall_once(tmp_path: Path) -> None:
    # A clear anchor and a second point 0.9 mm through the top surface.
    p = [0.002, 0.001, 0.0041]
    parts, pack = _fixture(tmp_path, [[0.002, 0.001, 0.006], p, p, p])
    pose = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    goal = torch.zeros(3)
    velocity = torch.zeros((1, 6))
    assert (
        P1Surface(parts, pack, samples_per_support=1).peak_depth(pose, goal).item() == 0
    )
    reference = None
    for count in [2, 4]:
        m = P1Surface(parts, pack, samples_per_support=count)
        result = m.contact(pose, velocity, goal)
        wrench, load, depth, gap = result
        torch.testing.assert_close(m.peak_depth(pose, goal), depth)
        assert depth.item() == pytest.approx(0.0009, abs=1.0e-8)
        assert gap.item() == pytest.approx(-0.0009, abs=1.0e-8)
        assert load.item() == pytest.approx(8.55, abs=1.0e-4)
        torch.testing.assert_close(
            wrench,
            torch.tensor([[0.0, 0.0, 8.55, 0.00855, -0.0171, 0.0]]),
            atol=2.0e-5,
            rtol=1.0e-5,
        )
        if reference is not None:
            for old, new in zip(reference, result, strict=True):
                torch.testing.assert_close(old, new, rtol=0, atol=0)
        reference = result


@pytest.mark.parametrize("point", [[0.0053, 0.0054, 0.001], [0.0053, 0.0054, 0.0052]])
def test_inner_edge_and_vertex_wrench_derivatives(
    tmp_path: Path, point: list[float]
) -> None:
    # A convex cavity inside a larger solid creates concave contact features.
    parts, pack = _fixture(tmp_path, [point, point], cavity=True)
    model = P1Surface(parts, pack, samples_per_support=2)
    target = torch.zeros(3)
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], requires_grad=True)
    vel = torch.tensor([[0.003, -0.002, 0.004, 0.1, -0.2, 0.3]], requires_grad=True)
    dq = torch.tensor([[1.0e-6, -1.5e-6, 0.7e-6, 0.0, 0.0001, 0.0002, -0.0001]])
    dv = torch.tensor([[0.00001, -0.00001, 0.00002, 0.0003, -0.0006, 0.0005]])

    def objective(pose: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
        wrench, load, depth, _ = model.contact(pose, speed, target)
        assert depth.item() > 0
        return wrench[0, 0] - 0.3 * wrench[0, 1] + 0.2 * load[0] + 5 * wrench[0, 5]

    grad = torch.autograd.grad(objective(q, vel), (q, vel))
    for a, b in [(dq, torch.zeros_like(dv)), (torch.zeros_like(dq), dv)]:
        analytic = (grad[0] * a).sum() + (grad[1] * b).sum()
        fd = (objective(q + a, vel + b) - objective(q - a, vel - b)) * 0.5
        assert abs(fd.item()) > 1.0e-4
        assert analytic.item() == pytest.approx(fd.item(), rel=0.004, abs=1.0e-5)


def test_rejects_stale_anchor_or_invalid_budget(tmp_path: Path) -> None:
    parts, pack = _fixture(tmp_path, [[0.002, 0.0, 0.006], [0.002, 0.0, 0.004]])
    with pytest.raises(ValueError, match="matching fitted"):
        P1Surface(parts, pack, samples_per_support=3)
    parts.points.add_(0.001)
    with pytest.raises(ValueError, match="matching fitted"):
        P1Surface(parts, pack, samples_per_support=2)
