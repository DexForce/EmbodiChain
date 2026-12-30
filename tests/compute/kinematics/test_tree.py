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

"""Tree kinematics contracts on an analytically solvable branched model."""

from __future__ import annotations

import math
import pytest
import torch

from embodichain.compute.kinematics.tree import TreeKinematics

URDF = """<robot name="branched">
<link name="base"/><link name="arm"/><link name="tip"/><link name="slider"/>
<joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/>
<origin xyz="1 0 0"/><axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14"/></joint>
<joint name="fixed" type="fixed"><parent link="arm"/><child link="tip"/><origin xyz="1 0 0"/></joint>
<joint name="slide" type="prismatic"><parent link="base"/><child link="slider"/>
<origin xyz="0 1 0"/><axis xyz="1 0 0"/><limit lower="-2" upper="2"/></joint></robot>"""


def test_branched_pose_and_link_origin_velocity():
    with pytest.raises(ValueError, match="every movable"):
        TreeKinematics(URDF, ["hinge"])
    kin = TreeKinematics(URDF, ["slide", "hinge"], dtype=torch.float64)
    q = torch.tensor([[0.7, math.pi / 2]], dtype=torch.float64)
    root = torch.zeros(1, 3, dtype=q.dtype)
    linear = torch.tensor([[0.2, -0.1, 0.3]], dtype=q.dtype)
    angular = torch.tensor([[0.0, 0.0, 2.0]], dtype=q.dtype)
    state = kin.evaluate(
        root,
        torch.eye(3, dtype=q.dtype)[None],
        q,
        linear,
        angular,
        torch.tensor([[0.4, 3.0]], dtype=q.dtype),
    )
    tip, slide = kin.link_indices(["tip", "slider"])
    torch.testing.assert_close(
        state.position[:, tip], torch.tensor([[1.0, 1.0, 0.0]], dtype=q.dtype)
    )
    torch.testing.assert_close(
        state.linear_velocity[:, tip], torch.tensor([[-4.8, 1.9, 0.3]], dtype=q.dtype)
    )
    torch.testing.assert_close(
        state.angular_velocity[:, tip], torch.tensor([[0.0, 0.0, 5.0]], dtype=q.dtype)
    )
    torch.testing.assert_close(
        state.position[:, slide], torch.tensor([[0.7, 1.0, 0.0]], dtype=q.dtype)
    )
    torch.testing.assert_close(
        state.linear_velocity[:, slide], torch.tensor([[-1.4, 1.3, 0.3]], dtype=q.dtype)
    )


def test_tree_gradients_and_arbitrary_batch_axes():
    kin = TreeKinematics(URDF, ["slide", "hinge"], dtype=torch.float64)
    q = torch.tensor(
        [[[0.3, 0.4], [0.8, -0.2]]], dtype=torch.float64, requires_grad=True
    )
    dq = torch.tensor(
        [[[0.1, 0.2], [0.2, 0.1]]], dtype=torch.float64, requires_grad=True
    )
    root = torch.zeros(1, 2, 3, dtype=q.dtype)
    rot = torch.eye(3, dtype=q.dtype).expand(1, 2, 3, 3)

    def evaluate(x, dx):
        k = kin.evaluate(root, rot, x, root, root, dx)
        return k.position, k.rotation, k.linear_velocity, k.angular_velocity

    assert torch.autograd.gradcheck(evaluate, (q, dq))
    first = evaluate(q, dq)[0]
    # Position-only supervision must include prismatic and fixed descendants.
    positions = kin.positions(root, rot, q)
    torch.testing.assert_close(positions, first, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.autograd.grad(positions.sum(), q)[0],
        torch.autograd.grad(first.sum(), q)[0],
    )
    original = first.detach().clone()
    evaluate(q + 1, dq)
    torch.testing.assert_close(first, original)


@pytest.mark.parametrize("joint_type", ["prismatic", "revolute"])
def test_selected_link_origins_preserve_order_and_gradients(joint_type: str) -> None:
    """Depth order differs from returned tree order for this branched robot."""
    kin = TreeKinematics(
        URDF.replace("prismatic", joint_type), ["slide", "hinge"], dtype=torch.float64
    )
    q = torch.tensor([[0.1, 0.2], [-0.3, 0.4]], dtype=kin.dtype, requires_grad=True)
    root = torch.zeros(2, 3, dtype=q.dtype, requires_grad=True)
    rotation = torch.eye(3, dtype=q.dtype).expand(2, 3, 3).requires_grad_()
    ids = kin.link_indices(["slider", "tip", "base", "tip"])
    expected = kin.evaluate(root, rotation, q, root, root, q).position[:, ids]
    selected = kin.positions(root, rotation, q, link_indices=ids)
    torch.testing.assert_close(selected, expected, rtol=0, atol=0)
    inputs = (root, rotation, q)
    torch.testing.assert_close(
        torch.autograd.grad(selected.square().sum(), inputs),
        torch.autograd.grad(expected.square().sum(), inputs),
    )


@pytest.mark.parametrize("joint_type", ["revolute", "prismatic"])
def test_moving_origins_preserve_local_velocity_and_input_gradients(
    joint_type: str,
) -> None:
    """A moving descendant across a fixed spacer must retain its parent's twist."""
    urdf = URDF.replace("prismatic", joint_type).replace(
        "</robot>",
        """<link name="finger"/>
        <joint name="bend" type="revolute"><parent link="tip"/><child link="finger"/>
        <origin xyz="0 1 0"/><axis xyz="1 0 0"/><limit lower="-2" upper="2"/></joint>
        </robot>""",
    )
    tree = TreeKinematics(urdf, ("slide", "bend", "hinge"), dtype=torch.float64)
    generator = torch.Generator().manual_seed(46)
    inputs = tuple(
        torch.randn(2, 3, 3, dtype=tree.dtype, generator=generator, requires_grad=True)
        for _ in range(3)
    )
    q, qd, gyro = inputs
    zero = torch.zeros_like(gyro)
    links = tree.evaluate(
        zero, torch.eye(3, dtype=tree.dtype).expand(2, 3, 3, 3), q, zero, gyro, qd
    )
    ids = tree.link_indices(("arm", "finger", "slider"))
    expected = (
        links.position.index_select(-2, ids),
        links.linear_velocity.index_select(-2, ids),
    )
    actual = tree.moving_origins(q, qd, gyro)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weights = tuple(
        torch.randn(x.shape, dtype=x.dtype, generator=generator) for x in expected
    )
    gradients = torch.autograd.grad(actual, inputs, weights)
    assert all(g.abs().sum() > 0 for g in gradients)
    torch.testing.assert_close(
        gradients, torch.autograd.grad(expected, inputs, weights), rtol=0, atol=0
    )
