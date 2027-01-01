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
    with pytest.raises(ValueError, match="every movable"):
        TreeKinematics(URDF.replace('name="slide"', 'name="hinge"'), ["hinge"])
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


def _spacer_urdf(joint_type: str) -> str:
    return URDF.replace("prismatic", joint_type).replace(
        "</robot>",
        """<link name="finger"/>
        <joint name="bend" type="revolute"><parent link="tip"/><child link="finger"/>
        <origin xyz="0 1 0"/><axis xyz="1 0 0"/><limit lower="-2" upper="2"/></joint>
        </robot>""",
    )


@pytest.mark.parametrize("joint_type", ["revolute", "prismatic"])
def test_moving_origins_preserve_local_velocity_and_input_gradients(
    joint_type: str,
) -> None:
    """A moving descendant across a fixed spacer must retain its parent's twist."""
    urdf = _spacer_urdf(joint_type)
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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("world", [False, True])
def test_fused_tree_matches_torch_states_and_derivatives(
    device: str, world: bool
) -> None:
    """Include a pruned fixed leaf, strided states and a shared root input."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    pytest.importorskip("warp")
    from embodichain.compute.kinematics._warp.tree import WarpTree

    urdf = _spacer_urdf("revolute").replace(
        "</robot>",
        """<link name="sensor"/>
        <joint name="mount" type="fixed"><parent link="finger"/><child link="sensor"/>
        <origin xyz=".3 -.5 .2" rpy=".3 -.4 .5"/></joint></robot>""",
    )
    tree = TreeKinematics(
        urdf, ("slide", "bend", "hinge"), device=device, use_warp=True
    )
    generator = torch.Generator().manual_seed(19)
    # Exercise the same kernels on CPU-only CI. CUDA exercises public dispatch.
    batch = 512 if device == "cuda" else 8

    def state(*dims):
        x = torch.randn(batch, 2, *dims, generator=generator).to(device)
        return x.transpose(0, 1).requires_grad_()

    # A conjugated imaginary view carries its minus sign in Torch metadata.
    # Direct Warp reads of angular positions and speeds must preserve it.
    def negative_joint_view():
        x = state(3).detach()
        return torch.complex(torch.zeros_like(x), x).conj().imag.requires_grad_()

    inputs = (negative_joint_view(), negative_joint_view(), state(3))
    if world:
        inputs += (state(3), state(3, 3))

    def run(model, args):
        q, dq, gyro, *root = args
        if not world:
            return model.moving_origins(q, dq, gyro)
        p, r = root
        result = model.evaluate(p, r, q, p, gyro, dq)
        return (
            result.position,
            result.rotation,
            result.linear_velocity,
            result.angular_velocity,
        )

    # Keep the same batch shape and gradient reduction order in the reference.
    reference = TreeKinematics(urdf, tree.joint_names, device=device, use_warp=False)
    expected = run(reference, inputs)
    with torch.inference_mode():
        fused = tree if device == "cuda" else WarpTree(tree, world=world)
        torch.testing.assert_close(run(fused, inputs), expected)
    actual = run(fused, inputs)
    torch.testing.assert_close(actual, expected)
    weights = tuple(
        torch.randn(x.shape, generator=generator).to(device) for x in expected
    )

    def derivatives(outputs):
        vjp = torch.autograd.grad(outputs, inputs, weights, retain_graph=True)
        # Pose-only supervision must leave unrelated input gradients unset.
        pose = outputs[1 if world else 0]
        pose_vjp = torch.autograd.grad(
            pose.sum(), inputs, retain_graph=True, allow_unused=True
        )
        # Differentiate FK itself with a constant velocity cotangent. This
        # isolates its Hessian from the outer loss's Gauss-Newton term.
        index = 2 if world else 1
        grad = torch.autograd.grad(
            outputs[index], inputs, weights[index], create_graph=True, retain_graph=True
        )
        curvature = torch.autograd.grad(
            sum(g.sum() for g in grad), inputs, allow_unused=True, retain_graph=True
        )
        return vjp, pose_vjp, grad, curvature

    # A long-horizon loss produces tiny adjoints. CUDA scatter has different
    # subnormal behavior from ordinary register addition, even for one child.
    tiny = tuple(w * 1.0e-37 for w in weights)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, tiny, retain_graph=True),
        torch.autograd.grad(expected, inputs, tiny, retain_graph=True),
        rtol=0,
        atol=0,
    )

    # Rollout velocities may be constants recorded in inference mode. Request
    # multiple VJPs after the ordinary forward pass, without building a Hessian.
    with torch.inference_mode():
        recorded = inputs[1].contiguous()
    mixed = run(fused, (inputs[0], recorded, *inputs[2:]))
    live = (inputs[0], *inputs[2:])
    seeds = tuple(torch.stack((w, w.flip(0))) for w in weights)

    def batched(outputs):
        return torch.autograd.grad(
            outputs, live, seeds, is_grads_batched=True, retain_graph=True
        )

    torch.testing.assert_close(batched(mixed), batched(expected))
    torch.testing.assert_close(derivatives(actual), derivatives(expected))

    # When only joint rates are trainable the angle gradient is unused,
    # but rates still need gradients in the original joint order.
    velocities = tuple(x if i == 1 else x.detach() for i, x in enumerate(inputs))
    rate_only = run(fused, velocities)
    assert not rate_only[0].requires_grad
    component = 2 if world else 1
    torch.testing.assert_close(
        torch.autograd.grad(rate_only[component], inputs[1], weights[component]),
        torch.autograd.grad(
            expected[component], inputs[1], weights[component], retain_graph=True
        ),
        rtol=0,
        atol=0,
    )

    def quadratic_hvp(outputs, variables=inputs):
        velocity = outputs[2 if world else 1]
        grad = torch.autograd.grad(
            velocity.square().sum(), variables, create_graph=True
        )
        return torch.autograd.grad(sum(g.sum() for g in grad), variables)

    # For a nonlinear cotangent the two terms accumulate at different
    # points of the graph. Check each tensor against a double-precision
    # reference, including contributions that cancel at individual entries.
    double = TreeKinematics(urdf, tree.joint_names, device=device, dtype=torch.float64)
    variables = tuple(x.double() for x in inputs)
    target = quadratic_hvp(run(double, variables), variables)
    for reference_value, value, exact in zip(
        quadratic_hvp(expected), quadratic_hvp(actual), target, strict=True
    ):
        reference_error = (reference_value - exact).norm()
        error = (value - exact).norm()
        rounding = torch.finfo(value.dtype).eps * exact.norm()
        assert error <= reference_error + rounding


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("world", [False, True])
def test_fused_tree_preserves_large_strided_batch_and_tail(
    device: str, world: bool
) -> None:
    """A 256 by 256 rollout crosses the small-GEMM boundary by one sample."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    pytest.importorskip("warp")
    from embodichain.compute.kinematics._warp.tree import WarpTree

    # An oblique axis exercises all nine terms of the joint-rotation pullback.
    urdf = (
        _spacer_urdf("revolute")
        .replace('xyz="1 0 0"/>', 'xyz=".2 .1 .5" rpy=".3 -.4 .5"/>', 1)
        .replace('axis xyz="0 0 1"', 'axis xyz="1 2 -3"')
    )
    reference = TreeKinematics(urdf, ("slide", "bend", "hinge"), device=device)
    tree = TreeKinematics(urdf, reference.joint_names, device=device, use_warp=True)
    fused = tree if device == "cuda" else WarpTree(tree, world=world)
    generator = torch.Generator().manual_seed(211)
    # Select a non-contiguous window exactly as in reference motion previews.
    states = torch.randn(256, 257, 24, generator=generator).to(device).requires_grad_()

    def evaluate(model):
        q, dq, gyro, p, r, v = states[:, 1:].split((3, 3, 3, 3, 9, 3), -1)
        if not world:
            return model.moving_origins(q, dq, gyro)
        links = model.evaluate(p, r.unflatten(-1, (3, 3)), q, v, gyro, dq)
        return tuple(vars(links).values())

    expected, actual = evaluate(reference), evaluate(fused)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    weights = tuple(
        torch.randn(x.shape, generator=generator).to(device) for x in expected
    )
    torch.testing.assert_close(
        torch.autograd.grad(actual, states, weights),
        torch.autograd.grad(expected, states, weights),
        rtol=0,
        atol=0,
    )
