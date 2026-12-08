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

from __future__ import annotations

import pytest
import torch
import warp as wp

newton = pytest.importorskip("newton")

from embodichain.lab.sim.diff._newton_contacts import _newton_primitive_contacts


@pytest.mark.parametrize("partner", ("sphere", "static_box"))
def test_contact_geometry_and_gradients_match_collision_query(partner):
    builder = newton.ModelBuilder()
    cfg = builder.ShapeConfig(margin=0.004, gap=0.03)
    body = builder.add_body(xform=wp.transform((0.04, 0.24, 0.02), wp.quat_identity()))
    builder.add_shape_sphere(
        body,
        xform=wp.transform((0.014, 0.0, 0.0), wp.quat_identity()),
        radius=0.06,
        cfg=cfg,
    )
    if partner == "sphere":
        other = builder.add_body(
            xform=wp.transform((0.04, 0.34, 0.035), wp.quat_identity())
        )
        builder.add_shape_sphere(other, radius=0.065, cfg=cfg)
    else:
        builder.add_shape_box(
            -1,
            xform=wp.transform(
                wp.vec3(), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.18)
            ),
            hx=0.27,
            hy=0.20,
            hz=0.12,
            cfg=cfg,
        )
    model = builder.finalize(device="cpu", requires_grad=True)
    scale_adjoint = wp.to_torch(model.shape_scale.grad)
    scale_adjoint.fill_(1.0)
    pipeline = newton.CollisionPipeline(model)
    state, contacts = model.state(requires_grad=False), pipeline.contacts()
    pose = wp.to_torch(state.body_q).clone().requires_grad_()

    def query(transforms):
        wp.to_torch(state.body_q).copy_(transforms.detach())
        pipeline.collide(state, contacts)
        assert wp.to_torch(contacts.rigid_contact_count).item() == 1
        pairs = torch.stack(
            (
                wp.to_torch(contacts.rigid_contact_shape0)[0],
                wp.to_torch(contacts.rigid_contact_shape1)[0],
            )
        ).reshape(1, 2)
        points = torch.stack(
            (
                wp.to_torch(contacts.rigid_contact_point0)[0],
                wp.to_torch(contacts.rigid_contact_point1)[0],
            )
        ).unsqueeze(0)
        offsets = torch.stack(
            (
                wp.to_torch(contacts.rigid_contact_offset0)[0],
                wp.to_torch(contacts.rigid_contact_offset1)[0],
            )
        ).unsqueeze(0)
        normal = wp.to_torch(contacts.rigid_contact_normal)[:1].clone()
        distance = wp.empty(contacts.rigid_contact_max, dtype=float, device="cpu")
        newton.eval_rigid_contact_kinematics(
            model, state, contacts, out_distance=distance
        )
        return pairs, (points, offsets, normal, wp.to_torch(distance)[:1].clone())

    pairs, expected = query(pose)
    actual = _newton_primitive_contacts(model, pose, pairs)
    assert actual.supported.item()
    for result, reference in zip(actual[:4], expected, strict=True):
        torch.testing.assert_close(result, reference, atol=2.0e-6, rtol=0.0)

    weights = tuple(
        torch.arange(1.0, value.numel() + 1).reshape_as(value) for value in expected
    )

    def loss(values):
        return sum(
            (value * weight).sum()
            for value, weight in zip(values, weights, strict=True)
        )

    direction = torch.zeros_like(pose)
    direction[body, :3] = torch.tensor([0.3, -0.4, 0.5])
    # Vary the local friction offset through a tangent to the unit quaternion.
    direction[body, 4] = 0.2
    epsilon = 1.0e-3

    def perturb(step):
        moved = pose.detach() + step * direction
        moved[:, 3:] = torch.nn.functional.normalize(moved[:, 3:], dim=-1)
        return moved

    plus_pairs, plus = query(perturb(epsilon))
    minus_pairs, minus = query(perturb(-epsilon))
    assert torch.equal(plus_pairs, pairs) and torch.equal(minus_pairs, pairs)
    expected_derivative = (loss(plus) - loss(minus)) / (2 * epsilon)
    (gradient,) = torch.autograd.grad(loss(actual[:4]), pose, retain_graph=True)
    (repeated,) = torch.autograd.grad(loss(actual[:4]), pose)
    torch.testing.assert_close(gradient, repeated)
    torch.testing.assert_close(scale_adjoint, torch.ones_like(scale_adjoint))
    torch.testing.assert_close(
        (gradient * direction).sum(), expected_derivative, atol=4.0e-3, rtol=2.0e-3
    )

    reversed_geometry = _newton_primitive_contacts(model, pose, pairs.flip(1))
    torch.testing.assert_close(reversed_geometry.points, actual.points.flip(1))
    torch.testing.assert_close(reversed_geometry.offsets, actual.offsets.flip(1))
    torch.testing.assert_close(reversed_geometry.normal, -actual.normal)
    torch.testing.assert_close(reversed_geometry.distance, actual.distance)
