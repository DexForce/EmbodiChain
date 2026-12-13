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
@pytest.mark.parametrize(
    "device", ("cpu", pytest.param("cuda:0", marks=pytest.mark.gpu))
)
def test_contact_geometry_and_gradients_match_collision_query(partner, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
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
    model = builder.finalize(device=device, requires_grad=True)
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
        distance = wp.empty(contacts.rigid_contact_max, dtype=float, device=device)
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
        torch.arange(1.0, value.numel() + 1, device=device).reshape_as(value)
        for value in expected
    )

    def loss(values):
        return sum(
            (value * weight).sum()
            for value, weight in zip(values, weights, strict=True)
        )

    direction = torch.zeros_like(pose)
    direction[body, :3] = pose.new_tensor([0.3, -0.4, 0.5])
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
    # Canonicalizing the pair also needs to transpose the two witness seeds
    # and negate the normal seed. A forward-only order check misses this.
    recovered = (
        reversed_geometry.points.flip(1),
        reversed_geometry.offsets.flip(1),
        -reversed_geometry.normal,
        reversed_geometry.distance,
    )
    (flipped_gradient,) = torch.autograd.grad(loss(recovered), pose)
    torch.testing.assert_close(flipped_gradient, gradient, atol=3.0e-5, rtol=3.0e-5)


@pytest.mark.parametrize(
    "center",
    [
        pytest.param((0.0, 0.116, 0.0), id="face-diagonal"),
        pytest.param((0.449, 0.113, 0.07), id="edge"),
    ],
)
@pytest.mark.parametrize(
    "device", ("cpu", pytest.param("cuda:0", marks=pytest.mark.gpu))
)
def test_sphere_hull_gradients_match_equivalent_box(
    center: tuple[float, float, float],
    device: str,
) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    support = pytest.importorskip("newton._src.geometry.support_function")
    if not hasattr(support, "_support_map_convex_mesh_exhaustive"):
        pytest.skip(
            "Requires the Newton convex support functions used by the prototype"
        )

    builder = newton.ModelBuilder()
    half_extents = (0.42, 0.08, 0.21)
    mesh = newton.Mesh.create_box(
        *half_extents,
        duplicate_vertices=False,
        compute_normals=False,
        compute_uvs=False,
        compute_inertia=False,
    )
    hull = builder.add_shape_convex_hull(-1, mesh=mesh)
    box = builder.add_shape_box(
        -1, hx=half_extents[0], hy=half_extents[1], hz=half_extents[2]
    )
    # Both cases put the center outside the hull and the sphere surface inside it.
    body = builder.add_body()
    sphere = builder.add_shape_sphere(body, radius=0.05)
    model = builder.finalize(device=device)
    hull_pair = torch.tensor([[sphere, hull]], dtype=torch.int32, device=device)
    box_pair = torch.tensor([[sphere, box]], dtype=torch.int32, device=device)
    pose = torch.tensor(
        [[*center, 0.0, 0.0, 0.0, 1.0]], requires_grad=True, device=device
    )
    direction = pose.new_tensor([[0.3, -0.4, 0.5, 0.0, 0.0, 0.0, 0.0]])

    actual = _newton_primitive_contacts(
        model, pose, hull_pair, include_convex_hull=True
    )
    expected = _newton_primitive_contacts(model, pose.detach(), box_pair)
    assert actual.supported.item()
    for field, expected_field in zip(actual[:4], expected[:4], strict=True):
        torch.testing.assert_close(field, expected_field, atol=3.0e-6, rtol=0.0)

    flipped = _newton_primitive_contacts(
        model, pose, hull_pair.flip(1), include_convex_hull=True
    )
    torch.testing.assert_close(flipped.points, actual.points.flip(1))
    torch.testing.assert_close(flipped.normal, -actual.normal)

    def point_and_normal(geometry: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return torch.cat((geometry[0][0, 1], geometry[2][0]))

    step = 2.0e-4
    plus = _newton_primitive_contacts(model, pose.detach() + step * direction, box_pair)
    minus = _newton_primitive_contacts(
        model, pose.detach() - step * direction, box_pair
    )
    expected_directional = (point_and_normal(plus) - point_and_normal(minus)) / (
        2 * step
    )
    actual_directional = torch.stack(
        [
            (torch.autograd.grad(value, pose, retain_graph=True)[0] * direction).sum()
            for value in point_and_normal(actual)
        ]
    )
    torch.testing.assert_close(
        actual_directional, expected_directional, atol=4.0e-3, rtol=2.0e-3
    )
