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

import json
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch
import warp as wp

newton = pytest.importorskip("newton")
pytest.importorskip(
    "embodichain.lab.sim.diff._newton_convex_features", exc_type=ImportError
)

from embodichain.lab.sim.diff._newton_convex_contacts import _newton_convex_contacts

STEP = 2.0e-4  # meters for translation, radians for rotation


class _Fixture(NamedTuple):
    model: Any
    pipeline: Any
    contacts: Any
    state: Any


def _poses(feature: str, surface_gap: float) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    a = np.array([0.30, 0.22, 0.12])
    b = np.array([0.093, 0.071, 0.057])
    if feature == "vertex-face":
        rotation = Rotation.from_euler("xyz", [0.43, 0.31, 0.23]).as_matrix()
        height = a[2] + np.abs(rotation[2]) @ b
        translation = np.array([0.034, -0.027, height + surface_gap])
    else:
        alpha, phi, angle = 0.86, 0.64, 0.67
        edge_a = np.array([1.0, 0.0, 0.0])
        edge_b = np.array(
            [np.cos(alpha), np.sin(alpha) * np.cos(phi), np.sin(alpha) * np.sin(phi)]
        )
        normal = np.cross(edge_a, edge_b)
        normal /= np.linalg.norm(normal)
        tangent = np.cross(normal, edge_b)
        rotation = np.column_stack(
            (
                edge_b,
                np.cos(angle) * tangent + np.sin(angle) * normal,
                -np.sin(angle) * tangent + np.cos(angle) * normal,
            )
        )
        witness_a = np.array([0.049, -a[1], a[2]])
        witness_b = np.array([-0.016, -b[1], -b[2]])
        translation = witness_a + normal * surface_gap - rotation @ witness_b
    return (
        (a, b),
        (np.zeros(3), translation),
        (np.array([0.0, 0.0, 0.0, 1.0]), Rotation.from_matrix(rotation).as_quat()),
    )


def _build(feature: str, gap: float, *, hull: bool) -> _Fixture:
    sizes, locations, rotations = _poses(feature, gap)
    builder = newton.ModelBuilder(gravity=(0, 0, 0))
    cfg = builder.ShapeConfig(margin=0.001, gap=0.009)
    for h, t, q in zip(sizes, locations, rotations, strict=True):
        body = builder.add_body(xform=wp.transform(tuple(t), tuple(q)))
        if hull:
            mesh = newton.Mesh.create_box(
                *h, duplicate_vertices=False, compute_normals=False, compute_uvs=False
            )
            builder.add_shape_convex_hull(body, mesh=mesh, cfg=cfg)
        else:
            builder.add_shape_box(body, hx=h[0], hy=h[1], hz=h[2], cfg=cfg)
    model = builder.finalize(device="cpu")
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=24)
    return _Fixture(model, pipeline, pipeline.contacts(), model.state())


def _pose(base: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    delta = delta.reshape(2, 6)
    shift, spin = delta[:, :3], delta[:, 3:]
    dq = torch.nn.functional.normalize(
        torch.cat((0.5 * spin, torch.ones_like(spin[:, :1])), dim=1), dim=1
    )
    a, w = dq[:, :3], dq[:, 3:]
    b, s = base[:, 3:6], base[:, 6:]
    orientation = torch.cat(
        (
            w * b + s * a + torch.linalg.cross(a, b),
            w * s - (a * b).sum(dim=1, keepdim=True),
        ),
        dim=1,
    )
    return torch.cat((base[:, :3] + shift, orientation), dim=1)


def _query(fixture: _Fixture, pose: torch.Tensor) -> None:
    wp.to_torch(fixture.state.body_q).copy_(pose.detach())
    fixture.pipeline.collide(fixture.state, fixture.contacts)
    assert wp.to_torch(fixture.contacts.rigid_contact_count).item() == 1
    assert wp.to_torch(fixture.contacts.rigid_contact_shape0)[0].item() == 0
    assert wp.to_torch(fixture.contacts.rigid_contact_shape1)[0].item() == 1


def _observe(fixture: _Fixture, pose: torch.Tensor) -> torch.Tensor:
    _query(fixture, pose)
    rows = fixture.contacts.rigid_contact_max
    p = wp.zeros(rows, dtype=wp.vec3, device="cpu")
    q = wp.zeros_like(p)
    gap = wp.zeros(rows, dtype=float, device="cpu")
    newton.eval_rigid_contact_kinematics(
        fixture.model,
        fixture.state,
        fixture.contacts,
        out_point0_world=p,
        out_point1_world=q,
        out_distance=gap,
    )
    normal = wp.to_torch(fixture.contacts.rigid_contact_normal)[0].clone()
    return torch.cat(
        (wp.to_torch(p)[0], wp.to_torch(q)[0], normal, wp.to_torch(gap)[:1])
    )


def _differences(fixture: _Fixture, base: torch.Tensor) -> torch.Tensor:
    columns = []
    for vec in torch.eye(12) * STEP:
        plus = _observe(fixture, _pose(base, vec))
        minus = _observe(fixture, _pose(base, -vec))
        columns.append((plus - minus) / (2 * STEP))
    return torch.stack(columns, dim=1)


def _native_gap_gradient(fixture: _Fixture, base: torch.Tensor) -> torch.Tensor:
    delta = torch.zeros(12, requires_grad=True)
    pose = _pose(base, delta)
    _query(fixture, pose)
    body_q = wp.from_torch(
        pose.detach().contiguous(), dtype=wp.transform, requires_grad=True
    )
    state = SimpleNamespace(body_q=body_q)
    distance = wp.zeros(
        fixture.contacts.rigid_contact_max,
        dtype=float,
        device="cpu",
        requires_grad=True,
    )
    with wp.Tape() as tape:
        newton.eval_rigid_contact_kinematics(
            fixture.model, state, fixture.contacts, out_distance=distance
        )
    seed = torch.zeros_like(wp.to_torch(distance, requires_grad=False))
    seed[0] = 1.0
    tape.backward(grads={distance: wp.from_torch(seed)})
    return torch.autograd.grad(pose, delta, wp.to_torch(body_q.grad))[0]


@pytest.mark.parametrize("feature", ("vertex-face", "edge-edge"))
@pytest.mark.parametrize(
    "gap,expected_method", [(0.006, 1), (-0.004, 2)], ids=("gjk", "mpr")
)
def test_convex_feature_gradient_matches_box_and_central_difference(
    feature: str, gap: float, expected_method: int
) -> None:
    hull, box = _build(feature, gap, hull=True), _build(feature, gap, hull=False)
    base = wp.to_torch(hull.state.body_q).clone()
    zero = torch.zeros(12)

    def replay(delta: torch.Tensor) -> torch.Tensor:
        pose = _pose(base, delta)
        _query(hull, pose)
        value = _newton_convex_contacts(hull.model, pose, hull.contacts)
        assert value.method[0].item() == expected_method
        return torch.cat(
            (value.point_a[0], value.point_b[0], value.normal[0], value.distance[:1])
        )

    reconstructed = replay(zero)
    hull_reference, box_reference = _observe(hull, base), _observe(box, base)
    torch.testing.assert_close(reconstructed, hull_reference, rtol=0, atol=0)
    torch.testing.assert_close(hull_reference, box_reference, rtol=0, atol=2.0e-6)

    automatic = torch.autograd.functional.jacobian(replay, zero)
    native_gap = _native_gap_gradient(hull, base)
    torch.testing.assert_close(automatic[-1], native_gap, atol=0, rtol=0)
    hull_fd, box_fd = _differences(hull, base), _differences(box, base)
    torch.testing.assert_close(automatic, hull_fd, atol=1.5e-3, rtol=1.5e-3)
    torch.testing.assert_close(automatic, box_fd, atol=1.5e-3, rtol=1.5e-3)

    def max_by_input(error: torch.Tensor) -> list[float]:
        return error.abs().amax(dim=0).reshape(4, 3).amax(dim=1).tolist()

    record = dict(
        feature=feature,
        gap=gap,
        method="GJK" if expected_method == 1 else "MPR",
        step=STEP,
        order_inputs=["A translation", "A rotation", "B translation", "B rotation"],
        order_outputs=["p_A", "p_B", "normal", "gap"],
        point_forward_delta_m=float(
            (hull_reference[:6] - box_reference[:6]).abs().max()
        ),
        normal_forward_delta=float(
            (hull_reference[6:9] - box_reference[6:9]).abs().max()
        ),
        gap_forward_delta_m=float((hull_reference[9] - box_reference[9]).abs()),
        hull_fd_max_by_input=max_by_input(automatic - hull_fd),
        box_fd_max_by_input=max_by_input(automatic - box_fd),
        gap_fd_max=float((automatic[-1] - hull_fd[-1]).abs().max()),
        native_gap_vjp_max_delta=float((automatic[-1] - native_gap).abs().max()),
        gradient=automatic.tolist(),
        hull_fd=hull_fd.tolist(),
        box_fd=box_fd.tolist(),
    )
    print("CONVEX_PAIR_RESULT " + json.dumps(record), flush=True)
