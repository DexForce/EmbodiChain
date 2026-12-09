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

from embodichain.lab.sim.diff._newton_fk import _stream_scope
from embodichain.lab.sim.diff._newton_soft_contacts import (
    _newton_particle_cylinder_contact_geometry,
)


@pytest.mark.parametrize("device", ("cpu", "cuda:0"))
def test_particle_cylinder_replay_matches_native_central_differences(
    device: str,
) -> None:
    if device.startswith("cuda") and (
        not torch.cuda.is_available() or not wp.is_cuda_available()
    ):
        pytest.skip("CUDA is unavailable")
    with _stream_scope(torch.device(device)):
        builder = newton.ModelBuilder()
        guide = builder.add_shape_cylinder(
            -1,
            xform=wp.transform(
                (0.10, 0.0, 0.23),
                wp.quat_from_axis_angle(wp.vec3(1, 0, 0), -1.5707963267948966),
            ),
            radius=0.05,
            half_height=0.23,
        )
        for position in ((0.13, -0.07, 0.271), (0.061, 0.05, 0.264), (0.3, 0.0, 0.4)):
            builder.add_particle(position, (0, 0, 0), mass=0.01, radius=0.006)
        model = builder.finalize(device=device, requires_grad=True)
        shape_adjoint = wp.to_torch(model.shape_scale.grad)
        shape_adjoint.fill_(1.0)
        pipeline = newton.CollisionPipeline(model)
        state, contacts = model.state(requires_grad=False), pipeline.contacts()
        particle_q = wp.to_torch(state.particle_q).double().clone().requires_grad_()
        particle_ids = torch.tensor([1, 0], device=device)
        gap = (
            pipeline.soft_contact_gap
            if hasattr(pipeline, "soft_contact_gap")
            else pipeline.soft_contact_margin
        )

        @torch.no_grad()
        def query(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            wp.to_torch(state.particle_q).copy_(q.detach())
            pipeline.collide(state, contacts)
            assert int(wp.to_torch(contacts.soft_contact_count)[0]) == len(particle_ids)
            seen = wp.to_torch(contacts.soft_contact_particle)[: len(particle_ids)]
            shapes = wp.to_torch(contacts.soft_contact_shape)[: len(particle_ids)]
            assert bool((shapes == guide).all())
            order = (particle_ids[:, None] == seen[None]).nonzero()[:, 1]
            return (
                wp.to_torch(contacts.soft_contact_body_pos)[order],
                wp.to_torch(contacts.soft_contact_normal)[order].double(),
            )

        native = query(particle_q)
        actual = _newton_particle_cylinder_contact_geometry(
            model, particle_q, particle_ids, guide, *native, gap=gap
        )
        for output, reference in zip(actual, native, strict=True):
            torch.testing.assert_close(output, reference, atol=0, rtol=0)

        direction = particle_q.new_tensor(
            ((0.4, 0.2, -0.6), (0.7, -0.4, 0.1), (0.0, 0.0, 0.0))
        )
        h = 2.0e-4
        plus, minus = query(particle_q + h * direction), query(
            particle_q - h * direction
        )
        weights = particle_q.new_tensor(((0.4, -0.2, 0.7), (-0.8, 0.3, 0.5)))
        for output, high, low in zip(actual, plus, minus, strict=True):
            exact = ((high - low) * weights).sum() / (2 * h)
            assert abs(float(exact)) > 0.02
            (gradient,) = torch.autograd.grad(
                (output * weights).sum(), particle_q, retain_graph=True
            )
            (repeated,) = torch.autograd.grad(
                (output * weights).sum(), particle_q, retain_graph=True
            )
            torch.testing.assert_close(gradient, repeated)
            torch.testing.assert_close(gradient[-1], torch.zeros_like(gradient[-1]))
            torch.testing.assert_close(
                (gradient * direction).sum(), exact, atol=4.0e-4, rtol=2.0e-3
            )
        torch.testing.assert_close(shape_adjoint, torch.ones_like(shape_adjoint))
