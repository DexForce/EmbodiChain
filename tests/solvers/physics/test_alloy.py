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

"""Physical checks for the optional Alloy rigid bridge."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def test_rigid_step_and_reset_use_host_state() -> None:
    pytest.importorskip("alloy.isaaclab.solver")
    import newton
    import warp as wp
    from embodichain.extensions.solvers.physics.alloy.provider import AlloyProvider

    provider = AlloyProvider()
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    provider.register_custom_attributes(builder, {})
    body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.025, hy=0.025, hz=0.025)
    model = builder.finalize(device="cpu")
    before, after = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, before)
    extension = provider.create(SimpleNamespace(model=model), {})
    extension.validate(model.device)
    solver = extension.native_solver
    control = model.control()

    def drop() -> float:
        nonlocal before, after
        for _ in range(20):
            before.clear_forces()
            solver.step(before, after, control, None, 0.005)
            before, after = after, before
        return float(before.body_q.numpy()[0, 2])

    z = drop()
    assert z == pytest.approx(0.5 - 0.5 * 9.81 * 0.1**2, abs=0.003)
    for state in (before, after):
        solver.reset(state)
    assert np.isclose(drop(), z, atol=1e-6)
