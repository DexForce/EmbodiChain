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

"""Pin crossing interpolation and branch identity for the interchangeable predictors."""

from __future__ import annotations

import numpy as np
import pytest

from embodichain.lab.gs_world import StateFrame
from examples.sim.gs_world.ping_pong._flight import FlightSeed, predict

pytestmark = pytest.mark.no_sim


def test_forecast_interpolates_the_same_physical_plane_and_validates_its_branch():
    class LinearFlight:
        def __init__(self, seed, stream):
            self.seed = seed
            self.stream = stream
            self.step = 0

        def advance(self, command, dt, inputs):
            self.step += 1
            t = self.step * dt
            return StateFrame(
                self.stream, self.step, t, self.seed.position + t * self.seed.velocity
            )

    seed = FlightSeed(
        np.array([0.3, 0.1, 1.0]), np.array([2.0, 0.0, -1.0]), np.zeros(3)
    )
    forecast = predict(LinearFlight, seed, 10, 0.975)
    np.testing.assert_allclose(forecast["aim"], [0.35, 0.1, 0.975])
    assert forecast["cross_at"] == pytest.approx(11.5)
    with pytest.raises(RuntimeError, match="foreign stream"):
        predict(lambda seed, stream: LinearFlight(seed, "execution"), seed, 10, 0.975)


def test_external_runtime_factory_owns_lifetime(monkeypatch, tmp_path):
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace

    from examples.sim.gs_world.ping_pong import __main__ as demo

    runtime = object()
    urdf = tmp_path / "robot.urdf"
    events = []

    @contextmanager
    def factory(seed, robot_urdf):
        assert robot_urdf == urdf
        events.append("open")
        try:
            yield runtime
        finally:
            events.append("close")

    def fail_after_binding(args, bound, seed):
        assert bound is runtime
        np.testing.assert_allclose(seed.omega / (2 * np.pi), [0, 15, 0])
        raise RuntimeError("trial interrupted")

    monkeypatch.setitem(
        sys.modules, "catch_fixture", SimpleNamespace(open_world=factory)
    )
    monkeypatch.setattr(demo, "_run_bound", fail_after_binding)
    with pytest.raises(RuntimeError, match="trial interrupted"):
        demo.run(SimpleNamespace(runtime="catch_fixture:open_world", robot_urdf=urdf))
    assert events == ["open", "close"]
