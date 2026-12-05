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

"""Still-air sphere model in SI units; coefficients are simulation assumptions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from embodichain.lab.gs_world import Physics, StateFrame

DT = 1 / 60


@dataclass(frozen=True)
class FlightSeed:
    """Optically estimated position, linear velocity and effective angular velocity (SI)."""

    position: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray


R = 0.020
M = 0.0027
RHO = 1.20
CD = 0.48
GAIN = 0.70
SAT = 0.85
K = 0.5 * RHO * np.pi * R**2
GRAV = np.array([0.0, 0.0, -9.81])
H = 1 / 180


def forces(v: np.ndarray, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return drag and Magnus forces in newtons, including for a batch of velocities."""
    v = np.asarray(v, dtype=float)
    speed = np.linalg.norm(v, axis=-1, keepdims=True)
    cross = R * np.cross(omega, v)
    spin_ratio = np.linalg.norm(cross, axis=-1, keepdims=True) / np.maximum(
        speed**2, 1e-12
    )
    drag = -K * CD * speed * v
    lift = K * GAIN * cross / (1 + SAT * spin_ratio)
    return drag, lift


def estimate(signals: dict[int, dict | None], f: int) -> FlightSeed | None:
    """Fit position, velocity and effective spin using only observations through tick f."""
    from scipy.optimize import least_squares

    # Only stereo positions and timestamps enter the flight fit.
    pairs = [
        (i, s["xyz"]) for i, s in sorted(signals.items()) if i <= f and s is not None
    ]
    if len(pairs) < 5:
        return None
    ids = np.array([i for i, _ in pairs])
    pts = np.array([p for _, p in pairs])
    steps = (ids - ids[0]) * 3
    t = steps * H
    grid = np.arange(steps[-1]) * H
    coef = np.polynomial.polynomial.polyfit(t, pts, 2)
    observed_v = coef[1] + 2 * grid[:, None] * coef[2]
    basis = np.stack((np.ones_like(t), t), axis=1)
    pinv = np.linalg.pinv(basis)

    def integrate(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        drag, lift = forces(observed_v, w)
        velocity = np.vstack(
            (np.zeros(3), np.cumsum((GRAV + (drag + lift) / M) * H, axis=0))
        )
        displacement = np.vstack((np.zeros(3), np.cumsum(velocity[1:] * H, axis=0)))
        intercept, v0 = pinv @ (pts - displacement[steps])
        residual = basis @ np.stack((intercept, v0)) + displacement[steps] - pts
        return residual, intercept + v0 * t[-1] + displacement[-1], v0 + velocity[-1]

    def residual(w: np.ndarray) -> np.ndarray:
        return np.r_[integrate(w)[0].ravel(), w * 0.000022]

    w = least_squares(
        residual,
        np.zeros(3),
        bounds=(-210.0, 210.0),
        max_nfev=32,
        ftol=1e-9,
        gtol=1e-12,
    ).x
    _, p, v = integrate(w)
    return FlightSeed(p, v, w)


class AnalyticalFlight:
    """Integrate the explicit drag/Magnus law for free flight, up to the cup rim."""

    def __init__(self, seed: FlightSeed, stream: str) -> None:
        self.position = seed.position.copy()
        self.velocity = seed.velocity.copy()
        self.omega = seed.omega.copy()
        self.stream = stream
        self.step = 0
        self.substeps = 0

    def advance(self, command: None, dt: float, inputs: None) -> StateFrame[np.ndarray]:
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Free-flight duration must be positive and finite")
        count = round(dt / H)
        if count < 1 or not np.isclose(count * H, dt, atol=1e-10, rtol=0):
            raise ValueError(
                "Free-flight duration must be a multiple of the physical substep"
            )
        for _ in range(count):
            drag, lift = forces(self.velocity, self.omega)
            self.velocity += (GRAV + (drag + lift) / M) * H
            self.position += self.velocity * H
        self.step += 1
        self.substeps += count
        return StateFrame(
            self.stream, self.step, self.substeps * H, self.position.copy()
        )


FlightFactory = Callable[[FlightSeed, str], Physics[None, None, np.ndarray]]


def predict(
    factory: FlightFactory, seed: FlightSeed, tick: int, height: float
) -> dict | None:
    """Run either model at equal cadence and interpolate the descending rim crossing."""
    if seed.position[2] <= height and seed.velocity[2] < 0:
        return None
    stream = f"prediction-{tick}"
    model = factory(seed, stream)
    last = seed.position
    path = [last.tolist()]
    for n in range(1, 80):
        frame = model.advance(None, DT, None)
        point = frame.value
        if (
            frame.step != n
            or frame.stream != stream
            or not np.isclose(frame.time_s, n * DT)
        ):
            raise RuntimeError("Prediction returned a foreign stream or clock")
        if point[2] <= height < last[2]:
            alpha = (height - last[2]) / (point[2] - last[2])
            hit = last + alpha * (point - last)
            path.append(hit.tolist())
            return dict(
                model=type(model).__module__ + "." + type(model).__qualname__,
                aim=hit.tolist(),
                cross_at=float(tick + n - 1 + alpha),
                path=path,
                steps=n,
            )
        path.append(point.tolist())
        last = point
    return None
