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

"""Identify closed-loop drive response and isolated contact experiments."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

__all__ = ["identify_drive", "identify_contact"]


def _trace(
    command: np.ndarray, feedback: np.ndarray, delay: int
) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(command, dtype=float)
    y = np.asarray(feedback, dtype=float)
    if (
        u.ndim != 2
        or u.shape != y.shape
        or not u.shape[1]
        or len(u) < delay + 4
        or not np.isfinite(u).all()
        or not np.isfinite(y).all()
        or (np.ptp(u[: len(u) - 1 - delay], axis=0) <= 1e-10).any()
        or (np.ptp(y, axis=0) <= 1e-10).any()
    ):
        raise ValueError(
            "Each joint needs a finite, excited command and feedback trace"
        )
    return u, y


def _forecast(
    u: np.ndarray, start: np.ndarray, delay: np.ndarray, gain: np.ndarray
) -> np.ndarray:
    predicted = np.empty((len(u) - 1, len(start)))
    for i, (d, b) in enumerate(zip(delay, gain, strict=True)):
        # Command before the first recorded interval is the initial setpoint.
        index = np.maximum(0, np.arange(len(u) - 1) - d)
        predicted[:, i], _ = lfilter(
            [b], [1.0, b - 1], u[index, i], zi=[(1 - b) * start[i]]
        )
    return predicted


def identify_drive(
    command: np.ndarray,
    feedback: np.ndarray,
    test_command: np.ndarray,
    test_feedback: np.ndarray,
    *,
    dt: float,
    max_delay: int,
) -> dict[str, list]:
    """Fit a stable, first-order response and integer latency for each joint.

    Args:
        command: Uniformly sampled training commands (steps, joints).
        feedback: Encoder readings at the start of each corresponding interval.
        test_command: Independent holdout commands, in the same order and units.
        test_feedback: Corresponding holdout encoder positions.
        dt: Sampling interval in seconds.
        max_delay: Largest transport delay to search, in samples.

    Returns:
        Delays, time constants and free-running prediction errors per axis.
        The estimates include controller and plant response together.
    """
    if not np.isfinite(dt) or dt <= 0 or type(max_delay) is not int or max_delay < 0:
        raise ValueError("Invalid sampling interval or maximum delay")
    u, y = _trace(command, feedback, max_delay)
    test, target = _trace(test_command, test_feedback, max_delay)
    if test.shape[1] != u.shape[1] or (
        np.array_equal(u, test) and np.array_equal(y, target)
    ):
        raise ValueError("Use independent holdout traces in the same joint order")
    best = np.full(u.shape[1], np.inf)
    delay = np.zeros_like(best, dtype=int)
    gain = np.zeros_like(best)
    dy = np.diff(y, axis=0)
    for d in range(max_delay + 1):
        error = u[np.maximum(0, np.arange(len(u) - 1) - d)] - y[:-1]
        energy = np.sum(error**2, axis=0)
        b = np.divide(
            np.sum(dy * error, axis=0),
            energy,
            out=np.zeros_like(best),
            where=energy > 1e-16,
        )
        b = np.clip(b, 0.0, 1.0)
        pred = _forecast(u, y[0], np.full_like(delay, d), b)
        loss = np.mean((pred - y[1:]) ** 2, axis=0)
        improve = (loss < best) & (b > 0)
        best[improve] = loss[improve]
        gain[improve] = b[improve]
        delay[improve] = d
    if not np.isfinite(best).all():
        raise ValueError("No stable drive fit")
    pred = _forecast(test, target[0], delay, gain)
    tau = np.zeros_like(gain)
    mask = gain < 1.0
    tau[mask] = -dt / np.log1p(-gain[mask])
    return dict(
        delay_steps=delay.tolist(),
        delay_s=(delay * dt).tolist(),
        time_constant_s=tau.tolist(),
        fit_rmse=np.sqrt(best).tolist(),
        holdout_rmse=np.sqrt(np.mean((pred - target[1:]) ** 2, axis=0)).tolist(),
    )


def identify_contact(
    kind: str, train: np.ndarray, holdout: np.ndarray
) -> dict[str, float]:
    """Estimate physical properties from independent bench experiments in SI.

    Args:
        kind: One of mass, friction or gripper.
        train: Rows of acceleration and signed force, normal and opposing
            sliding force magnitudes, or compression, compression velocity
            and normal force for a Kelvin-Voigt gripper.
        holdout: Independent rows in the same format.

    Returns:
        Model parameters and held-out force RMSE in newtons. Mass fitting
        includes a constant force offset to absorb gravity and sensor tare.
    """
    names = {
        "mass": ("mass_kg", "tare_n"),
        "friction": ("sliding_friction",),
        "gripper": ("stiffness_n_m", "damping_ns_m"),
    }
    if kind not in names:
        raise ValueError("Unsupported contact experiment")

    def design(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(rows, dtype=float)
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] != (3 if kind == "gripper" else 2)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid contact data")
        if kind == "mass":
            return np.column_stack((x[:, 0], np.ones(len(x)))), x[:, 1]
        if (x[:, 0] <= 0).any() or (x[:, -1] < 0).any():
            raise ValueError(
                "Use positive contact load or compression and nonnegative force magnitudes"
            )
        return x[:, :-1], x[:, -1]

    a, y = design(train)
    t, z = design(holdout)
    if np.array_equal(a, t) and np.array_equal(y, z):
        raise ValueError("Use independent contact experiments")
    beta, _, rank, _ = np.linalg.lstsq(a, y, rcond=1e-9)
    if (
        rank != len(beta)
        or len(a) <= rank
        or beta[0] <= 0
        or (kind == "gripper" and beta[1] < 0)
    ):
        raise ValueError("Unobservable or nonphysical contact parameters")
    return {
        **dict(zip(names[kind], beta.tolist(), strict=True)),
        "holdout_rmse_n": float(np.sqrt(np.mean((t @ beta - z) ** 2))),
    }
