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

"""Verify the live predictor swap and replay analytical flight on the exact external seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ._flight import AnalyticalFlight, FlightSeed, predict


def _read(run: Path, name: str) -> dict:
    return json.loads((run / (name + ".json")).read_text())


def compare(external_run: Path, analytical_run: Path) -> dict:
    """Check the shared bindings, initial command prefix and forecast implementations."""
    baseline = _read(external_run, "result")
    candidate = _read(analytical_run, "result")
    shared = (
        "execution",
        "motion",
        "renderer",
        "decoder",
        "office_sha256",
        "urdf_sha256",
        "policy_sha256",
        "runtime_identity",
        "initial_xyz",
        "initial_velocity",
        "spin_rps",
        "control_dt",
        "physics_dt",
        "execution_steps",
    )
    differences = [k for k in shared if baseline[k] != candidate[k]]
    if differences:
        raise ValueError(
            f"Trial bindings differ outside the prediction slot: {differences}"
        )

    external = _read(external_run, "forecasts")
    analytical = _read(analytical_run, "forecasts")
    seeds = _read(external_run, "seeds")
    for report, forecasts, selection, model in [
        (
            baseline,
            external,
            "external",
            next(iter(external.values()))["model"] if external else None,
        ),
        (
            candidate,
            analytical,
            "analytical",
            AnalyticalFlight.__module__ + "." + AnalyticalFlight.__qualname__,
        ),
    ]:
        if (
            not forecasts
            or report["predictor"] != selection
            or any(v["model"] != model for v in forecasts.values())
        ):
            raise ValueError(
                f"Unexpected forecast implementation in the {selection} trial"
            )

    if (
        next(iter(external.values()))["model"]
        == next(iter(analytical.values()))["model"]
    ):
        raise ValueError("Both trials used the same predictor")

    first = min(map(int, external))
    if first != min(map(int, analytical)):
        raise ValueError("First prediction ticks differ")
    with (
        np.load(external_run / "trajectory.npz") as a,
        np.load(analytical_run / "trajectory.npz") as b,
    ):
        np.testing.assert_allclose(
            a["commands"][:first], b["commands"][:first], rtol=0, atol=1e-6
        )
        np.testing.assert_allclose(
            a["bodies"][: first + 1], b["bodies"][: first + 1], rtol=0, atol=1e-6
        )
        actual = a["bodies"][:, 9, :3]
    height = float(external[str(first)]["aim"][2])
    descending = np.flatnonzero((actual[:-1, 2] > height) & (actual[1:, 2] <= height))
    if not len(descending):
        raise ValueError("external execution did not cross the forecast scoring plane")
    i = int(descending[0])
    fraction = (height - actual[i, 2]) / (actual[i + 1, 2] - actual[i, 2])
    hit = actual[i, :2] + fraction * (actual[i + 1, :2] - actual[i, :2])

    # Live wrist images can differ after an action changes. This second check
    # deliberately gives both predictors the same recorded state estimates.
    errors = []
    for key, future in external.items():
        seed = FlightSeed(*(np.array(values) for values in seeds[key]))
        alternate = predict(AnalyticalFlight, seed, int(key), height)
        if alternate is None:
            raise ValueError(
                f"Analytical replay did not return a crossing at tick {key}"
            )
        targets = np.array([future["aim"][:2], alternate["aim"][:2]])
        errors.append(1000 * np.linalg.norm(targets - hit, axis=1))
    rmse = np.sqrt(np.mean(np.square(errors), axis=0))
    return dict(
        shared_bindings={k: baseline[k] for k in shared},
        identical_command_prefix_steps=first,
        live={
            r["predictor"]: {
                k: r[k]
                for k in (
                    "forecasts",
                    "prediction_steps",
                    "rim_error_mm",
                    "retained_seconds",
                    "caught",
                )
            }
            for r in (baseline, candidate)
        },
        identical_seed_replay=dict(
            frames=len(errors),
            reference_run="external",
            height_m=height,
            external_xy_rmse_mm=float(rmse[0]),
            analytical_xy_rmse_mm=float(rmse[1]),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external_run", type=Path)
    parser.add_argument("analytical_run", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.external_run, args.analytical_run), indent=2))
