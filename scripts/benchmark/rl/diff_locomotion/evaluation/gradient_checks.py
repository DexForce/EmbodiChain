# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Summarize contact histories and validate finite-difference reruns without a simulator."""

from __future__ import annotations

import math
from typing import Any


def observed_regime(counts: list[int]) -> str:
    """Classify an observed contact sequence.

    Args:
        counts: Active normal force count after each physics substep.

    Returns:
        No contact, persistent contact, a landing or another transition.
    """
    if not counts or min(counts) < 0:
        raise ValueError("Expected nonnegative contact counts for each substep.")
    if max(counts) == 0:
        return "no_contact"
    if min(counts) > 0:
        return "persistent_contact"
    if counts[0] == 0 and counts[-1] > 0:
        return "contact_switching"
    return "other"


def contact_evidence(
    regime: str,
    counts: list[int],
    objective: float,
    analytic: list[float],
    finite_difference: list[float],
    perturbations: list[tuple[list[int], list[int], float, float]],
) -> dict[str, Any]:
    """Record the actual trajectory and both perturbations in time-major action order.

    Matching counts do not establish that the same contact pairs remained active.
    The historical consistency fraction compares just the two perturbed trajectories.

    Args:
        regime: Contact sequence requested by the sampler.
        counts: Observed contact count after each unperturbed substep.
        objective: Unperturbed scalar loss.
        analytic: Flattened adjoint at the unperturbed actions.
        finite_difference: Central differences in the same order.
        perturbations: Positive and negative contact traces and their two losses
            for each perturbed action coordinate.

    Returns:
        Contact classification, matching fractions and per-coordinate evidence.
    """
    actual = observed_regime(counts)
    if not perturbations:
        raise ValueError("Expected at least one perturbed action coordinate.")

    def number(value: float) -> float | None:
        return value if math.isfinite(value) else None

    coordinates = []
    paired = 0
    for a, fd, (plus, minus, lp, lm) in zip(
        analytic, finite_difference, perturbations, strict=True
    ):
        if len(plus) != len(counts) or len(minus) != len(counts):
            raise ValueError("Perturbed and nominal substep counts differ in length.")
        paired += plus == minus
        coordinates.append(
            {
                "analytic": number(a),
                "central": number(fd),
                "plus_loss": number(lp),
                "minus_loss": number(lm),
                "plus_counts": plus,
                "minus_counts": minus,
                "same_counts": plus == counts == minus,
            }
        )
    return {
        "observed_regime": actual,
        "regime_matches": actual == regime,
        "ncon_trace": counts,
        "nominal_loss": number(objective),
        "contact_consistent_frac": round(paired / len(coordinates), 4),
        "nominal_consistent_frac": round(
            sum(c["same_counts"] for c in coordinates) / len(coordinates), 4
        ),
        "coordinates": coordinates,
    }


def validate_resume(
    results: dict[str, Any],
    *,
    horizon: int,
    substeps: int | None,
    num_samples: int,
    eps: float,
    precisions: list[str],
    check_dr: bool,
) -> None:
    """Reject mixed settings or incomplete evidence before appending another task.

    Args:
        results: Existing records keyed by task.
        horizon: Number of control steps per sample.
        substeps: Optional override of the task's physics steps per action.
        num_samples: Number of samples per contact regime.
        eps: Action perturbation size.
        precisions: Requested solver precision modes.
        check_dr: Whether to require the per-world randomization check.
    """
    for task, record in results.items():
        expected = {
            "task": task,
            "horizon": horizon,
            "substeps_per_step": (
                substeps
                if substeps is not None
                else record.get("audit", {}).get("control_substeps")
            ),
            "num_samples": num_samples,
            "eps": eps,
        }
        for key, value in expected.items():
            if value is None or record.get(key) != value:
                raise ValueError(f"{task}: incompatible {key}. Use a new --out file.")
        groups = record.get("precisions", {})
        if set(groups) != set(precisions) or check_dr != ("per_world_dr" in record):
            raise ValueError(
                f"{task}: different precision or DR checks. Use a new --out file."
            )
        dimension = record.get("audit", {}).get("action_dim", 0)
        if dimension <= 0:
            raise ValueError(f"{task}: missing action dimension. Use a new --out file.")
        if (
            check_dr
            and len(
                record["per_world_dr"].get("precisions", {}).get("fp32_refined", [])
            )
            != 4
        ):
            raise ValueError(f"{task}: incomplete DR checks. Use a new --out file.")
        for regimes in groups.values():
            if set(regimes) != {
                "no_contact",
                "persistent_contact",
                "contact_switching",
            }:
                raise ValueError(
                    f"{task}: missing contact regimes. Use a new --out file."
                )
            for group in regimes.values():
                samples = group.get("samples", [])
                if len(samples) != num_samples or any(
                    len(s.get("coordinates", [])) != horizon * dimension
                    or len(s.get("ncon_trace", []))
                    != horizon * expected["substeps_per_step"]
                    for s in samples
                ):
                    raise ValueError(
                        f"{task}: incomplete samples. Use a new --out file."
                    )
