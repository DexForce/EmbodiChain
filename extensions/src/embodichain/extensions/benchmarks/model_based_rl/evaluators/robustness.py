# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Zero-shot dynamics perturbation and OOD parameter corner evaluation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import itertools
import math
from typing import Any

from ..contracts import RobustnessRecord

__all__ = [
    "build_mass_friction_perturbation_grid",
    "build_physics_corner_grid",
    "summarize_ood_regimes",
    "summarize_robustness_regimes",
]


def _format_param_value(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(f"{float(v):g}" for v in value) + "]"
    return f"{float(value):g}"


def _finite_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def build_physics_corner_grid(
    nominal: Mapping[str, Any],
    bounds: Mapping[str, tuple[Any, Any]],
) -> list[dict[str, Any]]:
    """Return ``nominal`` followed by all :math:`2^K` parameter-bound corners."""
    names = list(bounds.keys())
    regimes: list[dict[str, Any]] = [
        {
            "regime": "nominal",
            "is_corner": False,
            "params": {k: nominal[k] for k in names},
        }
    ]
    if not names:
        return regimes
    axis_values = [(bounds[k][0], bounds[k][1]) for k in names]
    for combo in itertools.product(*axis_values):
        params = {k: v for k, v in zip(names, combo)}
        label = ",".join(f"{k}={_format_param_value(params[k])}" for k in names)
        regimes.append({"regime": label, "is_corner": True, "params": params})
    return regimes


def build_mass_friction_perturbation_grid(
    scale: float = 0.20,
) -> list[dict[str, Any]]:
    """Return the standard zero-shot ``+/-scale`` mass & friction perturbation matrix.

    Matches the benchmark proposal's 6-regime robustness protocol: nominal,
    mass ``(1 - s, 1 + s)``, friction ``(1 - s, 1 + s)``, and joint low/high
    corners.
    """
    lo = round(1.0 - float(scale), 4)
    hi = round(1.0 + float(scale), 4)
    pct = int(round(100.0 * float(scale)))
    return [
        {
            "regime": "nominal",
            "is_perturbed": False,
            "mass_scale": 1.0,
            "friction_scale": 1.0,
        },
        {
            "regime": f"mass_-{pct}pct",
            "is_perturbed": True,
            "mass_scale": lo,
            "friction_scale": 1.0,
        },
        {
            "regime": f"mass_+{pct}pct",
            "is_perturbed": True,
            "mass_scale": hi,
            "friction_scale": 1.0,
        },
        {
            "regime": f"friction_-{pct}pct",
            "is_perturbed": True,
            "mass_scale": 1.0,
            "friction_scale": lo,
        },
        {
            "regime": f"friction_+{pct}pct",
            "is_perturbed": True,
            "mass_scale": 1.0,
            "friction_scale": hi,
        },
        {
            "regime": f"mass_-{pct}pct_friction_-{pct}pct",
            "is_perturbed": True,
            "mass_scale": lo,
            "friction_scale": lo,
        },
        {
            "regime": f"mass_+{pct}pct_friction_+{pct}pct",
            "is_perturbed": True,
            "mass_scale": hi,
            "friction_scale": hi,
        },
    ]


def summarize_ood_regimes(regimes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute nominal, mean-corner, and worst-corner OOD robustness statistics."""
    nominal_entry = next(
        (r for r in regimes if not r.get("is_corner", False)),
        None,
    )
    corners = [r for r in regimes if r.get("is_corner", False)]

    nom_ret = (
        _finite_float(nominal_entry["metrics"].get("eval/avg_reward"))
        if nominal_entry is not None
        else float("nan")
    )
    nom_suc = (
        _finite_float(nominal_entry["metrics"].get("eval/success_rate"))
        if nominal_entry is not None
        else float("nan")
    )
    if not corners:
        return {
            "num_corners": 0,
            "nominal_return": nom_ret,
            "nominal_success_rate": nom_suc,
            "mean_corner_return": nom_ret,
            "mean_corner_success_rate": nom_suc,
            "worst_corner_return": nom_ret,
            "worst_corner_success_rate": nom_suc,
            "worst_corner_regime": "nominal",
            "corner_drop_return": 0.0,
            "corner_drop_success_rate": 0.0,
        }

    corner_rets = [
        (_finite_float(c["metrics"].get("eval/avg_reward")), c) for c in corners
    ]
    corner_sucs = [
        _finite_float(c["metrics"].get("eval/success_rate")) for c in corners
    ]
    valid_rets = [(v, c) for v, c in corner_rets if math.isfinite(v)]
    valid_sucs = [v for v in corner_sucs if math.isfinite(v)]

    if valid_rets:
        mean_ret = sum(v for v, _ in valid_rets) / len(valid_rets)
        worst_ret, worst_entry = min(valid_rets, key=lambda item: item[0])
        worst_regime = str(worst_entry.get("regime", ""))
        worst_suc = _finite_float(worst_entry["metrics"].get("eval/success_rate"))
    else:
        mean_ret = float("nan")
        worst_ret = float("nan")
        worst_regime = ""
        worst_suc = float("nan")

    mean_suc = (sum(valid_sucs) / len(valid_sucs)) if valid_sucs else float("nan")
    drop_ret = (
        nom_ret - worst_ret
        if math.isfinite(nom_ret) and math.isfinite(worst_ret)
        else float("nan")
    )
    drop_suc = (
        nom_suc - worst_suc
        if math.isfinite(nom_suc) and math.isfinite(worst_suc)
        else float("nan")
    )
    return {
        "num_corners": len(corners),
        "nominal_return": nom_ret,
        "nominal_success_rate": nom_suc,
        "mean_corner_return": mean_ret,
        "mean_corner_success_rate": mean_suc,
        "worst_corner_return": worst_ret,
        "worst_corner_success_rate": worst_suc,
        "worst_corner_regime": worst_regime,
        "corner_drop_return": drop_ret,
        "corner_drop_success_rate": drop_suc,
    }


def summarize_robustness_regimes(
    regimes: Sequence[Mapping[str, Any]],
    *,
    mode: str = "mass_friction_20pct",
) -> RobustnessRecord:
    """Summarize nominal vs perturbed regimes into a :class:`RobustnessRecord`."""
    if not regimes:
        return RobustnessRecord(status="not_run", mode=mode)  # type: ignore[arg-type]

    nominal = next(
        (r for r in regimes if not r.get("is_perturbed", r.get("is_corner", False))),
        None,
    )
    perturbed = [r for r in regimes if r.get("is_perturbed", r.get("is_corner", False))]
    nom_suc = (
        _finite_float(nominal["metrics"].get("eval/success_rate"))
        if nominal is not None
        else float("nan")
    )
    nom_ret = (
        _finite_float(nominal["metrics"].get("eval/avg_reward"))
        if nominal is not None
        else float("nan")
    )

    valid_perturbed = [
        (_finite_float(r["metrics"].get("eval/success_rate")), r)
        for r in perturbed
        if math.isfinite(_finite_float(r["metrics"].get("eval/success_rate")))
    ]
    if valid_perturbed:
        mean_suc = sum(v for v, _ in valid_perturbed) / len(valid_perturbed)
        worst_suc, worst_entry = min(valid_perturbed, key=lambda item: item[0])
        worst_regime = str(worst_entry.get("regime", ""))
        max_drop = (nom_suc - worst_suc) if math.isfinite(nom_suc) else None
    else:
        mean_suc = None
        worst_suc = None
        worst_regime = None
        max_drop = None

    return RobustnessRecord(
        status="completed",
        mode=mode,  # type: ignore[arg-type]
        nominal_success_rate=nom_suc if math.isfinite(nom_suc) else None,
        nominal_return=nom_ret if math.isfinite(nom_ret) else None,
        mean_perturbed_success_rate=mean_suc,
        worst_perturbed_success_rate=worst_suc,
        max_success_drop=max_drop,
        worst_regime=worst_regime,
        regimes=[dict(r) for r in regimes],
    )
