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

"""Evaluation stage modules covering all seven benchmark metric categories."""

from __future__ import annotations

from .efficiency import (
    bootstrap_iqm,
    bootstrap_paired_difference,
    compute_efficiency_summary,
    compute_stability_summary,
    fixed_horizon_auc,
    interquartile_mean,
    performance_profile,
    probability_of_improvement,
    trapezoidal_auc,
)
from .fidelity import build_unrun_fidelity_record
from .gradient import audit_task_gradients, classify_contact_stratum
from .robustness import (
    build_mass_friction_perturbation_grid,
    build_physics_corner_grid,
    summarize_ood_regimes,
    summarize_robustness_regimes,
)
from .task_eval import (
    EpisodeTraceCollector,
    evaluate_policy_checkpoint,
    rescore_episode_traces,
)
from .throughput import measure_task_throughput

__all__ = [
    "EpisodeTraceCollector",
    "audit_task_gradients",
    "bootstrap_iqm",
    "bootstrap_paired_difference",
    "build_mass_friction_perturbation_grid",
    "build_physics_corner_grid",
    "build_unrun_fidelity_record",
    "classify_contact_stratum",
    "compute_efficiency_summary",
    "compute_stability_summary",
    "evaluate_policy_checkpoint",
    "fixed_horizon_auc",
    "interquartile_mean",
    "measure_task_throughput",
    "performance_profile",
    "probability_of_improvement",
    "rescore_episode_traces",
    "summarize_ood_regimes",
    "summarize_robustness_regimes",
    "trapezoidal_auc",
]
