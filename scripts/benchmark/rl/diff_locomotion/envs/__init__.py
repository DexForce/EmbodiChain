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
"""Locomotion environments, robot task specs, differentiable rewards, and actuators."""

from __future__ import annotations

from .rewards import (
    annealed_target_step_rms,
    compute_diff_smooth_v2_terms,
    resolve_quad_diagonal_pairs,
)
from .robots import (
    DEFAULT_EVAL_INTERVAL_STEPS,
    DEFAULT_TOTAL_STEPS,
    TASK_REGISTRY,
    CommandSpec,
    DRSpec,
    LocoTaskSpec,
    RewardSpec,
    get_task_spec,
    list_tasks,
)

__all__ = [
    "CommandSpec",
    "DEFAULT_EVAL_INTERVAL_STEPS",
    "DEFAULT_TOTAL_STEPS",
    "DRSpec",
    "LocoTaskSpec",
    "RewardSpec",
    "TASK_REGISTRY",
    "annealed_target_step_rms",
    "compute_diff_smooth_v2_terms",
    "get_task_spec",
    "list_tasks",
    "resolve_quad_diagonal_pairs",
]
