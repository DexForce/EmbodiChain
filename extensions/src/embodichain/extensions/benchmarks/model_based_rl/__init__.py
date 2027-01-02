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

"""Standardized Model-Based RL benchmark package (starting with the ``dynamics`` track)."""

from __future__ import annotations

from .contracts import (
    ActionDimBucket,
    BenchmarkReport,
    CriterionSpec,
    EfficiencySummary,
    FidelityRecord,
    GradientAuditRecord,
    MethodSpec,
    RobustnessRecord,
    RunProvenance,
    RunRecord,
    SCHEMA_VERSION,
    StabilitySummary,
    SuiteSpec,
    TaskSpec,
    ThroughputRecord,
    action_dim_bucket,
)
from .registry import (
    METHOD_REGISTRY,
    list_suites,
    load_suite,
    load_task_registry,
    resolve_agent_config,
    resolve_method,
    resolve_task_config_dir,
)
from .reporting import (
    aggregate_records,
    compute_rliable_summary,
    format_markdown_report,
    write_report_bundle,
)
from .runner import run_benchmark_suite
from .validation import ValidationIssue, validate_suite, validate_task_contract

__all__ = [
    "ActionDimBucket",
    "BenchmarkReport",
    "CriterionSpec",
    "EfficiencySummary",
    "FidelityRecord",
    "GradientAuditRecord",
    "METHOD_REGISTRY",
    "MethodSpec",
    "RobustnessRecord",
    "RunProvenance",
    "RunRecord",
    "SCHEMA_VERSION",
    "StabilitySummary",
    "SuiteSpec",
    "TaskSpec",
    "ThroughputRecord",
    "ValidationIssue",
    "action_dim_bucket",
    "aggregate_records",
    "compute_rliable_summary",
    "format_markdown_report",
    "list_suites",
    "load_suite",
    "load_task_registry",
    "resolve_agent_config",
    "resolve_method",
    "resolve_task_config_dir",
    "run_benchmark_suite",
    "validate_suite",
    "validate_task_contract",
    "write_report_bundle",
]
