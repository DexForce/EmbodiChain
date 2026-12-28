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

"""Motion Generation Benchmark: Offline Planning and Online Reactive evaluation.

Loading suites, resolving robots, or evaluating trajectories never constructs a
simulator. Simulator-backed planners instantiate headless scenes lazily.
"""

from __future__ import annotations

from .config import (
    MethodSpec,
    SuiteSpec,
    TrackSpec,
    available_builtin_suites,
    load_suite,
    method_execution_protocol_sha256,
    method_execution_protocol_signature,
    stable_config_sha256,
)
from .contracts import (
    AttachedSphere,
    BenchmarkReport,
    CaseOutcome,
    MeshObstacle,
    MethodSummary,
    MotionCase,
    MotionLimitSpec,
    OfflinePlanOutput,
    OnlineRolloutTrace,
    OnlineStepCommand,
    OnlineTarget,
    PrimitiveObstacle,
    SceneSpec,
    ToleranceSpec,
)
from .dataset import (
    ensure_suite_corpus,
    generate_suite_cases,
    load_corpus,
    save_corpus,
)
from .evaluator import evaluate_offline_output, evaluate_online_trace
from .planners import (
    OfflinePlanner,
    OnlineController,
    PlannerContext,
    create_offline_planner,
    create_online_controller,
    register_offline_planner,
    register_online_controller,
)
from .reporting import (
    compare_reports,
    format_markdown_report,
    summarize_method_outcomes,
    write_benchmark_artifacts,
)
from .robots import (
    BUILTIN_ROBOT_IDS,
    BenchmarkRobot,
    BenchmarkRobotKinematics,
    RobotSpec,
    builtin_robot_spec,
    canonical_robot_id,
    resolve_benchmark_robot,
)
from .runner import DEFAULT_CORPUS_ROOT, run_benchmark, run_online_case

__all__ = [
    "AttachedSphere",
    "BUILTIN_ROBOT_IDS",
    "BenchmarkReport",
    "BenchmarkRobot",
    "BenchmarkRobotKinematics",
    "CaseOutcome",
    "DEFAULT_CORPUS_ROOT",
    "MeshObstacle",
    "MethodSpec",
    "MethodSummary",
    "MotionCase",
    "MotionLimitSpec",
    "OfflinePlanOutput",
    "OfflinePlanner",
    "OnlineController",
    "OnlineRolloutTrace",
    "OnlineStepCommand",
    "OnlineTarget",
    "PlannerContext",
    "PrimitiveObstacle",
    "RobotSpec",
    "SceneSpec",
    "SuiteSpec",
    "ToleranceSpec",
    "TrackSpec",
    "available_builtin_suites",
    "builtin_robot_spec",
    "canonical_robot_id",
    "compare_reports",
    "create_offline_planner",
    "create_online_controller",
    "ensure_suite_corpus",
    "evaluate_offline_output",
    "evaluate_online_trace",
    "format_markdown_report",
    "generate_suite_cases",
    "load_corpus",
    "load_suite",
    "method_execution_protocol_sha256",
    "method_execution_protocol_signature",
    "register_offline_planner",
    "register_online_controller",
    "resolve_benchmark_robot",
    "run_benchmark",
    "run_online_case",
    "save_corpus",
    "stable_config_sha256",
    "summarize_method_outcomes",
    "write_benchmark_artifacts",
]
