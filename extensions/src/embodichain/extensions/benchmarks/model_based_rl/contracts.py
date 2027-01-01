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

"""Simulator-independent contracts for the Model-Based RL benchmark suite.

Defines the canonical taxonomy across task families, transition tracks
(``dynamics``, ``ndm``, ``kinematics``), orthogonal method families versus
execution runtimes, selection protocols, and all seven evaluation metric
categories (efficiency, throughput, gradient quality, task performance,
stability, cross-simulator fidelity, and zero-shot robustness).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, field, is_dataclass
import math
import os
from typing import Any, Literal

from embodichain.utils.configclass import (
    _validate as _configclass_validate,
    configclass,
)

SCHEMA_VERSION = "1.0"

TaskFamily = Literal[
    "balance_flight",
    "locomotion",
    "articulated_manipulation",
    "free_object_manipulation",
    "assembly",
]
TransitionTrack = Literal["dynamics", "ndm", "kinematics"]
TaskOwnership = Literal["benchmark", "official_task"]
MethodFamily = Literal["model_free", "analytic", "hybrid", "surrogate"]
MethodRole = Literal["candidate", "baseline", "reference"]
RuntimeBackend = Literal["eager", "cuda_graph", "split_graph"]
SelectionProtocol = Literal["fixed_budget", "val_threshold_stop"]
SuiteTier = Literal["smoke", "standard", "full"]
CriterionKind = Literal[
    "final_step",
    "first_hit",
    "cumulative_count",
    "sustained_hold",
    "peak_constraint",
]
RunStatus = Literal[
    "passed",
    "failed_threshold",
    "completed",
    "crashed",
    "not_run",
    "skipped",
]
ContactStratum = Literal["no_contact", "sustained_contact", "contact_switch"]
ActionDimBucket = Literal["low_1_7", "mid_8_19", "high_20_plus"]

VALID_TASK_FAMILIES: tuple[TaskFamily, ...] = (
    "balance_flight",
    "locomotion",
    "articulated_manipulation",
    "free_object_manipulation",
    "assembly",
)
VALID_TRANSITION_TRACKS: tuple[TransitionTrack, ...] = (
    "dynamics",
    "ndm",
    "kinematics",
)
VALID_METHOD_FAMILIES: tuple[MethodFamily, ...] = (
    "model_free",
    "analytic",
    "hybrid",
    "surrogate",
)
VALID_RUNTIME_BACKENDS: tuple[RuntimeBackend, ...] = (
    "eager",
    "cuda_graph",
    "split_graph",
)
VALID_SELECTION_PROTOCOLS: tuple[SelectionProtocol, ...] = (
    "fixed_budget",
    "val_threshold_stop",
)
VALID_RUN_STATUSES: tuple[RunStatus, ...] = (
    "passed",
    "failed_threshold",
    "completed",
    "crashed",
    "not_run",
    "skipped",
)

__all__ = [
    "ActionDimBucket",
    "BenchmarkReport",
    "ContactStratum",
    "CriterionKind",
    "CriterionSpec",
    "EfficiencySummary",
    "FidelityRecord",
    "GradientAuditRecord",
    "GradientStratumSummary",
    "MethodFamily",
    "MethodRole",
    "MethodSpec",
    "RobustnessRecord",
    "RunProvenance",
    "RunRecord",
    "RunStatus",
    "RuntimeBackend",
    "SCHEMA_VERSION",
    "SelectionProtocol",
    "StabilitySummary",
    "SuiteSpec",
    "SuiteTier",
    "TaskFamily",
    "TaskOwnership",
    "TaskSpec",
    "ThroughputRecord",
    "TransitionTrack",
    "VALID_METHOD_FAMILIES",
    "VALID_RUN_STATUSES",
    "VALID_RUNTIME_BACKENDS",
    "VALID_SELECTION_PROTOCOLS",
    "VALID_TASK_FAMILIES",
    "VALID_TRANSITION_TRACKS",
    "action_dim_bucket",
    "json_safe",
]


def action_dim_bucket(action_dim: int | None) -> ActionDimBucket | None:
    """Map an action-space dimension (DoF) to a canonical scaling bucket."""
    if action_dim is None:
        return None
    dim = int(action_dim)
    if dim <= 0:
        return None
    if dim <= 7:
        return "low_1_7"
    if dim <= 19:
        return "mid_8_19"
    return "high_20_plus"


def json_safe(value: Any) -> Any:
    """Recursively convert dataclass/path/numeric values into JSON-safe types."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, os.PathLike):
        return str(os.fspath(value))
    if is_dataclass(value) and not isinstance(value, type):
        return json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return [json_safe(v) for v in sorted(value, key=str)]
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return json_safe(item_fn())
        except Exception:
            pass
    return str(value)


_VALID_CRITERION_KINDS: tuple[CriterionKind, ...] = (
    "final_step",
    "first_hit",
    "cumulative_count",
    "sustained_hold",
    "peak_constraint",
)
_VALID_COMPARATORS: tuple[str, ...] = (">=", ">", "<=", "<")


def _attach_configclass_validator(cls: type[Any]) -> type[Any]:
    """Wrap ``@configclass`` validation so ``validate()`` checks both ``MISSING`` and invariants."""

    def _validate_cfg(self: Any, prefix: str = "") -> list[str]:
        missing = _configclass_validate(self, prefix=prefix)
        if prefix == "":
            self._check_invariants()
        return missing

    _validate_cfg.__name__ = "validate"
    _validate_cfg.__qualname__ = f"{cls.__name__}.validate"
    cls.validate = _validate_cfg
    return cls


@configclass
class CriterionSpec:
    """Machine-readable definition of a primary or strict physical success test."""

    name: str = MISSING  # type: ignore[assignment]
    kind: CriterionKind = MISSING  # type: ignore[assignment]
    metric_key: str = "success"
    threshold: float = 0.5
    comparator: Literal[">=", ">", "<=", "<"] = ">="
    hold_steps: int = 1
    description: str = ""

    def _check_invariants(self) -> None:
        if not self.name:
            raise ValueError("CriterionSpec requires a non-empty name.")
        if self.kind not in _VALID_CRITERION_KINDS:
            raise ValueError(
                f"Invalid criterion kind {self.kind!r}; expected one of {_VALID_CRITERION_KINDS}."
            )
        if not self.metric_key:
            raise ValueError("CriterionSpec requires a non-empty metric_key.")
        if self.comparator not in _VALID_COMPARATORS:
            raise ValueError(
                f"Invalid comparator {self.comparator!r}; expected one of {_VALID_COMPARATORS}."
            )
        if self.hold_steps < 1:
            raise ValueError("CriterionSpec hold_steps must be >= 1.")

    def __post_init__(self) -> None:
        if self.name is MISSING or self.kind is MISSING:
            return
        self._check_invariants()


_attach_configclass_validator(CriterionSpec)


@configclass
class TaskSpec:
    """Declarative specification for one Model-Based RL benchmark task."""

    task_id: str = MISSING  # type: ignore[assignment]
    env_id: str = MISSING  # type: ignore[assignment]
    family: TaskFamily = MISSING  # type: ignore[assignment]
    track: TransitionTrack = MISSING  # type: ignore[assignment]
    ownership: TaskOwnership = MISSING  # type: ignore[assignment]
    config_dir: str = MISSING  # type: ignore[assignment]
    algorithms: tuple[str, ...] = MISSING  # type: ignore[assignment]
    primary_criterion: CriterionSpec = MISSING  # type: ignore[assignment]
    strict_criterion: CriterionSpec | None = None
    specialist_metrics: tuple[str, ...] = ()
    action_dim: int | None = None
    supports_ood_corners: bool = False
    robustness_perturbation_scale: float = 0.20
    sim_prerequisites: tuple[str, ...] = ("rigid_only",)
    grad_tags: tuple[str, ...] = ()
    isaac_reference_id: str | None = None
    notes: str = ""

    def _check_invariants(self) -> None:
        if not self.task_id or not self.env_id:
            raise ValueError("TaskSpec requires non-empty task_id and env_id.")
        if self.family not in VALID_TASK_FAMILIES:
            raise ValueError(
                f"Invalid task family {self.family!r}; expected one of {VALID_TASK_FAMILIES}."
            )
        if self.track not in VALID_TRANSITION_TRACKS:
            raise ValueError(
                f"Invalid transition track {self.track!r}; expected one of {VALID_TRANSITION_TRACKS}."
            )
        if self.ownership not in ("benchmark", "official_task"):
            raise ValueError(f"Invalid task ownership {self.ownership!r}.")
        if not self.algorithms:
            raise ValueError(
                f"Task {self.task_id!r} must declare at least one algorithm."
            )
        self.primary_criterion.validate()
        if self.strict_criterion is not None:
            self.strict_criterion.validate()

    def __post_init__(self) -> None:
        required = (
            self.task_id,
            self.env_id,
            self.family,
            self.track,
            self.ownership,
            self.config_dir,
            self.algorithms,
            self.primary_criterion,
        )
        if any(value is MISSING for value in required):
            return
        self._check_invariants()


_attach_configclass_validator(TaskSpec)


@configclass
class MethodSpec:
    """Orthogonal description of a policy optimization method and its runtime."""

    method_id: str = MISSING  # type: ignore[assignment]
    algorithm: str = MISSING  # type: ignore[assignment]
    family: MethodFamily = MISSING  # type: ignore[assignment]
    role: MethodRole = "candidate"
    runtime_backend: RuntimeBackend = "cuda_graph"
    value_bootstrap: bool = True
    uses_physics_gradient: bool = True
    agent_config_key: str = ""
    trainer_overrides: dict[str, Any] = field(default_factory=dict)

    def _check_invariants(self) -> None:
        if not self.method_id or not self.algorithm:
            raise ValueError("MethodSpec requires non-empty method_id and algorithm.")
        if self.family not in VALID_METHOD_FAMILIES:
            raise ValueError(f"Invalid method family {self.family!r}.")
        if self.runtime_backend not in VALID_RUNTIME_BACKENDS:
            raise ValueError(f"Invalid runtime backend {self.runtime_backend!r}.")

    def __post_init__(self) -> None:
        if any(
            value is MISSING for value in (self.method_id, self.algorithm, self.family)
        ):
            return
        self._check_invariants()

    @property
    def resolved_agent_key(self) -> str:
        """Return the ``agents/<key>.yaml`` stem backing this method."""
        return self.agent_config_key or self.algorithm


_attach_configclass_validator(MethodSpec)


@configclass
class SuiteSpec:
    """Declarative benchmark suite tier and evaluation protocol."""

    suite_id: str = MISSING  # type: ignore[assignment]
    tier: SuiteTier = MISSING  # type: ignore[assignment]
    track: TransitionTrack = MISSING  # type: ignore[assignment]
    tasks: tuple[str, ...] = MISSING  # type: ignore[assignment]
    methods: tuple[str, ...] = MISSING  # type: ignore[assignment]
    seeds: tuple[int, ...] = (0,)
    selection_protocol: SelectionProtocol = "fixed_budget"
    eval_episodes: int = 256
    eval_seed: int = 777
    val_seed: int = 2731
    success_threshold: float = 0.80
    sustain_evals: int = 3
    iterations_override: int | None = None
    num_envs_override: int | None = None
    enable_gradient_audit: bool = False
    enable_throughput_bench: bool = False
    enable_robustness: bool = False
    enable_fidelity: bool = False
    protocol_version: str = SCHEMA_VERSION
    description: str = ""

    def _check_invariants(self) -> None:
        if not self.suite_id:
            raise ValueError("SuiteSpec requires a non-empty suite_id.")
        if self.track not in VALID_TRANSITION_TRACKS:
            raise ValueError(f"Invalid suite track {self.track!r}.")
        if self.selection_protocol not in VALID_SELECTION_PROTOCOLS:
            raise ValueError(f"Invalid selection protocol {self.selection_protocol!r}.")
        if self.eval_episodes <= 0:
            raise ValueError("eval_episodes must be positive.")
        if not self.tasks:
            raise ValueError(f"Suite {self.suite_id!r} must include at least one task.")
        if not self.methods:
            raise ValueError(
                f"Suite {self.suite_id!r} must include at least one method."
            )

    def __post_init__(self) -> None:
        required = (
            self.suite_id,
            self.tier,
            self.track,
            self.tasks,
            self.methods,
        )
        if any(value is MISSING for value in required):
            return
        self._check_invariants()


_attach_configclass_validator(SuiteSpec)


@dataclass(frozen=True)
class RunProvenance:
    """Hardware, software, and configuration fingerprint for comparability checks."""

    git_sha: str | None = None
    dexsim_version: str | None = None
    torch_version: str | None = None
    gpu_name: str | None = None
    num_envs: int | None = None
    horizon_h: int | None = None
    graph_chunk_size: int | None = None
    runtime_backend: RuntimeBackend = "eager"
    deterministic: bool | None = None
    model_seed: int | None = None
    rollout_seed: int | None = None
    eval_seed: int = 777
    val_seed: int = 2731
    obs_normalization: bool | None = None
    action_clipping: bool | None = None
    selection_protocol: SelectionProtocol = "fixed_budget"

    def throughput_key(self) -> tuple[Any, ...]:
        """Return the strict comparability key required before computing speedups."""
        return (
            self.gpu_name,
            self.dexsim_version,
            self.num_envs,
            self.deterministic,
        )


@dataclass(frozen=True)
class EfficiencySummary:
    """Sample-efficiency and wall-clock-efficiency metrics."""

    sample_auc: float | None = None
    wall_time_auc: float | None = None
    steps_to_threshold_first_hit: int | None = None
    steps_to_threshold_sustained: int | None = None
    wall_time_to_threshold_s: float | None = None
    train_only_wall_time_s: float | None = None
    train_only_wall_time_auc: float | None = None
    train_only_wall_time_to_threshold_s: float | None = None
    fixed_wall_time_budget_s: float | None = None
    fixed_wall_time_auc: float | None = None
    threshold: float = 0.80
    sustain_evals: int = 3


@dataclass(frozen=True)
class StabilitySummary:
    """Training numerical and convergence stability counters."""

    nan_count: int = 0
    oom_count: int = 0
    crash_count: int = 0
    skipped_updates: int = 0
    post_threshold_drops: int = 0


@dataclass(frozen=True)
class GradientStratumSummary:
    """Finite-difference vs analytic gradient metrics for one contact stratum."""

    stratum: ContactStratum
    samples: int = 0
    passed: int = 0
    pass_rate: float | None = None
    mean_rel_err: float | None = None
    max_rel_err: float | None = None
    mean_cosine: float | None = None


@dataclass(frozen=True)
class GradientAuditRecord:
    """Structured VJP vs finite-difference gradient quality audit result."""

    task_id: str
    env_id: str
    status: RunStatus = "not_run"
    horizon_steps: int = 6
    rel_err_tol: float = 1.0e-2
    overall_rel_err: float | None = None
    overall_cosine: float | None = None
    overall_passed: bool | None = None
    strata: dict[str, GradientStratumSummary] = field(default_factory=dict)
    notes: str = ""


@dataclass(frozen=True)
class ThroughputRecord:
    """Forward, forward+backward, training throughput, and VRAM measurements."""

    task_id: str
    env_id: str
    status: RunStatus = "not_run"
    num_envs: int | None = None
    horizon_h: int | None = None
    forward_sps: float | None = None
    forward_rtf: float | None = None
    forward_backward_sps: float | None = None
    backward_overhead_x: float | None = None
    training_sps: float | None = None
    end_to_end_sps: float | None = None
    peak_vram_mb: float | None = None
    sweep: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""


@dataclass(frozen=True)
class RobustnessRecord:
    """Zero-shot dynamics perturbation and OOD parameter corner evaluation."""

    status: RunStatus = "not_run"
    mode: Literal["mass_friction_20pct", "ood_corners", "combined"] = (
        "mass_friction_20pct"
    )
    nominal_success_rate: float | None = None
    nominal_return: float | None = None
    mean_perturbed_success_rate: float | None = None
    worst_perturbed_success_rate: float | None = None
    max_success_drop: float | None = None
    worst_regime: str | None = None
    regimes: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""


@dataclass(frozen=True)
class FidelityRecord:
    """Cross-simulator physical fidelity evaluation against an external engine."""

    status: RunStatus = "not_run"
    reference_engine: str = "isaac_lab"
    reference_task_id: str | None = None
    source_success_rate: float | None = None
    reference_success_rate: float | None = None
    success_rate_gap: float | None = None
    open_loop_qpos_rmse: float | None = None
    open_loop_body_pos_rmse_m: float | None = None
    notes: str = "External simulator fidelity check not executed."


@dataclass(frozen=True)
class RunRecord:
    """Complete machine-readable record for one ``(task, method, seed)`` run."""

    task_id: str
    env_id: str
    family: TaskFamily
    track: TransitionTrack
    method_id: str
    method_family: MethodFamily
    runtime_backend: RuntimeBackend
    seed: int
    status: RunStatus
    provenance: RunProvenance = field(default_factory=RunProvenance)
    total_steps: int = 0
    wall_time_s: float = 0.0
    train_only_wall_time_s: float | None = None
    training_sps: float | None = None
    peak_vram_mb: float | None = None
    primary_success_rate: float | None = None
    strict_success_rate: float | None = None
    avg_return: float | None = None
    raw_return: float | None = None
    avg_episode_length: float | None = None
    action_dim: int | None = None
    physical_quality: dict[str, float] = field(default_factory=dict)
    specialist_metrics: dict[str, float] = field(default_factory=dict)
    efficiency: EfficiencySummary = field(default_factory=EfficiencySummary)
    stability: StabilitySummary = field(default_factory=StabilitySummary)
    robustness: RobustnessRecord = field(default_factory=RobustnessRecord)
    fidelity: FidelityRecord = field(default_factory=FidelityRecord)
    checkpoint_tag: str = "latest"
    checkpoint_path: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-safe dictionary."""
        return json_safe(asdict(self))


@dataclass(frozen=True)
class BenchmarkReport:
    """Top-level benchmark report payload written to ``results.json``."""

    schema_version: str
    suite_id: str
    track: TransitionTrack
    selection_protocol: SelectionProtocol
    created_at: str
    metadata: dict[str, Any]
    runs: list[dict[str, Any]]
    aggregates: list[dict[str, Any]]
    gradient_audits: list[dict[str, Any]] = field(default_factory=list)
    throughput_records: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize into a JSON-safe dictionary."""
        return json_safe(asdict(self))
