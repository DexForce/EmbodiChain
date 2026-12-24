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

"""Segment-aware expert demonstration protocol and executor."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from inspect import signature
from types import MappingProxyType
from typing import Any, Literal

import inspect
import math
import time

import torch

from embodichain.utils import configclass, logger

from ._json import json_safe_copy as _json_safe_copy
from .objectives.conditions import ObjectMotionMetrics

__all__ = [
    "DEMO_ANNOTATION_KEYS",
    "DEMO_SCHEMA_VERSION",
    "DemoExecutionCfg",
    "DemoQualification",
    "DemoEpisodeResult",
    "DemoOutputMode",
    "DemoSegment",
    "DemoSegmentOutcomeKind",
    "DemoSegmentResult",
    "execute_demo_episode",
    "resolve_demo_segments",
    "resolve_demo_instruction",
]

DEMO_SCHEMA_VERSION = 3
"""Current version of the segment-aware demonstration metadata schema."""

DEMO_ANNOTATION_KEYS = (
    "valid",
    "episode_step",
    "segment_id",
    "segment_step",
    "segment_start",
    "segment_end",
    "segment_accepted",
    "segment_attempt_id",
    "continuity_id",
    "terminated",
    "truncated",
)
"""Per-frame annotation keys stored in expert rollout buffers."""

DemoOutputMode = Literal["continuous", "segment_fragments"]
"""Supported persistence layouts for one demonstration execution."""

DemoSegmentOutcomeKind = Literal[
    "succeeded",
    "runtime_failed",
    "post_policy_failed",
    "validation_failed",
    "cancelled",
    "truncated",
    "not_attempted",
]
"""Stable, first-failure-phase outcome for one program segment row."""


class DemoQualification:
    """Measure configured object motion and numeric observation bounds.

    Args:
        env: Host supplying simulation objects, observations and control timing.
        declaration: Optional ``object_motion`` bounds and named ``observations``
            with elementwise ``min``/``max`` lists.
            Null list entries are unbounded. An observation's ``when`` is
            ``final`` (default) or ``always`` across the sampled boundaries.

    Sources must be stateless raw functions that read directly from ``env``.
    They receive an empty observation input; base-policy and cross-term input
    dependencies are unsupported. Acquisition does not advance history, apply
    policy noise/projection or invoke a stateful functor twice.
    Motion extrema stay on the host device with O(B) storage. Raw diagnostic
    observations are sampled about once per second and at episode boundaries.
    This monitor reports physical truth; the collector owns episode acceptance.
    """

    def __init__(self, env: Any, declaration: Mapping[str, Any]) -> None:
        if not isinstance(declaration, Mapping) or set(declaration) - {
            "object_motion",
            "observations",
        }:
            raise ValueError("Unknown collection qualification fields.")
        self._env = env
        motion = declaration.get("object_motion")
        self._object = None
        self._motion_limits = {}
        if motion is not None:
            if not isinstance(motion, Mapping) or set(motion) != {
                "uid",
                "min_lift_m",
                "min_tilt_deg",
                "max_return_error_m",
            }:
                raise ValueError("object_motion requires a UID and all three bounds.")
            if not isinstance(motion["uid"], str) or not motion["uid"]:
                raise ValueError("object_motion.uid must be a nonempty string.")
            self._object = env.sim.get_rigid_object(motion["uid"])
            if self._object is None:
                raise ValueError("Unknown qualification object.")
            for name in ("min_lift_m", "min_tilt_deg", "max_return_error_m"):
                value = motion[name]
                if (
                    type(value) not in (int, float)
                    or not math.isfinite(value)
                    or value < 0
                ):
                    raise ValueError("Motion bounds must be finite and nonnegative.")
                self._motion_limits[name] = float(value)
        observations = declaration.get("observations", {})
        if not isinstance(observations, Mapping):
            raise ValueError("Qualification observations must be a mapping.")
        self._sources: dict[str, tuple[Any, torch.Tensor, torch.Tensor, str]] = {}
        manager = getattr(env, "observation_manager", None)
        for name, bounds in observations.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Qualification observation names must be nonempty.")
            if not isinstance(bounds, Mapping) or set(bounds) - {"min", "max", "when"}:
                raise ValueError("Unknown observation qualification bounds.")
            lower, upper = bounds.get("min"), bounds.get("max")
            supplied = [value for value in (lower, upper) if value is not None]
            if not supplied or any(
                not isinstance(value, (list, tuple)) or not value for value in supplied
            ):
                raise ValueError("Observation bounds require nonempty min/max lists.")
            width = len(supplied[0])
            if any(len(value) != width for value in supplied):
                raise ValueError("Observation bounds must have equal widths.")
            limits = []
            for values, default in ((lower, -math.inf), (upper, math.inf)):
                converted = []
                for value in ([None] * width if values is None else values):
                    if value is not None and (
                        type(value) not in (int, float) or not math.isfinite(value)
                    ):
                        raise ValueError("Observation bounds must be finite or null.")
                    converted.append(default if value is None else float(value))
                limits.append(
                    torch.tensor(converted, dtype=torch.float64, device=env.device)
                )
            if bool((limits[0] > limits[1]).any()):
                raise ValueError("Observation minimum cannot exceed maximum.")
            when = bounds.get("when", "final")
            if when not in ("always", "final"):
                raise ValueError("Observation when must be 'always' or 'final'.")
            cfg = (
                manager.get_functor_cfg(name)
                if manager is not None
                else getattr(env.cfg.observations, name, None)
            )
            if cfg is None or not inspect.isfunction(cfg.func):
                raise ValueError(
                    "Qualification requires stateless observation functions."
                )
            self._sources[name] = (cfg, limits[0], limits[1], when)
        if self._object is None and not self._sources:
            raise ValueError("Qualification requires motion or observation bounds.")
        self._stride = max(1, round(1 / env.step_dt))
        self._motion: ObjectMotionMetrics | None = None
        self._samples: list[dict[str, Any]] = []
        self._latest: dict[str, torch.Tensor] = {}
        self._always_passed: dict[str, torch.Tensor] = {}
        self._steps = 0
        self._started: float | None = None

    @staticmethod
    def _matches_bounds(
        value: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor
    ) -> torch.Tensor:
        dtype = value.dtype if value.is_floating_point() else torch.float64
        return (
            (value >= lower.to(dtype=dtype)) & (value <= upper.to(dtype=dtype))
        ).all(-1)

    def _sample(self) -> dict[str, Any]:
        from .managers.observation_types import ObservationSample

        observations = {}
        for name, (cfg, lower, upper, when) in self._sources.items():
            try:
                value = cfg.func(self._env, {}, **cfg.params)
            except KeyError as error:
                raise ValueError(
                    f"Cannot acquire qualification observation {name!r}; sources "
                    "must read raw data directly from env without obs dependencies."
                ) from error
            if isinstance(value, ObservationSample):
                if not bool(value.valid.all()):
                    raise RuntimeError(
                        f"Qualification observation {name!r} is unavailable."
                    )
                value = value.values
            if isinstance(value, torch.Tensor) and value.ndim == 1:
                value = value[:, None]
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != (self._env.num_envs, lower.numel())
                or value.device != torch.device(self._env.device)
            ):
                raise ValueError(
                    f"Qualification observation {name!r} has an invalid layout."
                )
            if not bool(torch.isfinite(value).all()):
                raise RuntimeError(
                    f"Qualification observation {name!r} became non-finite."
                )
            self._latest[name] = value.detach().clone()
            if when == "always":
                self._always_passed[name] &= self._matches_bounds(value, lower, upper)
            observations[name] = value.detach().cpu().tolist()
        sample = {
            "time_s": self._steps * self._env.step_dt,
            "observations": observations,
        }
        if self._object is not None:
            sample["object_pose"] = (
                self._object.get_local_pose().detach().cpu().tolist()
            )
        return sample

    def start(self) -> None:
        """Seed one attempt after its reset; no prior attempt state is retained."""
        self._motion = (
            ObjectMotionMetrics(self._object.get_local_pose())
            if self._object is not None
            else None
        )
        self._always_passed = {
            name: torch.ones(
                self._env.num_envs, dtype=torch.bool, device=self._env.device
            )
            for name in self._sources
        }
        self._steps = 0
        self._latest.clear()
        self._samples = [self._sample()]
        self._started = time.perf_counter()

    def after_step(self) -> None:
        """Update motion at each control boundary and sample configured observations."""
        if self._started is None:
            raise RuntimeError("Qualification must start after reset.")
        if self._motion is not None:
            self._motion.update(self._object.get_local_pose())
        self._steps += 1
        if self._steps % self._stride == 0:
            self._samples.append(self._sample())

    def finish(self, selected_rows: Sequence[int]) -> dict[str, Any]:
        """Return physical measurements for selected rows without committing data.

        Args:
            selected_rows: Nonempty unique environment indices to qualify.

        Returns:
            Physical acceptance, motion metrics and sampled raw observations.
        """
        if self._started is None:
            raise RuntimeError("Qualification must start after reset.")
        selected = tuple(selected_rows)
        if (
            not selected
            or len(set(selected)) != len(selected)
            or any(
                type(row) is not int or not 0 <= row < self._env.num_envs
                for row in selected
            )
        ):
            raise ValueError("Qualification must select unique valid rows.")
        accepted = torch.ones(
            self._env.num_envs, dtype=torch.bool, device=self._env.device
        )
        motion_report = None
        if self._motion is not None:
            self._motion.update(self._object.get_local_pose())
            motion = self._motion.evaluate(**self._motion_limits)
            if not bool(motion.valid.all()):
                raise RuntimeError("Qualification object motion became non-finite.")
            accepted &= motion.satisfied
            motion_report = {
                **{
                    name: value.cpu().tolist() for name, value in motion.metrics.items()
                },
                "accepted": motion.satisfied.cpu().tolist(),
            }
        self._samples.append(self._sample())
        for name, (_, lower, upper, when) in self._sources.items():
            value = self._latest[name]
            accepted &= (
                self._always_passed[name]
                if when == "always"
                else self._matches_bounds(value, lower, upper)
            )
        return {
            "accepted": bool(accepted[list(selected)].all()),
            "accepted_rows": accepted.cpu().tolist(),
            "object_motion": motion_report,
            "num_envs": self._env.num_envs,
            "control_dt": self._env.step_dt,
            "samples": self._samples,
            "wall_seconds": time.perf_counter() - self._started,
            "selected_rows": list(selected),
        }


@configclass
class DemoExecutionCfg:
    """Collector-owned settings for demonstration persistence.

    ``segment_fragments`` persists each eligible program segment as an
    independent LeRobot episode. It does not resume execution after a failed
    segment; checkpoint capture and resume are intentionally outside this
    configuration until an authoritative restore port exists.

    Args:
        mode: Continuous episode or independent segment-fragment persistence.
        save_failed_fragments: Whether failed segments with recorded frames are
            retained in fragment mode. Failed fragments remain explicitly
            annotated and are excluded by successful-segment sampling.
    """

    mode: DemoOutputMode = "continuous"
    save_failed_fragments: bool = False

    def __post_init__(self) -> None:
        if self.mode not in {"continuous", "segment_fragments"}:
            raise ValueError(
                "mode must be 'continuous' or 'segment_fragments', "
                f"got {self.mode!r}."
            )
        if not isinstance(self.save_failed_fragments, bool):
            raise TypeError("save_failed_fragments must be a bool.")
        if self.mode == "continuous" and self.save_failed_fragments:
            raise ValueError(
                "save_failed_fragments is only valid in segment_fragments mode."
            )


def _validation_mask_value(
    validation: Mapping[str, Any], key: str, env_id: int
) -> bool | None:
    """Return one optional row value from bridge validation metadata."""
    values = validation.get(key)
    if not isinstance(values, (list, tuple)) or env_id >= len(values):
        return None
    value = values[env_id]
    return bool(value) if isinstance(value, bool) else None


def _segment_outcome_kind(
    *,
    participant: bool,
    success: bool,
    failure_reason: str | None,
    metadata: Mapping[str, Any],
    env_id: int,
) -> DemoSegmentOutcomeKind:
    """Derive the first authoritative failure phase without re-validating."""
    if not participant:
        return "not_attempted"
    if success:
        return "succeeded"
    if failure_reason == "truncated":
        return "truncated"
    if failure_reason in {"interrupted", "batch_aborted", "empty_segment"}:
        return "cancelled"

    validation = metadata.get("validation")
    pre_policies = metadata.get("pre_policies")
    if isinstance(pre_policies, (list, tuple)):
        for policy in pre_policies:
            if (
                isinstance(policy, Mapping)
                and _validation_mask_value(policy, "result_mask", env_id) is False
            ):
                return "validation_failed"
    contract = metadata.get("segment_contract")
    if isinstance(contract, Mapping) and (
        _validation_mask_value(contract, "prerequisite_mask", env_id) is False
    ):
        return "validation_failed"
    if isinstance(validation, Mapping):
        if _validation_mask_value(validation, "runtime_success_mask", env_id) is False:
            return "runtime_failed"
        if (
            _validation_mask_value(validation, "post_policy_success_mask", env_id)
            is False
        ):
            return "post_policy_failed"
        validators = validation.get("validators")
        if isinstance(validators, (list, tuple)):
            for validator in validators:
                if not isinstance(validator, Mapping):
                    continue
                result_mask = validator.get("result_mask")
                if (
                    isinstance(result_mask, (list, tuple))
                    and env_id < len(result_mask)
                    and result_mask[env_id] is False
                ):
                    return "validation_failed"
        if _validation_mask_value(validation, "accepted_mask", env_id) is False:
            return "validation_failed"

    if failure_reason == "segment_validation_failed":
        return "validation_failed"
    if failure_reason is None:
        return "not_attempted"
    return "runtime_failed"


@dataclass(frozen=True)
class DemoSegment:
    """One semantic subtask inside a demonstration episode.

    The action iterable may be lazy. This lets a task yield one segment, wait
    for it to execute, inspect the updated scene, and only then plan the next
    segment.

    Args:
        actions: Actions for this segment.
        name: Stable human-readable segment name.
        target_uid: Optional scene entity manipulated by this segment.
        instruction: Optional language instruction specific to this segment.
        instruction_source: Annotation origin; the executor distinguishes an
            explicit segment label from a fallback to the overall task.
        metadata: Additional JSON-compatible task metadata.
        validator: Optional zero-argument callback that validates this segment
            after its actions are exhausted. It must return one boolean per
            parallel environment (or one scalar broadcast to every environment).
            Gym ``terminated`` and ``truncated`` remain episode-level signals;
            use this callback for subtask-level validation.
        abort_actions: Optional callback invoked when the executor stops after
            retrieving an action but before exhausting the iterable. It receives
            a reason and ``last_action_consumed`` flag, and must return any
            emergency controller actions that still need ordinary ``env.step``
            consumption. This is the explicit cancellation handshake for lazy
            runtimes whose command acknowledgements only mean locally buffered.
        failure_policy: ``"batch_abort"`` preserves legacy batch-atomic
            behavior. ``"row_independent"`` permanently freezes only failed
            environment rows while peers continue through the shared segment
            and later lazy segments.
        progress_total_steps: Optional exact action count used by terminal
            progress wrappers. Leave this as ``None`` when the segment can
            replan, retry, or otherwise emit a data-dependent number of
            actions.
    """

    actions: Iterable[Any]
    name: str = "segment"
    target_uid: str | None = None
    instruction: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    validator: Callable[[], Any] | None = field(default=None, repr=False, compare=False)
    abort_actions: Callable[..., Iterable[Any]] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    failure_policy: Literal["batch_abort", "row_independent"] = "batch_abort"
    progress_total_steps: int | None = None
    instruction_source: str | None = None

    def __post_init__(self) -> None:
        if self.abort_actions is not None and not callable(self.abort_actions):
            raise TypeError("abort_actions must be callable or None.")
        if self.failure_policy not in {"batch_abort", "row_independent"}:
            raise ValueError(
                "failure_policy must be 'batch_abort' or 'row_independent'."
            )
        if self.progress_total_steps is not None and (
            type(self.progress_total_steps) is not int or self.progress_total_steps < 1
        ):
            raise ValueError("progress_total_steps must be a positive integer or None.")


@dataclass(frozen=True)
class DemoSegmentResult:
    """Execution result and half-open frame range for one segment.

    Scalar span and status fields are batch aggregates kept for compatibility.
    The tuple fields preserve each vector-environment row independently.

    Args:
        segment_id: Zero-based segment index within the episode.
        name: Stable segment name supplied by the task.
        start_step: Earliest participating row start, inclusive.
        end_step: Latest participating row end, exclusive.
        success: Whether every participating row completed the segment.
        target_uid: Optional manipulated scene entity.
        instruction: Optional language instruction.
        instruction_source: Explicit segment label or overall-task fallback.
        failure_reason: First aggregate failure reason, if any.
        metadata: Additional JSON-compatible task metadata.
        active: Participation mask captured at segment start.
        start_steps: Per-environment inclusive starts.
        end_steps: Per-environment exclusive ends.
        successes: Per-environment segment status.
        failure_reasons: Per-environment failure reasons.
        attempt_id: Collection attempt that produced this segment.
        continuity_id: Causal-continuity region containing this segment.
        outcome_kind: Aggregate first-failure-phase outcome.
        outcome_kinds: Per-environment first-failure-phase outcomes.
        validator_accepted: Cached validator decisions, with None for rows
            where the validator did not run.
    """

    segment_id: int
    name: str
    start_step: int
    end_step: int
    success: bool
    target_uid: str | None = None
    instruction: str | None = None
    failure_reason: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    active: tuple[bool, ...] = ()
    start_steps: tuple[int, ...] = ()
    end_steps: tuple[int, ...] = ()
    successes: tuple[bool, ...] = ()
    failure_reasons: tuple[str | None, ...] = ()
    attempt_id: int = 0
    continuity_id: int = 0
    outcome_kind: DemoSegmentOutcomeKind | None = None
    outcome_kinds: tuple[DemoSegmentOutcomeKind, ...] = ()

    instruction_source: str | None = None
    validator_accepted: tuple[bool | None, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping.")
        if self.attempt_id < 0:
            raise ValueError("attempt_id must be non-negative.")
        if self.continuity_id < 0:
            raise ValueError("continuity_id must be non-negative.")
        owned_metadata = _json_safe_copy(
            self.metadata,
            field_name="segment result metadata",
        )
        object.__setattr__(self, "metadata", MappingProxyType(owned_metadata))

        if self.outcome_kinds:
            expected = len(self.successes) or len(self.active)
            if expected and len(self.outcome_kinds) != expected:
                raise ValueError(
                    "outcome_kinds must contain one value per environment row."
                )
            row_outcomes = self.outcome_kinds
        elif self.successes:
            active = self.active or (True,) * len(self.successes)
            row_outcomes = tuple(
                _segment_outcome_kind(
                    participant=(active[env_id] if env_id < len(active) else True),
                    success=self.successes[env_id],
                    failure_reason=(
                        self.failure_reasons[env_id]
                        if env_id < len(self.failure_reasons)
                        else self.failure_reason
                    ),
                    metadata=owned_metadata,
                    env_id=env_id,
                )
                for env_id in range(len(self.successes))
            )
            object.__setattr__(self, "outcome_kinds", row_outcomes)
        else:
            row_outcomes = ()

        if self.outcome_kind is None:
            if self.success:
                aggregate_outcome: DemoSegmentOutcomeKind = "succeeded"
            elif row_outcomes:
                aggregate_outcome = next(
                    (
                        outcome
                        for outcome in row_outcomes
                        if outcome not in {"succeeded", "not_attempted"}
                    ),
                    "not_attempted",
                )
            else:
                aggregate_outcome = _segment_outcome_kind(
                    participant=True,
                    success=False,
                    failure_reason=self.failure_reason,
                    metadata=owned_metadata,
                    env_id=0,
                )
            object.__setattr__(self, "outcome_kind", aggregate_outcome)

    def to_metadata(self, env_id: int | None = None) -> dict[str, Any]:
        """Return a JSON-compatible aggregate or per-environment representation.

        Args:
            env_id: Optional parallel-environment index. When provided, scalar
                spans and status are selected from the per-environment fields.

        Returns:
            JSON-compatible segment metadata.
        """
        metadata = {
            "segment_id": self.segment_id,
            "name": self.name,
            "target_uid": self.target_uid,
            "instruction": self.instruction,
            "instruction_source": self.instruction_source,
            "attempt_id": self.attempt_id,
            "continuity_id": self.continuity_id,
            "metadata": _json_safe_copy(
                self.metadata,
                field_name="segment result metadata",
            ),
        }
        if env_id is not None and self.start_steps:
            if self.validator_accepted:
                metadata["validator_accepted"] = self.validator_accepted[env_id]
            metadata.update(
                {
                    "start_step": self.start_steps[env_id],
                    "end_step": (
                        self.end_steps[env_id]
                        if env_id < len(self.end_steps)
                        else self.end_step
                    ),
                    "success": (
                        self.successes[env_id]
                        if env_id < len(self.successes)
                        else self.success
                    ),
                    "failure_reason": (
                        self.failure_reasons[env_id]
                        if env_id < len(self.failure_reasons)
                        else self.failure_reason
                    ),
                    "outcome_kind": (
                        self.outcome_kinds[env_id]
                        if env_id < len(self.outcome_kinds)
                        else self.outcome_kind
                    ),
                }
            )
            return metadata

        metadata.update(
            {
                "start_step": self.start_step,
                "end_step": self.end_step,
                "success": self.success,
                "failure_reason": self.failure_reason,
                "outcome_kind": self.outcome_kind,
            }
        )
        if self.active:
            metadata.update(
                {
                    "active": list(self.active),
                    "start_steps": list(self.start_steps),
                    "end_steps": list(self.end_steps),
                    "successes": list(self.successes),
                    "failure_reasons": list(self.failure_reasons),
                    "outcome_kinds": list(self.outcome_kinds),
                }
            )
        if self.validator_accepted:
            metadata["validator_accepted"] = list(self.validator_accepted)
        return metadata


@dataclass(frozen=True)
class DemoEpisodeResult:
    """Result of executing all planned segments for one batched episode.

    Args:
        episode_index: Logical episode identifier.
        length: Maximum recorded row length.
        completed: Whether every environment completed successfully.
        success: Sticky per-environment success flags.
        terminated: Sticky per-environment Gym termination flags.
        truncated: Sticky per-environment Gym truncation flags.
        terminal_reason: Aggregate terminal reason.
        segments: Executed segment results.
        lengths: Independent per-environment recorded lengths.
        completed_by_env: Independent valid-completion flags.
        terminal_reasons: Independent terminal reasons.
        execution_mode: Persistence layout selected for this execution.
        attempt_id: Zero-based collection attempt identifier.
        instruction: Overall task language frozen before execution.
        instruction_source: Origin of the overall task language.
        execution_eligible: Row eligibility before the deployment's final gate.
    """

    episode_index: int
    length: int
    completed: bool
    success: tuple[bool, ...]
    terminated: tuple[bool, ...]
    truncated: tuple[bool, ...]
    terminal_reason: str
    segments: tuple[DemoSegmentResult, ...] = ()
    lengths: tuple[int, ...] = ()
    completed_by_env: tuple[bool, ...] = ()
    terminal_reasons: tuple[str, ...] = ()
    execution_mode: DemoOutputMode = "continuous"
    attempt_id: int = 0

    instruction: str | None = None
    instruction_source: str | None = None
    execution_eligible: tuple[bool, ...] = ()

    @property
    def all_success(self) -> bool:
        """Whether every parallel environment completed successfully."""
        return bool(self.success) and all(self.success)

    @property
    def any_success(self) -> bool:
        """Whether at least one parallel environment completed successfully."""
        return any(self.success)

    @property
    def successful_fragment_count_by_env(self) -> tuple[int, ...]:
        """Count accepted, non-empty program segments for each environment."""
        if not self.success:
            return ()
        counts = [0] * len(self.success)
        for segment in self.segments:
            if not segment.successes:
                if segment.success and segment.end_step > segment.start_step:
                    counts[0] += 1
                continue
            for env_id, accepted in enumerate(segment.successes):
                start = (
                    segment.start_steps[env_id]
                    if env_id < len(segment.start_steps)
                    else segment.start_step
                )
                end = (
                    segment.end_steps[env_id]
                    if env_id < len(segment.end_steps)
                    else segment.end_step
                )
                if (
                    accepted
                    and (
                        not segment.active
                        or env_id >= len(segment.active)
                        or segment.active[env_id]
                    )
                    and end > start
                ):
                    counts[env_id] += 1
        return tuple(counts)

    def to_metadata(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        metadata = {
            "instruction": self.instruction,
            "instruction_source": self.instruction_source,
            "schema_version": DEMO_SCHEMA_VERSION,
            "episode_index": self.episode_index,
            "execution_mode": self.execution_mode,
            "attempt_id": self.attempt_id,
            "length": self.length,
            "completed": self.completed,
            "success": list(self.success),
            "terminated": list(self.terminated),
            "truncated": list(self.truncated),
            "terminal_reason": self.terminal_reason,
            "segments": [segment.to_metadata() for segment in self.segments],
            "successful_fragment_count_by_env": list(
                self.successful_fragment_count_by_env
            ),
        }
        if self.lengths:
            metadata.update(
                {
                    "lengths": list(self.lengths),
                    "completed_by_env": list(self.completed_by_env),
                    "terminal_reasons": list(self.terminal_reasons),
                }
            )
        if self.execution_eligible:
            metadata["execution_eligible"] = list(self.execution_eligible)
        return metadata


ProgressWrapper = Callable[[Iterable[Any], str], Iterable[Any]]
StopPredicate = Callable[[], bool]


@dataclass(frozen=True)
class _SizedActionIterable:
    """Expose a declared action count without materializing a lazy iterable."""

    actions: Iterable[Any]
    total_steps: int

    def __iter__(self) -> Iterator[Any]:
        """Return the original lazy action iterator."""
        return iter(self.actions)

    def __len__(self) -> int:
        """Return the exact declared number of action steps."""
        return self.total_steps


def _env_target(env: Any) -> Any:
    """Return the unwrapped environment when available."""
    return getattr(env, "unwrapped", env)


def _get_env_callable(env: Any, name: str) -> Callable[..., Any] | None:
    """Resolve an environment method through Gym wrappers when necessary."""
    getter = getattr(env, "get_wrapper_attr", None)
    if getter is not None:
        try:
            value = getter(name)
        except AttributeError:
            value = None
        if callable(value):
            return value

    value = getattr(_env_target(env), name, None)
    return value if callable(value) else None


def _as_bool_tuple(value: Any, num_envs: int) -> tuple[bool, ...]:
    """Normalize a scalar, sequence, or tensor to one flag per environment."""
    if value is None:
        return (False,) * num_envs
    tensor = torch.as_tensor(value, dtype=torch.bool).reshape(-1).cpu()
    if tensor.numel() == 1 and num_envs > 1:
        tensor = tensor.repeat(num_envs)
    if tensor.numel() != num_envs:
        raise ValueError(
            f"Expected {num_envs} environment flags, got {tensor.numel()}."
        )
    return tuple(bool(item) for item in tensor.tolist())


def _has_terminal_runtime_failure_trace(segment: DemoSegment) -> bool:
    """Return whether a lazy segment recorded a canonical failed runtime.

    Task Program action iterables may terminate before yielding a controller
    command when planning fails.  Their bridge finalizes the runtime trace while
    exhausting the iterable and exposes a validator that commits row-local
    failure.  This marker distinguishes that outcome from an ordinary empty
    ``DemoSegment``, whose existing ``empty_segment`` guard remains unchanged.
    """
    runtime = segment.metadata.get("runtime")
    if not isinstance(runtime, Mapping):
        return False
    return (
        runtime.get("kind")
        in {
            "skill_result",
            "parallel_skill_result",
        }
        and runtime.get("status") == "failed"
    )


def _instruction_text(
    value: Any, *, field_name: str, legacy: bool = False
) -> str | None:
    if legacy and isinstance(value, Mapping):
        value = value.get("lang")
    if value is None:
        return None
    if type(value) is not str or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty instruction string.")
    return value.strip()


def _config_value(config: Any, key: str) -> Any:
    return (
        config.get(key) if isinstance(config, Mapping) else getattr(config, key, None)
    )


def resolve_demo_instruction(
    env: Any,
    *,
    instruction: str | None = None,
    task_program: Any | None = None,
    legacy_instruction: Any | None = None,
) -> tuple[str, str]:
    """Resolve task-owned language independently of recorder construction.

    Args:
        env: Environment or wrapper exposing task configuration.
        instruction: Explicit instruction for this episode.
        task_program: Actually selected program. Omission uses the static one.
        legacy_instruction: Recorder fallback for legacy/external callers.

    Returns:
        Overall instruction and its source: ``episode``, ``task_program``,
        ``task``, ``legacy_recorder``, or ``unknown``. A selected dynamic program
        never borrows the static program's instruction.

    Raises:
        ValueError: If a provided instruction is invalid or legacy recorders
            disagree without an authoritative task instruction.
    """
    text = _instruction_text(instruction, field_name="episode instruction")
    if text is not None:
        return text, "episode"
    target = _env_target(env)
    config = getattr(target, "cfg", None)
    selected = (
        task_program
        if task_program is not None
        else _config_value(config, "task_program")
    )
    text = _instruction_text(
        _config_value(selected, "instruction"), field_name="Task Program instruction"
    )
    if text is not None:
        return text, "task_program"
    text = _instruction_text(
        _config_value(config, "task_instruction"), field_name="task_instruction"
    )
    if text is not None:
        return text, "task"

    # Read legacy config even when online generation disables DatasetManager.
    descriptions: set[str] = set()
    dataset = _config_value(config, "dataset")
    if dataset is not None:
        fields = (
            dataset.values()
            if isinstance(dataset, Mapping)
            else vars(dataset).values() if hasattr(dataset, "__dict__") else ()
        )
        for functor in fields:
            params = _config_value(functor, "params")
            if isinstance(params, Mapping):
                text = _instruction_text(
                    params.get("instruction"),
                    field_name="legacy recorder instruction",
                    legacy=True,
                )
                if text is not None:
                    descriptions.add(text)
    text = _instruction_text(
        legacy_instruction, field_name="legacy recorder instruction", legacy=True
    )
    if text is not None:
        descriptions.add(text)
    if not descriptions:
        metadata = getattr(target, "metadata", {})
        dataset_metadata = (
            metadata.get("dataset", {}) if isinstance(metadata, Mapping) else {}
        )
        text = _instruction_text(
            (
                dataset_metadata.get("instruction")
                if isinstance(dataset_metadata, Mapping)
                else None
            ),
            field_name="legacy dataset instruction",
            legacy=True,
        )
        if text is not None:
            descriptions.add(text)
    if len(descriptions) > 1:
        raise ValueError(
            "Legacy recorders disagree on task language; configure task_instruction or the program instruction."
        )
    return (
        (next(iter(descriptions)), "legacy_recorder")
        if descriptions
        else ("unknown_task", "unknown")
    )


def _episode_instruction(env: Any, **kwargs: Any) -> tuple[str, str]:
    snapshot = getattr(_env_target(env), "_demo_instruction_snapshot", None)
    return snapshot if snapshot is not None else resolve_demo_instruction(env, **kwargs)


def resolve_demo_segments(env: Any, **kwargs: Any) -> Iterable[DemoSegment]:
    """Resolve a task's segment plan with legacy single-action-list fallback.

    Tasks implementing ``create_demo_segments`` own the number, order, and
    targets of segments. Older tasks that only implement
    ``create_demo_action_list`` are represented as one ``legacy`` segment.

    Args:
        env: Gym environment or wrapper.
        **kwargs: Planning arguments forwarded to the task method.

    Returns:
        A possibly lazy iterable of :class:`DemoSegment` objects.

    Raises:
        AttributeError: If the environment exposes neither planning API.
        TypeError: If a segment planner yields a value of the wrong type.
    """
    creator = _get_env_callable(env, "create_demo_segments")
    if creator is not None:
        segments = creator(**kwargs)
    else:
        legacy_creator = _get_env_callable(env, "create_demo_action_list")
        if legacy_creator is None:
            raise AttributeError(
                "Environment must implement create_demo_segments() or "
                "create_demo_action_list()."
            )
        actions = legacy_creator(**kwargs)
        segments = (
            ()
            if actions is None
            else (DemoSegment(actions, name="legacy", metadata={"segment_count": 1}),)
        )

    return _validated_demo_segments(env, segments, **kwargs)


def _validated_demo_segments(
    env: Any,
    segments: Iterable[DemoSegment] | DemoSegment | None,
    **kwargs: Any,
) -> Iterable[DemoSegment]:
    """Apply the same segment and instruction contract to every plan source."""
    if segments is None:
        return ()
    if isinstance(segments, DemoSegment):
        segments = (segments,)

    fallback_instruction, _ = _episode_instruction(
        env, task_program=kwargs.get("task_program")
    )

    def _validate() -> Iterable[DemoSegment]:
        for segment in segments:
            if not isinstance(segment, DemoSegment):
                raise TypeError(
                    "create_demo_segments() must yield DemoSegment objects, "
                    f"got {type(segment).__name__}."
                )
            if (
                segment.instruction is None
                or segment.instruction_source == "task_fallback"
            ):
                segment = replace(
                    segment,
                    instruction=fallback_instruction,
                    instruction_source="task_fallback",
                )
            elif segment.instruction_source is None:
                segment = replace(segment, instruction_source="segment")
            yield segment

    return _validate()


def execute_demo_episode(
    env: Any,
    *,
    episode_index: int = 0,
    execution_cfg: DemoExecutionCfg | None = None,
    attempt_id: int = 0,
    instruction: str | None = None,
    should_stop: StopPredicate | None = None,
    progress: ProgressWrapper | None = None,
    segments: Iterable[DemoSegment] | None = None,
    active_env_ids: tuple[int, ...] | None = None,
    step_observer: Callable[[tuple[bool, ...], Any, Any], None] | None = None,
    on_segment_completed: Callable[[DemoSegmentResult], None] | None = None,
    **plan_kwargs: Any,
) -> DemoEpisodeResult:
    """Plan and execute every segment in one environment episode.

    Auto-reset is suspended for the duration of execution. The caller owns the
    transaction boundary and must explicitly call ``env.reset()`` to commit a
    successful episode or ``env.reset(options={"save_data": False})`` to
    discard an invalid attempt. A sealed deployment-gated row must be reset
    before another attempt.

    Args:
        env: Gym environment or wrapper.
        episode_index: Logical episode identifier used in metadata and logs.
        execution_cfg: Collector-owned output settings. Defaults to continuous
            episode persistence.
        attempt_id: Zero-based identifier for this collection attempt.
        instruction: Optional overall language override bound to this episode.
        should_stop: Optional callback checked before every action.
        progress: Optional wrapper such as ``tqdm`` for action iterables.
        segments: Optional trusted segment iterable. When provided, bypasses
            task planner selection while retaining ordinary segment validation,
            instruction fallback, execution, and recording. An empty iterable
            produces an empty-plan failure. Otherwise planning methods are
            selected as usual.
        on_segment_completed: Optional read-only boundary observer called after
            ordinary recording and before requesting the next segment, including
            failed/cancelled results constructed by the normal executor path.
            Callback exceptions propagate; it must not step or reset the environment.
        **plan_kwargs: Arguments forwarded to the task's planning method.

    Returns:
        A :class:`DemoEpisodeResult` describing segment spans and terminal
        state.
    """
    if on_segment_completed is not None and not callable(on_segment_completed):
        raise TypeError("on_segment_completed must be callable or None.")
    if execution_cfg is None:
        execution_cfg = DemoExecutionCfg()
    elif not isinstance(execution_cfg, DemoExecutionCfg):
        raise TypeError("execution_cfg must be a DemoExecutionCfg or None.")
    if attempt_id < 0:
        raise ValueError("attempt_id must be non-negative.")

    target = _env_target(env)
    task_instruction, instruction_source = resolve_demo_instruction(
        env, instruction=instruction, task_program=plan_kwargs.get("task_program")
    )
    num_envs = int(getattr(target, "num_envs", 1))
    begin_episode = _get_env_callable(env, "_begin_demo_episode_recording")
    begin_segment = _get_env_callable(env, "_begin_demo_segment_recording")
    end_segment = _get_env_callable(env, "_end_demo_segment_recording")
    end_episode = _get_env_callable(env, "_end_demo_episode_recording")
    capture_terminal_physical = _get_env_callable(
        env, "_capture_demo_terminal_physical"
    )
    normalize_action = _get_env_callable(env, "_normalize_demo_action")
    mask_action = _get_env_callable(env, "_mask_demo_action")
    set_active_mask = _get_env_callable(env, "_set_demo_active_mask")
    success_fn = _get_env_callable(env, "is_task_success")
    final_acceptance_fn = _get_env_callable(env, "_finalize_demo_task_success")

    if active_env_ids is not None and (
        not active_env_ids
        or len(set(active_env_ids)) != len(active_env_ids)
        or any(type(i) is not int or not 0 <= i < num_envs for i in active_env_ids)
    ):
        raise ValueError("active_env_ids must contain unique physical row indices")
    if step_observer is not None and not callable(step_observer):
        raise TypeError("step_observer must be callable")
    active = [
        active_env_ids is None or row in active_env_ids for row in range(num_envs)
    ]

    def publish_active_mask() -> None:
        """Publish executor liveness to recording hooks and action masking."""
        if set_active_mask is not None:
            set_active_mask(tuple(active))
            return
        previous = getattr(target, "_demo_active_mask", None)
        device = getattr(previous, "device", None)
        setattr(
            target,
            "_demo_active_mask",
            torch.tensor(active, dtype=torch.bool, device=device),
        )

    previous_instruction_snapshot = getattr(target, "_demo_instruction_snapshot", None)
    setattr(
        target, "_demo_instruction_snapshot", (task_instruction, instruction_source)
    )
    previous_no_auto_reset = bool(getattr(target, "_demo_no_auto_reset", False))
    setattr(target, "_demo_no_auto_reset", True)

    lengths = [0] * num_envs
    success = [False] * num_envs
    completed_by_env = [False] * num_envs
    terminated = [False] * num_envs
    truncated = [False] * num_envs
    terminal_reasons = ["pending"] * num_envs
    segment_results: list[DemoSegmentResult] = []
    last_info: Mapping[str, Any] = {}
    fatal_reason: str | None = None
    recording_started = False
    outcome_published = False

    def capture_frozen_rows(before: tuple[bool, ...]) -> None:
        if capture_terminal_physical is not None and (
            "task_outcome" in last_info or "physical_objective" in last_info
        ):
            frozen = [
                row
                for row, was_active in enumerate(before)
                if was_active and not active[row]
            ]
            if frozen:
                capture_terminal_physical(frozen, last_info)

    def episode_result(
        reason: str, execution_eligible: tuple[bool, ...]
    ) -> DemoEpisodeResult:
        return DemoEpisodeResult(
            episode_index=episode_index,
            length=max(lengths, default=0),
            completed=all(completed_by_env),
            success=tuple(success),
            terminated=tuple(terminated),
            truncated=tuple(truncated),
            terminal_reason=reason,
            segments=tuple(segment_results),
            lengths=tuple(lengths),
            completed_by_env=tuple(completed_by_env),
            terminal_reasons=tuple(terminal_reasons),
            execution_mode=execution_cfg.mode,
            attempt_id=attempt_id,
            instruction=task_instruction,
            instruction_source=instruction_source,
            execution_eligible=execution_eligible,
        )

    try:
        if begin_episode is not None:
            parameters = signature(begin_episode).parameters
            row_options = {}
            if active_env_ids is not None and "active_env_ids" in parameters:
                row_options["active_env_ids"] = active_env_ids
            if "replan" in parameters:
                row_options["replan"] = segments is None
            begin_episode(
                episode_index=episode_index,
                execution_cfg=execution_cfg,
                attempt_id=attempt_id,
                **row_options,
            )
        recording_started = True
        publish_active_mask()
        segment_count = 0
        segment_iterator = iter(
            resolve_demo_segments(env, **plan_kwargs)
            if segments is None
            else _validated_demo_segments(env, segments, **plan_kwargs)
        )
        while any(active):
            if should_stop is not None and should_stop():
                fatal_reason = "interrupted"
                for env_id, is_active in enumerate(active):
                    if is_active:
                        terminal_reasons[env_id] = fatal_reason
                        active[env_id] = False
                publish_active_mask()
                break
            try:
                segment = next(segment_iterator)
            except StopIteration:
                break

            segment_id = segment_count
            segment_count += 1
            participants = tuple(active)
            start_steps = tuple(lengths)
            segment_successes = [False] * num_envs
            segment_failure_reasons: list[str | None] = [None] * num_envs
            validator_accepted: tuple[bool | None, ...] = ()
            segment_reason: str | None = None
            if begin_segment is not None:
                begin_segment(segment_id=segment_id, segment=segment)

            action_count = 0
            actions_exhausted = True
            actions: Iterable[Any] = segment.actions
            if actions is None:
                actions = ()
            if progress is not None:
                if segment.progress_total_steps is not None:
                    actions = _SizedActionIterable(
                        actions, segment.progress_total_steps
                    )
                segment_total = segment.metadata.get("segment_count")
                segment_label = f"#{segment_id + 1}"
                if type(segment_total) is int and segment_total > segment_id:
                    segment_label = f"{segment_id + 1}/{segment_total}"
                actions = progress(
                    actions,
                    f"Ep {episode_index} · Seg {segment_label} · {segment.name}",
                )

            action_iterator = iter(actions)
            last_action_consumed: bool | None = None
            action_error: Exception | None = None
            while True:
                try:
                    action = next(action_iterator)
                except StopIteration:
                    break
                except Exception as exc:
                    action_error = exc
                    actions_exhausted = False
                    segment_reason = "action_generation_failed"
                    break
                last_action_consumed = False
                if should_stop is not None and should_stop():
                    actions_exhausted = False
                    fatal_reason = "interrupted"
                    segment_reason = fatal_reason
                    for env_id, is_active in enumerate(active):
                        if is_active:
                            terminal_reasons[env_id] = fatal_reason
                            segment_failure_reasons[env_id] = fatal_reason
                            active[env_id] = False
                    publish_active_mask()
                    break

                try:
                    if normalize_action is not None:
                        action = normalize_action(action)
                    if not all(active):
                        if mask_action is None:
                            raise RuntimeError(
                                "A vector demo environment completed asynchronously "
                                "but does not implement "
                                "_mask_demo_action(action, active_mask)."
                            )
                        action = mask_action(action, tuple(active))
                except Exception as exc:
                    action_error = exc
                    actions_exhausted = False
                    segment_reason = "action_processing_failed"
                    break

                active_before_step = tuple(active)
                try:
                    observation, _, terminated_value, truncated_value, info = env.step(
                        action
                    )
                    last_action_consumed = True
                    if step_observer is not None:
                        step_observer(active_before_step, action, observation)
                except Exception as exc:
                    action_error = exc
                    actions_exhausted = False
                    segment_reason = "action_execution_failed"
                    break
                last_action_consumed = True
                action_count += 1
                last_info = info
                for env_id, was_active in enumerate(active_before_step):
                    if was_active:
                        lengths[env_id] += 1

                step_terminated = _as_bool_tuple(terminated_value, num_envs)
                step_truncated = _as_bool_tuple(truncated_value, num_envs)
                step_success_source = last_info.get("success")
                if step_success_source is None and any(
                    step_terminated[env_id]
                    for env_id, was_active in enumerate(active_before_step)
                    if was_active
                ):
                    step_success_source = (
                        success_fn() if success_fn is not None else False
                    )
                step_success = _as_bool_tuple(step_success_source, num_envs)
                step_failure = _as_bool_tuple(last_info.get("fail"), num_envs)

                step_failed = False
                active_step_truncated = False
                for env_id, was_active in enumerate(active_before_step):
                    if not was_active:
                        continue
                    # Preserve both raw Gym flags when an environment reports
                    # terminated and truncated on the same transition.
                    terminated[env_id] |= step_terminated[env_id]
                    truncated[env_id] |= step_truncated[env_id]
                    if step_truncated[env_id]:
                        active_step_truncated = True
                        success[env_id] = False
                        terminal_reasons[env_id] = "truncated"
                        segment_failure_reasons[env_id] = "truncated"
                        active[env_id] = False
                        step_failed = True
                    elif step_failure[env_id]:
                        success[env_id] = False
                        terminal_reasons[env_id] = "failure"
                        segment_failure_reasons[env_id] = "failure"
                        active[env_id] = False
                        step_failed = True
                    elif step_terminated[env_id]:
                        active[env_id] = False
                        if step_success[env_id]:
                            success[env_id] = True
                            completed_by_env[env_id] = True
                            terminal_reasons[env_id] = "success"
                            segment_successes[env_id] = True
                        else:
                            success[env_id] = False
                            terminal_reasons[env_id] = "failure"
                            segment_failure_reasons[env_id] = "failure"
                            step_failed = True

                if step_failed:
                    if segment.failure_policy == "batch_abort":
                        actions_exhausted = False
                        fatal_reason = (
                            "truncated" if active_step_truncated else "failure"
                        )
                        segment_reason = fatal_reason
                        for env_id, is_active in enumerate(active):
                            if is_active:
                                terminal_reasons[env_id] = "batch_aborted"
                                segment_failure_reasons[env_id] = "batch_aborted"
                                active[env_id] = False
                    publish_active_mask()
                    if segment.failure_policy == "batch_abort" or not any(active):
                        capture_frozen_rows(active_before_step)
                        actions_exhausted = False
                        break

                capture_frozen_rows(active_before_step)
                publish_active_mask()
                if not any(active):
                    # Every row reached episode-level success. Stop this segment
                    # and do not request another lazy segment.
                    actions_exhausted = False
                    break
                if should_stop is not None and should_stop():
                    actions_exhausted = False
                    fatal_reason = "interrupted"
                    segment_reason = fatal_reason
                    for env_id, is_active in enumerate(active):
                        if is_active:
                            terminal_reasons[env_id] = fatal_reason
                            segment_failure_reasons[env_id] = fatal_reason
                            active[env_id] = False
                    publish_active_mask()
                    break

            if not actions_exhausted:
                if segment.abort_actions is not None:
                    reason = (
                        segment_reason
                        or fatal_reason
                        or "demo segment execution stopped before exhaustion"
                    )
                    try:
                        emergency_actions = segment.abort_actions(
                            reason,
                            last_action_consumed=bool(last_action_consumed),
                        )
                        if isinstance(emergency_actions, (str, bytes)):
                            raise TypeError(
                                "abort_actions must return an iterable of actions."
                            )
                        emergency_iterator = iter(emergency_actions)
                        try:
                            for emergency_action in emergency_iterator:
                                if normalize_action is not None:
                                    emergency_action = normalize_action(
                                        emergency_action
                                    )
                                try:
                                    emergency_observation, _, _, _, emergency_info = (
                                        env.step(emergency_action)
                                    )
                                    if step_observer is not None:
                                        step_observer(
                                            tuple(participants),
                                            emergency_action,
                                            emergency_observation,
                                        )
                                except Exception as exc:
                                    raise RuntimeError(
                                        "Emergency demo safe-stop action failed "
                                        "during env.step()."
                                    ) from exc
                                action_count += 1
                                last_info = emergency_info
                                for env_id, is_participant in enumerate(participants):
                                    if is_participant:
                                        lengths[env_id] += 1
                        finally:
                            close_emergency = getattr(
                                emergency_iterator,
                                "close",
                                None,
                            )
                            if callable(close_emergency):
                                close_emergency()
                    finally:
                        close_actions = getattr(action_iterator, "close", None)
                        if callable(close_actions):
                            close_actions()
                else:
                    close_actions = getattr(action_iterator, "close", None)
                    if callable(close_actions):
                        close_actions()

            if action_error is not None:
                raise RuntimeError(
                    "Demo action generation and action expansion, processing, or execution failed "
                    "after an emergency safe-stop attempt."
                ) from action_error

            contract = segment.metadata.get("segment_contract")
            traced_boundary_rejection = (
                action_count == 0
                and actions_exhausted
                and segment_reason is None
                and segment.validator is not None
                and (
                    _has_terminal_runtime_failure_trace(segment)
                    or segment.metadata.get("entry_wait_rejected_all") is True
                    or (
                        isinstance(contract, Mapping)
                        and contract.get("prerequisites_rejected_all") is True
                    )
                )
            )
            if (
                action_count == 0
                and segment_reason is None
                and not traced_boundary_rejection
            ):
                fatal_reason = "empty_segment"
                segment_reason = fatal_reason
                for env_id, is_participant in enumerate(participants):
                    if is_participant:
                        terminal_reasons[env_id] = fatal_reason
                        segment_failure_reasons[env_id] = fatal_reason
                        active[env_id] = False
                publish_active_mask()

            if actions_exhausted and segment_reason is None:
                active_before_validation = tuple(active)
                validation = (
                    _as_bool_tuple(segment.validator(), num_envs)
                    if segment.validator is not None
                    else (True,) * num_envs
                )
                if segment.validator is not None:
                    validator_accepted = tuple(
                        validation[row] if active[row] else None
                        for row in range(num_envs)
                    )
                validation_failed = False
                for env_id, is_participant in enumerate(participants):
                    if not is_participant:
                        continue
                    if completed_by_env[env_id] and success[env_id]:
                        segment_successes[env_id] = True
                    elif active[env_id] and validation[env_id]:
                        segment_successes[env_id] = True
                    elif active[env_id]:
                        validation_failed = True
                        segment_failure_reasons[env_id] = "segment_validation_failed"
                        terminal_reasons[env_id] = "segment_validation_failed"

                if validation_failed:
                    if segment.failure_policy == "batch_abort":
                        fatal_reason = "segment_validation_failed"
                        segment_reason = fatal_reason
                        for env_id, is_active in enumerate(active):
                            if is_active:
                                if segment_failure_reasons[env_id] is None:
                                    segment_failure_reasons[env_id] = "batch_aborted"
                                    terminal_reasons[env_id] = "batch_aborted"
                                segment_successes[env_id] = False
                                active[env_id] = False
                    else:
                        for env_id, is_active in enumerate(active):
                            if (
                                is_active
                                and segment_failure_reasons[env_id]
                                == "segment_validation_failed"
                            ):
                                segment_successes[env_id] = False
                                active[env_id] = False
                    publish_active_mask()
                    capture_frozen_rows(active_before_validation)

            participant_ids = [
                env_id
                for env_id, is_participant in enumerate(participants)
                if is_participant
            ]
            segment_ok = bool(participant_ids) and all(
                segment_successes[env_id] for env_id in participant_ids
            )
            aggregate_failure = segment_reason or next(
                (
                    segment_failure_reasons[env_id]
                    for env_id in participant_ids
                    if segment_failure_reasons[env_id] is not None
                ),
                None,
            )
            end_steps = tuple(lengths)
            segment_result = DemoSegmentResult(
                segment_id=segment_id,
                name=segment.name,
                start_step=min(start_steps[env_id] for env_id in participant_ids),
                end_step=max(end_steps[env_id] for env_id in participant_ids),
                success=segment_ok,
                target_uid=segment.target_uid,
                instruction=segment.instruction,
                instruction_source=segment.instruction_source,
                failure_reason=aggregate_failure,
                metadata=segment.metadata,
                active=participants,
                start_steps=start_steps,
                end_steps=end_steps,
                successes=tuple(segment_successes),
                failure_reasons=tuple(segment_failure_reasons),
                attempt_id=attempt_id,
                continuity_id=0,
                validator_accepted=validator_accepted,
            )
            segment_results.append(segment_result)
            if end_segment is not None:
                end_segment(result=segment_result)
            if on_segment_completed is not None:
                on_segment_completed(segment_result)

            if segment_reason is not None or not any(active):
                break

        final_gate = None
        normal_exhaustion = segment_count > 0 and fatal_reason is None
        execution_eligible = tuple(
            succeeded or (normal_exhaustion and is_active)
            for succeeded, is_active in zip(success, active, strict=True)
        )
        if final_acceptance_fn is not None:
            final_acceptance = final_acceptance_fn(execution_eligible)
            if final_acceptance is not None:
                final_gate = _as_bool_tuple(final_acceptance, num_envs)
        if final_gate is not None:
            # A step outcome cannot bypass the deployment gate or bridge completion.
            for env_id, accepted in enumerate(final_gate):
                if success[env_id] and not accepted:
                    success[env_id] = False
                    completed_by_env[env_id] = False
                    terminal_reasons[env_id] = "task_incomplete"

        if segment_count == 0 and fatal_reason is None:
            fatal_reason = "empty_plan"
            for env_id, is_active in enumerate(active):
                if is_active:
                    terminal_reasons[env_id] = fatal_reason
                    active[env_id] = False
            publish_active_mask()
        elif fatal_reason is None and any(active):
            # Normal plan exhaustion validates only rows that have not already
            # reached sticky episode success. Legacy expert tasks use
            # is_task_success() for this final validation.
            final_success = final_gate
            if final_success is None:
                success_source = (
                    success_fn()
                    if success_fn is not None
                    else last_info.get("success", True)
                )
                final_success = _as_bool_tuple(success_source, num_envs)
            for env_id, is_active in enumerate(active):
                if not is_active:
                    continue
                success[env_id] = final_success[env_id]
                completed_by_env[env_id] = final_success[env_id]
                terminal_reasons[env_id] = (
                    "success" if final_success[env_id] else "task_incomplete"
                )
                active[env_id] = False
            publish_active_mask()

        completed = bool(completed_by_env) and all(completed_by_env)
        if fatal_reason is not None:
            terminal_reason = fatal_reason
        elif completed and all(success):
            terminal_reason = "success"
        else:
            terminal_reason = next(
                (reason for reason in terminal_reasons if reason != "success"),
                "task_incomplete",
            )

        result = episode_result(terminal_reason, execution_eligible)
        if end_episode is not None:
            outcome_published = True
            end_episode(result=result)
        return result
    except Exception:
        if recording_started and not outcome_published and end_episode is not None:
            for row, is_active in enumerate(active):
                if is_active:
                    terminal_reasons[row] = "execution_error"
            try:
                end_episode(result=episode_result("execution_error", tuple(success)))
            except Exception as error:
                logger.log_warning(f"Could not seal failed demo episode: {error}")
        raise
    finally:
        setattr(target, "_demo_instruction_snapshot", previous_instruction_snapshot)
        setattr(target, "_demo_no_auto_reset", previous_no_auto_reset)
