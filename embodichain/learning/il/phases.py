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

"""Successful-update phase gates shared by offline and interactive imitation learning."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import MISSING
import math
from typing import TYPE_CHECKING, Any, Literal

from embodichain.utils import configclass

if TYPE_CHECKING:
    from embodichain.learning.sl import SupervisedLearner

__all__ = ["DaggerPhaseCfg", "DaggerPhaseController"]


@configclass
class DaggerPhaseCfg:
    """Declare bootstrap, BC warm-up and update-based expert-execution mixing.

    Args:
        total_updates: Absolute successful-update budget including warm-up.
        warmup_updates: Successful updates before student-control activation.
        feedback_enabled: False keeps expert-only execution throughout training.
        beta_kind: Constant beta or a linear decay after warm-up.
        beta_start: Expert probability at activation, or constant probability.
        beta_end: Expert probability once the linear decay finishes.
        beta_rampdown_updates: Successful post-warm-up updates for linear decay.

    During bootstrap and BC warm-up beta is exactly one. The controller never
    selects scenes, executes control, steps an optimizer or certifies an expert.
    """

    total_updates: int = MISSING
    warmup_updates: int = 2000
    feedback_enabled: bool = True
    beta_kind: Literal["constant", "linear"] = "linear"
    beta_start: float = 0.5
    beta_end: float = 0.0
    beta_rampdown_updates: int = 4000
    nominal_interleave_ratio: float = 0.0


class DaggerPhaseController:
    """Track a deterministic activation boundary using committed learner updates.

    Args:
        cfg: Explicit warm-up, execution-mixing and successful-update budgets.
        initial_updates: Committed updates imported from a declared common BC
            checkpoint. Ordinary round recovery instead uses load_state_dict.
        bootstrap_complete: Whether that checkpoint's corpus and normalization
            have already passed bootstrap admission.

    Register this object as a supervised training-state participant or call
    :meth:`on_update` only after a successful learner update. Checkpoint state
    is portable across collection backends; restoring it does not restore a live
    producer. A collecting snapshot is frozen separately by the trainer.
    """

    def __init__(
        self,
        cfg: DaggerPhaseCfg,
        *,
        initial_updates: int = 0,
        bootstrap_complete: bool = False,
    ) -> None:
        cfg.validate()
        if (
            type(cfg.total_updates) is not int
            or cfg.total_updates < 1
            or type(cfg.warmup_updates) is not int
            or not 0 <= cfg.warmup_updates <= cfg.total_updates
            or type(cfg.feedback_enabled) is not bool
            or cfg.beta_kind not in ("constant", "linear")
            or any(
                not isinstance(v, (int, float))
                or isinstance(v, bool)
                or not math.isfinite(v)
                or not 0 <= v <= 1
                for v in (cfg.beta_start, cfg.beta_end)
            )
            or type(cfg.beta_rampdown_updates) is not int
            or cfg.beta_rampdown_updates < 1
            or not isinstance(cfg.nominal_interleave_ratio, (int, float))
            or isinstance(cfg.nominal_interleave_ratio, bool)
            or not math.isfinite(cfg.nominal_interleave_ratio)
            or not 0.0 <= float(cfg.nominal_interleave_ratio) < 1.0
        ):
            raise ValueError("Invalid successful-update DAgger phase configuration")
        if (
            type(initial_updates) is not int
            or not 0 <= initial_updates <= cfg.total_updates
            or type(bootstrap_complete) is not bool
            or (not bootstrap_complete and initial_updates != 0)
        ):
            raise ValueError("Invalid imported BC update boundary")
        self.cfg = copy.deepcopy(cfg)
        self.successful_updates = initial_updates
        self.policy_version = 0
        self.bootstrap_complete = bootstrap_complete

    def finish_bootstrap(self) -> None:
        """Mark the common expert corpus and fixed normalization as available."""
        self.bootstrap_complete = True

    def commit_update(self, successful_updates: int) -> None:
        """Observe one committed update, allowing an idempotent repeated receipt.

        Args:
            successful_updates: Learner's absolute successful-update count.

        Rejected or failed optimizer attempts must not increment this value.
        Skipping a count is rejected so a missed notification is observable.
        """
        if not self.bootstrap_complete:
            raise RuntimeError("Finish bootstrap before committing training updates")
        if (
            type(successful_updates) is not int
            or successful_updates
            not in (
                self.successful_updates,
                self.successful_updates + 1,
            )
            or successful_updates > self.cfg.total_updates
        ):
            raise ValueError("Expected the current or next successful update count")
        self.successful_updates = successful_updates

    def on_update(self, learner: SupervisedLearner) -> None:
        """Participate in the shared trainer's successful-update lifecycle.

        Args:
            learner: Learner after a successful optimizer update.
        """
        self.commit_update(learner.num_updates)

    def record_policy_version(self, version: int) -> None:
        """Record a published collecting snapshot without advancing beta.

        Args:
            version: Nonnegative, nondecreasing collecting-policy identity.
        """
        if type(version) is not int or version < self.policy_version:
            raise ValueError("Collecting policy versions must not move backwards")
        self.policy_version = version

    def _progress(self, bootstrap: bool, updates: int) -> dict[str, Any]:
        active = bootstrap and updates >= self.cfg.warmup_updates
        position = max(0, updates - self.cfg.warmup_updates) if bootstrap else 0
        if not bootstrap:
            phase = "bootstrap"
        elif updates == self.cfg.total_updates:
            phase = "complete"
        elif not active:
            phase = "bc_warmup"
        else:
            phase = "dagger" if self.cfg.feedback_enabled else "expert_only"
        beta = 1.0
        if active and self.cfg.feedback_enabled:
            beta = float(self.cfg.beta_start)
            if self.cfg.beta_kind == "linear":
                fraction = min(1.0, position / self.cfg.beta_rampdown_updates)
                beta += fraction * (self.cfg.beta_end - self.cfg.beta_start)
        return dict(
            phase=phase,
            beta=float(beta),
            beta_position=position,
            activation_reason=(
                "successful_update_threshold"
                if active and self.cfg.feedback_enabled
                else "expert_only" if active else None
            ),
        )

    @property
    def beta(self) -> float:
        """Expert-execution probability at the committed update boundary."""
        return self._progress(self.bootstrap_complete, self.successful_updates)["beta"]

    def beta_for_collection(self, collection_index: int) -> float:
        """Return expert-execution probability for one post-warmup collection slot.

        When ``nominal_interleave_ratio`` is zero (default), returns :attr:`beta`.
        Otherwise, during the active DAgger phase, deterministically interleaves
        full-expert (``beta=1.0``) rollouts at the configured ratio via Bresenham
        spacing so nominal coverage is preserved alongside student corrections.
        """
        if type(collection_index) is not int or collection_index < 0:
            raise ValueError("collection_index must be a nonnegative integer")
        progress = self._progress(self.bootstrap_complete, self.successful_updates)
        ratio = float(self.cfg.nominal_interleave_ratio)
        if progress["phase"] == "dagger" and ratio > 0.0:
            if int((collection_index + 1) * ratio) > int(collection_index * ratio):
                return 1.0
        return progress["beta"]

    def state_dict(self) -> dict[str, Any]:
        """Return owned phase, update, beta and collecting-policy checkpoint state.

        Returns:
            Serializable state with the complete phase configuration identity.
        """
        return dict(
            version=1,
            cfg=self.cfg.to_dict(),
            bootstrap_complete=self.bootstrap_complete,
            successful_updates=self.successful_updates,
            policy_version=self.policy_version,
            **self._progress(self.bootstrap_complete, self.successful_updates),
        )

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate configuration and derived progress before any live mutation.

        Args:
            state: Candidate state returned by :meth:`state_dict`.
        """
        updates, bootstrap = state.get("successful_updates"), state.get(
            "bootstrap_complete"
        )
        version = state.get("policy_version")
        if (
            state.get("version") != 1
            or state.get("cfg") != self.cfg.to_dict()
            or type(updates) is not int
            or not 0 <= updates <= self.cfg.total_updates
            or type(bootstrap) is not bool
            or (not bootstrap and updates != 0)
            or type(version) is not int
            or version < 0
        ):
            raise ValueError("Incompatible DAgger phase checkpoint")
        if any(
            state.get(key) != value
            for key, value in self._progress(bootstrap, updates).items()
        ):
            raise ValueError("DAgger phase checkpoint progress is inconsistent")

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore a compatible boundary without recreating producer state.

        Args:
            state: Candidate checkpoint, validated before restoring any field.
        """
        self.validate_state_dict(state)
        self.bootstrap_complete = state["bootstrap_complete"]
        self.successful_updates = state["successful_updates"]
        self.policy_version = state["policy_version"]
