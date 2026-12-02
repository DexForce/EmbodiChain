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

"""Opt-in data-allocation and effective-coverage experiments for DAgger."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import MISSING
import copy
import math
import threading
from typing import Any
import torch
from embodichain.utils import configclass
from .dataset import DaggerDataView

__all__ = [
    "StageReplayCfg",
    "StageReplayPolicy",
    "CoverageReleaseCfg",
    "CoverageReleaseLedger",
]


@configclass
class StageReplayCfg:
    """Explicit experimental distribution; standard frame-uniform replay is the default.

    Args:
        enabled: Opt into stage-directed acquisition and replay.
        exploration: Uniform floor across calibrated, queryable stages.
        reference_fraction: Portion drawn uniformly from complete history.
        recent_fraction: Portion drawn from the latest collecting policy.
    """

    enabled: bool = False
    exploration: float = 0.2
    reference_fraction: float = 0.25
    recent_fraction: float = 0.25


class StageReplayPolicy:
    """Allocate collection and replay from separately measured stage success.

    Args:
        cfg: Experimental mixture settings. Calibration uses development scenes,
            never the final test set. Weights intentionally change the objective.
    """

    def __init__(self, cfg: StageReplayCfg | None = None) -> None:
        self.cfg = copy.deepcopy(cfg or StageReplayCfg())
        values = (
            self.cfg.exploration,
            self.cfg.reference_fraction,
            self.cfg.recent_fraction,
        )
        if (
            any(not math.isfinite(v) or not 0 <= v <= 1 for v in values)
            or sum(values[1:]) > 1
        ):
            raise ValueError("Invalid experimental replay fractions")
        self.success: dict[int, float] = {}
        self._view: DaggerDataView | None = None
        self._stages: dict[int, dict[int, torch.Tensor]] = {}
        self._recent = torch.empty(0, dtype=torch.long, device="cpu")
        self._coverage: dict[int, int] = {}

    def _prepare(self, view: DaggerDataView) -> None:
        if self._view is view:
            return
        stages: dict[int, dict[int, list[int]]] = {}
        latest = int(view.index["policy_version"].max()) if view.size else -1
        coverage: dict[int, set[int]] = {}
        for i, (stage, episode, version) in enumerate(
            zip(
                view.index["stage_id"].tolist(),
                view.index["episode_id"].tolist(),
                view.index["policy_version"].tolist(),
            )
        ):
            stages.setdefault(stage, {}).setdefault(episode, []).append(i)
            if version == latest:
                coverage.setdefault(stage, set()).add(episode)
        self._stages = {
            s: {e: torch.tensor(indices, device="cpu") for e, indices in scenes.items()}
            for s, scenes in stages.items()
        }
        self._coverage = {s: len(v) for s, v in coverage.items()}
        self._recent = (view.index["policy_version"] == latest).nonzero().flatten()
        self._view = view

    def calibrate(self, outcomes: Mapping[int, tuple[int, int]]) -> None:
        """Replace stage success rates using independent calibration outcomes.

        Args:
            outcomes: Stage to (successes, attempted eligible scenes).
        """
        result = {}
        for stage, (successes, attempts) in outcomes.items():
            if (
                type(stage) is not int
                or stage < 0
                or type(attempts) is not int
                or type(successes) is not int
                or not 0 <= successes <= attempts
                or attempts < 1
            ):
                raise ValueError(
                    "Calibration requires positive attempts and bounded successes"
                )
            result[stage] = successes / attempts
        self.success = result

    def collection_probabilities(
        self, view: DaggerDataView
    ) -> tuple[tuple[int, float], ...]:
        """Compute the declared failure/coverage acquisition distribution.

        Args:
            view: Current cumulative data; coverage counts distinct latest-version scenes.

        Returns:
            Stage/probability pairs, or an empty tuple when disabled or uncalibrated.
        """
        if not self.cfg.enabled or not self.success:
            return ()
        self._prepare(view)
        stages = sorted(self.success)
        demand = []
        for stage in stages:
            count = self._coverage.get(stage, 0)
            demand.append((1 - self.success[stage]) / math.sqrt(1 + count))
        total = sum(demand)
        if total == 0:
            return tuple((stage, 1 / len(stages)) for stage in stages)
        floor = self.cfg.exploration / len(stages)
        return tuple(
            (stage, floor + (1 - self.cfg.exploration) * d / total)
            for stage, d in zip(stages, demand)
        )

    def sample_indices(
        self, view: DaggerDataView, count: int, generator: torch.Generator
    ) -> torch.Tensor:
        """Draw the reference/recent/stage mixture with explicit fallbacks.

        Args:
            view: Frozen source view.
            count: Positive batch size.
            generator: Caller-owned CPU generator.

        Returns:
            Logical row indices; stage draws choose a scene before choosing a frame.
        """
        if type(count) is not int or count < 1 or not view.size:
            raise ValueError("Sampling needs a nonempty source and positive batch")
        if not self.cfg.enabled:
            return torch.randint(view.size, (count,), generator=generator, device="cpu")
        self._prepare(view)
        reference = int(count * self.cfg.reference_fraction)
        recent_count = int(count * self.cfg.recent_fraction)
        output = torch.randint(view.size, (count,), generator=generator, device="cpu")
        recent = self._recent
        if len(recent):
            output[reference : reference + recent_count] = recent[
                torch.randint(
                    len(recent), (recent_count,), generator=generator, device="cpu"
                )
            ]
        probabilities = self.collection_probabilities(view)
        available = [(s, p) for s, p in probabilities if s in self._stages and p > 0]
        remaining = count - reference - recent_count
        if available and remaining:
            weights = torch.tensor(
                [p for _, p in available], dtype=torch.float64, device="cpu"
            )
            chosen = torch.multinomial(
                weights, remaining, replacement=True, generator=generator
            )
            for j, stage_offset in enumerate(chosen.tolist()):
                stage = available[stage_offset][0]
                scenes = list(self._stages[stage])
                scene = scenes[
                    int(
                        torch.randint(
                            len(scenes), (), generator=generator, device="cpu"
                        )
                    )
                ]
                pool = self._stages[stage][scene]
                output[reference + recent_count + j] = pool[
                    torch.randint(len(pool), (), generator=generator, device="cpu")
                ]
        return output[torch.randperm(count, generator=generator, device="cpu")]

    def state_dict(self) -> dict[str, Any]:
        """Return owned calibration state for a checkpoint.

        Returns:
            Configuration and calibrated conditional success rates.
        """
        return {"cfg": self.cfg.to_dict(), "success": dict(self.success)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore compatible calibration state.

        Args:
            state: State produced by state_dict.
        """
        self.validate_state_dict(state)
        self.success = dict(state["success"])

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate calibration without copying or mutating the large source index.

        Args:
            state: Candidate replay checkpoint.
        """
        if state["cfg"] != self.cfg.to_dict() or any(
            type(k) is not int or k < 0 or not math.isfinite(v) or not 0 <= v <= 1
            for k, v in state["success"].items()
        ):
            raise ValueError("Experimental replay state is incompatible")


@configclass
class CoverageReleaseCfg:
    """Opt-in shared-slot retention based on successful unique-label coverage.

    Args:
        enabled: Activate retention instead of immediate archival acknowledgement.
        target_anchors: Required distinct anchors, capped by fragment length.
        max_resident_updates: Explicit age bound in successful optimizer updates.
    """

    enabled: bool = False
    target_anchors: int = 32
    max_resident_updates: int = MISSING


class CoverageReleaseLedger:
    """Track bounded live-fragment exposure without equating repeated draws to diversity.

    Args:
        cfg: Explicit coverage and maximum-residency experiment settings.

    Register only after durable archival. Commit only after successful optimizer
    work and synchronization. Age release preserves the archive and records
    unmet coverage; it never silently deletes training data.
    """

    def __init__(self, cfg: CoverageReleaseCfg) -> None:
        cfg.validate()
        if (
            type(cfg.target_anchors) is not int
            or cfg.target_anchors < 1
            or type(cfg.max_resident_updates) is not int
            or cfg.max_resident_updates < 1
        ):
            raise ValueError("Coverage and residency budgets must be positive")
        self.cfg = copy.deepcopy(cfg)
        self._groups: dict[int, Any] = {}
        self._last_update = 0
        self._lock = threading.RLock()

    def register(
        self,
        generation: int,
        frames: Mapping[int, Sequence[int]],
        *,
        archived_manifest: str,
        update: int,
    ) -> None:
        """Register durably archived fragments and their actual eligible anchors.

        Args:
            generation: Unique live publication identity.
            frames: Episode identity to valid original frame indices.
            archived_manifest: Nonempty durable archive receipt.
            update: Current committed learner update.
        """
        if (
            not archived_manifest
            or not frames
            or any(not values for values in frames.values())
        ):
            raise ValueError(
                "Coverage registration requires a durable nonempty archive"
            )
        with self._lock:
            if generation in self._groups:
                raise ValueError("Generation is already registered")
            self._groups[generation] = dict(
                frames={k: set(v) for k, v in frames.items()},
                seen={k: set() for k in frames},
                update=update,
                manifest=archived_manifest,
                committed_draws=0,
                action_targets=0,
            )

    def commit(self, record: Mapping[str, torch.Tensor], *, update: int) -> None:
        """Credit a successful update exactly once.

        Args:
            record: Batch metadata with episode_id, frame_index and label_valid.
            update: Strictly increasing successful update counter.
        """
        ids = record["episode_id"].cpu().tolist()
        frames = record["frame_index"].cpu().tolist()
        valid = record["label_valid"].cpu()
        if (
            valid.ndim != 2
            or valid.dtype != torch.bool
            or len(ids) != len(frames)
            or len(ids) != len(valid)
        ):
            raise ValueError("Invalid committed label metadata")
        with self._lock:
            if update <= self._last_update:
                raise ValueError("An optimizer update may be credited only once")
            for group in self._groups.values():
                for i, (episode, frame) in enumerate(zip(ids, frames)):
                    if (
                        episode in group["frames"]
                        and frame in group["frames"][episode]
                        and valid[i, 0]
                    ):
                        group["committed_draws"] += 1
                        group["action_targets"] += int(valid[i].sum())
                        seen = group["seen"][episode]
                        if len(seen) < min(
                            self.cfg.target_anchors, len(group["frames"][episode])
                        ):
                            seen.add(frame)
            self._last_update = update

    def ready(self, generation: int, *, update: int) -> bool:
        """Return whether unique coverage or the explicit age bound permits release.

        Args:
            generation: Registered generation.
            update: Current committed update.

        Returns:
            Whether the caller may acknowledge this already archived generation.
        """
        with self._lock:
            group = self._groups[generation]
            covered = all(
                len(group["seen"][k]) >= min(self.cfg.target_anchors, len(v))
                for k, v in group["frames"].items()
            )
            return (
                not self.cfg.enabled
                or covered
                or update - group["update"] >= self.cfg.max_resident_updates
            )

    def release(self, generation: int, *, update: int) -> dict[str, Any]:
        """Consume a ready group and return its audit receipt.

        Args:
            generation: Group whose ODS acknowledgement will be issued by the caller.
            update: Current successful update counter.

        Returns:
            Coverage, draw and valid-target counts, including any unmet coverage.
        """
        with self._lock:
            if not self.ready(generation, update=update):
                raise RuntimeError("Group has not reached coverage or its age bound")
            group = self._groups.pop(generation)
            return dict(
                generation=generation,
                manifest=group["manifest"],
                unique_anchors={k: len(v) for k, v in group["seen"].items()},
                unmet_coverage={
                    k: max(
                        0, min(self.cfg.target_anchors, len(v)) - len(group["seen"][k])
                    )
                    for k, v in group["frames"].items()
                },
                committed_draws=group["committed_draws"],
                action_targets=group["action_targets"],
            )
