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

"""Storage-independent contracts for standard, fully labelled DAgger."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, MISSING
import math
from typing import Any, Literal, Protocol
import torch
from torch import nn
from embodichain.utils import configclass

__all__ = [
    "BetaScheduleCfg",
    "DaggerCfg",
    "ExpertLabels",
    "ExpertPolicy",
    "PolicyAdapter",
    "CollectionRequest",
    "CollectionBackend",
    "TorchPolicyAdapter",
]


@configclass
class BetaScheduleCfg:
    """Compute expert execution probability from the committed round.

    Args:
        kind: Linear or exponential decay.
        rampdown_rounds: Linear schedule reaches zero at this round.
        decay: Exponential base; beta is decay raised to the round index.
    """

    kind: Literal["linear", "exponential"] = "linear"
    rampdown_rounds: int = 15
    decay: float = 0.95

    def value(self, round_index: int) -> float:
        """Return beta without consuming RNG or mutating the schedule.

        Args:
            round_index: Nonnegative committed round index.

        Returns:
            Expert execution probability, starting at one.
        """
        if type(round_index) is not int or round_index < 0:
            raise ValueError("Round index must be nonnegative")
        if self.kind == "linear":
            if type(self.rampdown_rounds) is not int or self.rampdown_rounds < 1:
                raise ValueError("rampdown_rounds must be positive")
            return max(0.0, 1 - round_index / self.rampdown_rounds)
        if (
            self.kind == "exponential"
            and math.isfinite(self.decay)
            and 0 < self.decay < 1
        ):
            return self.decay**round_index
        raise ValueError("Expected a linear or convergent exponential schedule")


@configclass
class DaggerCfg:
    """Explicit collection and supervised-update budgets.

    Args:
        rounds: Total committed rounds.
        episodes_per_round: Complete episodes per frozen policy.
        updates_per_round: Optimizer updates on cumulative data per round.
        batch_size: Uniform labelled anchors per update.
        seed: Independent collection and sampling RNG root.
        beta: Expert execution schedule.
        collection_round_offset: First collection identity, allowing a common
            bootstrap corpus to occupy earlier round namespaces. Policy versions
            and committed training-round counts still start at zero.
    """

    rounds: int = MISSING
    episodes_per_round: int = MISSING
    updates_per_round: int = MISSING
    batch_size: int = 256
    seed: int = 0
    beta: BetaScheduleCfg = BetaScheduleCfg()
    collection_round_offset: int = 0
    recent_fraction: float = 0.0
    recent_episodes: int = 10


@dataclass(frozen=True)
class ExpertLabels:
    """Labels of the measured pre-action state, separate from executed actions.

    Args:
        actions: Step targets [B,A] or discrete [B], or proposed chunks [B,H,A].
        valid: Boolean [B] for steps, or [B,H] for chunks.
        kind: Step labels or chunks proposed directly from the current observation.
    """

    actions: torch.Tensor
    valid: torch.Tensor
    kind: Literal["step", "chunk"] = "step"

    def validate(self, batch_size: int) -> None:
        """Check expert coverage before any environment step.

        Args:
            batch_size: Number of queried lanes.
        """
        if self.kind not in ("step", "chunk"):
            raise ValueError("Unknown expert target kind")
        step = self.kind == "step"
        if (
            self.actions.ndim not in ((1, 2) if step else (3,))
            or len(self.actions) != batch_size
        ):
            raise ValueError("Expert action batch dimensions disagree")
        expected = (batch_size,) if step else self.actions.shape[:2]
        if (
            self.valid.shape != expected
            or self.valid.dtype != torch.bool
            or self.valid.device != self.actions.device
        ):
            raise ValueError("Expert validity must match the target layout and device")
        if not step and self.actions.shape[1] < 1:
            raise ValueError("Empty expert action chunk")
        current = self.valid if step else self.valid[:, 0]
        if not current.all():
            raise ValueError(
                "Standard DAgger requires an expert label for every visited state"
            )
        if not torch.isfinite(self.actions[self.valid]).all():
            raise ValueError("Nonfinite expert action")
        if not step and (self.valid != self.valid.cumprod(1).bool()).any():
            raise ValueError("Expert chunk validity must be a contiguous prefix")


class PolicyAdapter(Protocol):
    """Per-lane inference with explicit resets and no environment stepping."""

    def begin_collection(self, request: CollectionRequest) -> None:
        """Reset private inference randomness from this immutable request.

        Args:
            request: Collection identity and seed to replay on recovery.
        """
        ...

    def act(self, observation: Any, env_ids: torch.Tensor) -> torch.Tensor:
        """Return physical actions for selected pre-action observations.

        Args:
            observation: Selected student-visible tensor tree.
            env_ids: Canonical lanes corresponding to these observations.

        Returns:
            Batched actions in the declared environment contract.
        """
        ...

    def reset(self, env_ids: torch.Tensor) -> None:
        """Invalidate inference history on reset or control handoff.

        Args:
            env_ids: Lanes whose cached inference state is invalid.
        """
        ...


class ExpertPolicy(Protocol):
    """Oracle capable of labelling the states visited by the collecting policy."""

    expert_id: str

    def begin_collection(self, request: CollectionRequest) -> None:
        """Reset oracle state and private randomness from request.seed.

        Args:
            request: Collection seed and identity, shared across backends.
        """
        ...

    def label(self, observation: Any, env_ids: torch.Tensor) -> ExpertLabels:
        """Query selected lanes without advancing the environment.

        Args:
            observation: Selected expert view of the same pre-action state.
            env_ids: Canonical queried lanes.

        Returns:
            Explicit step or proposed-chunk expert labels.
        """
        ...

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset selected expert episode states.

        Args:
            env_ids: Lanes beginning new episodes.
        """
        ...


@dataclass(frozen=True)
class CollectionRequest:
    """Immutable collection identity shared by local and ODS backends.

    Args:
        round_index: Dataset aggregation round.
        policy_version: Frozen collecting policy version.
        episodes: Complete episode quota.
        beta: Expert execution probability.
        seed: Root for reset and isolated mixture randomness.
        stage_probabilities: Optional task-owned acquisition distribution.
    """

    round_index: int
    policy_version: int
    episodes: int
    beta: float
    seed: int
    stage_probabilities: tuple[tuple[int, float], ...] = ()

    def validate(self) -> None:
        """Validate identity and budgets before resetting the environment."""
        if any(
            type(v) is not int or v < 0
            for v in (self.round_index, self.policy_version, self.seed)
        ):
            raise ValueError(
                "Collection identity and seed must be nonnegative integers"
            )
        if self.round_index >= 2**31 or self.episodes >= 2**32:
            raise ValueError("Collection identity exceeds the int64 episode namespace")
        if (
            type(self.episodes) is not int
            or self.episodes < 1
            or not math.isfinite(self.beta)
            or not 0 <= self.beta <= 1
        ):
            raise ValueError("Invalid episode budget or beta")
        if self.stage_probabilities and (
            len({s for s, _ in self.stage_probabilities})
            != len(self.stage_probabilities)
            or any(
                type(s) is not int or s < 0 or not math.isfinite(p) or p < 0
                for s, p in self.stage_probabilities
            )
            or not math.isclose(sum(p for _, p in self.stage_probabilities), 1.0)
        ):
            raise ValueError("Invalid stage acquisition distribution")


class CollectionBackend(Protocol):
    """Yield owned CPU records from one frozen request."""

    def collect_into(
        self,
        policy: PolicyAdapter,
        expert: ExpertPolicy,
        request: CollectionRequest,
        dataset: Any,
    ) -> None:
        """Append records without modifying the learner or publishing its policy.

        Args:
            policy: Frozen collecting student.
            expert: Oracle providing labels at visited states.
            request: Immutable collection budget and identity.
            dataset: Cumulative receiver of owned CPU records.
        """
        ...


class TorchPolicyAdapter:
    """Run a stateless frozen Torch model.

    Args:
        model: Inference module, owned by the caller or a trainer snapshot.
        transform: Optional callable for observations and frozen normalization.
    """

    def __init__(self, model: nn.Module, transform: Any = None) -> None:
        self.model = model.eval()
        self.transform = transform
        self._cpu_rng: torch.Tensor | None = None
        self._cuda_rng: torch.Tensor | None = None

    def begin_collection(self, request: CollectionRequest) -> None:
        """Reset the policy's isolated Torch random streams.

        Args:
            request: Frozen collection seed, independent of optimizer randomness.
        """
        self._cpu_rng = (
            torch.Generator(device="cpu").manual_seed(request.seed + 17).get_state()
        )
        device = next(self.model.parameters(), torch.empty(0, device="cpu")).device
        self._cuda_rng = (
            torch.Generator(device=device).manual_seed(request.seed + 17).get_state()
            if device.type == "cuda"
            else None
        )

    @torch.no_grad()
    def act(self, observation: Any, env_ids: torch.Tensor) -> torch.Tensor:
        """Predict actions for the selected observations.

        Args:
            observation: Tensor or model-specific input tree.
            env_ids: Selected lanes, unused by a stateless model.

        Returns:
            Physical actions in the environment contract.
        """
        if self._cpu_rng is None:
            self.begin_collection(CollectionRequest(0, 0, 1, 0, 0))
        device = next(self.model.parameters(), torch.empty(0, device="cpu")).device
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(self._cpu_rng)
            if self._cuda_rng is not None:
                torch.cuda.set_rng_state(self._cuda_rng, device)
            result = self.model(
                self.transform(observation) if self.transform else observation
            )
            self._cpu_rng = torch.get_rng_state()
            if self._cuda_rng is not None:
                self._cuda_rng = torch.cuda.get_rng_state(device)
        return result

    def reset(self, env_ids: torch.Tensor) -> None:
        """Accept selected lane resets; this adapter is stateless.

        Args:
            env_ids: Lanes starting an episode or changing control source.
        """
