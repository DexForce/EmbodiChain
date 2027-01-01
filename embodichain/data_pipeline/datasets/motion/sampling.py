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

"""Adaptive reference-start sampling from per-bin tracking returns."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
import torch
from embodichain.utils import configclass
from .library import MotionLibrary
from ._diversity import cluster_windows

__all__ = ["MotionStartSampler", "MotionStartSamplerCfg"]

_MAX_MULTINOMIAL_BINS = 1 << 24


@configclass
class MotionStartSamplerCfg:
    """Mixture of uniform, current low-return and past low-return probabilities."""

    bin_seconds: float = 1.0
    uniform_weight: float = 0.5
    current_weight: float = 0.4
    past_weight: float = 0.1
    temperature: float = 25.0
    probability_cap: float = 50.0
    return_ema: float = 0.1
    past_decay: float = 0.999
    # Zero preserves time-balanced LAFAN1 resets. Balance the uniform
    # component over occupied motion clusters when enabled.
    clusters: int = 0
    failure_fraction: float = 0.0

    def check_parameters(self) -> None:
        """Validate bounds before allocating device buffers or publishing a corpus."""
        if (
            type(self.clusters) is not int
            or not 0 <= self.clusters <= 4096
            or type(self.failure_fraction) not in (int, float)
            or not 0 <= self.failure_fraction <= 1
            or self.bin_seconds <= 0
            or self.temperature < 0
            or self.probability_cap < 1
            or not 0 < self.return_ema <= 1
            or not 0 < self.past_decay <= 1
            or min(self.uniform_weight, self.current_weight, self.past_weight) < 0
            or abs(self.uniform_weight + self.current_weight + self.past_weight - 1)
            > 1e-8
        ):
            raise ValueError("Invalid reference-start sampling configuration.")


class MotionStartSampler:
    """Sample clip-local time bins and learn their normalized return statistics.

    The cap is a multiple of one bin's uniform share, applied to the current
    softmax component before mixing. Scores from simultaneous episodes in the
    same bin are averaged before their exponential moving average is updated.
    """

    def __init__(
        self, motion: MotionLibrary, cfg: MotionStartSamplerCfg | None = None
    ) -> None:
        self.motion, self.cfg = motion, cfg or MotionStartSamplerCfg()
        c = self.cfg
        c.check_parameters()
        self.width = max(1, round(c.bin_seconds * motion.fps))
        lengths = motion.lengths.cpu().tolist()
        # Check clip-local rounding before building Python lists or device buffers.
        bin_count = sum(len(range(0, n - 1, self.width)) for n in lengths)
        if bin_count > _MAX_MULTINOMIAL_BINS:
            raise ValueError(
                f"Motion sampling requires {bin_count} bins, exceeding the "
                f"torch.multinomial limit of {_MAX_MULTINOMIAL_BINS}. "
                "Increase bin_seconds or split the corpus."
            )
        starts = motion.starts.cpu().tolist()
        lo = []
        hi = []
        base = []
        for start, length in zip(starts, lengths, strict=True):
            base.append(len(lo))
            # Only frames with a successor can start an episode.
            stop = length - 1
            for offset in range(0, stop, self.width):
                lo.append(start + offset)
                hi.append(start + min(offset + self.width, stop))
        self.lower = torch.tensor(lo, device=motion.device)
        self.upper = torch.tensor(hi, device=motion.device)
        self.base = torch.tensor(base, device=motion.device)
        self.scores = torch.zeros(len(lo), device=motion.device)
        self.visits = torch.zeros(len(lo), device=motion.device)
        self.past = torch.zeros(len(lo), device=motion.device)

        self.floor = c.uniform_weight / len(lo)
        if c.clusters:
            labels = cluster_windows(
                motion, self.lower, self.upper, self.width, c.clusters
            )
            sizes = labels.bincount()
            mass = c.uniform_weight / (sizes > 0).sum().item()
            self.floor = (mass / sizes[labels].float()).to(motion.device)
        self._statistics = ("scores", "visits", "past")
        if c.failure_fraction:
            self.failures = torch.zeros_like(self.scores)
            self._statistics += ("failures",)
            previous = torch.arange(len(lo), device=motion.device) - 1
            self._previous = torch.maximum(
                previous, self.base[motion.clip_ids(self.lower)]
            )

    def bins(self, frames: torch.Tensor) -> torch.Tensor:
        """Map reference frames to their clip-local time bins."""
        clips = self.motion.clip_ids(frames)
        # A terminal frame belongs to its own clip's final transition.
        starts = torch.minimum(frames, self.motion.ends[clips] - 2)
        return self.base[clips] + (starts - self.motion.starts[clips]) // self.width

    def _return_distribution(self) -> torch.Tensor:
        """Advance the past-softmax envelope for return-adaptive sampling."""
        c = self.cfg
        n = self.scores.numel()
        soft = (-c.temperature * self.scores).softmax(0)
        cap = min(1.0, c.probability_cap / n)
        for _ in range(8):
            excess = (soft - cap).clamp_min(0).sum()
            free = torch.where(soft > cap, 0.0, soft)
            soft = soft.clamp_max(cap) + excess * free / free.sum().clamp_min(1e-30)
        self.past.copy_(torch.maximum(self.past * c.past_decay, soft))
        return (
            self.floor
            + c.current_weight * soft
            + c.past_weight * self.past / self.past.sum()
        )

    @torch.no_grad()
    def probabilities(self, *, include_returns: bool = True) -> torch.Tensor:
        """Mix the base distribution with the configured failure quota.

        Args:
            include_returns: Adapt the base using current and past returns.
                Disable to use only uniform or cluster-balanced mass, without
                reading or advancing the return statistics.
        """
        c = self.cfg
        if include_returns:
            distribution = self._return_distribution()
        elif isinstance(self.floor, torch.Tensor) and c.uniform_weight:
            distribution = self.floor / c.uniform_weight
        else:
            distribution = torch.full_like(self.scores, 1 / self.scores.numel())
        if c.failure_fraction:
            mass = torch.zeros_like(self.failures).index_add_(
                0, self._previous, self.failures
            )
            total = mass.sum()
            mixture = distribution.lerp(
                mass / total.clamp_min(torch.finfo(mass.dtype).tiny), c.failure_fraction
            )
            distribution = torch.where(total > 0, mixture, distribution)
        return distribution

    @torch.no_grad()
    def record_ends(self, frames: torch.Tensor, terminated: torch.Tensor) -> None:
        """Update actual end-bin failure rates before reset, excluding timeouts as failures."""
        if not self.cfg.failure_fraction:
            return
        bins = self.bins(frames)
        count = torch.zeros_like(self.failures).index_add_(
            0, bins, torch.ones_like(frames, dtype=torch.float32)
        )
        falls = torch.zeros_like(self.failures).index_add_(0, bins, terminated.float())
        self.failures.mul_(self.cfg.past_decay)
        self.failures.lerp_(
            falls / count.clamp_min(1), (count > 0).float() * self.cfg.return_ema
        )

    @torch.no_grad()
    def sample(
        self, count: int, generator: torch.Generator, *, include_returns: bool = True
    ) -> torch.Tensor:
        """Draw nonterminal frames, optionally omitting the return-based weighting."""
        bins = torch.multinomial(
            self.probabilities(include_returns=include_returns),
            count,
            replacement=True,
            generator=generator,
        )
        lower = self.lower[bins]
        offset = torch.rand(count, device=self.motion.device, generator=generator)
        return lower + (offset * (self.upper[bins] - lower)).long()

    @torch.no_grad()
    def update(self, frames: torch.Tensor, normalized_returns: torch.Tensor) -> None:
        """Merge completed episodes by their start frames, including repeated bins."""
        bins = self.bins(frames)
        count = torch.zeros_like(self.scores).index_add_(
            0, bins, torch.ones_like(normalized_returns)
        )
        sums = torch.zeros_like(self.scores).index_add_(0, bins, normalized_returns)
        mean = sums / count.clamp_min(1)
        merged = torch.where(
            self.visits > 0,
            (1 - self.cfg.return_ema) * self.scores + self.cfg.return_ema * mean,
            mean,
        )
        self.scores.copy_(torch.where(count > 0, merged.clamp(0, 1), self.scores))
        self.visits.add_(count)

    def state_dict(self) -> dict[str, Any]:
        """Save distribution statistics with the motion-layout identity."""
        return {
            "config": self.cfg.to_dict(),
            "names": self.motion.names,
            "lengths": self.motion.lengths.cpu().tolist(),
            "content_digest": self.motion.content_digest,
            **{key: getattr(self, key).clone() for key in self._statistics},
        }

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate saved bins and statistics before mutating the sampler."""
        if (
            state["config"] != self.cfg.to_dict()
            or tuple(state["names"]) != self.motion.names
            or state["lengths"] != self.motion.lengths.cpu().tolist()
            or state.get("content_digest") != self.motion.content_digest
        ):
            raise ValueError("Motion sampler checkpoint layout or content differs.")
        for key in self._statistics:
            value = state.get(key)
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != self.scores.shape
                or not bool(torch.isfinite(value).all())
                or bool((value < 0).any())
            ):
                raise ValueError("Invalid motion sampler statistics.")

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore the current and historical curriculum distribution."""
        self.validate_state_dict(state)
        for key in self._statistics:
            getattr(self, key).copy_(state[key])
