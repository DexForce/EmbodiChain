# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Apply the benchmark's mean update to the SDK's existing SHAC rollout."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from embodichain.learning.rl._truncated_bptt_cuda_graph import (
    _TruncatedBPTTCUDAGraphRunner,
)
from embodichain.learning.rl.bptt import TruncatedBPTTStrategy
from .step import _flat, action_limit, natural_step

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer

__all__ = ["NaturalSHACStrategy", "make_schedule"]


def make_schedule(
    optimizer: torch.optim.Optimizer, total: int, end_ratio: float, warmup: int = 0
) -> torch.optim.lr_scheduler.LRScheduler:
    """Set the rate for the first window before any optimizer update.

    Args:
        optimizer: Actor or critic optimizer.
        total: Planned windows, including any unexecuted tail of a short trial.
        end_ratio: Final learning rate divided by the peak rate.
        warmup: Linear warmup in windows.

    Returns:
        Scheduler to advance once per physics window.
    """
    if not 0 <= warmup < total:
        raise ValueError("Warmup must finish before the full training budget.")
    if warmup == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total, eta_min=optimizer.param_groups[0]["lr"] * end_ratio
        )

    def rate(i: int) -> float:
        if i < warmup:
            return (i + 1) / warmup
        angle = math.pi * (i - warmup) / (total - warmup)
        return end_ratio + (1.0 - end_ratio) * 0.5 * (1.0 + math.cos(angle))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=rate)


class _NaturalGraph(_TruncatedBPTTCUDAGraphRunner):
    def __init__(
        self,
        total: int,
        warmup: int,
        limit: float,
        relative_clip: float,
        advance_rng: bool,
    ) -> None:
        super().__init__(warmup_steps=2, capture_critic_update=True)
        self.total = total
        self.warmup = warmup
        self.limit = limit
        self.relative_clip = relative_clip
        self.advance_rng = advance_rng
        self.reference: nn.Sequential | None = None

    def _allocate_static_buffers(
        self, trainer: DifferentiableTrainer, horizon: int
    ) -> None:
        super()._allocate_static_buffers(trainer, horizon)
        norm = getattr(trainer.policy, "actor_obs_normalizer", None)
        if not trainer.cfg.clip_actions_to_space or (
            norm is not None and not isinstance(norm, nn.Identity)
        ):
            raise ValueError(
                "Use action bounds and the trainer's observation normalizer."
            )
        if not isinstance(trainer.policy.actor, nn.Sequential) or not hasattr(
            trainer.policy, "log_std"
        ):
            raise TypeError("Expected an ELU mean network and a separate log_std.")
        assert self._g_obs_raw_buf is not None and self._g_action_low is not None
        self.inputs = torch.empty_like(self._g_obs_raw_buf)
        self.samples = self.inputs.new_empty(
            (horizon, trainer.env.num_envs, self._g_action_low.shape[-1])
        )
        self.adjoints = torch.zeros_like(self.samples)
        self.parameters = tuple(trainer.policy.actor.parameters())

    def _observe_action(
        self, index: int, obs: Tensor, sample: Tensor, action: Tensor
    ) -> None:
        self.inputs[index].copy_(obs.detach())
        self.samples[index].copy_(sample.detach())
        self.adjoints[index].zero_()

        def record(grad: Tensor) -> None:
            self.adjoints[index].copy_(grad.detach())

        if action.requires_grad:
            action.register_hook(record)

    def _bind_env_to_static_state(self, env: Any, *, obs: Tensor | None = None) -> None:
        if obs is not None and self.advance_rng:
            if not isinstance(self._in_meta, dict) or getattr(env, "_managed", False):
                raise TypeError("The RNG override requires a velocity-task checkpoint.")
            # The replay already advanced these generators. Capture still restores them.
            generators = {"rng_state", "cmd_rng_state", "obs_noise_rng_state"}
            env.restore_checkpoint_state(
                self._in_state,
                {k: v for k, v in self._in_meta.items() if k not in generators},
            )
        else:
            super()._bind_env_to_static_state(env, obs=obs)
        if obs is not None:
            # Preserve the actual ascent gradient before native norm clipping and Adam.
            self.gradient = -_flat(p.grad for p in self.parameters)

    def run_update(
        self, trainer: DifferentiableTrainer, *, segment_length: int
    ) -> tuple[int, dict[str, float]]:
        policy = trainer.policy
        index = trainer.num_updates + 1
        limit = action_limit(index, self.total, self.limit, self.warmup)
        if self.reference is None:
            self.reference = copy.deepcopy(policy.actor).requires_grad_(False)
        else:
            self.reference.load_state_dict(policy.actor.state_dict())
        std = policy.log_std.detach().clone()
        n, metrics = super().run_update(trainer, segment_length=segment_length)
        # Keep native skip checks, critic fitting and optimizer state. Replace only
        # the proposed mean parameters and hold exploration at its initial value.
        with torch.no_grad():
            policy.log_std.copy_(std)
        if not metrics["skipped_update"]:
            assert self._g_action_low is not None and self._g_action_high is not None
            policy.actor.load_state_dict(self.reference.state_dict())
            metrics.update(
                natural_step(
                    policy.actor,
                    self.reference,
                    self.inputs.flatten(0, 1),
                    self.gradient,
                    -self.adjoints.flatten(0, 1),
                    self.samples.flatten(0, 1),
                    (self._g_action_low, self._g_action_high),
                    update=index,
                    limit=limit,
                    relative_clip=self.relative_clip,
                )
            )
        return n, metrics


class NaturalSHACStrategy(TruncatedBPTTStrategy):
    """CUDA Graph SHAC with a bounded, damped natural-gradient action update.

    Args:
        total_updates: Length of the full training schedule.
        warmup: Updates used to ramp the action bound.
        limit: Peak RMS change in action means.
        relative_clip: Additional median multiplier. Set to zero to disable.
        advance_rng: Preserve advanced device RNGs for the replay benchmark.
    """

    def __init__(
        self,
        *,
        total_updates: int,
        warmup: int = 20,
        limit: float = 0.02,
        relative_clip: float = 3.0,
        advance_rng: bool = False,
    ) -> None:
        if (
            not 0 <= warmup < total_updates
            or not 0 < limit <= 0.1
            or not 0 <= relative_clip < math.inf
        ):
            raise ValueError("Invalid SHAC schedule or median multiplier.")
        super().__init__(
            use_cuda_graph=True, warmup_steps=2, capture_critic_update=True
        )
        self._cuda_graph_runner = _NaturalGraph(
            total_updates, warmup, limit, relative_clip, advance_rng
        )
