# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Opt-in SHAC interventions for the locomotion benchmark."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from embodichain.learning.rl._truncated_bptt_cuda_graph import (
    _TruncatedBPTTCUDAGraphRunner,
)
from embodichain.learning.rl.bptt import TruncatedBPTTStrategy
from embodichain.learning.rl.gradients import clip_batched_gradient_norm
from embodichain.utils import configclass

from ..algorithms.shac import _flat, _rms, action_limit, apply_shac_step
from ..algorithms.targets import (
    annealed_target_step_rms,
    clip_batched_gradient_norm_median_graphsafe,
)
from ..experiments.startup import align_critic
from .rollout import LOCOMOTION_RNG_KEYS, _LocomotionGraph

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer

__all__ = ["ExperimentalSHACStrategy", "SHACUpdateCfg"]


@configclass
class SHACUpdateCfg:
    """Policy update choices. The original strategy remains the training default."""

    direction: str = "adam"
    fixed_std: bool = False
    limit: float = 0.0
    relative_clip: float = 0.0
    damping: float = 0.02
    iterations: int = 16
    step_median: bool = False
    startup: str = "standard"

    def __post_init__(self) -> None:
        if self.direction not in ("adam", "natural", "radius"):
            raise ValueError("Unknown SHAC update direction.")
        if self.startup not in ("standard", "stop_value", "rebase", "gradual"):
            raise ValueError("Unknown startup control.")
        if (
            not 0 <= self.limit <= 0.1
            or not 0 < self.damping <= 1
            or not 1 <= self.iterations <= 48
        ):
            raise ValueError("Invalid action bound, damping or solver iterations.")
        if self.direction == "natural" and not self.limit:
            raise ValueError("The natural update needs a positive action bound.")
        if self.limit and (not self.fixed_std or self.direction == "radius"):
            raise ValueError("The bounded comparison requires fixed exploration.")
        if self.relative_clip < 0 or (
            self.relative_clip and self.direction != "natural"
        ):
            raise ValueError(
                "Only the natural update supports extra gradient clipping."
            )


@torch.no_grad()
def _shrink_proposal(
    actor: nn.Sequential, saved: nn.Sequential, inputs: Tensor, radius: float
) -> None:
    """Early Adam control using the NablaPO target radius with learned noise."""
    before = saved(inputs)
    size = float(_rms(actor(inputs) - before))
    if size <= radius:
        return
    pairs = tuple(zip(actor.parameters(), saved.parameters(), strict=True))
    changes = [current - old for current, old in pairs]
    scale = 0.995 * radius / size
    while True:
        for (current, old), d in zip(pairs, changes, strict=True):
            current.copy_(old + scale * d)
        size = float(_rms(actor(inputs) - before))
        if size <= radius:
            return
        scale *= min(0.8, 0.95 * radius / size)
        if scale < 1e-8:
            for current, old in pairs:
                current.copy_(old)
            return


class _SHACGraph(_LocomotionGraph):
    """Reuse native PR #1493 CUDA Graph rollout, critic fit, and hooks.

    Production SHAC and bounded natural-gradient SHAC (SHAC-BNG) runs execute
    directly through upstream :meth:`_TruncatedBPTTCUDAGraphRunner._rollout_and_backward`
    (and split-graph capture) via ``_observe_action``, ``preserve_rng_keys``, and
    ``_on_replay_gradients_ready``. The legacy diagnostic rollout path is entered
    only for explicit diagnostic controls (``WindowTrace``, ``stop_value``, or
    ``step_median``).
    """

    def __init__(
        self,
        options: SHACUpdateCfg,
        total: int,
        warmup: int,
        advance_rng: bool,
        graph_chunk_steps: int | None = None,
    ) -> None:
        super().__init__(
            warmup_steps=2,
            capture_critic_update=True,
            graph_chunk_steps=graph_chunk_steps,
            preserve_rng_keys=LOCOMOTION_RNG_KEYS if advance_rng else None,
        )
        self.options = options
        self._total = total
        self._warmup = warmup
        self._advance_rng = advance_rng
        self._detach_bootstrap = options.startup == "stop_value"
        self._index = 0
        self._saved: nn.Sequential | None = None
        self._raw: Tensor | None = None
        self._ascent: Tensor | None = None
        self._actor_params_only: tuple[nn.Parameter, ...] = ()

    @property
    def uses_native_rollout(self) -> bool:
        """True when executing directly on the upstream SDK CUDA Graph rollout."""
        return (
            self.trace is None
            and not self._detach_bootstrap
            and not self.options.step_median
        )

    def _allocate_static_buffers(
        self, trainer: DifferentiableTrainer, horizon: int
    ) -> None:
        super()._allocate_static_buffers(trainer, horizon)
        if self.options.limit:
            assert self._g_action_grad_buf is not None
            self._raw = torch.empty_like(self._g_action_grad_buf)
            self._actor_params_only = tuple(trainer.policy.actor.parameters())

    def _observe_action(
        self, index: int, obs: Tensor, sample: Tensor, action: Tensor
    ) -> None:
        """Capture actor inputs, pre-clip samples, and post-clip action adjoints."""
        assert self._g_actor_obs_buf is not None and self._g_action_grad_buf is not None
        self._g_actor_obs_buf[index].copy_(obs.detach())
        if self._raw is not None:
            self._raw[index].copy_(sample.detach())
        self._g_action_grad_buf[index].zero_()

        def record(gradient: Tensor) -> None:
            assert self._g_action_grad_buf is not None
            self._g_action_grad_buf[index].copy_(gradient.detach())

        if action.requires_grad:
            action.register_hook(record)

    def _rollout_and_backward(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
        *,
        zero_grads_inplace: bool,
    ) -> None:
        if self.uses_native_rollout:
            if self.options.limit and not trainer.cfg.clip_actions_to_space:
                raise ValueError("The bounded comparison needs action-space bounds.")
            _TruncatedBPTTCUDAGraphRunner._rollout_and_backward(
                self, trainer, horizon, zero_grads_inplace=zero_grads_inplace
            )
            return
        super()._rollout_and_backward(
            trainer, horizon, zero_grads_inplace=zero_grads_inplace
        )

    def _prepare_backward(
        self, trainer: DifferentiableTrainer, horizon: int, zero_grads: bool
    ) -> None:
        if zero_grads:
            self._zero_captured_grads_inplace()
        self._zero_grad_stats_inplace()
        assert self._g_action_grad_buf is not None
        self._g_action_grad_buf.zero_()
        if self.trace is not None:
            self.trace.raw_adjoint.zero_()
        self._entropy_coef = float(trainer.algorithm.cfg.ent_coef)
        self._max_norm = float(trainer.cfg.action_adjoint_max_norm)
        divisor = horizon if trainer.algorithm.cfg.normalize_return else 1
        self._loss_scale = 1.0 / (trainer.env.num_envs * divisor)
        if self._grad_stats is not None:
            self._grad_stats.row_loss_scale = self._loss_scale
        if self.options.limit and not trainer.cfg.clip_actions_to_space:
            raise ValueError("The bounded comparison needs action-space bounds.")

    def _on_action(self, t: int, raw: Tensor, action: Tensor) -> None:
        if self._raw is not None:
            self._raw[t].copy_(raw.detach())

        def record(gradient: Tensor) -> Tensor:
            if self.trace is not None:
                self.trace.raw_adjoint[t].copy_(gradient.detach())
            if self.options.step_median:
                gradient = (
                    clip_batched_gradient_norm_median_graphsafe(
                        gradient / self._loss_scale, 3.0, self._grad_stats
                    )
                    * self._loss_scale
                )
            elif self._max_norm > 0:
                gradient = clip_batched_gradient_norm(
                    gradient,
                    self._max_norm,
                    self._grad_stats,
                    row_loss_scale=self._loss_scale,
                )
            assert self._g_action_grad_buf is not None
            self._g_action_grad_buf[t].copy_(gradient.detach())
            return gradient

        if action.requires_grad:
            action.register_hook(record)

    def _differentiate(
        self, returns: Tensor, actions_list: list[Tensor], loss: Tensor
    ) -> None:
        loss.backward()

    def _snapshot_unclipped_ascent(self) -> None:
        if self.options.limit and self._actor_params_only:
            if all(p.grad is not None for p in self._actor_params_only):
                self._ascent = -_flat(p.grad for p in self._actor_params_only)

    def _on_replay_gradients_ready(self, trainer: DifferentiableTrainer) -> None:
        del trainer
        if (
            self.trace is not None
            and self.trace.split is not None
            and self.trace.split.reference is None
        ):
            self.trace.split.capture()
        self._snapshot_unclipped_ascent()

    def _bind_env_to_static_state(self, env: Any, *, obs: Tensor | None = None) -> None:
        super()._bind_env_to_static_state(env, obs=obs)
        if obs is not None:
            if self.trace is not None and self.trace.split is not None:
                self.trace.split.capture()
            # Also snapshot for direct CPU unit tests invoking _bind_env_to_static_state.
            self._snapshot_unclipped_ascent()

    @torch.no_grad()
    def _finish_actor(
        self, trainer: DifferentiableTrainer, metrics: dict[str, float]
    ) -> None:
        policy = trainer.policy
        assert self._g_actor_obs_buf is not None
        x = self._g_actor_obs_buf.flatten(0, 1)
        if self.options.limit:
            assert self._saved is not None and self._raw is not None
            assert self._g_action_low is not None and self._g_action_high is not None
            assert self._g_action_grad_buf is not None and self._ascent is not None
            report = apply_shac_step(
                policy.actor,
                self._saved,
                x,
                self._ascent,
                -self._g_action_grad_buf.flatten(0, 1),
                self._raw.flatten(0, 1),
                (self._g_action_low, self._g_action_high),
                update=self._index,
                limit=action_limit(
                    self._index, self._total, self.options.limit, self._warmup
                ),
                direction=self.options.direction,
                relative_clip=self.options.relative_clip,
                damping=self.options.damping,
                iterations=self.options.iterations,
            )
            metrics.update({"shac_" + k: v for k, v in report.items()})
        elif self.options.direction == "radius":
            assert self._saved is not None
            radius = annealed_target_step_rms(
                self._index - 1,
                initial_rms=0.08,
                final_rms=0.015,
                total_updates=self._total,
                anneal_start_frac=0.30,
            )
            _shrink_proposal(policy.actor, self._saved, x, radius)
        if self._index == 1 and self.options.startup == "rebase":
            norm = trainer.observation_normalizer
            assert (
                norm is not None
                and self._g_obs_mean is not None
                and self._g_obs_denom is not None
            )
            old_value = policy.critic(x)
            assert self._g_obs_raw_buf is not None
            updated = norm.normalize(self._g_obs_raw_buf.flatten(0, 1))
            metrics["value_shift_before_rebase"] = float(
                _rms(policy.critic(updated) - old_value)
            )
            align_critic(
                policy.critic[0],
                self._g_obs_mean,
                self._g_obs_denom,
                norm.mean,
                norm.var.sqrt() + 1e-8,
                norm.normalize_mask,
            )
            metrics["value_shift_after_rebase"] = float(
                _rms(policy.critic(updated) - old_value)
            )

    def run_update(
        self, trainer: DifferentiableTrainer, *, segment_length: int
    ) -> tuple[int, dict[str, float]]:
        actor = trainer.policy.actor
        if self.options.limit or self.options.direction == "radius":
            if self._saved is None:
                self._saved = copy.deepcopy(actor).eval().requires_grad_(False)
            else:
                with torch.no_grad():
                    for dst, src in zip(
                        self._saved.parameters(), actor.parameters(), strict=True
                    ):
                        dst.copy_(src)
        log_std = (
            trainer.policy.log_std.detach().clone() if self.options.fixed_std else None
        )
        collected, metrics = super().run_update(trainer, segment_length=segment_length)
        self._index += 1
        if not metrics["skipped_update"]:
            self._finish_actor(trainer, metrics)
        if log_std is not None:
            # Preserve Adam moments and the joint clipping effect of log-std.
            with torch.no_grad():
                trainer.policy.log_std.copy_(log_std)
        return collected, metrics


class ExperimentalSHACStrategy(TruncatedBPTTStrategy):
    """Short-horizon policy controls sharing the native trainer and critic.

    Args:
        options: Action direction, bound, exploration and startup controls.
        total_updates: Full scheduled number of physics windows.
        warmup: Windows used to ramp the action bound.
        advance_rng: Keep the three environment RNG streams advancing at replay.
    """

    def __init__(
        self,
        options: SHACUpdateCfg,
        *,
        total_updates: int,
        warmup: int = 0,
        advance_rng: bool = False,
        graph_chunk_steps: int | None = None,
    ) -> None:
        super().__init__(
            use_cuda_graph=True,
            warmup_steps=2,
            capture_critic_update=True,
            graph_chunk_steps=graph_chunk_steps,
            preserve_rng_keys=LOCOMOTION_RNG_KEYS if advance_rng else None,
        )
        self._cuda_graph_runner = _SHACGraph(
            options,
            total_updates,
            warmup,
            advance_rng,
            graph_chunk_steps=graph_chunk_steps,
        )
