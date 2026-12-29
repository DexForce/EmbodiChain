# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Replay diagnostics for startup, exploration and policy update comparisons."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from embodichain.learning.rl.algo.apg_actor_critic import differentiable_lambda_returns

from .gradient_agreement import GradientAgreement
from .substeps import SubstepTrace

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer

    from ..algorithms.targets import ActionTargets

__all__ = ["WindowTrace"]


def _rms(x: Tensor) -> Tensor:
    return x.square().mean().sqrt()


def _top_share(g: Tensor) -> Tensor:
    # Accumulate squared lengths in float64. A large finite action derivative
    # can overflow when squared in the actor's native precision.
    safe = torch.where(torch.isfinite(g).all(dim=1, keepdim=True), g, 0.0)
    mass = safe.double().square().sum(1)
    return mass.topk(math.ceil(len(g) / 100)).values.sum() / mass.sum().clamp_min(
        1.0e-30
    )


def _second_window(
    graph: Any, critic: nn.Module, gamma: float, lam: float
) -> dict[str, Tensor]:
    """Change only the coordinates used to evaluate identical successors."""
    normalized = graph._g_critic_succ_buf
    identity = torch.where(
        graph._g_obs_mask,
        normalized * graph._g_obs_denom + graph._g_obs_mean,
        normalized,
    )

    def targets(x: Tensor) -> Tensor:
        vals = critic(x.flatten(0, 1)).reshape_as(graph._g_rew_buf)
        return differentiable_lambda_returns(
            graph._g_rew_buf,
            vals,
            graph._g_cont_buf,
            graph._g_done_buf,
            gamma=gamma,
            gae_lambda=lam,
        )

    actual = targets(normalized)
    raw = targets(identity)
    return dict(
        target_normalized=actual.mean(),
        target_identity=raw.mean(),
        target_gap_rms=_rms(actual - raw),
    )


class WindowTrace:
    """Inspect a rollout without resampling any actions or changing statistics.

    Args:
        trainer: Locomotion actor-critic trainer before graph capture.
        horizon: Number of control steps per rollout.
        path: Window log inside the fresh output directory.
        split_gradient: Compare disjoint environment groups on the same rollout.
        trace_substeps: Save physical states and controls for forward replay.
    """

    def __init__(
        self,
        trainer: DifferentiableTrainer,
        horizon: int,
        path: Path,
        *,
        split_gradient: bool = False,
        trace_substeps: bool = False,
    ) -> None:
        env = trainer.env
        shape = (horizon, env.num_envs)
        self.path = path
        self.substeps = (
            SubstepTrace(env, horizon, path.parent) if trace_substeps else None
        )
        self.split = GradientAgreement(trainer.policy.actor) if split_gradient else None
        self.actor = copy.deepcopy(trainer.policy.actor).eval().requires_grad_(False)
        self.std = trainer.policy.action_std.detach().clone()
        self.critic: nn.Module | None = None
        self.raw = torch.empty(*shape, env.action_dim, device=env.device)
        self.draws = torch.empty(*shape, 8, device=env.device)
        self.noise = torch.empty(*shape, 6, device=env.device)
        self.active = torch.empty(shape, dtype=torch.bool, device=env.device)
        self.age = torch.empty(shape, dtype=torch.int32, device=env.device)
        self.raw_adjoint = torch.zeros_like(self.raw)
        self._fit: tuple[ActionTargets, Tensor, Tensor | None] | None = None
        self.previous: tuple[Tensor, ...] | None = None

    def observe(self, t: int, raw: Tensor, env: Any) -> None:
        """Capture the input-side draws before a possible reset.

        Args:
            t: Index in the static rollout.
            raw: Sample before action-space clipping.
            env: Locomotion environment that generated the observation.
        """
        self.raw[t].copy_(raw.detach())
        self.noise[t].copy_(env._last_obs_noise[:, :6].detach())
        self.active[t].copy_(env._step_count > 0)
        self.age[t].copy_(env._step_count)

    def candidates(self, t: int, info: dict[str, Any]) -> None:
        """Copy existing random candidates even when a reset is not selected.

        Args:
            t: Index in the static rollout.
            info: Step details from the graph-compatible environment.
        """
        self.draws[t, :, :6].copy_(info["reset_velocity_candidate"])
        self.draws[t, :, 6].copy_(info["command_heading_candidate"])
        self.draws[t, :, 7].copy_(info["reset_heading_candidate"])

    def observe_fit(
        self, batch: ActionTargets, clipped: Tensor, predict: Callable[[], Tensor]
    ) -> Callable[[int, int, Tensor | None], None]:
        """Record the first fit on the fixed rollout for the aligned controls.

        Args:
            batch: Targets and weights held fixed for all fits.
            clipped: Action derivatives used to form the targets.
            predict: Evaluate current means on the original normalized inputs.

        Returns:
            Observation callback for the regression loop.
        """
        self._fit = (batch, clipped, None)

        @torch.no_grad()
        def capture(attempt: int, phase: int, indices: Tensor | None) -> None:
            # Boundary 3 follows backward, before global gradient clipping.
            if self.split is not None and attempt == 0 and phase == 3:
                self.split.capture()
            # Boundary 5 follows the optimizer attempt (including a skipped step).
            if attempt == 0 and phase == 5:
                self._fit = (batch, clipped, predict().detach())

        return capture

    def _fit_measures(self, means: Tensor) -> dict[str, Tensor]:
        assert self._fit is not None
        batch, clipped, first = self._fit
        self._fit = None
        weights = batch.weights[:, None]

        def error(y: Tensor) -> Tensor:
            return (
                ((y - batch.actions).square() * weights).sum()
                / (weights.sum() * y.shape[1]).clamp_min(1.0)
            ).sqrt()

        result = {
            "top_percent_mass": _top_share(clipped),
            "target_error_initial": error(batch.base),
            "target_error_final": error(means),
            "target_weight_fraction": batch.weights.mean(),
        }
        if first is not None:
            move = first - batch.base
            target = batch.actions - batch.base
            result.update(
                target_error_first=error(first),
                first_fit_rms=_rms(move),
                first_fit_cos=(target * move).mean()
                / (_rms(target) * _rms(move)).clamp_min(1.0e-20),
            )
        return result

    def _repeat_counts(self, eps: Tensor, update: int) -> dict[str, Tensor]:
        result = {}
        if self.previous is not None and update >= 3:
            draws, noise, active, old_eps = self.previous
            common = active[1:] & self.active[1:]
            same = self.draws == draws
            result = dict(
                reset_velocity_matches=same[:, :, :6].all(-1).sum(),
                command_heading_matches=same[:, :, 6].sum(),
                reset_heading_matches=same[:, :, 7].sum(),
                sensor_rows=common.sum(),
                sensor_matches=((self.noise[1:] == noise[1:]).all(-1) & common).sum(),
                # Recovered from the pre-clamp sample, allowing rounding in subtraction.
                exploration_close=((eps - old_eps).abs() <= 1.0e-5).all(-1).sum(),
            )
        self.previous = (
            self.draws.clone(),
            self.noise.clone(),
            self.active.clone(),
            eps,
        )
        return result

    @torch.no_grad()
    def record(
        self, trainer: DifferentiableTrainer, update: int, metrics: dict[str, float]
    ) -> None:
        """Compare networks and normalization on the exact same raw inputs.

        Args:
            trainer: Trainer after this window's updates.
            update: One-based rollout index.
            metrics: Measurements from the actor and critic.
        """
        if self.substeps is not None:
            self.substeps.record(update)
        graph = trainer.bptt_strategy._cuda_graph_runner
        policy = trainer.policy
        norm = trainer.observation_normalizer
        assert norm is not None
        raw = graph._g_obs_raw_buf.flatten(0, 1)
        old = graph._g_actor_obs_buf.flatten(0, 1)
        new = norm.normalize(raw)
        prior = self.actor(old)
        before = policy.actor(old)
        after = policy.actor(new)
        applied = self.raw.clamp(min=graph._g_action_low, max=graph._g_action_high)
        g = graph._g_action_grad_buf.flatten(0, 1)
        step_limit = getattr(graph, "step_adjoint_limit", 0.0)
        raw_adjoint = (
            g
            if self._fit is not None and not step_limit
            else self.raw_adjoint.flatten(0, 1)
        )
        measurements = {
            "max_obs_std": norm.var.sqrt().max(),
            "max_obs_column": norm.var.argmax(),
            "max_unscaled_input": raw.abs().max(),
            "mean_std": policy.action_std.mean(),
            "fraction_done": graph._g_done_buf.float().mean(),
            "action_rms": _rms(applied),
            "network_rms": _rms(before - prior),
            "normalizer_action_rms": _rms(after - before),
            "joint_rms": _rms(after - prior),
            "saturated_fraction": (
                (self.raw >= graph._g_action_high) | (self.raw <= graph._g_action_low)
            )
            .float()
            .mean(),
            "normalizer_value_rms": _rms(policy.critic(new) - policy.critic(old)),
            "raw_top_percent_mass": _top_share(raw_adjoint),
            "age_500_fraction": (self.age >= 500).float().mean(),
        }
        if step_limit:
            lengths = raw_adjoint.double().norm(dim=-1)
            finite = lengths.isfinite()
            measurements.update(
                step_clipped_rows=(finite & (lengths > step_limit)).sum(),
                step_invalid_rows=(~finite).sum(),
                step_incoming_max=lengths.masked_fill(~finite, 0.0).max(),
                step_outgoing_max=g.double().norm(dim=-1).max(),
            )
        if self.split is not None:
            measurements.update(
                self.split.measure(
                    self.actor,
                    old,
                    update,
                    self.raw,
                    g,
                    (graph._g_action_low, graph._g_action_high),
                    self._fit[0] if self._fit is not None else None,
                )
            )
        if self._fit is not None:
            measurements.update(self._fit_measures(before))
        else:
            measurements["top_percent_mass"] = _top_share(g)
        eps = (self.raw.flatten(0, 1)[:, :3] - prior[:, :3]) / self.std.reshape(-1)[:3]
        measurements.update(self._repeat_counts(eps, update))
        if update == 1:
            self.critic = copy.deepcopy(policy.critic).eval().requires_grad_(False)
        elif update == 2 and self.critic is not None:
            cfg = trainer.algorithm.cfg
            measurements.update(
                _second_window(graph, self.critic, cfg.gamma, cfg.gae_lambda)
            )
            self.critic = None
        for dst, src in zip(
            self.actor.parameters(), policy.actor.parameters(), strict=True
        ):
            dst.copy_(src)
        self.std.copy_(policy.action_std)
        readings = torch.stack([v.float() for v in measurements.values()]).tolist()
        values = dict(metrics, **dict(zip(measurements, readings, strict=True)))
        values.update(
            update=update,
            rows=len(raw),
            actor_lr=float(trainer.algorithm.optimizer.param_groups[0]["lr"]),
            critic_lr=float(trainer.algorithm.critic_optimizer.param_groups[0]["lr"]),
        )
        clean = {key: v if math.isfinite(v) else None for key, v in values.items()}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(clean, allow_nan=False) + "\n")
