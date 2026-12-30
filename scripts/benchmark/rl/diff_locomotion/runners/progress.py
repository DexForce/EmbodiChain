# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Evaluation, timing, stopping and checkpoint selection shared by DexSim runners."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from torch import nn

from ..config import uses_local_update
from ..envs.runtime import is_cuda_oom
from ..evaluation.metrics import evaluate_velocity_policy
from ..evaluation.scoring import confirmed_index, summarize_learning_curve
from .checkpoints import save_portable_checkpoint

if TYPE_CHECKING:
    from ..envs.env import IsaacVelocityDiffEnv

__all__ = ["RunRecorder"]


class RunRecorder:
    """Own the observations for one training run and its separate evaluation environment.

    Args:
        args: Resolved options for this run.
        controls: Named experiment settings shared with this run.
        folder: Exclusive output directory.
        start: Monotonic start time including environment construction.
    """

    def __init__(
        self,
        args: argparse.Namespace,
        controls: dict[str, Any],
        folder: Path,
        start: float,
    ) -> None:
        self.args = args
        self.controls = controls
        self.folder = folder
        self.start = start
        self.setup = 0.0
        self.eval_seconds = 0.0
        self.records: list[dict[str, Any]] = []
        self.best = (-1.0, float("-inf"))
        self.stop_reason = "budget_reached"
        self.skipped_updates = 0
        self.critic_skipped_updates = 0
        self.critic_skipped_minibatches = 0
        self.critic_completed_minibatches = 0
        self.actor_fit_attempts = 0
        self.actor_fit_steps = 0
        self.nan_count = 0

    def bind(self, env: IsaacVelocityDiffEnv, eval_env: IsaacVelocityDiffEnv) -> None:
        """Start the training clock after both environments are ready.

        Args:
            env: Source of policy and joint metadata.
            eval_env: Separate environment for deterministic inference.
        """
        self.env = env
        self.eval_env = eval_env
        self.setup = time.perf_counter() - self.start

    @property
    def stopped(self) -> bool:
        """Check early termination after the latest evaluation.

        Returns:
            True when a stopping rule ended training before the budget.
        """
        return self.stop_reason != "budget_reached"

    def _check_early_stop(self, steps: int) -> None:
        args = self.args
        if args.no_early_stop or not steps:
            return
        # The historical early-stop rule excludes the untrained checkpoint.
        trained = self.records[1:]
        index = confirmed_index(trained, args.early_stop_success_th)
        if index is not None:
            first = trained[index]["env_steps"]
            if 0 < args.early_stop_converged_extra <= steps - first:
                self.stop_reason = "converged_plus_10m"
            return
        count = args.early_stop_nonconv_window
        if 0 < args.early_stop_nonconv_min_steps <= steps and len(trained) >= count:
            recent = trained[-count:]
            stalled = recent[-1]["eval_return"] - recent[0]["eval_return"] < 1.0
            low_survival = all(r["eval_survival_rate"] < 0.10 for r in recent)
            if all(r["eval_success"] < 0.05 for r in recent) and (
                stalled or low_survival
            ):
                self.stop_reason = "early_stop_non_convergent"

    def count_update(self, metrics: dict[str, float], *, skipped: int) -> None:
        """Separate policy skips, critic skips and windows affected by either.

        Args:
            metrics: Values emitted by one differentiable trainer update.
            skipped: Cumulative policy skips recorded by the trainer.
        """
        self.nan_count += skipped - self.skipped_updates
        self.skipped_updates = skipped
        if self.args.method == "cg_nablapo":
            self.actor_fit_attempts += self.args.nabla_steps
            self.actor_fit_steps += int(metrics["actual_fit_steps"])
        self.critic_completed_minibatches += int(metrics.get("critic_updates", 0))
        missed = int(
            metrics.get(
                "critic_skipped_updates", metrics.get("critic_skipped_update", 0)
            )
        )
        if missed:
            self.critic_skipped_updates += 1
            self.critic_skipped_minibatches += missed
            self.nan_count += 1

    def evaluate(
        self,
        policy: nn.Module,
        obs_norm: Any,
        env_steps: int,
        update: int,
        extra: dict[str, Any],
    ) -> None:
        """Evaluate once, append the curve and replace only this run's snapshots.

        Args:
            policy: Current policy.
            obs_norm: Optional external observation normalizer.
            env_steps: Real control steps collected so far.
            update: Completed optimizer windows.
            extra: Per-method diagnostics for this checkpoint.
        """
        args = self.args
        start = time.perf_counter()
        ev = evaluate_velocity_policy(
            self.eval_env,
            policy,
            obs_normalizer=obs_norm,
            num_scenes=args.eval_scenes,
            eval_seed=args.eval_seed,
        )
        self.eval_seconds += time.perf_counter() - start
        wall = time.perf_counter() - self.start
        rec = dict(
            task=args.task,
            method=args.method,
            variant=args.variant,
            seed=args.seed,
            env_steps=int(env_steps),
            wall_sec=round(wall, 3),
            train_wall_sec=round(max(wall - self.eval_seconds - self.setup, 0.0), 3),
            update=int(update),
            **extra,
            **ev,
        )
        self.records.append(rec)
        with (self.folder / "curve.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        names = ["latest"]
        score = (ev["eval_success"], ev["eval_return"])
        if score > self.best:
            self.best = score
            names.append("best")
        for name in names:
            save_portable_checkpoint(
                self.folder / f"{name}.pt",
                task_id=args.task,
                method=args.method,
                seed=args.seed,
                env=self.env,
                policy=policy,
                obs_normalizer=obs_norm,
                env_steps=env_steps,
                wall_sec=rec["wall_sec"],
                eval_metrics=ev,
                variant=args.variant,
            )
        print(
            f"[{args.task}][{args.variant or args.method} s={args.seed} {args.reward_mode}] "
            f"steps={env_steps:9d} t={rec['wall_sec']:7.1f}s "
            f"succ={ev['eval_success']*100:5.1f}% strict={ev['eval_strict_success']*100:5.1f}% "
            f"surv={ev['eval_survival_rate']*100:5.1f}% ret={ev['eval_return']:7.2f} "
            f"raw={ev['eval_isaac_raw_return']:7.2f} slip={ev['eval_foot_slip_mps']:.3f} "
            f"cslip={ev['eval_contact_slip_mps']:.3f} exy={ev['eval_error_vel_xy']:.3f}",
            flush=True,
        )
        self._check_early_stop(env_steps)

    def finish(
        self, elapsed: float, peak_vram_mb: float | None, error: BaseException | None
    ) -> dict[str, Any]:
        """Record the termination reason even if setup or training failed.

        Args:
            elapsed: Time through the final update, excluding teardown.
            peak_vram_mb: Peak allocated tensor memory, when available.
            error: Exception that stopped this run, if any.

        Returns:
            The persisted summary. A failed run cannot be used as a completed trial.
        """
        args = self.args
        status = "completed"
        if error is not None:
            status = "oom" if is_cuda_oom(error) else "crash"
        use_critic = args.method in ("cg_shac", "cg_nablapo")
        regression = args.method == "cg_nablapo"
        train = max(elapsed - self.eval_seconds - self.setup, 1.0e-6)
        summary = summarize_learning_curve(self.records)
        summary.update(
            status=status,
            task=args.task,
            method=args.method,
            variant=args.variant,
            critic_skipped_minibatches=self.critic_skipped_minibatches,
            critic_completed_minibatches=(
                self.critic_completed_minibatches if use_critic else None
            ),
            actor_fit_attempts=self.actor_fit_attempts if regression else None,
            actor_fit_steps=self.actor_fit_steps if regression else None,
            provenance={
                "cg_shac": (
                    "benchmark_shac_extension"
                    if uses_local_update(self.controls)
                    else "embodichain_upstream"
                ),
                "cg_nablapo": "benchmark_nablapo_extension",
                "supermimic": "benchmark_world_model",
            }.get(args.method, "embodichain_upstream"),
            apg_mode=args.apg_mode if args.method == "apg" else None,
            seed=args.seed,
            reward_mode=args.reward_mode,
            run_name=self.folder.name,
            nabla_step_rms=args.nabla_step_rms if regression else None,
            nabla_step_rms_final=args.nabla_step_rms_final if regression else None,
            nabla_anneal_start_frac=(
                args.nabla_anneal_start_frac if regression else None
            ),
            deterministic=args.deterministic,
            enable_physics_dr=args.enable_physics_dr,
            stop_reason=status if error is not None else self.stop_reason,
            num_envs=args.num_envs,
            precision=args.precision,
            horizon=args.ppo_horizon if args.method == "ppo" else args.horizon,
            setup_wall_sec=round(self.setup, 3),
            eval_wall_sec=round(self.eval_seconds, 3),
            train_only_wall_sec=round(train, 3),
            train_only_sps=summary.get("final_env_steps", 0) / train,
            skipped_updates=self.skipped_updates,
            critic_skipped_updates=self.critic_skipped_updates,
            nan_count=self.nan_count,
            oom_count=int(status == "oom"),
            crash=f"{type(error).__name__}: {error}" if error is not None else None,
            peak_vram_mb=peak_vram_mb,
        )
        (self.folder / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
