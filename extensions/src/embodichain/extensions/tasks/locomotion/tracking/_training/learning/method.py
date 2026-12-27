# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Bind tracking samplers, symmetry, averaging and optimizer settings."""

from __future__ import annotations

import math
from typing import Any

import torch

from embodichain.extensions.models.dynamics.rwm import TransitionReplay
from embodichain.learning.dynamics import OnlineModelBasedSchedule
from embodichain.learning.sl import SupervisedLearner
from ..._components import window_counts
from .archive import WindowArchive
from .soap import ActorSOAP
from .ema import build_ema
from .optimizers import HiddenMuon, bind_parameters, install
from .sampling import WindowGraph, tilted_frames
from .symmetry import Mirror, TiedActor

__all__: list[str] = []


def learning_rate_scales(
    cfg: dict, *, collections: int, policy_updates: int
) -> tuple[float, float]:
    """Return the base and actor scales at the requested schedule boundary."""
    index = policy_updates if cfg["counter"] == "policy_updates" else collections
    frac = cfg["final_fraction"]
    ratio = min(1.0, index / cfg["decay_steps"])
    scale = frac + (1 - frac) * 0.5 * (1 + math.cos(math.pi * ratio))
    actor = cfg["actor_multiplier"]
    progress = (index - actor["start"]) / actor["length"]
    return scale, scale * (
        1.0 - (1.0 - actor["final_fraction"]) * min(max(progress, 0.0), 1.0)
    )


class TrackingMethod:
    """Own the optimizer, symmetry and sampling choices outside the training loop."""

    def __init__(self, config: dict) -> None:
        self.cfg = config["method"]
        self.execution = config["execution"]
        self.batch = config["wm_batch"]
        self.horizon = config["wm_horizon"]
        self.hard, self.flip = window_counts(self.cfg, self.batch)

    def bind(
        self,
        env: Any,
        actor: torch.nn.Module,
        algorithm: Any,
        learner: SupervisedLearner,
        replay: TransitionReplay,
    ) -> None:
        """Install projection on the final optimizer before averaging its actor."""
        self._bind_optimizers(actor, algorithm, learner)
        self.algorithm = algorithm
        self.boost = 1.0
        self._bind_symmetry(env, actor, algorithm.optimizer)
        self.ema = build_ema(actor, self.cfg["ema"])
        self._bind_sampling(env, replay)
        if env.device.type == "cuda" and self.execution["optimizer_cuda_graph"]:
            install(learner.optimizer)
            if not self.cfg["soap"]["enabled"]:
                install(algorithm.optimizer)

    def _bind_optimizers(
        self, actor: torch.nn.Module, algorithm: Any, learner: SupervisedLearner
    ) -> None:
        muon = self.cfg["muon"]
        if muon["world_model"]:
            learner.optimizer = HiddenMuon([learner.model.net], learner.optimizer)
        networks = [
            getattr(actor, name)
            for name in ("encoder", "decoder")
            if muon["actor_" + name]
        ]
        if networks:
            algorithm.optimizer = HiddenMuon(networks, algorithm.optimizer)
        soap = self.cfg["soap"]
        if soap["enabled"]:
            algorithm.optimizer = ActorSOAP(
                actor,
                algorithm.optimizer,
                precondition_every=soap["precondition_every"],
                encoder_lr_multiplier=soap["encoder_lr_multiplier"],
            )
        bind_parameters(learner.model, learner.optimizer)
        bind_parameters(actor, algorithm.optimizer)
        bind_parameters(algorithm.policy.critic, algorithm.critic_optimizer)

    def _bind_symmetry(
        self, env: Any, actor: torch.nn.Module, optimizer: torch.optim.Optimizer
    ) -> None:
        self.reflection = self.mirror = self.tied = None
        tie = self.cfg["symmetry"]["tie_actor"]
        if self.flip or tie or self.cfg["symmetry"]["average_actor"]:
            self.reflection = env.profile.reflection()
            self.mirror = Mirror(self.reflection, env.device)
        if tie:
            self.tied = TiedActor(actor, self.mirror, env.task)
            optimizer.register_step_pre_hook(
                lambda *_: self.tied.project(gradients=True)
            )
            optimizer.register_step_post_hook(lambda *_: self.tied.project())

    def _bind_sampling(self, env: Any, replay: TransitionReplay) -> None:
        self.replay = replay
        sampling = self.cfg["sampling"]
        self.priority = None
        if self.hard:
            self.priority = tilted_frames(
                env.motion, sampling["lookahead"], sampling["tilt_threshold"]
            )
        archive = self.cfg["archive"]
        self.archive = (
            WindowArchive(replay, self.batch, self.horizon, **archive)
            if archive["share"]
            else None
        )
        self._windows = None
        if env.device.type == "cuda" and self.execution["replay_cuda_graph"]:
            self._windows = WindowGraph(
                replay,
                self.batch,
                self.horizon,
                mirror=self.mirror,
                priority=self.priority,
                hard=self.hard,
                flip=self.flip if self.archive is None else 0,
            )

    @property
    def replay_status(self) -> str:
        """Report graph coverage for the complete-window sampler."""
        return self._windows.graph_status if self._windows is not None else "eager"

    def windows(self) -> dict[str, torch.Tensor]:
        """Select intact rows before augmentation and measured-data statistics."""
        if self._windows is not None:
            windows = self._windows()
            if self.archive is None:
                return windows
        else:
            windows = self.replay.sample_complete_windows(
                self.batch,
                self.horizon,
                preferred_frames=self.priority,
                preferred_count=self.hard,
            )
        if self.archive is not None:
            self.archive.mix(windows)
        if self.flip:
            self.mirror.augment(windows, self.flip)
        return windows

    def update_rates(
        self,
        schedule: OnlineModelBasedSchedule,
        groups: list[tuple[torch.optim.Optimizer, list[float]]],
        actor_optimizer: torch.optim.Optimizer,
    ) -> None:
        """Use one explicit time base for the cosine and optional actor multiplier."""
        cfg = self.cfg["lr_schedule"]
        for phase in cfg["phases"]:
            if schedule.policy_updates >= phase["start"]:
                cfg = {**cfg, **phase}
                if "critic_epochs" in phase:
                    self.algorithm.cfg.critic_epochs = phase["critic_epochs"]
        base, actor = learning_rate_scales(
            cfg,
            collections=schedule.iterations,
            policy_updates=schedule.policy_updates,
        )
        for optimizer, rates in groups:
            multiplier = actor if optimizer is actor_optimizer else base
            for group, lr in zip(optimizer.param_groups, rates, strict=True):
                group["lr"] = lr * multiplier * self.boost
