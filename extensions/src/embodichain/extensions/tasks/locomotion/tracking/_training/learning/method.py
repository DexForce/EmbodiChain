# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Bind tracking samplers, symmetry, averaging and optimizer settings."""

from __future__ import annotations

import math
from typing import Any

import torch

from embodichain.extensions.models.dynamics.rwm import TransitionReplay
from embodichain.learning.dynamics import OnlineModelBasedSchedule
from embodichain.learning.optim import (
    HiddenMuon,
    bind_parameters,
    enable_muon_graph,
    build_ema,
)
from embodichain.learning.sl import SupervisedLearner

from ..._components import window_counts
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
        self._bind_symmetry(env, actor, algorithm.optimizer)
        ema = self.cfg["ema"]
        self.ema = (
            build_ema(actor, decay=ema["decay"], use_buffers=ema["use_buffers"])
            if ema["enabled"]
            else None
        )
        self._bind_sampling(env, replay)
        if env.device.type == "cuda" and self.execution["optimizer_cuda_graph"]:
            enable_muon_graph(learner.optimizer)
            enable_muon_graph(algorithm.optimizer)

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
            if hasattr(algorithm, "_configured_group_lrs"):
                algorithm._configured_group_lrs = tuple(
                    float(group["lr"]) for group in algorithm.optimizer.param_groups
                )
        bind_parameters(learner.model, learner.optimizer)
        bind_parameters(actor, algorithm.optimizer)
        self.optimizers = {
            "world_model": learner.optimizer,
            "actor": algorithm.optimizer,
        }
        critic = getattr(algorithm, "critic_optimizer", None)
        if critic is not None:
            bind_parameters(algorithm.policy.critic, critic)
            self.optimizers["critic"] = critic
        self._initial_rates = {
            name: tuple(group["lr"] for group in opt.param_groups)
            for name, opt in self.optimizers.items()
        }

    def _bind_symmetry(
        self, env: Any, actor: torch.nn.Module, optimizer: torch.optim.Optimizer
    ) -> None:
        self.reflection = self.mirror = self.tied = None
        tie = self.cfg["symmetry"]["tie_actor"]
        if self.flip or tie:
            self.reflection = env.profile.reflection()
            self.mirror = Mirror(self.reflection, env.device)
        if tie:
            self.tied = TiedActor(actor, self.mirror, env.task)
            optimizer.register_step_pre_hook(
                lambda *_: self.tied.project(gradients=True)
            )
            optimizer.register_step_post_hook(lambda *_: self.tied.project())

    def _bind_sampling(self, env: Any, replay: TransitionReplay) -> None:
        sampling = self.cfg["sampling"]
        priority = None
        if self.hard:
            priority = tilted_frames(
                env.motion, sampling["lookahead"], sampling["tilt_threshold"]
            )
        self._windows = WindowGraph(
            replay,
            self.batch,
            self.horizon,
            mirror=self.mirror,
            priority=priority,
            hard=self.hard,
            flip=self.flip,
            capture=self.execution["replay_cuda_graph"],
        )

    @property
    def replay_status(self) -> str:
        """Report graph coverage for the complete-window sampler."""
        return self._windows.graph_status

    def windows(self) -> dict[str, torch.Tensor]:
        """Select intact rows before augmentation and measured-data statistics."""
        return self._windows()

    def update_rates(self, schedule: OnlineModelBasedSchedule) -> None:
        """Use one explicit time base for the cosine and optional actor multiplier."""
        base, actor = learning_rate_scales(
            self.cfg["lr_schedule"],
            collections=schedule.iterations,
            policy_updates=schedule.policy_updates,
        )
        for name, optimizer in self.optimizers.items():
            rates = self._initial_rates[name]
            multiplier = actor if name == "actor" else base
            for group, lr in zip(optimizer.param_groups, rates, strict=True):
                group["lr"] = lr * multiplier
