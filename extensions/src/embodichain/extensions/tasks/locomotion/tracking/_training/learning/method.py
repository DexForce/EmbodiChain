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
from .archive import WindowArchive
from .soap import ActorSOAP
from .sampling import WindowGraph, tilted_frames
from .symmetry import Mirror, TiedActor, TiedCritic, TiedWorldModel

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
    if actor.get("cosine"):
        progress = 0.5 * (1 - math.cos(math.pi * min(max(progress, 0.0), 1.0)))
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
        self._bind_symmetry(env, actor, algorithm)
        self.tied_world = None
        if self.cfg["symmetry"]["tie_world_model"]:
            self.tied_world = TiedWorldModel(learner.model, self.mirror, env.task)
            self.tied_world.bind(learner.optimizer)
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
            if self.cfg["muon"]["critic"]:
                enable_muon_graph(algorithm.critic_optimizer)

    def _bind_optimizers(
        self, actor: torch.nn.Module, algorithm: Any, learner: SupervisedLearner
    ) -> None:
        muon = self.cfg["muon"]
        if muon["world_model"]:
            learner.optimizer = HiddenMuon(
                [learner.model.net],
                learner.optimizer,
                normuon=muon["normuon"],
                momentum=muon["world_momentum"],
            )
        networks = [
            getattr(actor, name)
            for name in ("encoder", "decoder")
            if muon["actor_" + name]
        ]
        if networks:
            algorithm.optimizer = HiddenMuon(
                networks,
                algorithm.optimizer,
                normuon=muon["normuon"],
                precondition=muon["precondition"],
                momentum=muon["actor_momentum"],
                matrix_weight_decay=muon["actor_matrix_decay"],
            )
        soap = self.cfg["soap"]
        if soap["enabled"]:
            algorithm.optimizer = ActorSOAP(
                actor,
                algorithm.optimizer,
                precondition_every=soap["precondition_every"],
                encoder_lr_multiplier=soap["encoder_lr_multiplier"],
                use_cuda_graph=self.execution["optimizer_cuda_graph"],
            )
        bind_parameters(learner.model, learner.optimizer)
        bind_parameters(actor, algorithm.optimizer)
        self.optimizers = {
            "world_model": learner.optimizer,
            "actor": algorithm.optimizer,
        }
        critic = getattr(algorithm, "critic_optimizer", None)
        if critic is not None:
            if muon["critic"]:
                critic = algorithm.critic_optimizer = HiddenMuon(
                    [algorithm.policy.critic],
                    critic,
                    normuon=muon["normuon"],
                    include_input=False,
                )
            bind_parameters(algorithm.policy.critic, critic)
            self.optimizers["critic"] = critic
        if any("critic_epochs" in phase for phase in self.cfg["lr_schedule"]["phases"]):
            if critic is None or not hasattr(algorithm.cfg, "critic_epochs"):
                raise ValueError(
                    "A critic epoch schedule requires a configurable critic"
                )
            self._critic_cfg = algorithm.cfg
        self._initial_rates = {
            name: tuple(group["lr"] for group in opt.param_groups)
            for name, opt in self.optimizers.items()
        }

    def _bind_symmetry(self, env: Any, actor: torch.nn.Module, algorithm: Any) -> None:
        self.reflection = self.mirror = self.tied = None
        tie = self.cfg["symmetry"]["tie_actor"]
        if self.flip or any(self.cfg["symmetry"].values()):
            self.reflection = env.profile.reflection()
            self.mirror = Mirror(self.reflection, env.device)
        if tie:
            self.tied = TiedActor(actor, self.mirror, env.task)
            self.tied.bind(algorithm.optimizer)
            if self.cfg["muon"]["precondition"]:
                algorithm.optimizer.tie_inputs(self.tied.layers)
        if self.cfg["symmetry"]["tie_critic"]:
            critic = TiedCritic(algorithm.policy, self.mirror, env.task)
            critic.bind(algorithm.critic_optimizer)
            algorithm.sync_critic_target()
            algorithm.policy.critic_normalization_hook = critic.normalize

    def _bind_sampling(self, env: Any, replay: TransitionReplay) -> None:
        sampling = self.cfg["sampling"]
        priority = None
        if self.hard:
            priority = tilted_frames(
                env.motion, sampling["lookahead"], sampling["tilt_threshold"]
            )
        archive = self.cfg["archive"]
        self.archive = (
            WindowArchive(replay, self.batch, self.horizon, **archive)
            if archive["share"]
            else None
        )
        self._windows = WindowGraph(
            replay,
            self.batch,
            self.horizon,
            mirror=self.mirror if self.archive is None else None,
            priority=priority,
            hard=self.hard,
            flip=self.flip if self.archive is None else 0,
            capture=self.execution["replay_cuda_graph"],
            reserve=self.archive is not None,
        )

    @property
    def replay_status(self) -> str:
        """Report graph coverage for the complete-window sampler."""
        return self._windows.graph_status

    def windows(self) -> dict[str, torch.Tensor]:
        """Select intact rows before augmentation and measured-data statistics."""
        windows = self._windows()
        if self.archive is not None:
            # Graph outputs are reused on replay. Do not remove the captured
            # lookup from the original mapping or mutate the lookup itself.
            windows = windows.copy()
            self.archive.mix(windows, available=windows.pop("uniform_rows", None))
            if self.flip:
                self.mirror.augment(windows, self.flip)
        return windows

    def update_rates(
        self, schedule: OnlineModelBasedSchedule, *, boost: float = 1.0
    ) -> None:
        """Use one explicit time base for the cosine and optional actor multiplier."""
        cfg = self.cfg["lr_schedule"]
        for phase in cfg["phases"]:
            if schedule.policy_updates < phase["start"]:
                break
            cfg = {**cfg, **phase}
            if "critic_epochs" in phase:
                self._critic_cfg.critic_epochs = phase["critic_epochs"]
        base, actor = learning_rate_scales(
            cfg,
            collections=schedule.iterations,
            policy_updates=schedule.policy_updates,
        )
        for name, optimizer in self.optimizers.items():
            rates = self._initial_rates[name]
            multiplier = actor if name == "actor" else base
            for group, lr in zip(optimizer.param_groups, rates, strict=True):
                group["lr"] = lr * multiplier * boost
