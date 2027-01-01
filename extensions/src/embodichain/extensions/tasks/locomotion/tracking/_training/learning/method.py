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
    progress = min(max((index - actor["start"]) / actor["length"], 0.0), 1.0)
    if actor.get("cosine"):
        progress = 0.5 * (1 - math.cos(math.pi * progress))
    return scale, scale * (1.0 - (1.0 - actor["final_fraction"]) * progress)


class TrackingMethod:
    """Own the optimizer, symmetry and sampling choices outside the training loop."""

    def __init__(self, config: dict) -> None:
        self.cfg = config["method"]
        self.execution = config["execution"]
        self.fixed_world = config.get("learning_mode") == "fixed_world_model"
        self.tied_world: TiedWorldModel | None = None
        self.batch = config["wm_batch"]
        self.horizon = config["wm_horizon"]
        self.hard, self.flip = window_counts(self.cfg, self.batch)

    def bind(
        self,
        env: Any,
        algorithm: Any,
        learner: SupervisedLearner,
        replay: TransitionReplay,
    ) -> None:
        """Install projection on the final optimizer before averaging its actor."""
        actor, critic = algorithm.policy.optimization_modules()
        self._bind_optimizers(actor, critic, algorithm, learner)
        self._bind_symmetry(env, actor, algorithm, learner)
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
        self,
        actor: torch.nn.Module,
        critic_net: torch.nn.Module,
        algorithm: Any,
        learner: SupervisedLearner,
    ) -> None:
        muon = self.cfg["muon"]
        if muon["world_model"]:
            learner.optimizer = HiddenMuon(
                learner.model.optimization_networks(),
                learner.optimizer,
                normuon=muon["normuon"],
                momentum=muon["world_momentum"],
            )
        networks = actor.optimization_networks(
            encoder=muon["actor_encoder"], decoder=muon["actor_decoder"]
        )
        if networks:
            algorithm.optimizer = HiddenMuon(
                networks,
                algorithm.optimizer,
                normuon=muon["normuon"],
                precondition=muon["precondition"],
                momentum=muon["actor_momentum"],
                matrix_weight_decay=muon["actor_matrix_decay"],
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
                    [critic_net],
                    critic,
                    normuon=muon["normuon"],
                    include_input=False,
                )
            bind_parameters(critic_net, critic)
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

    def _bind_symmetry(
        self,
        env: Any,
        actor: torch.nn.Module,
        algorithm: Any,
        learner: SupervisedLearner,
    ) -> None:
        self.reflection = self.mirror = self.tied = self.tied_world = None
        symmetry = self.cfg["symmetry"]
        if self.flip or any(symmetry.values()):
            self.reflection = env.profile.reflection()
            self.mirror = Mirror(self.reflection, env.device)
        if symmetry["tie_actor"]:
            self.tied = TiedActor(actor, self.mirror, env.task)
            self.tied.bind(algorithm.optimizer)
            if self.cfg["muon"]["precondition"]:
                algorithm.optimizer.tie_inputs(self.tied.layers)
        if symmetry["tie_critic"]:
            critic = TiedCritic(algorithm.policy, self.mirror, env.task)
            critic.bind(algorithm.critic_optimizer)
            algorithm.policy.critic_normalization_hook = critic.normalize
        if symmetry["tie_world_model"]:
            self.tied_world = TiedWorldModel(learner.model, self.mirror, env.task)
            if self.fixed_world:
                learner.model.register_load_state_dict_post_hook(
                    self.tied_world.validate_frozen
                )
            else:
                self.tied_world.bind(learner.optimizer)

    def import_world_model(self, model: torch.nn.Module, weights: dict) -> None:
        """Apply online symmetry once to imported weights, leaving exact resume alone."""
        model.load_state_dict(weights)
        if self.tied_world is not None and not self.fixed_world:
            self.tied_world.project()
            self.tied_world.normalize(model)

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

    def failure_weight(self, updates: int) -> float:
        """Schedule the imagined failure cost independently of the physical curriculum."""
        cost = self.cfg["actor_cost"]
        return cost["failure_weight"] if updates >= cost["failure_start"] else 0.0

    def update_rates(self, schedule: OnlineModelBasedSchedule) -> None:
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
                group["lr"] = lr * multiplier
