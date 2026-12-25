# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Build the tracking model, sampling and optimization rules from a resolved recipe."""

from __future__ import annotations

import math
from typing import Any

import torch

from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
    TransitionReplay,
)
from embodichain.learning.dynamics import OnlineModelBasedSchedule
from embodichain.learning.sl import SupervisedLearner
from .ema import build_ema
from .optimizers import HiddenMuon, bind_parameters, install
from .sampling import WindowGraph, tilted_frames
from .symmetry import Mirror, TiedActor

__all__: list[str] = []


def model_error_weights(
    joint_weights: tuple[float, ...], device: torch.device
) -> tuple[float, ...] | None:
    """Normalize joint penalties for position and velocity after the root channels."""
    if not joint_weights:
        return None
    w = torch.tensor(joint_weights, device=device).clamp(0.25, 4)
    w = w / w.mean()
    return tuple(torch.cat((w.new_ones(12), w, w)).cpu().tolist())


def build_model(env: Any, cfg: dict) -> KinematicWorldModel:
    """Keep the kinematic baseline and compact dynamics on the same state layout."""
    model_type, config_type = KinematicWorldModel, KinematicWorldModelCfg
    options = {}
    if cfg["kind"] == "structured":
        from embodichain.extensions.models.dynamics.rwm._structured import (
            StructuredCfg,
            StructuredModel,
        )

        model_type, config_type = StructuredModel, StructuredCfg
        options.update(hidden_norm=cfg["hidden_norm"], substeps=env.solver_steps)
    options["step_dt"] = env.step_dt
    return model_type(
        env.urdf,
        config_type(
            **options,
            joint_names=env.names,
            resting_position=tuple(env.rest.tolist()),
            action_dim=env.task.dof,
            context_dim=env.context_dim,
            hidden_dims=tuple(cfg["hidden_dims"]),
            normalization_epsilon=cfg["normalization_epsilon"],
            amp_bfloat16=cfg["amp_bfloat16"],
        ),
    ).to(env.device)


class TrackingMethod:
    """Own the optimizer, symmetry and sampling choices outside the training loop."""

    def __init__(self, config: dict) -> None:
        self.cfg = config["method"]
        self.execution = config["execution"]
        self.batch = config["wm_batch"]
        self.horizon = config["wm_horizon"]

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
        self.ema = build_ema(actor, self.cfg["ema"])
        self._bind_sampling(env, replay)
        if env.device.type == "cuda" and self.execution["optimizer_cuda_graph"]:
            install(learner.optimizer)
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
        bind_parameters(learner.model, learner.optimizer)
        bind_parameters(actor, algorithm.optimizer)
        bind_parameters(algorithm.policy.critic, algorithm.critic_optimizer)

    def _bind_symmetry(
        self, env: Any, actor: torch.nn.Module, optimizer: torch.optim.Optimizer
    ) -> None:
        self.reflection = self.mirror = self.tied = None
        tie = self.cfg["symmetry"]["tie_actor"]
        if self.cfg["augmentation"]["mirror_fraction"] or tie:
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
        self.hard = round(self.batch * sampling.get("priority_fraction", 0.0))
        self.flip = round(self.batch * self.cfg["augmentation"]["mirror_fraction"])
        self.priority = None
        if self.hard:
            self.priority = tilted_frames(
                env.motion, sampling["lookahead"], sampling["tilt_threshold"]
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
                flip=self.flip,
            )

    @property
    def replay_status(self) -> str:
        """Report graph coverage for the complete-window sampler."""
        return self._windows.graph_status if self._windows is not None else "eager"

    def windows(self) -> dict[str, torch.Tensor]:
        """Select intact rows before augmentation and measured-data statistics."""
        if self._windows is not None:
            return self._windows(self.batch, self.horizon)
        windows = self.replay.sample_complete_windows(
            self.batch,
            self.horizon,
            preferred_frames=self.priority,
            preferred_count=self.hard,
        )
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
        frac = cfg["final_fraction"]
        index = (
            schedule.policy_updates
            if cfg["counter"] == "policy_updates"
            else schedule.iterations
        )
        ratio = min(1.0, index / cfg["decay_steps"])
        scale = frac + (1 - frac) * 0.5 * (1 + math.cos(math.pi * ratio))
        actor = cfg["actor_multiplier"]
        for optimizer, rates in groups:
            multiplier = scale
            if optimizer is actor_optimizer:
                progress = (index - actor["start"]) / actor["length"]
                multiplier *= 1.0 - (1.0 - actor["final_fraction"]) * min(
                    max(progress, 0.0), 1.0
                )
            for group, lr in zip(optimizer.param_groups, rates, strict=True):
                group["lr"] = lr * multiplier
