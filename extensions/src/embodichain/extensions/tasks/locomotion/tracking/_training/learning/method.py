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
        self.workflow = config
        self.cfg = config["method"]

    def bind(
        self,
        env: Any,
        actor: torch.nn.Module,
        algorithm: Any,
        learner: SupervisedLearner,
        replay: TransitionReplay,
    ) -> None:
        """Bind optimizers and sampling once both seeded networks exist."""
        config = self.workflow
        self.replay = replay
        device = env.device
        cfg = self.cfg
        batch = config["wm_batch"]
        sampling = cfg["sampling"]
        self.hard = round(batch * sampling.get("priority_fraction", 0.0))
        self.flip = round(batch * cfg["augmentation"]["mirror_fraction"])
        self.priority = None
        if self.hard:
            from .sampling import tilted_frames

            self.priority = tilted_frames(
                env.motion, sampling["lookahead"], sampling["tilt_threshold"]
            )

        self.reflection = self.mirror = self.tied = None
        tie = cfg["symmetry"]["tie_actor"]
        if cfg["augmentation"]["mirror_fraction"] or tie:
            from .symmetry import Mirror

            self.reflection = env.profile.reflection()
            self.mirror = Mirror(self.reflection, device)

        from .optimizers import HiddenMuon, bind_parameters, install

        muon = cfg["muon"]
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

        if tie:
            from .symmetry import TiedActor

            self.tied = TiedActor(actor, self.mirror, env.task)
            algorithm.optimizer.register_step_pre_hook(
                lambda *_: self.tied.project(gradients=True)
            )
            algorithm.optimizer.register_step_post_hook(lambda *_: self.tied.project())

        self.ema = None
        ema = cfg["ema"]
        if ema["enabled"]:
            self.ema = torch.optim.swa_utils.AveragedModel(
                actor,
                use_buffers=ema["use_buffers"],
                multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema["decay"]),
            )

        self._windows = None
        execution = config["execution"]
        if device.type == "cuda" and execution["replay_cuda_graph"]:
            from .sampling import WindowGraph

            self._windows = WindowGraph(
                replay,
                batch,
                config["wm_horizon"],
                mirror=self.mirror,
                priority=self.priority,
                hard=self.hard,
                flip=self.flip,
            )
        if device.type == "cuda" and execution["optimizer_cuda_graph"]:
            install(learner.optimizer)
            install(algorithm.optimizer)

    def windows(self, batch: int, horizon: int) -> dict[str, torch.Tensor]:
        """Select intact rows before updating measured-data statistics."""
        if self._windows is not None:
            return self._windows(batch, horizon)
        windows = self.replay.sample_complete_windows(
            batch,
            horizon,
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
