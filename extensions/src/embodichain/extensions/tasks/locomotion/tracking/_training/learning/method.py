# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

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


def build_model(env: Any, flow: dict, amp: bool) -> KinematicWorldModel:
    """Keep the kinematic baseline and compact dynamics on the same state layout."""
    model_type, config_type = KinematicWorldModel, KinematicWorldModelCfg
    options = {}
    if flow.get("mimic"):
        from embodichain.extensions.models.dynamics.rwm._structured import (
            StructuredCfg,
            StructuredModel,
        )

        model_type, config_type = StructuredModel, StructuredCfg
        options.update(
            hidden_norm=flow["mimic"]["hidden_norm"], substeps=env.solver_steps
        )
    options["step_dt"] = env.step_dt
    return model_type(
        env.urdf,
        config_type(
            **options,
            joint_names=env.names,
            resting_position=tuple(env.rest.tolist()),
            action_dim=env.task.dof,
            context_dim=env.context_dim,
            hidden_dims=tuple(flow["wm_hidden"]),
            amp_bfloat16=amp,
        ),
    ).to(env.device)


class TrackingMethod:
    """Own the optimizer, symmetry and sampling choices outside the training loop."""

    def __init__(self, config: dict) -> None:
        self.workflow = config
        self.policy_first = config.get("policy_first", False)
        self.zero_critic_output = config.get("zero_critic_output", False)
        self.group_by_policy_update = config.get("group_by_policy_update", False)

    def bind(
        self,
        env: Any,
        actor: torch.nn.Module,
        algorithm: Any,
        learner: SupervisedLearner,
        replay: TransitionReplay,
        *,
        consecutive_frames: bool,
    ) -> None:
        """Bind optimizers and sampling once both seeded networks exist."""
        config = self.workflow
        self.replay = replay
        self.consecutive_frames = consecutive_frames
        device = env.device
        mimic = config.get("mimic")
        self.hard = (
            round(config["wm_batch"] * mimic.get("hard_fraction", 0.0)) if mimic else 0
        )
        self.flip = round(config["wm_batch"] * mimic["mirror_fraction"]) if mimic else 0
        self.ema = None
        self.tied = None
        self._windows = self.priority = None
        if mimic:
            from .optimizers import HiddenMuon
            from .symmetry import Mirror

            self.mirror = Mirror(env.profile.reflection(), device)
            learner.optimizer = HiddenMuon([learner.model.net], learner.optimizer)
            algorithm.optimizer = HiddenMuon(
                [actor.encoder, actor.decoder], algorithm.optimizer
            )
            if self.hard:
                from .sampling import tilted_frames

                self.priority = tilted_frames(env.motion)
            if mimic["tie_actor"]:
                from .symmetry import TiedActor

                self.tied = TiedActor(actor, self.mirror, env.task)
                algorithm.optimizer.register_step_pre_hook(
                    lambda *_: self.tied.project(gradients=True)
                )
                algorithm.optimizer.register_step_post_hook(
                    lambda *_: self.tied.project()
                )
            self.ema = torch.optim.swa_utils.AveragedModel(
                actor,
                use_buffers=True,
                multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(mimic["ema"]),
            )
        # Reuse only fixed-shape indexing and optimizer launches. Keep the native
        # model loss, rollout, actor gradients and critic reduction order.
        if (
            mimic is not None
            and device.type == "cuda"
            and config.get("mimic_cuda_graph", False)
        ):
            from .sampling import WindowGraph
            from .optimizers import install

            self._windows = WindowGraph(
                replay,
                config["wm_batch"],
                config["wm_horizon"],
                mirror=self.mirror,
                priority=self.priority,
                hard=self.hard,
                flip=self.flip,
                consecutive_frames=self.consecutive_frames,
            )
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
            consecutive_frames=self.consecutive_frames,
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
        """Decay by policy update for compact methods and by collection for the baseline."""
        cfg = self.workflow
        frac = cfg["lr_final_fraction"]
        mimic = cfg.get("mimic")
        index = schedule.policy_updates if mimic else schedule.iterations
        ratio = min(1.0, index / cfg["lr_decay_steps"])
        scale = frac + (1 - frac) * 0.5 * (1 + math.cos(math.pi * ratio))
        for optimizer, rates in groups:
            multiplier = scale
            if mimic and optimizer is actor_optimizer:
                progress = (index - mimic["actor_decay_start"]) / mimic[
                    "actor_decay_length"
                ]
                multiplier *= 1.0 - (1.0 - mimic["actor_final_fraction"]) * min(
                    max(progress, 0.0), 1.0
                )
            for group, lr in zip(optimizer.param_groups, rates, strict=True):
                group["lr"] = lr * multiplier
