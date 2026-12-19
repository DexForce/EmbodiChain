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

"""Measured H1 transitions, online world model fitting and imagined policy updates."""

from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDict
from torch import Tensor

from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
    TransitionReplay,
)
from embodichain.extensions.models.dynamics.rwm.robot_state import (
    pack_robot_state,
    unpack_robot_state,
)
from embodichain.extensions.tasks.locomotion.tracking.h1_motion import (
    DexForceH1MotionEnv,
    _state,
)
from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainerCfg
from embodichain.learning.rl.env import DifferentiableRolloutSpec, DifferentiationSpec
from .world import OnlineWorld

__all__: list[str] = []


class _Imagined:
    """Use the physical H1 observation layout, without privileged G1 context channels."""

    def __init__(
        self,
        env: DexForceH1MotionEnv,
        model: KinematicWorldModel,
        replay: TransitionReplay,
        horizon: int,
    ) -> None:
        self.env, self.model, self.replay, self.horizon = env, model, replay, horizon
        self.num_envs, self.device = env.num_envs, env.device
        self.single_action_space = env.single_action_space
        self.single_observation_space = env.single_observation_space
        self.differentiation_spec = DifferentiationSpec(
            "ndm", "fixed_horizon", env.step_dt, signals=frozenset({"continuation"})
        )

    def prepare_differentiable_rollout(self, index: int) -> DifferentiableRolloutSpec:
        return DifferentiableRolloutSpec(self.horizon)

    def _observe(
        self, state: dict, links: Any, reference: dict | None = None
    ) -> TensorDict:
        self.features = self.env.task.features(state, links)
        self.obs = self.env.observe(
            state, self.frame, self.history, features=self.features, reference=reference
        )
        return self.obs

    @torch.no_grad()
    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple:
        e = self.env
        for _ in range(4):
            data = self.replay.sample_starts(
                3 * self.num_envs,
                10,
                fields=("state", "previous_action", "frame", "bias"),
            )
            start = data["start"]
            f = start["frame"]
            indices = torch.where(
                (f + self.horizon <= e.hi[f]) & data["history_complete"]
            )[0][: self.num_envs]
            if len(indices) == self.num_envs:
                break
        else:
            raise RuntimeError(
                "Not enough complete motion histories with a full prediction horizon"
            )
        self.frame = f[indices]
        self.state = start["state"][indices]
        self.prev = start["previous_action"][indices]
        self.bias = start["bias"][indices]
        history = data["history"]
        self.history = e.task.observation(
            unpack_robot_state(history["state"][indices]),
            history["previous_action"][indices],
            self.bias[:, None],
        )
        if e.options.observation_noise:
            self.history += (2 * torch.rand_like(self.history) - 1) * e.task.noise_scale
        state = unpack_robot_state(self.state)
        return self._observe(state, e.task.links(state)), {}

    def step(self, action: Tensor) -> tuple:
        e = self.env
        control = (e.targets(self.frame) - e.rest) / e.scale + action.clamp(-16, 16)
        self.state = self.model(self.state, control, features=self.features)
        self.frame = self.frame + 1
        s = unpack_robot_state(self.state)
        target = e.motion.frame(self.frame)
        links = e.task.links(s)
        reward, _ = e.task.reward(s, target, action, self.prev, links)
        fail, continuation = e.task.termination(s, target)
        self.prev = action
        obs = e.task.observation(s, action, self.bias)
        if e.options.observation_noise:
            obs = obs + (2 * torch.rand_like(obs) - 1) * e.task.noise_scale
        self.history = torch.cat((self.history[:, 1:], obs[:, None]), 1)
        # Fixed-horizon rows never auto-reset. Preserve the last reward but
        # suppress APG's terminal value when the clip has no successor.
        continuation = continuation * (~fail & (self.frame < e.hi[self.frame])).float()
        done = torch.zeros_like(fail)
        return (
            self._observe(s, links, target),
            reward,
            done,
            done,
            dict(continuation=continuation),
        )

    def detach_state(self) -> TensorDict:
        self.state, self.history, self.prev, self.features, self.obs = (
            x.detach()
            for x in (self.state, self.history, self.prev, self.features, self.obs)
        )
        return self.obs

    def close(self) -> None:
        """The surrounding physical environment owns the scene."""


class WorldTraining(OnlineWorld):
    """Fit an autoregressive RWM and optimize the actor through frozen predictions."""

    def __init__(
        self, e: DexForceH1MotionEnv, net: Any, algorithm: Any, cfg: dict, seed: int
    ) -> None:
        self.env, self.net, self.cfg = e, net, cfg
        action_dim = e.single_action_space.shape[0]
        self.model = KinematicWorldModel(
            e.urdf,
            KinematicWorldModelCfg(
                joint_names=e.names,
                resting_position=tuple(e.rest.tolist()),
                action_dim=action_dim,
                context_dim=0,
                hidden_dims=tuple(cfg["wm_hidden"]),
                step_dt=e.step_dt,
                amp_bfloat16=net.actor.cfg.amp_bfloat16,
            ),
        ).to(e.device)
        self.setup_world(
            cfg,
            seed=seed,
            context_dim=0,
            extras={
                "frame": (None, torch.int64),
                "bias": (action_dim, torch.float32),
                "previous_action": (action_dim, torch.float32),
            },
        )
        imagined = _Imagined(e, self.model, self.replay, cfg["horizon"])
        self.bind_imagination(
            DifferentiableTrainerCfg(
                rollout_mode="complete",
                segment_length=cfg["horizon"],
                deterministic_actions=True,
                action_adjoint_max_norm=cfg["action_adjoint_max_norm"],
            ),
            imagined,
            net,
            algorithm,
        )

    @torch.no_grad()
    def collect(self) -> int:
        """Record the measured successor, never the next episode's reset pose."""
        e = self.env
        x, f, a0, bias = e.x, e.frame, e.prev, e.bias
        obs = e.obs["policy"]
        self.net.update_actor_normalization(obs)
        action = self.net.actor(obs)
        noise = torch.randn_like(action) * self.cfg["action_noise"]
        noise[: round(e.num_envs * self.cfg["deterministic_fraction"])] = 0
        action = action + noise
        control = (e.targets(f) - e.rest) / e.scale + action.clamp(-16, 16)
        _, r, term, timeout, info = e.step(action)
        self.replay.append(
            pack_robot_state(_state(x)),
            control,
            pack_robot_state(_state(info["successor"])),
            terminated=term,
            truncated=timeout,
            extras=dict(frame=f, previous_action=a0, bias=bias),
        )
        self.reward = r.mean()
        return e.num_envs

    def update(self, index: int) -> dict:
        """Advance through the next policy boundary."""
        if self.schedule.policy_updates + 1 != index:
            raise ValueError("RWM schedule and policy update counters differ")
        result = self.advance(policy_boundary=True)
        return dict(
            **result,
            mean_reward=float(self.reward),
            physical_steps=self.schedule.physical_transitions,
            imagined_steps=self.trainer.global_step,
            wm_updates=self.schedule.model_updates,
        )

    def state_dict(self) -> dict:
        return dict(
            learner=self.learner.state_dict(),
            replay=self.replay.state_dict(),
            schedule=self.schedule.state_dict(),
        )

    def load_state_dict(self, state: dict) -> None:
        self.learner.load_state_dict(state["learner"])
        self.replay.load_state_dict(state["replay"])
        self.schedule.load_state_dict(state["schedule"])
