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
        self.graph_enabled = False
        self._graphs = None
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
        self._index = 0
        return self._observe(state, e.task.links(state)), {}

    def _transition(
        self,
        old: Tensor,
        features: Tensor,
        history: Tensor,
        previous: Tensor,
        action: Tensor,
        bias: Tensor,
        frame: Tensor,
        noise: Tensor,
    ) -> tuple[Tensor, ...]:
        e = self.env
        control = (e.targets(frame) - e.rest) / e.scale + action.clamp(-16, 16)
        new = self.model(old, control, features=features)
        frame = frame + 1
        state = unpack_robot_state(new)
        target = e.motion.frame(frame)
        links = e.task.links(state)
        reward, _ = e.task.reward(state, target, action, previous, links)
        fail, continuation = e.task.termination(state, target)
        obs = e.task.observation(state, action, bias)
        if e.options.observation_noise:
            obs = obs + noise
        history = torch.cat((history[:, 1:], obs[:, None]), 1)
        continuation = continuation * (~fail & (frame < e.hi[frame])).float()
        features = e.task.features(state, links)
        future = e.motion.future(frame, e.task.future_offsets)
        goal, critic_goal = e.task.goals(state, target, future)
        actor = torch.cat((history.flatten(1), goal), -1)
        critic = torch.cat((features, critic_goal), -1)
        return new, features, history, actor, critic, reward, continuation

    def _make_graphs(self, args: tuple[Tensor, ...]) -> tuple:
        # The first transition starts from detached replay data. The following
        # transitions also need derivatives through the preceding state/action.
        samples = tuple(
            tuple(
                x.detach().clone().requires_grad_(k == 4 or (i > 0 and k < 4))
                for k, x in enumerate(args)
            )
            for i in range(self.horizon)
        )
        return torch.cuda.make_graphed_callables(
            (self._transition,) * self.horizon,
            samples,
            num_warmup_iters=1,
            allow_unused_input=True,
        )

    def _graph_step(self, action: Tensor) -> tuple:
        e = self.env
        shape = (self.num_envs, e.task.observation_dim)
        noise = (
            (2 * torch.rand(shape, device=self.device) - 1) * e.task.noise_scale
            if e.options.observation_noise
            else torch.zeros(shape, device=self.device)
        )
        inputs = (
            self.state,
            self.features,
            self.history,
            self.prev,
            action,
            self.bias,
            self.frame,
            noise,
        )
        if self._graphs is None:
            self._graphs = self._make_graphs(inputs)
        fn = self._graphs[self._index]
        self.state, self.features, self.history, actor, critic, reward, cont = fn(
            *inputs
        )
        self.prev = action
        self.frame = self.frame + 1
        self._index += 1
        self.obs = TensorDict(
            dict(policy=actor, critic=critic),
            batch_size=[self.num_envs],
            device=self.device,
        )
        done = torch.zeros_like(self.frame, dtype=torch.bool)
        return self.obs, reward, done, done, dict(continuation=cont)

    def step(self, action: Tensor) -> tuple:
        if self.graph_enabled:
            return self._graph_step(action)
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
        mimic = cfg.get("mimic")
        model_type, config_type = KinematicWorldModel, KinematicWorldModelCfg
        options = {}
        if mimic:
            from embodichain.extensions.models.dynamics.rwm._structured import (
                StructuredModel,
                StructuredCfg,
            )

            model_type, config_type = StructuredModel, StructuredCfg
            options = dict(hidden_norm=mimic["hidden_norm"], substeps=4)
        self.model = model_type(
            e.urdf,
            config_type(
                **options,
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
        self._configure_mimic(e.names, net, algorithm)
        imagined = _Imagined(e, self.model, self.replay, cfg["horizon"])
        if mimic:
            imagined.num_envs = min(cfg["learning_batch"], e.num_envs)
        imagined.graph_enabled = bool(
            mimic and cfg.get("mimic_cuda_graph") and e.device.type == "cuda"
        )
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
        if self.tied is not None:
            self.tied.normalize(self.net.actor)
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
        state = dict(
            learner=self.learner.state_dict(),
            replay=self.replay.state_dict(),
            schedule=self.schedule.state_dict(),
        )

        if self.ema is not None:
            state["ema"] = self.ema.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])
        self.learner.load_state_dict(state["learner"])
        self.replay.load_state_dict(state["replay"])
        self.schedule.load_state_dict(state["schedule"])
