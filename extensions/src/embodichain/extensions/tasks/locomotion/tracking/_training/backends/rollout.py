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

"""Differentiable packed transitions and graph capture for context-free worlds."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from torch import Tensor

from embodichain.compute.kinematics import LinkKinematics
from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    TransitionReplay,
)
from embodichain.extensions.models.dynamics.rwm.robot_state import (
    unpack_robot_state,
)
from ..._packed import PackedTrackingEnv
from embodichain.learning.rl.env import DifferentiableRolloutSpec, DifferentiationSpec

__all__: list[str] = []


class _Imagined:
    """Use the measured observation layout without privileged context channels."""

    def __init__(
        self,
        env: PackedTrackingEnv,
        model: KinematicWorldModel,
        replay: TransitionReplay,
        horizon: int,
    ) -> None:
        self.graph_enabled = False
        self._index = 0
        self._graphs = None
        self._reference_links: tuple[Tensor, ...] | None = None
        self.env, self.model, self.replay, self.horizon = env, model, replay, horizon
        self.num_envs, self.device = env.num_envs, env.device
        self.single_action_space = env.single_action_space
        self.single_observation_space = env.single_observation_space
        self.differentiation_spec = DifferentiationSpec(
            "ndm", "fixed_horizon", env.step_dt, signals=frozenset({"continuation"})
        )

    def prepare_differentiable_rollout(self, index: int) -> DifferentiableRolloutSpec:
        return DifferentiableRolloutSpec(self.horizon)

    @torch.no_grad()
    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple:
        e = self.env
        for _ in range(4):
            data = self.replay.sample_starts(
                3 * self.num_envs,
                e.task.cfg.history_steps,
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
        self.features = e.task.features(state, e.task.links(state))
        self.obs = e.observe(state, self.frame, self.history, features=self.features)
        return self.obs, {}

    @torch.no_grad()
    def _cache_reference_links(self) -> None:
        """Reuse immutable reference kinematics across captured transitions."""
        motion = self.env.motion
        n, batch = motion.num_frames, self.num_envs
        # Bound storage and initialization work relative to the rollout size.
        # For large libraries or tiny batches, compute links in the step graph.
        if n > 8 * batch * self.horizon:
            return
        # Match the transition batch shape, including the last partial block.
        # Changing the batch axes can change FP32 rotation rounding.
        offsets = torch.arange(batch, device=self.device)
        for start in range(0, n, batch):
            frame = (offsets + start).clamp_max(n - 1)
            links = self.env.task.links(motion.frame(frame))
            values = (
                links.position,
                links.rotation,
                links.linear_velocity,
                links.angular_velocity,
            )
            if self._reference_links is None:
                self._reference_links = tuple(
                    x.new_empty((n, *x.shape[1:])) for x in values
                )
            for dest, src in zip(self._reference_links, values, strict=True):
                dest[start : start + batch].copy_(src[: n - start])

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
        reference = None
        if self._reference_links is not None:
            reference = LinkKinematics(
                *(x.index_select(0, frame) for x in self._reference_links)
            )
        reward, _ = e.task.reward(state, target, action, previous, links, reference)
        fail, continuation = e.task.termination(state, target)
        obs = e.task.observation(state, action, bias)
        if e.options.observation_noise:
            obs = obs + noise
        history = torch.cat((history[:, 1:], obs[:, None]), 1)
        # Keep the last reward but suppress the value beyond clip end or failure.
        continuation = continuation * (~fail & (frame < e.hi[frame])).float()
        features = e.task.features(state, links)
        future = e.motion.future(frame, e.task.future_offsets)
        goal, critic_goal = e.task.goals(state, target, future)
        actor = torch.cat((history.flatten(1), goal), -1)
        critic = torch.cat((features, critic_goal), -1)
        return new, features, history, actor, critic, reward, continuation

    def _make_graphs(self, args: tuple[Tensor, ...]) -> tuple:
        self._cache_reference_links()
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

    def step(self, action: Tensor) -> tuple:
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
        fn = self._transition
        if self.graph_enabled:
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

    def detach_state(self) -> TensorDict:
        self.state, self.history, self.prev, self.features, self.obs = (
            x.detach()
            for x in (self.state, self.history, self.prev, self.features, self.obs)
        )
        return self.obs

    def close(self) -> None:
        """The surrounding physical environment owns the scene."""
