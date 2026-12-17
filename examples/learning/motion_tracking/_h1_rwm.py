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

"""Measured H1 transitions, online world model fitting and imagined SHAC updates."""

from __future__ import annotations

from collections import Counter
import math
from typing import Any

import torch
from tensordict import TensorDict
from torch import Tensor

from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
    TransitionReplay,
    RobotWorldModelObjective,
    replay_supervised_batch,
)
from embodichain.extensions.models.dynamics.rwm.model import frozen_world_model
from embodichain.extensions.models.dynamics.rwm.robot_state import (
    pack_robot_state,
    unpack_robot_state,
)
from embodichain.extensions.tasks.locomotion.tracking.h1_motion import (
    DexForceH1MotionEnv,
    _state,
)
from embodichain.learning.dynamics import (
    OnlineModelBasedSchedule,
    OnlineModelBasedScheduleCfg,
)
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.env import DifferentiableRolloutSpec, DifferentiationSpec
from embodichain.learning.sl import SupervisedLearner

if __package__:
    from ._h1_runtime import anchors
else:
    from _h1_runtime import anchors

__all__: list[str] = []


class Recovery:
    """Mix balanced hard starts and recent rollout failures into the base sampler."""

    def __init__(self, e: DexForceH1MotionEnv, phases: list[dict]) -> None:
        self.env = e
        self.phases = phases
        self.step = 0
        self.anchors = anchors(e)
        self.hits = [0] * len(self.anchors)
        self.recent = [[] for _ in e.motion.names]
        self.refresh()

    def refresh(self) -> None:
        """Downweight solved anchors while keeping each motion represented."""
        self.pools = []
        for falls in (True, False):
            self.pools.append(
                self._pool(
                    [
                        (i, f, 0.1 if hits >= 8 else 1.0)
                        for (i, f), hits in zip(self.anchors, self.hits, strict=True)
                        if self.env.motion.names[i].startswith("fall") == falls
                    ]
                )
            )
        self.latest = self._pool(
            [(i, f, 1.0) for i, frames in enumerate(self.recent) for f in frames]
        )

    def _pool(self, entries: list) -> Tensor | None:
        if not entries:
            return None
        count = Counter(i for i, _, _ in entries)
        weights = self.env.rest.new_tensor(
            [weight / count[i] for i, _, weight in entries]
        )
        starts = self.env.motion.starts.tolist()
        points = torch.tensor(
            [starts[i] + f for i, f, _ in entries], device=self.env.device
        )
        rng = torch.Generator(device=self.env.device).manual_seed(33913)
        return points[torch.multinomial(weights, 8192, replacement=True, generator=rng)]

    def feedback(self, report: dict) -> None:
        """Use only failed uncapped physical rollouts and successful anchor checks."""
        if report["cap"] is not None:
            return
        self.hits = report["anchor_passes"]
        for i, row in enumerate(report["clips"]):
            if row["first_failure_frame"] is not None:
                self.recent[i] = (self.recent[i] + [row["first_failure_frame"]])[-8:]
        self.refresh()

    def __call__(self, base: Tensor) -> Tensor:
        phase = next(
            (p for p in self.phases if self.step <= p["through"]), self.phases[-1]
        )
        known, recent, first = [phase[k] for k in ("known", "recent", "first")]
        if known + recent + first == 0:
            return base
        e = self.env
        r = torch.rand((6, len(base)), device=e.device, generator=e.rng)

        def lookback(pool: Tensor | None, draw: Tensor, lead: Tensor) -> Tensor:
            if pool is None:
                return base
            f = pool[(draw * len(pool)).long()]
            return (f - 25 - (lead * 76).long()).maximum(e.lo[f])

        hard = torch.where(
            r[1] < 0.5,
            lookback(self.pools[0], r[2], r[3]),
            lookback(self.pools[1], r[2], r[3]),
        )
        failed = lookback(self.latest, r[4], r[3]) if self.latest is not None else hard
        beginning = e.motion.starts[(r[5] * e.motion.num_clips).long()]
        return torch.where(
            r[0] < first,
            beginning,
            torch.where(
                r[0] < first + recent,
                failed,
                torch.where(r[0] < first + recent + known, hard, base),
            ),
        )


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

    def _observe(self, state: dict, links: Any) -> TensorDict:
        self.features = self.env.task.features(state, links)
        goal = self.env.task.goal(
            state, self.env.motion.future(self.frame, self.env.task.future_offsets)
        )
        self.obs = TensorDict(
            dict(
                policy=torch.cat((self.history.flatten(1), goal), -1),
                critic=torch.cat((self.features, goal), -1),
            ),
            batch_size=[self.num_envs],
            device=self.device,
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
        done = torch.zeros_like(fail)
        return (
            self._observe(s, links),
            reward,
            done,
            done,
            dict(continuation=continuation * (~fail).float()),
        )

    def detach_state(self) -> TensorDict:
        self.state, self.history, self.prev, self.features, self.obs = (
            x.detach()
            for x in (self.state, self.history, self.prev, self.features, self.obs)
        )
        return self.obs

    def close(self) -> None:
        """The surrounding physical environment owns the scene."""


class WorldTraining:
    """Fit an autoregressive RWM and optimize the actor through frozen predictions."""

    def __init__(
        self, e: DexForceH1MotionEnv, net: Any, algorithm: Any, cfg: dict, seed: int
    ) -> None:
        self.env, self.net, self.algo, self.cfg = e, net, algorithm, cfg
        self.recovery = Recovery(e, cfg["recovery"]) if cfg.get("recovery") else None
        e.sampling_override = self.recovery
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
        self.learner = SupervisedLearner(
            self.model,
            RobotWorldModelObjective(None, temporal_reduction="sum"),
            torch.optim.Adam(
                self.model.parameters(), lr=cfg["wm_learning_rate"], fused=True
            ),
            max_grad_norm=1.0,
        )
        self.replay = TransitionReplay(
            cfg["buffer_steps"],
            e.num_envs,
            self.model.state_dim,
            action_dim,
            context_dim=0,
            device=e.device,
            seed=seed + 1,
            extra_fields={
                "frame": (None, torch.int64),
                "bias": (action_dim, torch.float32),
                "previous_action": (action_dim, torch.float32),
            },
        )
        self.schedule = OnlineModelBasedSchedule(
            OnlineModelBasedScheduleCfg(
                warmup_updates=0,
                updates_per_collect=cfg["updates_per_collect"],
                model_updates_per_cycle=cfg["wm_batches"],
            )
        )
        imagined = _Imagined(e, self.model, self.replay, cfg["horizon"])
        self.trainer = DifferentiableTrainer(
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

    def fit(self) -> dict:
        """Train on uninterrupted physical windows from a single source clip."""
        b = self.cfg["wm_batch"]
        for _ in range(4):
            windows = self.replay.sample_windows(b * 4, self.cfg["wm_horizon"])
            valid = windows["valid"].all(1) & (windows["frame"].diff(dim=1) == 1).all(1)
            indices = torch.where(valid)[0][:b]
            if len(indices) == b:
                break
        else:
            raise RuntimeError("Insufficient intact replay windows")
        windows = {k: v[indices] for k, v in windows.items()}
        if (
            self.schedule.model_updates
            % (self.cfg["norm_update_every"] * self.cfg["wm_batches"])
            == 0
        ):
            self.model.update_normalization(
                *(windows[k].flatten(0, 1) for k in ("state", "action", "next_state"))
            )
        result = self.learner.update(
            replay_supervised_batch(windows, complete_windows=True)
        )
        return {"loss": result["loss"], "grad_norm": result["grad_norm"]}

    def _policy_update(self) -> dict:
        with frozen_world_model(self.model):
            return self.trainer.update_once()

    def update(self, index: int) -> dict:
        """Accrue fractional policy credit from vector collection steps."""
        if self.recovery:
            self.recovery.step = index
        frac = self.cfg["lr_final_fraction"]
        scale = frac + (1 - frac) * 0.5 * (
            1
            + math.cos(
                math.pi
                * min(1.0, self.schedule.iterations / self.cfg["lr_decay_steps"])
            )
        )
        for opt in (
            self.algo.optimizer,
            self.algo.critic_optimizer,
            self.learner.optimizer,
        ):
            for group in opt.param_groups:
                group["lr"] = group.setdefault("base_lr", group["lr"]) * scale
        while self.schedule.policy_updates < index:
            result = self.schedule.step(self.collect, self.fit, self._policy_update)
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
            recent=self.recovery.recent if self.recovery else None,
            hits=self.recovery.hits if self.recovery else None,
        )

    def load_state_dict(self, state: dict) -> None:
        self.learner.load_state_dict(state["learner"])
        self.replay.load_state_dict(state["replay"])
        self.schedule.load_state_dict(state["schedule"])
        if self.recovery:
            self.recovery.recent, self.recovery.hits = state["recent"], state["hits"]
            self.recovery.refresh()
