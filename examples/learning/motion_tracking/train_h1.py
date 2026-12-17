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

"""Run the H1 RWM, PPO and direct SHAC recipes through one physical environment."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor
from tensordict import TensorDict

from embodichain.extensions.models.policy.motion_tracking import MotionTrackingPolicy
from embodichain.extensions.tasks.locomotion.tracking.h1_motion import (
    DexForceH1MotionEnv,
    _state,
)
from embodichain.learning.rl.algo import build_algo
from embodichain.learning.rl.checkpoint import _atomic_write, _capture_rng, _restore_rng
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.policies.policy import _TrainingInputSpec
from embodichain.utils.utility import load_config

if __package__:
    from ._h1_runtime import CONFIG, identity, make_env, load_policy
    from ._h1_rwm import WorldTraining
    from .evaluate_h1 import evaluate
else:
    from _h1_runtime import CONFIG, identity, make_env, load_policy
    from _h1_rwm import WorldTraining
    from evaluate_h1 import evaluate

__all__: list[str] = []

_RECIPES = ("model_based_full", "model_based_recovery", "ppo", "shac")
_CURSORS = ("x", "frame", "prev", "history", "bias", "first", "gain", "_elapsed_steps")


class _GaussianTracker(MotionTrackingPolicy):
    """Keep the shared deterministic actor and add a per-joint PPO deviation."""

    def _training_input_spec(self) -> _TrainingInputSpec:
        return _TrainingInputSpec(
            fields=("obs", "critic_obs", "action"),
            mutates_inputs=False,
            normalization_fields=(),
        )

    def distribution(self, x: Tensor) -> torch.distributions.Normal:
        mean = self.actor(x)
        return torch.distributions.Normal(
            mean,
            self.log_std.clamp(-3, 0.35).exp().expand_as(mean),
            validate_args=False,
        )

    def value(self, x: Tensor) -> Tensor:
        return self.critic(self.critic_obs_normalizer(x)).squeeze(-1)

    def evaluate_actions(self, batch: TensorDict) -> TensorDict:
        dist = self.distribution(batch["obs"])
        return TensorDict(
            dict(
                action_mean=dist.mean,
                action_std=dist.stddev,
                entropy=dist.entropy().sum(-1),
                sample_log_prob=dist.log_prob(batch["action"]).sum(-1),
                value=self.value(batch["critic_obs"]),
            ),
            batch_size=batch.batch_size,
            device=self.device,
        )


@torch.no_grad()
def _ppo_batch(
    e: DexForceH1MotionEnv, net: _GaussianTracker, horizon: int
) -> TensorDict:
    rows = []
    for _ in range(horizon):
        actor, critic = e.obs["policy"], e.obs["critic"]
        dist = net.distribution(actor)
        a = dist.sample()
        _, reward, term, timeout, info = e.step(a)
        rows.append(
            dict(
                obs=actor,
                critic_obs=critic,
                action=a,
                sample_log_prob=dist.log_prob(a).sum(-1),
                value=net.value(critic),
                reward=reward,
                terminated=term,
                truncated=timeout,
                done=term | timeout,
                timeout_value=net.value(info["terminal_observation"]["critic"]),
            )
        )
    last = {k: torch.zeros_like(v) for k, v in rows[0].items()}
    last.update(
        obs=e.obs["policy"],
        critic_obs=e.obs["critic"],
        value=net.value(e.obs["critic"]),
    )
    rows.append(last)
    return TensorDict(
        {k: torch.stack([r[k] for r in rows], dim=1) for k in last},
        batch_size=[e.num_envs, horizon + 1],
        device=e.device,
    )


class _Run:
    def __init__(self, e: DexForceH1MotionEnv, recipe: dict) -> None:
        self.e = e
        self.recipe = recipe
        self.cfg = recipe["trainer"]["workflow"]
        self.method = self.cfg["method"]
        if (
            self.method not in ("ppo", "shac", "rwm")
            or recipe["policy"]["name"] != "motion_tracking"
        ):
            raise ValueError("Unsupported H1 recipe")
        expected = "ppo" if self.method == "ppo" else "apg_actor_critic"
        if recipe["algorithm"]["name"] != expected:
            raise ValueError(f"H1 {self.method} requires {expected}")
        e.discount = recipe["algorithm"]["cfg"]["gamma"]
        self.horizon = self.cfg["horizon"]
        self.seed = recipe["trainer"]["seed"]
        self.identity = identity(e)
        cls = _GaussianTracker if self.method == "ppo" else MotionTrackingPolicy
        self.net = cls.from_config(
            recipe["policy"],
            obs_space=e.single_observation_space,
            action_space=e.single_action_space,
            device=e.device,
        )
        torch.nn.init.zeros_(self.net.critic[-1].weight)
        if self.method == "ppo":
            self.net.log_std = torch.nn.Parameter(
                torch.full(
                    e.single_action_space.shape,
                    math.log(self.cfg["initial_std"]),
                    device=e.device,
                )
            )
        config = deepcopy(recipe["algorithm"]["cfg"])
        if "betas" in config["optimizer"].get("kwargs", {}):
            config["optimizer"]["kwargs"]["betas"] = tuple(
                config["optimizer"]["kwargs"]["betas"]
            )
        self.algorithm = build_algo(
            recipe["algorithm"]["name"], config, self.net, e.device
        )
        self.world = None
        self.trainer = None
        if self.method == "rwm":
            self.world = WorldTraining(e, self.net, self.algorithm, self.cfg, self.seed)
            self.trainer = self.world.trainer
        elif self.method == "shac":
            e.action_noise = self.cfg["action_noise"]
            self.trainer = DifferentiableTrainer(
                DifferentiableTrainerCfg(
                    segment_length=self.cfg["segment_length"],
                    update_horizon=self.horizon,
                    rollout_mode="segmented",
                    deterministic_actions=True,
                    action_adjoint_max_norm=self.cfg["action_adjoint_max_norm"],
                    rollout_seed=self.seed,
                ),
                e,
                self.net,
                self.algorithm,
            )
        self.index = 0
        self.best = None
        self.training_s = 0.0

    def initialize(self) -> None:
        self.net.train()
        if self.world:
            for _ in range(self.cfg["prefill_steps"]):
                self.world.schedule.collect(self.world.collect, prefill=True)
        else:
            self.net.update_actor_normalization(self.e.obs["policy"])
            if self.trainer:
                self.trainer.collector.set_observation(self.e.obs)
            else:
                self.net.update_critic_normalization(self.e.obs["critic"])

    def update(self) -> dict:
        self.index += 1
        self.net.train()
        if self.world:
            return self.world.update(self.index)
        if self.method == "ppo":
            batch = _ppo_batch(self.e, self.net, self.horizon)
            metrics = self.algorithm.update(batch)
            self.net.update_actor_normalization(batch["obs"][:, :-1])
            self.net.update_critic_normalization(batch["critic_obs"][:, :-1])
            metrics["mean_reward"] = batch["reward"][:, :-1].mean().item()
        else:
            # Do not mutate the actor statistics while a segment owns its graph.
            observations = []
            handle = self.net.actor.register_forward_pre_hook(
                lambda module, args: observations.append(args[0].detach())
            )
            try:
                metrics = self.trainer.update_once()
            finally:
                handle.remove()
            self.net.update_actor_normalization(torch.cat(observations))
        return dict(
            **metrics,
            physical_steps=self.index * self.e.num_envs * self.horizon,
            imagined_steps=0,
            wm_updates=0,
        )

    def snapshot(self) -> dict:
        return dict(
            num_updates=self.index,
            policy=self.net.state_dict(),
            h1=self.identity,
            method=self.method,
        )

    def checkpoint(self, path: Path) -> None:
        e = self.e
        data = dict(
            **self.snapshot(),
            recipe=self.recipe,
            best=self.best,
            training_s=self.training_s,
            algorithm=self.algorithm.state_dict(),
            rng=_capture_rng(e.device),
            sampler=e.sampler.state_dict(),
            env_rng=e.rng.get_state(),
            rows={name: getattr(e, name).detach() for name in _CURSORS},
            world=self.world.state_dict() if self.world else None,
        )
        if self.trainer:
            t = self.trainer
            data["trainer"] = dict(
                step=t.global_step,
                count=t.num_updates,
                rollout=t._rollout_index,
                skipped=t.num_skipped_updates,
                episode_return=t._episode_return,
                episode_length=t._episode_length,
                returns=list(t.ret_window),
                lengths=list(t.len_window),
            )
        _save(path, data)

    def restore(self, path: Path) -> None:
        e = self.e
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["recipe"] != self.recipe or data["h1"] != self.identity:
            raise ValueError(
                "H1 recipe, training batch, motion or physical model mismatch"
            )
        self.net.load_state_dict(data["policy"])
        self.algorithm.load_state_dict(data["algorithm"])
        self.index, self.best, self.training_s = (
            data["num_updates"],
            data["best"],
            data["training_s"],
        )
        for name in _CURSORS:
            setattr(e, name, data["rows"][name].to(e.device))
        e.rng.set_state(data["env_rng"])
        e.sampler.load_state_dict(data["sampler"])
        e.obs = e.observe(_state(e.x), e.frame, e.history)
        if self.world:
            self.world.load_state_dict(data["world"])
        if self.trainer:
            t = self.trainer
            saved = data["trainer"]
            t.global_step, t.num_updates, t._rollout_index, t.num_skipped_updates = (
                saved[k] for k in ("step", "count", "rollout", "skipped")
            )
            t._episode_return.copy_(saved["episode_return"])
            t._episode_length.copy_(saved["episode_length"])
            t.ret_window.extend(saved["returns"])
            t.len_window.extend(saved["lengths"])
            if not self.world:
                t.collector.set_observation(e.obs)
        _restore_rng(data["rng"], e.device)


def _save(path: Path, data: dict) -> None:
    _atomic_write(path, lambda f: torch.save(data, f))


def _train(e: DexForceH1MotionEnv, cfg: dict, args: argparse.Namespace) -> None:
    run = _Run(e, cfg)
    output = args.output
    latest = output / "latest.pt"
    if args.resume:
        run.restore(latest)
        # Do not append a second copy of updates logged after the last save.
        metrics_path = output / "metrics.jsonl"
        if metrics_path.is_file():
            rows = metrics_path.read_text().splitlines()[: run.index]
            if [json.loads(row)["update"] for row in rows] != list(
                range(1, run.index + 1)
            ):
                raise ValueError("Metrics do not match the saved update prefix")
            _atomic_write(
                metrics_path,
                lambda stream: stream.write(("\n".join(rows) + "\n").encode()),
            )
    else:
        if args.initial_policy is not None:
            source = load_policy(e, args.initial_policy)
            run.net.load_state_dict(source.state_dict())
            del source
        run.initialize()
    target = args.updates or cfg["trainer"]["iterations"]
    if not run.index < target <= cfg["trainer"]["iterations"]:
        raise ValueError("Updates must advance the run within its configured budget")
    (output / "config.json").write_text(json.dumps(cfg, indent=2))
    every = cfg["trainer"]["workflow"]["eval_every"]
    with (output / "metrics.jsonl").open("a") as log:
        while run.index < target:
            start = time.perf_counter()
            metrics = run.update()
            torch.cuda.synchronize(e.device)
            seconds = time.perf_counter() - start
            run.training_s += seconds
            record = {
                k: (
                    int(v)
                    if k in ("physical_steps", "imagined_steps", "wm_updates")
                    else float(v)
                )
                for k, v in metrics.items()
            }
            if not all(math.isfinite(v) for v in record.values()) or any(
                v
                for k, v in record.items()
                if k.endswith(
                    (
                        "skipped_update",
                        "critic_skipped_updates",
                        "action_adjoint_nonfinite_fraction",
                    )
                )
            ):
                raise FloatingPointError(f"Unhealthy H1 update: {record}")
            i = run.index
            record.update(
                update=i,
                seconds=seconds,
                training_s=run.training_s,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            )
            print(json.dumps(record, allow_nan=False), file=log, flush=True)
            if i == 1 or i % 50 == 0 or i == target:
                print("Update", record, flush=True)
            review = i == target or (every and i % every == 0) or i == 1000
            if review:
                report = evaluate(e, run.net, cap=args.eval_cap)
                (output / f"eval_{i:06}.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False)
                )
                m = report["metrics"]
                print("Evaluation", i, m, flush=True)
                if run.world and run.world.recovery:
                    run.world.recovery.feedback(report)
                score = (
                    m["qualified"],
                    m["complete"],
                    m["coverage"],
                    m["passed"],
                    m["solved"],
                    -m["head"],
                    m["reward"],
                )
                if run.best is None or score > run.best:
                    run.best = score
                    _save(output / "best.pt", run.snapshot())
                _save(output / "last.pt", run.snapshot())
            if review or i % cfg["trainer"]["save_frequency_updates"] == 0:
                run.checkpoint(latest)


def _validate(cfg: dict) -> None:
    """Check loop bounds before allocating a DexUni world or a replay buffer."""
    trainer = cfg["trainer"]
    w = trainer["workflow"]
    if (
        min(
            trainer["iterations"],
            trainer["num_envs"],
            trainer["save_frequency_updates"],
            w["horizon"],
        )
        < 1
        or w["eval_every"] < 0
    ):
        raise ValueError("Invalid H1 training budget")
    if not 0 < cfg["algorithm"]["cfg"]["gamma"] < 1:
        raise ValueError("Expected a discount between zero and one")
    if w["method"] == "rwm":
        if not (
            0 < w["updates_per_collect"] <= 1
            and w["buffer_steps"] >= w["prefill_steps"] >= max(10, w["wm_horizon"])
            and min(
                w["wm_horizon"],
                w["wm_batches"],
                w["wm_batch"],
                w["norm_update_every"],
                w["lr_decay_steps"],
            )
            > 0
        ):
            raise ValueError("Invalid H1 RWM budget or replay window")
        through = 0
        for phase in w.get("recovery", []):
            weights = [phase[k] for k in ("known", "recent", "first")]
            if phase["through"] <= through or min(weights) < 0 or not sum(weights) <= 1:
                raise ValueError("Invalid recovery thresholds or reset fractions")
            through = phase["through"]
    elif w["method"] == "shac":
        if w["segment_length"] < 1 or w["horizon"] % w["segment_length"]:
            raise ValueError("SHAC horizon must contain whole segments")
    elif w["method"] != "ppo" or w["initial_std"] <= 0:
        raise ValueError("Expected RWM, SHAC or PPO with a positive standard deviation")


def main() -> None:
    """Run one named recipe. Short validation runs change only explicit overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--recipe", choices=_RECIPES, default="model_based_full")
    selection.add_argument(
        "--config", type=Path, help="Use a local copy of a packaged H1 recipe."
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--updates", type=int, help="Absolute update target, including a resumed prefix"
    )
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--clips", nargs="+")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument(
        "--eval-cap",
        type=int,
        help="Diagnostic frame limit. Capped results cannot qualify.",
    )
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume", action="store_true")
    start.add_argument(
        "--initial-policy",
        type=Path,
        help="Start a new direct SHAC run from H1 policy and value weights.",
    )
    args = parser.parse_args()
    if args.updates is not None and args.updates < 1:
        parser.error("Expected positive --updates")
    if args.eval_cap is not None and args.eval_cap < 2:
        parser.error("Expected --eval-cap of at least two frames")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error("Use a new directory or --resume")
    if args.resume and not (args.output / "latest.pt").is_file():
        parser.error("No latest.pt to resume")
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = load_config(
        args.config.resolve() if args.config else f"{CONFIG}/agents/{args.recipe}.yaml"
    )
    if (
        args.initial_policy is not None
        and cfg["trainer"]["workflow"]["method"] != "shac"
    ):
        parser.error("--initial-policy requires the SHAC recipe")
    trainer = cfg["trainer"]
    trainer["eval_cap"] = args.eval_cap
    if args.num_envs is not None:
        trainer["num_envs"] = args.num_envs
    _validate(cfg)
    if args.updates and args.updates > trainer["iterations"]:
        parser.error("--updates exceeds the configured budget")
    torch.manual_seed(trainer["seed"])
    e = make_env(
        trainer["num_envs"],
        motion=args.motion,
        clips=args.clips,
        seed=trainer["seed"],
        gym_config=trainer["gym_config"],
    )
    try:
        _train(e, cfg, args)
    finally:
        e.close()


if __name__ == "__main__":
    main()
