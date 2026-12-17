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

"""Train H1 motion tracking with a learned world model or direct SHAC."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from typing import Any

import torch

from embodichain.extensions.models.policy.motion_tracking import MotionTrackingPolicy
from embodichain.extensions.tasks.locomotion.tracking.h1_motion import (
    DexForceH1MotionEnv,
    _state,
)
from .world import build_algorithm
from .loop import run_loop, save_weights, save_json
from .checkpoint import capture_training, restore_training, validate_training
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.utils.utility import load_config

from .h1_runtime import CONFIG, identity, make_env, load_policy
from .h1_world import WorldTraining
from .evaluate_h1 import evaluate

__all__: list[str] = []

_RECIPES = ("model_based_full", "shac")
_CURSORS = ("x", "frame", "prev", "history", "bias", "first", "gain", "_elapsed_steps")


class _Run:
    def __init__(self, e: DexForceH1MotionEnv, recipe: dict) -> None:
        _validate(recipe)
        self.e = e
        self.recipe = recipe
        self.cfg = recipe["trainer"]["workflow"]
        self.method = self.cfg["method"]
        if (self.method == "shac") != e.sim_cfg.physics_cfg.requires_grad:
            raise ValueError(
                "H1 SHAC requires the adjoint deployment and RWM requires the forward-only deployment"
            )
        e.discount = recipe["algorithm"]["cfg"]["gamma"]
        self.horizon = self.cfg["horizon"]
        self.seed = recipe["trainer"]["seed"]
        self.identity = identity(e)
        self.net = MotionTrackingPolicy.from_config(
            recipe["policy"],
            obs_space=e.single_observation_space,
            action_space=e.single_action_space,
            device=e.device,
        )
        torch.nn.init.zeros_(self.net.critic[-1].weight)
        self.algorithm = build_algorithm(recipe["algorithm"], self.net, e.device)
        self.world = None
        if self.method == "rwm":
            self.world = WorldTraining(e, self.net, self.algorithm, self.cfg, self.seed)
            self.trainer = self.world.trainer
        else:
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
            self.world.initialize_world()
        else:
            self.net.update_actor_normalization(self.e.obs["policy"])
            self.trainer.collector.set_observation(self.e.obs)

    def update(self) -> dict:
        self.index += 1
        self.net.train()
        if self.world:
            return self.world.update(self.index)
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
        torch.cuda.synchronize(self.e.device)
        return dict(
            **metrics,
            physical_steps=self.index * self.e.num_envs * self.horizon,
            imagined_steps=0,
            wm_updates=0,
        )

    def snapshot(self) -> dict:
        return dict(
            schema=1,
            purpose="evaluation",
            num_updates=self.index,
            policy=self.net.state_dict(),
            h1=self.identity,
            method=self.method,
        )

    def checkpoint(self, path: Path) -> None:
        e = self.e
        data = dict(
            **capture_training(self, self.recipe),
            h1=self.identity,
            recipe=self.recipe,
            sampler=e.sampler.state_dict(),
            env_rng=e.rng.get_state(),
            rows={name: getattr(e, name).detach() for name in _CURSORS},
            world=self.world.state_dict() if self.world else None,
        )
        save_weights(path, data)

    def restore(self, path: Path) -> None:
        e = self.e
        data = torch.load(path, weights_only=True, map_location="cpu")
        if "recipe" not in data or "trainer" not in data or "h1" not in data:
            raise ValueError(
                "Expected an H1 training checkpoint, not a policy snapshot"
            )
        if data["recipe"] != self.recipe or data["h1"] != self.identity:
            raise ValueError(
                "H1 recipe, training batch, motion or physical model mismatch"
            )
        validate_training(self, data)
        e.sampler.validate_state_dict(data["sampler"])
        restore_training(self, data)
        self.index = data["num_updates"]
        for name in _CURSORS:
            setattr(e, name, data["rows"][name].to(e.device))
        e.rng.set_state(data["env_rng"])
        e.sampler.load_state_dict(data["sampler"])
        e.obs = e.observe(_state(e.x), e.frame, e.history)
        if self.world:
            self.world.load_state_dict(data["world"])
        if not self.world:
            self.trainer.collector.set_observation(e.obs)

    def record_step(self, record: dict, stream: Any, *, final: bool) -> None:
        print(json.dumps(record, allow_nan=False), file=stream, flush=True)
        if self.index == 1 or self.index % 50 == 0 or final:
            print("Update", record, flush=True)

    def evaluate(self, label: str, cap: int | None) -> dict:
        report = evaluate(self.e, self.net, cap=cap)
        print("Evaluation", label, report["metrics"], flush=True)
        return report


def train(
    recipe: dict,
    output: Path,
    *,
    resume: Path | None,
    updates: int | None,
    initial_policy: Path | None,
) -> dict:
    """Use one physical H1 scene for training and deterministic evaluations."""
    trainer = recipe["trainer"]
    torch.manual_seed(trainer["seed"])
    env = make_env(
        trainer["num_envs"],
        seed=trainer["seed"],
        motion=Path(trainer["motion"]) if trainer.get("motion") else None,
        clips=trainer.get("clips"),
        gym_config=trainer["gym_config"],
    )
    try:
        session = _Run(env, recipe)
        if resume is not None:
            session.restore(resume)
        else:
            if initial_policy is not None:
                session.net.load_state_dict(
                    load_policy(env, initial_policy).state_dict()
                )
            session.initialize()
        result = run_loop(
            session,
            output,
            recipe,
            target=updates or trainer["iterations"],
            save_every=trainer["save_frequency_updates"],
            eval_every=session.cfg["eval_every"],
            evaluate_final=True,
            first_eval=1000,
            cap=trainer.get("eval_cap"),
        )
        save_json(output / "result.json", result)
        return result
    finally:
        env.close()


def _validate(cfg: dict) -> None:
    """Check loop bounds before allocating a DexUni world or a replay buffer."""
    trainer = cfg["trainer"]
    w = trainer["workflow"]
    if "recovery" in w:
        raise ValueError(
            "H1 recovery curricula are no longer supported. Use the RWM baseline for a new run."
        )
    if w["method"] not in ("rwm", "shac"):
        raise ValueError("H1 training supports only RWM and SHAC")
    if (
        cfg["policy"]["name"] != "motion_tracking"
        or cfg["algorithm"]["name"] != "apg_actor_critic"
    ):
        raise ValueError("H1 requires motion_tracking and apg_actor_critic")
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
    elif w["segment_length"] < 1 or w["horizon"] % w["segment_length"]:
        raise ValueError("SHAC horizon must contain whole segments")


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
    from .workflow import train as launch
    from embodichain.utils.config_paths import resolve_config_path

    path = resolve_config_path(args.config or f"{CONFIG}/agents/{args.recipe}.yaml")
    cfg = load_config(path)
    if args.motion:
        cfg["trainer"]["motion"] = str(args.motion.expanduser().resolve())
    if args.clips:
        cfg["trainer"]["clips"] = args.clips
    try:
        launch(
            cfg,
            config_path=path,
            output=args.output,
            resume=args.output / "latest.pt" if args.resume else None,
            updates=args.updates,
            num_envs=args.num_envs,
            eval_cap=args.eval_cap,
            initial_policy=args.initial_policy,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
