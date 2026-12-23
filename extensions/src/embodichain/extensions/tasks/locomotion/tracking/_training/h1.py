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

"""Train H1 motion tracking through a learned world model."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

from typing import Any

import torch

from embodichain.extensions.models.policy.motion_tracking import MotionTrackingPolicy
from embodichain.extensions.tasks.locomotion.tracking.h1_motion import (
    DexForceH1MotionEnv,
    _state,
)
from .config import validate_mimic, validate_wm_cuda_graph
from .world import build_algorithm
from .loop import run_loop, save_weights, save_json
from .checkpoint import capture_training, restore_training, validate_training
from embodichain.utils.utility import load_config

from .h1_runtime import CONFIG, identity, make_env, reference_displacement
from .h1_world import WorldTraining
from .evaluate_h1 import evaluate

__all__: list[str] = []

_RECIPES = ("model_based_full", "blinkmimic", "xmimic_v2")
_CURSORS = ("x", "frame", "prev", "history", "bias", "first", "gain", "_elapsed_steps")


class _Run:
    def __init__(self, e: DexForceH1MotionEnv, recipe: dict) -> None:
        _validate(recipe)
        self.e = e
        self.recipe = recipe
        self.cfg = recipe["trainer"]["workflow"]
        self.method = self.cfg["method"]
        e.discount = recipe["algorithm"]["cfg"]["gamma"]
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
        self.world = WorldTraining(e, self.net, self.algorithm, self.cfg, self.seed)
        self.trainer = self.world.trainer
        self.index = 0
        self.best = None
        self.training_s = 0.0

    def initialize(self) -> None:
        self.net.train()
        self.world.initialize_world()

    def update(self) -> dict:
        self.index += 1
        self.net.train()
        return self.world.update(self.index)

    def snapshot(self) -> dict:
        return dict(
            schema=1,
            purpose="evaluation",
            num_updates=self.index,
            policy=self.world.evaluation_weights(),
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
            world=self.world.state_dict(),
        )
        save_weights(path, data)

    def restore(self, path: Path) -> None:
        e = self.e
        data = torch.load(path, weights_only=True, map_location="cpu")
        if "recipe" not in data or "trainer" not in data or "h1" not in data:
            raise ValueError(
                "Expected an H1 training checkpoint, not a policy snapshot"
            )
        # A resume must retain the observation contract used to fit the
        # normalizers, including for runs saved before goals were versioned.
        use_reference = reference_displacement(data["h1"])
        expected = self.identity.copy()
        if not use_reference:
            expected.pop("actor_goal", None)
        # Capture is an execution choice. Pre-graph checkpoints omit this key.
        saved_recipe, current_recipe = deepcopy(data["recipe"]), deepcopy(self.recipe)
        for recipe in (saved_recipe, current_recipe):
            for flag in ("wm_cuda_graph", "mimic_cuda_graph"):
                recipe["trainer"]["workflow"].pop(flag, None)
        if saved_recipe != current_recipe or data["h1"] != expected:
            raise ValueError(
                "H1 recipe, training batch, motion or physical model mismatch"
            )
        validate_training(self, data)
        e.sampler.validate_state_dict(data["sampler"])
        restore_training(self, data)
        e.options.reference_displacement = e.task.reference_displacement = use_reference
        self.identity = expected
        self.index = data["num_updates"]
        for name in _CURSORS:
            setattr(e, name, data["rows"][name].to(e.device))
        e.rng.set_state(data["env_rng"])
        e.sampler.load_state_dict(data["sampler"])
        e.obs = e.observe(_state(e.x), e.frame, e.history)
        self.world.load_state_dict(data["world"])

    def record_step(self, record: dict, stream: Any, *, final: bool) -> None:
        print(json.dumps(record, allow_nan=False), file=stream, flush=True)
        # Filename identifies the physical collection step, not the policy update.
        interval = self.cfg.get("snapshot_updates")
        if interval and (self.index % interval == 0 or final):
            n = self.world.schedule.iterations
            save_weights(
                Path(stream.name).parent / f"policy-{n:06d}.pt", self.snapshot()
            )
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
            session.initialize()
        result = run_loop(
            session,
            output,
            recipe,
            target=updates or trainer["iterations"],
            save_every=trainer["save_frequency_updates"],
            eval_every=session.cfg["eval_every"],
            evaluate_final=not session.cfg.get("external_eval", False),
            first_eval=None if session.cfg.get("external_eval") else 1000,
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
    validate_wm_cuda_graph(w)
    validate_mimic(w, cfg["algorithm"], "H1")
    if w.get("mimic") and w.get("learning_batch", 0) < 1:
        raise ValueError("H1 tracking requires a positive learning_batch")
    if "snapshot_updates" in w and w["snapshot_updates"] < 1:
        raise ValueError("snapshot_updates must be positive")
    if not isinstance(w.get("external_eval", False), bool) or (
        w.get("external_eval") and w["eval_every"]
    ):
        raise ValueError("External H1 evaluation requires eval_every=0")
    if "recovery" in w:
        raise ValueError(
            "H1 recovery curricula are no longer supported. Use the RWM baseline for a new run."
        )
    if w["method"] != "rwm":
        raise ValueError("H1 motion training requires the RWM workflow")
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
    parser.add_argument("--resume", action="store_true")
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
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
