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

"""Training and evaluation entry points for the registered motion workflow."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any
import argparse
import math
import time

import torch
import yaml

from embodichain.learning.rl.policy_evaluation.report import write_evaluation_report
from embodichain.utils.config_paths import resolve_config_path
from .config import validate_recipe

__all__: list[str] = []


def _prepare(
    recipe: dict,
    directory: Path,
    *,
    updates: int | None,
    num_envs: int | None,
    eval_cap: int | None,
    resume: Path | None,
    wm_checkpoint: str | Path | None,
    initial_policy: str | Path | None,
) -> int | None:
    """Resolve native budgets before allocating a replay buffer or creating a scene."""
    if updates is not None and updates < 1 or num_envs is not None and num_envs < 1:
        raise ValueError("Expected a positive update target and environment count")
    if eval_cap is not None and eval_cap < 2:
        raise ValueError("Expected --eval-cap of at least two frames")
    if sum(v is not None for v in (resume, wm_checkpoint, initial_policy)) > 1:
        raise ValueError(
            "Choose one initialization source or resume a training checkpoint"
        )
    for path in (wm_checkpoint, initial_policy):
        if path is not None and not Path(path).expanduser().is_file():
            raise FileNotFoundError(f"Missing initialization weights: {path}")
    if resume is not None:
        if not resume.is_file():
            raise FileNotFoundError(f"Missing training checkpoint: {resume}")
        if resume.name in {"best.pt", "last.pt"}:
            raise ValueError(
                "Policy snapshots are for evaluation. Resume latest.pt instead."
            )
    trainer = recipe["trainer"]
    if ("gym_config" in trainer) == ("learning_env" in trainer):
        raise ValueError("Select exactly one environment for motion training")
    if "learning_env" in trainer and "workflow" in trainer:
        recipe["workflow"] = trainer.pop("workflow")
    elif "gym_config" in trainer and "workflow" in recipe:
        trainer["workflow"] = recipe.pop("workflow")
    if num_envs is not None:
        trainer["num_envs"] = num_envs
    if "workflow" in recipe:
        validate_recipe(recipe)
        w = recipe["workflow"]
        if initial_policy is not None:
            raise ValueError(
                "G1 RWM expects a learning_env and does not support --initial-policy"
            )
        if num_envs is not None:
            w["num_envs"] = num_envs
        for key in ("collection_env", "evaluation_env"):
            w[key] = str(resolve_config_path(w[key], base_dir=directory).resolve())
        if wm_checkpoint is not None:
            w["wm_checkpoint"] = str(Path(wm_checkpoint).expanduser().resolve())
        if w.get("learning_mode") == "fixed_world_model" and not (
            resume or w.get("wm_checkpoint")
        ):
            raise ValueError(
                "Fixed-model training requires --wm-checkpoint or --resume"
            )
        if (
            not math.isfinite(w["utd"])
            or w["utd"] <= 0
            or min(w["iterations"], w["num_envs"], trainer["num_envs"], w["log_every"])
            < 1
        ):
            raise ValueError("Invalid G1 collection schedule")
        if updates is None:
            return w["iterations"]
        target = math.ceil(updates / w["utd"] - 1e-12)
        if target > w["iterations"] or math.floor(target * w["utd"] + 1e-12) != updates:
            raise ValueError(
                "Requested update is outside the G1 collection budget or between collection boundaries"
            )
        return target

    from .h1 import _validate

    _validate(recipe)
    if wm_checkpoint is not None:
        raise ValueError("H1 expects a gym_config and does not support --wm-checkpoint")
    if initial_policy is not None and trainer["workflow"]["method"] != "shac":
        raise ValueError("--initial-policy requires the SHAC recipe")
    if updates is not None and updates > trainer["iterations"]:
        raise ValueError("--updates exceeds the configured budget")
    if eval_cap is not None:
        trainer["eval_cap"] = eval_cap
    trainer.setdefault("eval_cap", None)
    # Keep portable package references intact for old H1 checkpoint identities.
    gym = trainer["gym_config"]
    if not gym.startswith("embodichain/"):
        trainer["gym_config"] = str(
            resolve_config_path(gym, base_dir=directory).resolve()
        )
    return updates


def train(
    config: dict,
    *,
    config_path: Path,
    output: str | Path | None = None,
    resume: Path | None = None,
    updates: int | None = None,
    num_envs: int | None = None,
    eval_cap: int | None = None,
    wm_checkpoint: str | Path | None = None,
    initial_policy: str | Path | None = None,
) -> dict[str, Any]:
    """Route a motion recipe and retain one writer for the lifetime of the run."""
    import fcntl

    recipe = deepcopy(config)
    target = _prepare(
        recipe,
        config_path.resolve().parent,
        updates=updates,
        num_envs=num_envs,
        eval_cap=eval_cap,
        resume=resume,
        wm_checkpoint=wm_checkpoint,
        initial_policy=initial_policy,
    )
    if output is None:
        output = (
            resume.parent if resume else Path("outputs") / f"motion_{time.time_ns()}"
        )
    directory = Path(output).expanduser().resolve()
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        if resume is None or resume.resolve().parent != directory:
            raise ValueError("Use a new output directory or resume the same run")
    directory.mkdir(parents=True, exist_ok=True)
    print(f"Motion run: {directory}", flush=True)
    with (directory / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(
                "This output directory already has an active training process"
            ) from exc
        if "workflow" in recipe:
            from .g1 import MotionTraining

            session = MotionTraining(recipe, directory)
            try:
                if resume:
                    session.restore(resume)
                elif recipe["workflow"].get("wm_checkpoint"):
                    state = torch.load(
                        recipe["workflow"]["wm_checkpoint"],
                        map_location=session.env.device,
                        weights_only=True,
                    )
                    learner = state["learner"] if "learner" in state else state["model"]
                    session.model.load_state_dict(learner["model"])
                (directory / "config.yaml").write_text(
                    yaml.safe_dump(recipe, sort_keys=False)
                )
                return session.run(cap=eval_cap, target=target)
            finally:
                session.close()
        from . import h1

        return h1.train(
            recipe,
            directory,
            resume=resume,
            updates=target,
            initial_policy=(
                Path(initial_policy).expanduser() if initial_policy else None
            ),
        )


def evaluate_checkpoint(
    recipe: dict,
    checkpoint: Path,
    output: Path,
    args: argparse.Namespace,
) -> Path:
    """Score reference clips from frame zero and return a standard evaluation report."""
    from tempfile import TemporaryDirectory

    if (
        any(
            getattr(args, k, None) is not None
            for k in (
                "episodes",
                "duration",
                "command",
                "keymap",
                "termination_behavior",
                "gym_config",
                "device",
                "sim_device",
                "scene_config",
                "physics_backend",
                "resource_root",
                "cache_dir",
                "seed",
            )
        )
        or args.viewer
        or args.gpu_id
        or args.offline
        or args.renderer not in (None, "no-render")
        or args.episode_allocation != "first_completed"
    ):
        raise ValueError(
            "Motion evaluation uses the saved clip selection and physical scene. Use --control-steps for a diagnostic limit."
        )
    steps = args.control_steps
    if steps is not None and steps < 1:
        raise ValueError("--control-steps must be positive")
    if "learning_env" in recipe["trainer"]:
        from . import evaluate_g1

        if args.num_envs is not None:
            raise ValueError(
                "G1 evaluation allocates one environment per reference clip"
            )
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as tmp:
            report = evaluate_g1.evaluate(
                checkpoint, Path(tmp) / "evaluation.json", max_steps=steps
            )
            path = write_evaluation_report(output, report)
            (Path(tmp) / report["environment_metadata"]).rename(
                path.parent / report["environment_metadata"]
            )
            return path
    from .h1_runtime import make_env, load_policy
    from .evaluate_h1 import evaluate

    trainer = recipe["trainer"]
    e = make_env(
        64 if args.num_envs is None else args.num_envs,
        motion=Path(trainer["motion"]) if trainer.get("motion") else None,
        clips=trainer.get("clips"),
        gym_config=trainer["gym_config"],
        evaluation=True,
    )
    try:
        report = evaluate(
            e, load_policy(e, checkpoint), cap=steps + 1 if steps is not None else None
        )
        report.update(checkpoint=str(checkpoint), full_horizon=steps is None)
        return write_evaluation_report(output, report)
    finally:
        e.close()
