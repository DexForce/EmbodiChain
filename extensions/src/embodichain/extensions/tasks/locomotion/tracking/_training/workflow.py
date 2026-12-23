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

from collections.abc import Mapping
from pathlib import Path
from typing import Any
import argparse
import math
import time

import torch
import yaml

from embodichain.learning.rl.policy_evaluation.report import write_evaluation_report
from embodichain.utils.config_paths import resolve_config_path
from .config import policy_boundary, runtime_flow, validate_recipe, validate_packed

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
    collections: int | None = None,
) -> int:
    """Resolve native budgets before allocating a replay buffer or creating a scene."""
    if updates is not None and updates < 1 or num_envs is not None and num_envs < 1:
        raise ValueError("Expected a positive update target and environment count")
    if eval_cap is not None and eval_cap < 2:
        raise ValueError("Expected --eval-cap of at least two frames")
    if wm_checkpoint is not None:
        if resume is not None:
            raise ValueError("Choose either --wm-checkpoint or --resume")
        if not Path(wm_checkpoint).expanduser().is_file():
            raise FileNotFoundError(f"Missing initialization weights: {wm_checkpoint}")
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
    if collections is not None and updates is not None:
        raise ValueError("Choose either collections or updates")
    w = recipe.get("workflow", trainer.get("workflow"))
    if num_envs is not None:
        trainer["num_envs"] = num_envs
        if w.get("mimic"):
            w["learning_batch"] = min(num_envs, w["learning_batch"])
        elif "learning_env" in trainer:
            w["num_envs"] = num_envs
    if "learning_env" in trainer:
        validate_recipe(recipe)
        if collections is not None and not w.get("mimic"):
            w["iterations"] = collections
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
        flow = runtime_flow(recipe)
        rate = flow["updates_per_collect"]
        limit = flow["collections"]
        if (
            not math.isfinite(rate)
            or rate <= 0
            or min(
                limit,
                flow.get("num_envs", trainer["num_envs"]),
                trainer["num_envs"],
                w["log_every"],
            )
            < 1
        ):
            raise ValueError("Invalid collection schedule")
        target = limit if collections is None else collections
        if updates is not None:
            target = math.ceil(updates / rate - 1e-12)
            if math.floor(target * rate + 1e-12) != updates:
                raise ValueError("Requested update falls between collection boundaries")
        if not 1 <= target <= limit:
            raise ValueError(
                "Requested update is outside the physical collection budget"
            )
        return target

    validate_packed(recipe)
    if wm_checkpoint is not None:
        raise ValueError("Packed tracking does not support --wm-checkpoint")
    rate = w["updates_per_collect"]
    limit = (
        policy_boundary(w["collections"], rate)
        if w.get("mimic")
        else trainer["iterations"]
    )
    if collections is not None:
        updates = policy_boundary(collections, rate)
    if updates is not None and updates > limit:
        raise ValueError("--updates exceeds the configured budget")
    trainer["eval_cap"] = eval_cap
    # Keep portable package references intact for old H1 checkpoint identities.
    gym = trainer["gym_config"]
    if not gym.startswith("embodichain/"):
        trainer["gym_config"] = str(
            resolve_config_path(gym, base_dir=directory).resolve()
        )
    return updates or limit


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
    collections: int | None = None,
    seed: int | None = None,
    motion: Path | None = None,
    clips: list[str] | None = None,
    quaternion_order: str | None = None,
    evaluate_final: bool | None = None,
) -> dict[str, Any]:
    """Route a motion recipe and retain one writer for the lifetime of the run."""
    import fcntl

    from .presets import compose

    base = config_path.resolve().parent
    recipe = compose(config, base)
    trainer = recipe["trainer"]
    flow = recipe.get("workflow", trainer)
    if seed is not None:
        flow["seed"] = seed
    if "gym_config" in trainer:
        if quaternion_order not in (None, "xyzw") or evaluate_final is not None:
            raise ValueError(
                "Packed tracking expects XYZW references and separate evaluation"
            )
        if motion:
            trainer["motion"] = str(motion.expanduser().resolve())
        if clips is not None:
            trainer["clips"] = clips
        if eval_cap is None:
            eval_cap = trainer.get("eval_cap")
    else:
        if motion:
            flow.setdefault("task_options", {})["motion_path"] = str(
                motion.expanduser().resolve()
            )
        if quaternion_order:
            flow.setdefault("task_options", {})["quaternion_order"] = quaternion_order
        if clips is not None:
            flow["clips"] = clips
        if evaluate_final is not None:
            flow["evaluate_final"] = evaluate_final
    target = _prepare(
        recipe,
        base,
        updates=updates,
        collections=collections,
        num_envs=num_envs,
        eval_cap=eval_cap,
        resume=resume,
        wm_checkpoint=wm_checkpoint,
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
        from .session import MotionTraining

        session = MotionTraining(recipe, directory, resume=resume)
        try:
            if not resume and recipe.get("workflow", {}).get("wm_checkpoint"):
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


def evaluate_checkpoint(
    recipe: dict,
    checkpoint: Path,
    output: Path,
    args: argparse.Namespace,
    *,
    pretrained: Mapping[str, str] | None = None,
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
                "seed",
            )
        )
        or (args.cache_dir is not None and pretrained is None)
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
    from .evaluation import evaluate

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        report = evaluate(
            checkpoint,
            Path(tmp) / "evaluation.json",
            trainer=recipe["trainer"],
            max_steps=steps,
            num_envs=args.num_envs,
        )
        if pretrained is not None:
            report["pretrained"] = dict(pretrained)
        path = write_evaluation_report(output, report)
        if "environment_metadata" in report:
            metadata = report["environment_metadata"]
            (Path(tmp) / metadata).rename(path.parent / metadata)
        return path
