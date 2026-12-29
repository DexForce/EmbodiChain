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

from embodichain.learning.rl.policy_evaluation.report import write_evaluation_report
from ._config import preset_names, Deployment, compose, deployment, validate_recipe
from ._storage.identity import wm_source_digests

__all__ = ["train", "preset_names", "evaluate_checkpoint"]


def _prepare(
    recipe: dict,
    *,
    updates: int | None,
    num_envs: int | None,
    eval_cap: int | None,
    resume: Path | None,
    wm_checkpoint: str | Path | None,
    collections: int | None = None,
) -> tuple[int, Deployment]:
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
    flow = recipe["workflow"]
    if collections is not None and updates is not None:
        raise ValueError("Choose either collections or updates")
    if num_envs is not None:
        trainer["num_envs"] = num_envs
        flow["learning_batch"] = min(num_envs, flow["learning_batch"])
    if wm_checkpoint is not None:
        flow["wm_checkpoint"] = str(Path(wm_checkpoint).expanduser().resolve())
    if flow.get("learning_mode") == "fixed_world_model" and not (
        resume or flow.get("wm_checkpoint")
    ):
        raise ValueError("Fixed-model training requires --wm-checkpoint or --resume")
    resolved = deployment(recipe)
    validate_recipe(recipe, resolved.gym)
    rate = flow["updates_per_collect"]
    if updates is not None:
        target = math.ceil((updates + flow.get("wm_only_cycles", 0)) / rate - 1e-12)
    else:
        target = flow["collections"] if collections is None else collections
    if not 1 <= target <= flow["collections"]:
        raise ValueError("Requested target is outside the physical collection budget")
    return target, resolved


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
    corpus: Path | None = None,
    clips: list[str] | None = None,
    quaternion_order: str | None = None,
    evaluate_final: bool | None = None,
    max_wall_seconds: float | None = None,
    started_at: float | None = None,
) -> dict[str, Any]:
    """Route a motion recipe and retain one writer for the lifetime of the run."""
    import fcntl

    if started_at is None:
        started_at = time.perf_counter()
    if max_wall_seconds is not None and (
        not math.isfinite(max_wall_seconds) or max_wall_seconds <= 0
    ):
        raise ValueError("Wall budget must be finite and positive")

    recipe = compose(config, config_path.absolute().parent)
    flow = recipe["workflow"]
    if seed is not None:
        flow["seed"] = seed
    if corpus is not None:
        flow["corpus"] = str(corpus.expanduser().resolve())
    if motion is not None:
        flow["motion_path"] = str(motion.expanduser().resolve())
    if clips is not None:
        flow["clips"] = clips
    if quaternion_order is not None:
        flow["quaternion_order"] = quaternion_order
    if evaluate_final is not None:
        flow["evaluate_final"] = evaluate_final
    if eval_cap is not None:
        flow["eval_cap"] = eval_cap
    eval_cap = flow.get("eval_cap")
    target, resolved = _prepare(
        recipe,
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
        from ._training.session import TrackingSession

        session = TrackingSession(recipe, resolved, directory, resume=resume)
        try:
            if not resume and flow.get("wm_checkpoint"):
                state = torch.load(
                    recipe["workflow"]["wm_checkpoint"],
                    map_location=session.env.device,
                    weights_only=True,
                )
                learner = state["learner"] if "learner" in state else state["model"]
                session.model.load_state_dict(learner["model"])
                session.wm_source_digests = wm_source_digests(state, importing=True)
            return session.run(
                cap=eval_cap,
                target=target,
                started_at=started_at,
                max_wall_seconds=max_wall_seconds,
            )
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
    from .evaluation.runner import evaluate

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        report = evaluate(
            checkpoint,
            Path(tmp) / "evaluation.json",
            max_steps=steps,
            num_envs=args.num_envs,
            expected_robot=getattr(args, "expected_robot", None),
            reference_policy=(
                pretrained["model_id"]
                if pretrained
                else getattr(args, "reference_policy", None)
            ),
        )
        if pretrained is not None:
            report["pretrained"] = dict(pretrained)
        path = write_evaluation_report(output, report)
        if "environment_metadata" in report:
            metadata = report["environment_metadata"]
            (Path(tmp) / metadata).rename(path.parent / metadata)
        return path
