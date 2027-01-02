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

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import wandb
import yaml
from torch.utils.tensorboard import SummaryWriter

from embodichain.learning.checkpoint import atomic_write
from embodichain.learning.rl.checkpoint import (
    _checkpoint_context,
    _gym_snapshot_fingerprint,
    _resolve_resume,
    _sync_errors,
    _validate_saved_files,
)
from embodichain.learning.rl.policies import get_registered_policy_names
from embodichain.learning.rl.policy_evaluation.manifest import (
    write_run_manifest,
)
from embodichain.learning.rl.algo import (
    RolloutKind,
    build_algo,
    get_registered_algo_names,
)
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.runtime import (
    _close_environment,
    _manage_resource,
    _build_learning_environment,
    build_gym_policy_runtime,
    build_learning_policy_runtime,
)
from embodichain.learning.rl.routing import get_trainer_class
from embodichain.learning.rl.utils.trainer import Trainer
from embodichain.utils import logger, set_seed
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config
from embodichain.utils.module_utils import find_function_from_modules

_CAMERA_RECORDERS = {"record_camera_data", "record_camera_data_async"}


def _seed_training_rng(seed: int, device: torch.device) -> None:
    """Seed policy/trainer RNGs without changing deterministic-kernel settings."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Arguments excluding the command name. Uses ``sys.argv`` when
            omitted.

    Returns:
        Parsed training arguments.
    """
    parser = argparse.ArgumentParser(
        prog="embodichain train-rl",
        description="Train an RL agent from a JSON or YAML config.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to training config file (.json, .yaml, or .yml).",
    )
    parser.add_argument(
        "--gym-config",
        help="Bind an agent with trainer.gym_config: null to a deployment.",
    )
    parser.add_argument(
        "--distributed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable multi-GPU distributed training",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        default=False,
        help=(
            "Enable per-section time profiling of gym env reset/step "
            "(report on env.close()). Requires trainer.gym_config."
        ),
    )
    parser.add_argument(
        "--profile_output",
        type=str,
        default=None,
        help="Dump the profiling report as JSON on env.close() (requires --profile).",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume a checkpoint file, or latest/best selected from --run.",
    )
    parser.add_argument(
        "--run",
        type=str,
        default=None,
        help="Source run directory for --resume latest/best.",
    )
    parser.add_argument(
        "--resume-scheduler",
        choices=("restore", "restart"),
        default="restore",
        help="Restore the saved LR curve, or restart it with the current config.",
    )
    workflow = parser.add_argument_group("Task-owned workflows")
    workflow.add_argument(
        "--output", type=Path, help="Run directory for a workflow recipe."
    )
    workflow.add_argument(
        "--updates",
        type=int,
        help="Absolute policy update target, including resumed updates.",
    )
    workflow.add_argument("--num-envs", type=int, help="Override workflow batch sizes.")
    workflow.add_argument(
        "--eval-cap", type=int, help="Bound a diagnostic tracking evaluation in frames."
    )
    workflow.add_argument(
        "--wm-checkpoint", type=Path, help="Initialize G1 world-model weights."
    )
    args = parser.parse_args(argv)
    if args.resume in {"latest", "best"} and args.run is None:
        parser.error("--resume latest/best requires --run")
    if args.run is not None and args.resume not in {"latest", "best"}:
        parser.error("--run requires --resume latest/best")
    if args.resume is None and args.resume_scheduler != "restore":
        parser.error("--resume-scheduler requires --resume")
    return args


def _resolve_profile_output(
    path: str | None,
    *,
    rank: int,
    world_size: int,
) -> str | None:
    if path is None or world_size <= 1:
        return path
    output = Path(path)
    return str(output.with_name(f"{output.stem}_rank{rank}{output.suffix}"))


def _event_params(
    event_info: dict,
    *,
    run_base: str | Path,
    phase: str,
) -> dict:
    """Place default camera recordings under the current training run."""
    params = dict(event_info.get("params", {}))
    function_name = str(event_info.get("func", "")).rsplit(".", 1)[-1]
    if function_name in _CAMERA_RECORDERS:
        params.setdefault("save_path", str(Path(run_base) / "videos" / phase))
    return params


def _differentiable_config(
    trainer_cfg: dict,
    seed: int,
    checkpoint_dir: str | Path,
    exp_name: str,
    eval_freq: int,
    eval_seed: int,
    use_wandb: bool,
) -> DifferentiableTrainerCfg:
    """Decode the same BPTT and Grad-AdvDR options for both environment routes."""
    segment_length = int(trainer_cfg.get("segment_length", 16))
    raw_update_horizon = trainer_cfg.get("update_horizon")
    update_horizon = (
        segment_length if raw_update_horizon is None else int(raw_update_horizon)
    )
    from .adversarial_dr import AdversarialDRCfg

    adversarial = trainer_cfg.get("adversarial_dr")
    if adversarial is not None and not isinstance(
        adversarial, (Mapping, AdversarialDRCfg)
    ):
        raise TypeError(
            "trainer.adversarial_dr must be a mapping, AdversarialDRCfg, or null."
        )
    bptt_options = trainer_cfg.get("bptt_options")
    if bptt_options is not None and not isinstance(bptt_options, Mapping):
        raise TypeError("trainer.bptt_options must be a mapping or null.")
    return DifferentiableTrainerCfg(
        adversarial_dr=(
            AdversarialDRCfg(**adversarial)
            if isinstance(adversarial, Mapping)
            else adversarial
        ),
        bptt_options=dict(bptt_options) if bptt_options is not None else None,
        use_cuda_graph=bool(trainer_cfg.get("use_cuda_graph", False)),
        segment_length=segment_length,
        update_horizon=update_horizon,
        rollout_mode=str(trainer_cfg.get("rollout_mode", "segmented")),
        gradient_accumulation_steps=int(
            trainer_cfg.get("gradient_accumulation_steps", 1)
        ),
        deterministic_actions=bool(trainer_cfg.get("deterministic_actions", False)),
        clip_actions_to_space=bool(trainer_cfg.get("clip_actions_to_space", False)),
        action_adjoint_max_norm=float(trainer_cfg.get("action_adjoint_max_norm", 0.0)),
        action_adjoint_clip_quantile=float(
            trainer_cfg.get("action_adjoint_clip_quantile", 0.0)
        ),
        normalize_observations=bool(trainer_cfg.get("normalize_observations", False)),
        random_initial_episode_progress=bool(
            trainer_cfg.get("random_initial_episode_progress", False)
        ),
        rollout_seed=seed,
        checkpoint_dir=str(checkpoint_dir),
        experiment_name=exp_name,
        save_frequency_updates=int(trainer_cfg.get("save_frequency_updates", 0)),
        eval_frequency_steps=eval_freq,
        num_eval_episodes=int(trainer_cfg.get("num_eval_episodes", 5)),
        eval_seed=eval_seed,
        use_wandb=use_wandb,
        best_eval_metric=trainer_cfg.get("best_eval_metric", "eval/avg_reward"),
        best_eval_mode=trainer_cfg.get("best_eval_mode", "max"),
    )


def _optional_seed(trainer_cfg: Mapping[str, Any], key: str) -> int | None:
    value = trainer_cfg.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"trainer.{key} must be an integer when set, got {value!r}.")
    return int(value)


def _train_learning_env(
    cfg_data: dict,
    *,
    config_path: str | Path,
    distributed: bool | None,
    profile: bool = False,
    resume: str | Path | None = None,
    run: str | Path | None = None,
    resume_scheduler: str = "restore",
    stop_on_checkpoint: Callable[[Path, int], bool] | None = None,
) -> dict[str, object]:
    """Train a lightweight registered environment through the unified CLI."""
    if profile:
        raise ValueError(
            "--profile requires trainer.gym_config; learning_env is unsupported."
        )
    trainer_cfg = cfg_data["trainer"]
    algorithm_block = cfg_data["algorithm"]
    distributed = (
        bool(trainer_cfg.get("distributed", False))
        if distributed is None
        else distributed
    )
    if distributed:
        raise ValueError(
            "Learning environments do not yet support distributed training."
        )

    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )

    discover_task_packages()
    execute_init_hooks()
    seed = int(trainer_cfg.get("seed", 1))
    model_seed = _optional_seed(trainer_cfg, "model_seed")
    rollout_seed = _optional_seed(trainer_cfg, "rollout_seed")
    effective_rollout_seed = seed if rollout_seed is None else rollout_seed
    effective_model_seed = (
        None
        if (model_seed is None and rollout_seed is None)
        else (seed if model_seed is None else model_seed)
    )
    device = torch.device(trainer_cfg.get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    set_seed(
        effective_rollout_seed,
        deterministic=bool(trainer_cfg.get("torch_deterministic", False)),
    )

    num_envs = int(trainer_cfg.get("num_envs", 64))
    with ExitStack() as resources:
        runtime = build_learning_policy_runtime(
            cfg_data,
            num_envs=num_envs,
            device=device,
            **(
                {"policy_seed": effective_model_seed}
                if effective_model_seed is not None
                else {}
            ),
        )
        _manage_resource(resources, runtime.close, "training environment")
        env = runtime.env
        policy = runtime.policy
        env_name = runtime.env_id
        if model_seed is not None or rollout_seed is not None:
            set_seed(
                effective_rollout_seed,
                deterministic=bool(trainer_cfg.get("torch_deterministic", False)),
            )

        enable_eval = bool(trainer_cfg.get("enable_eval", False))
        eval_env = None
        if enable_eval:
            _eval_name, eval_env = _build_learning_environment(
                cfg_data,
                num_envs=int(trainer_cfg.get("num_eval_envs", 16)),
                device=device,
            )
            _manage_resource(
                resources,
                lambda: _close_environment(eval_env),
                "evaluation environment",
            )

        algorithm = build_algo(
            algorithm_block["name"],
            dict(algorithm_block.get("cfg", {})),
            policy,
            device,
        )
        trainer_class = get_trainer_class(algorithm)

        exp_name = trainer_cfg.get("exp_name", f"{env_name}_{algorithm_block['name']}")
        run_stamp = (
            f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}"
        )
        run_base = Path("outputs") / f"{exp_name}_{run_stamp}"
        log_dir = run_base / "logs" / exp_name
        checkpoint_dir = run_base / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(str(log_dir))
        _manage_resource(resources, writer.close, "summary writer")
        use_wandb = bool(trainer_cfg.get("use_wandb", False))
        if use_wandb:
            tracking_run = wandb.run
            if tracking_run is None:
                tracking_run = wandb.init(
                    project=trainer_cfg.get(
                        "wandb_project_name", "embodichain-generic"
                    ),
                    name=exp_name,
                    config=cfg_data,
                )
                if tracking_run is not None:
                    _manage_resource(resources, tracking_run.finish, "WandB run")

        eval_freq = int(trainer_cfg.get("eval_freq", 0)) if enable_eval else 0
        eval_seed = int(trainer_cfg.get("eval_seed", seed + 10_000))
        iterations = int(trainer_cfg.get("iterations", 250))
        if trainer_class is DifferentiableTrainer:
            diff_cfg = _differentiable_config(
                trainer_cfg,
                effective_rollout_seed,
                checkpoint_dir,
                exp_name,
                eval_freq,
                eval_seed,
                use_wandb,
            )
            trainer = DifferentiableTrainer(
                cfg=diff_cfg,
                env=env,
                policy=policy,
                algorithm=algorithm,
                writer=writer,
                eval_env=eval_env,
            )
        else:
            buffer_size = int(
                trainer_cfg.get("buffer_size", trainer_cfg.get("rollout_steps", 256))
            )
            trainer = Trainer(
                policy=policy,
                env=env,
                algorithm=algorithm,
                buffer_size=buffer_size,
                writer=writer,
                eval_freq=eval_freq,
                save_freq=int(trainer_cfg.get("save_freq", 0)),
                checkpoint_dir=str(checkpoint_dir),
                exp_name=exp_name,
                use_wandb=use_wandb,
                eval_env=eval_env,
                num_eval_episodes=int(trainer_cfg.get("num_eval_episodes", 5)),
                eval_seed=eval_seed,
                best_eval_metric=trainer_cfg.get("best_eval_metric", "eval/avg_reward"),
                best_eval_mode=trainer_cfg.get("best_eval_mode", "max"),
                save_frequency_updates=int(
                    trainer_cfg.get("save_frequency_updates", 0)
                ),
                random_initial_episode_progress=bool(
                    trainer_cfg.get("random_initial_episode_progress", False)
                ),
            )
        _configure_checkpoints(
            trainer,
            cfg_data,
            config_path,
            run_base,
            stop_on_checkpoint=stop_on_checkpoint,
        )
        _resume_training(trainer, resume, run, resume_scheduler)
        if trainer_class is DifferentiableTrainer:
            _train_differentiable(trainer, trainer_cfg, iterations)
        else:
            trainer.train(
                int(
                    trainer_cfg.get(
                        "total_timesteps", iterations * buffer_size * num_envs
                    )
                )
            )
        _save_final_checkpoint(trainer)
        summary = trainer.get_summary()
        return summary


def _train_differentiable(
    trainer: DifferentiableTrainer, trainer_cfg: dict, iterations: int
) -> None:
    """Use the same absolute budget for lightweight and Gym rollouts."""
    total_timesteps = trainer_cfg.get("total_timesteps")
    if total_timesteps is not None:
        trainer.train(total_timesteps=int(total_timesteps))
    else:
        trainer.train(total_updates=iterations)


def train_from_config(
    config_path: str,
    distributed: bool | None = None,
    *,
    profile: bool = False,
    profile_output: str | None = None,
    resume: str | Path | None = None,
    run: str | Path | None = None,
    resume_scheduler: str = "restore",
    output: str | Path | None = None,
    updates: int | None = None,
    num_envs: int | None = None,
    eval_cap: int | None = None,
    wm_checkpoint: str | Path | None = None,
    gym_config: str | Path | None = None,
    stop_on_checkpoint: Callable[[Path, int], bool] | None = None,
) -> dict[str, object] | None:
    """Run training from a config file path.

    Args:
        config_path: Path to the training config file (.json, .yaml, or .yml).
        distributed: If True, run multi-GPU distributed training.
            If None, use trainer.distributed from config.
        profile: Enable gym ``EnvProfiler`` on the training environment.
        profile_output: Optional JSON dump path for the profiling report.
        resume: Checkpoint file, or latest/best selected from run.
        run: Source run directory when resume selects latest/best.
        resume_scheduler: Restore the saved LR curve or restart the configured
            curve with optimizer momentum retained.
        output: Output directory for a registered workflow.
        updates: Absolute policy update target for a workflow.
        num_envs: Optional workflow batch override.
        eval_cap: Diagnostic evaluation limit in frames.
        wm_checkpoint: Initial world model for a compatible workflow.
        gym_config: Deployment for a workflow template with an unbound Gym config.
        stop_on_checkpoint: Single-device callback receiving each committed checkpoint
            path and transition count, including the final save. Return true to end
            training at that update. Registered workflows are unsupported.

    Returns:
        The trainer summary for lightweight or differentiable simulator
        training, or ``None`` for standard simulator training.
    """
    if profile_output is not None and not profile:
        raise ValueError("--profile_output requires --profile.")

    if resume_scheduler not in {"restore", "restart"}:
        raise ValueError("resume_scheduler must be 'restore' or 'restart'.")
    if resume is None and resume_scheduler != "restore":
        raise ValueError("resume_scheduler restart requires resume.")
    if resume is None and run is not None:
        raise ValueError("run requires resume latest/best.")
    config_path = str(resolve_config_path(config_path).absolute())
    cfg_data = load_config(config_path)

    from ._workflows import resolve_workflow

    trainer_cfg = cfg_data["trainer"]
    workflow = resolve_workflow(cfg_data)
    if stop_on_checkpoint is not None and (
        workflow is not None
        or (
            distributed
            if distributed is not None
            else trainer_cfg.get("distributed", False)
        )
    ):
        raise ValueError("stop_on_checkpoint requires single-device trainer execution.")
    if gym_config is not None:
        if trainer_cfg.get("gym_config", False) is not None:
            raise ValueError(
                "--gym-config requires an agent with trainer.gym_config: null"
            )
        trainer_cfg["gym_config"] = str(resolve_config_path(gym_config).absolute())
    elif trainer_cfg.get("gym_config", False) is None:
        raise ValueError("Bind this agent to a deployment with --gym-config")
    if workflow is not None:
        if (
            profile
            or resume_scheduler != "restore"
            or (
                distributed
                if distributed is not None
                else trainer_cfg.get("distributed", False)
            )
        ):
            raise ValueError(
                "The selected workflow requires single-device training without profiling or scheduler restart."
            )
        return workflow.train(
            cfg_data,
            config_path=Path(config_path),
            output=output,
            resume=_resolve_resume(resume, run),
            updates=updates,
            num_envs=num_envs,
            eval_cap=eval_cap,
            wm_checkpoint=wm_checkpoint,
        )
    if any(v is not None for v in (output, updates, num_envs, eval_cap, wm_checkpoint)):
        raise ValueError("Workflow overrides require a registered workflow recipe")
    if "learning_env" in trainer_cfg:
        if "gym_config" in trainer_cfg:
            raise ValueError(
                "Select exactly one of trainer.learning_env and trainer.gym_config."
            )
        return _train_learning_env(
            cfg_data,
            config_path=config_path,
            distributed=distributed,
            profile=profile,
            stop_on_checkpoint=stop_on_checkpoint,
            resume=resume,
            run=run,
            resume_scheduler=resume_scheduler,
        )
    from embodichain.lab.gym.envs.managers.cfg import EventCfg
    from embodichain.lab.gym.utils.profiler import EnvProfilerCfg
    from embodichain.lab.gym.utils.registration import build_env

    policy_block = cfg_data["policy"]
    algo_block = cfg_data["algorithm"]

    if distributed is None:
        distributed = bool(trainer_cfg.get("distributed", False))

    with ExitStack() as resources:
        rank = 0
        world_size = 1
        local_rank = 0
        if distributed:
            if not torch.distributed.is_available():
                raise RuntimeError(
                    "Distributed training requested but torch.distributed is not available."
                )
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "Distributed training with NCCL backend requires CUDA, "
                    "but torch.cuda.is_available() is False."
                )
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            if local_rank < 0 or local_rank >= torch.cuda.device_count():
                raise ValueError(
                    f"LOCAL_RANK {local_rank} is out of range "
                    f"(available GPUs: {torch.cuda.device_count()})."
                )
            torch.cuda.set_device(local_rank)
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(backend="nccl")
                _manage_resource(
                    resources,
                    torch.distributed.destroy_process_group,
                    "distributed process group",
                )
            rank = torch.distributed.get_rank()
            world_size = torch.distributed.get_world_size()

        exp_name = trainer_cfg.get("exp_name", "generic_exp")
        seed = int(trainer_cfg.get("seed", 1))
        model_seed = _optional_seed(trainer_cfg, "model_seed")
        rollout_seed = _optional_seed(trainer_cfg, "rollout_seed")
        device_str = trainer_cfg.get("device", "cpu")
        if distributed:
            device_str = f"cuda:{local_rank}"
        iterations = int(trainer_cfg.get("iterations", 250))
        buffer_size = int(
            trainer_cfg.get("buffer_size", trainer_cfg.get("rollout_steps", 2048))
        )
        enable_eval = bool(trainer_cfg.get("enable_eval", False))
        eval_freq = int(trainer_cfg.get("eval_freq", 10000))
        save_freq = int(
            trainer_cfg.get(
                "save_freq", 0 if "save_frequency_updates" in trainer_cfg else 50000
            )
        )
        num_eval_episodes = int(trainer_cfg.get("num_eval_episodes", 5))
        eval_seed = int(trainer_cfg.get("eval_seed", seed + 10_000))
        headless = bool(trainer_cfg.get("headless", True))
        renderer = trainer_cfg.get("renderer")
        gpu_id = int(trainer_cfg.get("gpu_id", 0))
        num_envs = trainer_cfg.get("num_envs", None)
        wandb_project_name = trainer_cfg.get(
            "wandb_project_name", "embodichain-generic"
        )

        if not isinstance(device_str, str):
            raise ValueError(
                f"runtime.device must be a string such as 'cpu' or 'cuda:0'. Got: {device_str!r}"
            )
        try:
            device = torch.device(device_str)
        except RuntimeError as exc:
            raise ValueError(
                f"Failed to parse runtime.device='{device_str}': {exc}"
            ) from exc

        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError(
                    "CUDA device requested but torch.cuda.is_available() is False."
                )
            index = (
                device.index
                if device.index is not None
                else torch.cuda.current_device()
            )
            device_count = torch.cuda.device_count()
            if index < 0 or index >= device_count:
                raise ValueError(
                    f"CUDA device index {index} is out of range (available devices: {device_count})."
                )
            torch.cuda.set_device(index)
            device = torch.device(f"cuda:{index}")
        elif device.type != "cpu":
            raise ValueError(f"Unsupported device type: {device}")
        if rank == 0:
            logger.log_info(f"Device: {device}")
        if distributed and rank == 0:
            logger.log_info(f"Distributed training: world_size={world_size}")

        effective_seed = (seed if rollout_seed is None else rollout_seed) + rank
        effective_model_seed = (
            None
            if (model_seed is None and rollout_seed is None)
            else (seed if model_seed is None else model_seed) + rank
        )
        _seed_training_rng(effective_seed, device)
        torch.backends.cudnn.deterministic = True

        if distributed:
            run_stamp = (
                f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}"
                if rank == 0
                else None
            )
            run_stamp_list = [run_stamp]
            torch.distributed.broadcast_object_list(run_stamp_list, src=0)
            run_stamp = run_stamp_list[0]
        else:
            run_stamp = (
                f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}"
            )
        run_base = os.path.join("outputs", f"{exp_name}_{run_stamp}")
        log_dir = os.path.join(run_base, "logs")
        checkpoint_dir = os.path.join(run_base, "checkpoints")
        if rank == 0:
            os.makedirs(log_dir, exist_ok=True)
            os.makedirs(checkpoint_dir, exist_ok=True)
        writer = SummaryWriter(f"{log_dir}/{exp_name}") if rank == 0 else None
        if writer is not None:
            _manage_resource(resources, writer.close, "summary writer")

        use_wandb = trainer_cfg.get("use_wandb", False)
        if use_wandb and rank == 0:
            tracking_run = wandb.run
            if tracking_run is None:
                tracking_run = wandb.init(
                    project=wandb_project_name, name=exp_name, config=cfg_data
                )
                if tracking_run is not None:
                    _manage_resource(
                        resources, tracking_run.finish, "WandB run", ignore_failure=True
                    )

        if rank == 0:
            logger.log_info(f"Current working directory: {Path.cwd()}")

        profiler = (
            EnvProfilerCfg(
                enable_time=True,
                output_path=_resolve_profile_output(
                    profile_output,
                    rank=rank,
                    world_size=world_size,
                ),
            )
            if profile
            else None
        )
        # Resolve active event callables before constructing the first World.
        event_modules = [
            "embodichain.lab.gym.envs.managers.randomization",
            "embodichain.lab.gym.envs.managers.record",
            "embodichain.lab.gym.envs.managers.events",
        ]
        events_dict = trainer_cfg.get("events", {})
        train_event_cfg = {}
        eval_event_cfg = {}
        for phase, event_cfg in (("train", train_event_cfg), ("eval", eval_event_cfg)):
            if phase == "eval" and not (enable_eval and rank == 0):
                continue
            for event_name, event_info in events_dict.get(phase, {}).items():
                event_func_str = event_info.get("func")
                mode = event_info.get("mode", "interval")
                params = _event_params(event_info, run_base=run_base, phase=phase)
                interval_step = event_info.get("interval_step", 1)
                event_func = find_function_from_modules(
                    event_func_str, event_modules, raise_if_not_found=True
                )
                event_cfg[event_name] = EventCfg(
                    func=event_func,
                    mode=mode,
                    params=params,
                    interval_step=interval_step,
                    is_global=event_info.get("is_global", False),
                )
        runtime = build_gym_policy_runtime(
            cfg_data,
            device=device,
            num_envs=num_envs,
            headless=headless,
            renderer=renderer,
            gpu_id=gpu_id,
            seed=effective_seed,
            **(
                {"policy_seed": effective_model_seed}
                if effective_model_seed is not None
                else {}
            ),
            config_dir=Path(config_path).parent,
            profiler=profiler,
            trainer_events=(*train_event_cfg.values(), *eval_event_cfg.values()),
        )
        _manage_resource(
            resources, runtime.close, "training environment", ignore_failure=True
        )
        env = runtime.env
        policy = runtime.policy
        gym_config_path = runtime.gym_config_path
        gym_config_data = runtime.gym_config
        gym_env_cfg = runtime.env_cfg
        if gym_config_path is None or gym_config_data is None or gym_env_cfg is None:
            raise RuntimeError("Simulator Policy runtime is missing task configuration")
        if rank == 0:
            logger.log_info(
                f"Loaded gym_config from {gym_config_path} (env_id={gym_config_data['id']}, num_envs={gym_env_cfg.num_envs}, headless={gym_env_cfg.sim_cfg.headless}, renderer={gym_env_cfg.sim_cfg.render_cfg.renderer}, device={gym_env_cfg.sim_cfg.device})"
            )

        eval_env = None
        num_eval_envs = trainer_cfg.get("num_eval_envs", 4)
        if enable_eval and rank == 0:
            eval_gym_env_cfg = deepcopy(gym_env_cfg)
            eval_gym_env_cfg.num_envs = int(num_eval_envs)
            eval_gym_env_cfg.seed = eval_seed
            eval_gym_env_cfg.sim_cfg.headless = True
            eval_gym_env_cfg.profiler = None
            eval_env = build_env(gym_config_data["id"], base_env_cfg=eval_gym_env_cfg)
            _manage_resource(
                resources,
                lambda: _close_environment(eval_env),
                "evaluation environment",
                ignore_failure=True,
            )
            logger.log_info(
                f"Evaluation environment created (num_envs={num_eval_envs}, headless=True)"
            )

        # Start training draws from the rank seed after environment/policy setup.
        _seed_training_rng(effective_seed, device)

        policy_name = policy_block["name"]

        algo_name = algo_block["name"].lower()
        algo_cfg = algo_block["cfg"]
        algo = build_algo(
            algo_name,
            algo_cfg,
            policy,
            device,
            distributed=distributed,
        )
        differentiable = algo.rollout_kind is RolloutKind.DIFFERENTIABLE
        if differentiable:
            from .env import DifferentiableEnvProtocol, _differentiation_spec

            if _differentiation_spec(env) is None or not isinstance(
                env, DifferentiableEnvProtocol
            ):
                raise ValueError(
                    "Differentiable algorithms require trainer.learning_env or a differentiable Gym task."
                )
            if distributed or train_event_cfg or eval_event_cfg:
                raise ValueError(
                    "Differentiable Gym training does not support distributed mode or trainer events."
                )
            trainer = DifferentiableTrainer(
                cfg=_differentiable_config(
                    trainer_cfg,
                    effective_seed,
                    checkpoint_dir,
                    exp_name,
                    eval_freq if enable_eval else 0,
                    eval_seed,
                    use_wandb,
                ),
                policy=policy,
                env=env,
                algorithm=algo,
                writer=writer,
                eval_env=eval_env,
            )
        else:
            if getattr(gym_env_cfg, "differentiation", None) is not None and (
                distributed or train_event_cfg or eval_event_cfg
            ):
                raise ValueError(
                    "Managed differentiable Gym training does not support distributed mode or trainer events."
                )
            trainer = Trainer(
                policy=policy,
                env=env,
                algorithm=algo,
                buffer_size=buffer_size,
                writer=writer,
                eval_freq=eval_freq if enable_eval else 0,
                save_freq=save_freq,
                save_frequency_updates=int(
                    trainer_cfg.get("save_frequency_updates", 0)
                ),
                random_initial_episode_progress=bool(
                    trainer_cfg.get("random_initial_episode_progress", False)
                ),
                checkpoint_dir=checkpoint_dir,
                exp_name=exp_name,
                use_wandb=use_wandb,
                eval_env=eval_env,
                event_cfg=train_event_cfg,
                eval_event_cfg=eval_event_cfg if (enable_eval and rank == 0) else {},
                num_eval_episodes=num_eval_episodes,
                distributed=distributed,
                rank=rank,
                world_size=world_size,
                eval_seed=eval_seed,
                best_eval_metric=trainer_cfg.get("best_eval_metric", "eval/avg_reward"),
                best_eval_mode=trainer_cfg.get("best_eval_mode", "max"),
            )

        if rank == 0:
            logger.log_info("Generic training initialized")
            logger.log_info(f"Task: {type(env).__name__}")
            logger.log_info(
                f"Policy: {policy_name} (available: {get_registered_policy_names()})"
            )
            logger.log_info(
                f"Algorithm: {algo_name} (available: {get_registered_algo_names()})"
            )

        total_steps = int(iterations * buffer_size * env.num_envs * world_size)
        if differentiable:
            logger.log_info(
                f"Differentiable training with {trainer.bptt_strategy.canonical_mode}"
            )
        elif rank == 0:
            logger.log_info(
                f"Total steps: {total_steps} (iterations≈{iterations}, world_size={world_size})"
            )

        try:
            _configure_checkpoints(
                trainer,
                cfg_data,
                config_path,
                run_base,
                gym_config=gym_config_path,
                gym_data=gym_config_data,
                stop_on_checkpoint=stop_on_checkpoint,
            )
            _resume_training(trainer, resume, run, resume_scheduler)
            if differentiable:
                _train_differentiable(trainer, trainer_cfg, iterations)
            else:
                trainer.train(total_steps)
            _save_final_checkpoint(trainer)
            if differentiable:
                return trainer.get_summary()
        except KeyboardInterrupt:
            if rank == 0:
                logger.log_info("Training interrupted by user")
    if rank == 0:
        logger.log_info("Training finished")


def _freeze_gym_config(gym_data: dict, source_path: str | Path) -> dict:
    """Freeze reusable physical components before relocating a task config.

    Relative component and local asset paths belong to the original deployment,
    not the run's ``configs`` directory. Configured Task Programs retain their
    selectors because embodiment selection also carries semantic skill metadata.
    """
    from embodichain.lab.gym.utils.composition import resolve_gym_components

    base_dir = resolve_config_path(source_path).absolute().parent
    resolved = resolve_gym_components(gym_data, base_dir=base_dir).config
    if "task_program" not in gym_data:
        return resolved

    from embodichain.lab.task_program.integrations._configured_composition import (
        _resolve_task_program_components,
    )
    from embodichain.utils.config_paths import resolve_component_path

    def owned_selector(value: str | dict, *, category: str | None = None) -> str | dict:
        if isinstance(value, str):
            if category is not None:
                return str(
                    resolve_component_path(
                        value, category=category, base_dir=base_dir
                    ).resolve()
                )
            return str(resolve_config_path(value, base_dir=base_dir).resolve())
        selected = deepcopy(value)
        for name in ("component", "default", "newton", "variants"):
            if name in selected:
                selected[name] = owned_selector(selected[name], category=category)
        return selected

    # Embodiment selectors also own semantic skill metadata. Retain them while
    # fixing their owner, rather than flattening away that information.
    frozen = deepcopy(gym_data)
    for name in frozen.keys() & resolved.keys():
        frozen[name] = resolved[name]
    for name in ("environment", "embodiment", "scene", "evaluation", "objective"):
        if name in frozen:
            frozen[name] = owned_selector(
                frozen[name],
                category="embodiments" if name == "embodiment" else None,
            )
    _, integration, policy = _resolve_task_program_components(
        gym_data["task_program"], base_dir=base_dir
    )
    # Resolve integration resources from their owner and preserve program tuning
    # when rebasing the file reference for the saved config directory.
    frozen["task_program"].update(
        program=owned_selector(gym_data["task_program"]["program"]),
        integration={"inline": integration},
        execution_policy={"inline": policy},
    )
    return frozen


def _configure_checkpoints(
    trainer,
    cfg_data: dict,
    config_path: str | Path,
    run_base: str | Path,
    *,
    gym_config: str | Path | None = None,
    gym_data: dict | None = None,
    stop_on_checkpoint: Callable[[Path, int], bool] | None = None,
) -> None:
    trainer._checkpoint_context = deepcopy(_checkpoint_context(cfg_data, gym_data))
    trainer._checkpoint_config = deepcopy(cfg_data)
    trainer._checkpoint_gym_snapshot_hash = None
    error = None
    try:
        if getattr(trainer, "rank", 0) == 0:
            _configure_checkpoint_files(
                trainer,
                config_path,
                run_base,
                gym_config=gym_config,
                gym_data=gym_data,
                stop_on_checkpoint=stop_on_checkpoint,
            )
    except Exception as exc:
        error = exc
    _sync_errors(error, getattr(trainer, "distributed", False))


def _configure_checkpoint_files(
    trainer,
    config_path: str | Path,
    run_base: str | Path,
    *,
    gym_config: str | Path | None,
    gym_data: dict | None,
    stop_on_checkpoint: Callable[[Path, int], bool] | None = None,
) -> None:
    """Prepare rank-zero snapshot files before the shared error barrier."""
    trainer._checkpoint_run = Path(run_base)
    config_dir = Path(run_base) / "configs"
    train_path = config_dir / f"train{Path(config_path).suffix.lower() or '.yaml'}"
    gym_path = (
        config_dir / f"gym{Path(gym_config or 'gym.yaml').suffix.lower() or '.yaml'}"
        if gym_data is not None
        else None
    )
    snapshots = {train_path: trainer._checkpoint_config}
    if gym_path is not None:
        frozen_gym = _freeze_gym_config(gym_data, gym_config or config_path)
        environment = getattr(trainer, "env", None)
        environment = getattr(environment, "unwrapped", environment)
        operation = getattr(getattr(environment, "cfg", None), "resource_export", None)
        if operation is not None:
            from embodichain.utils.string import string_to_callable

            operation.validate()
            export_gym_config = (
                string_to_callable(operation.func)
                if isinstance(operation.func, str)
                else operation.func
            )
            config_dir.mkdir(parents=True, exist_ok=True)
            frozen_gym = export_gym_config(
                environment, frozen_gym, config_dir, **operation.params
            )
            if not isinstance(frozen_gym, dict):
                raise TypeError("resource_export must return a Gym configuration dict.")
        frozen_gym = deepcopy(frozen_gym)
        effective_cfg = getattr(environment, "cfg", None)
        if (
            getattr(getattr(effective_cfg, "rl_task", None), "reward_composition", None)
            is not None
        ):
            from embodichain.lab.gym.envs.managers.reward_composition import (
                _snapshot_reward_composition,
            )

            root = frozen_gym.setdefault("rl_task", {})
            if effective_cfg.rl_task.skill is not None:
                root["skill"] = deepcopy(
                    effective_cfg.observations.skill_objective_standalone.params[
                        "objective"
                    ]
                )
            root["reward_composition"] = _snapshot_reward_composition(
                effective_cfg, root.get("reward_composition")
            )
        trainer._checkpoint_gym_snapshot_hash = _gym_snapshot_fingerprint(frozen_gym)
        snapshots[gym_path] = frozen_gym

    def update_manifest(summary: dict) -> None:
        for path, data in snapshots.items():
            contents = (
                json.dumps(data, indent=2)
                if path.suffix == ".json"
                else yaml.safe_dump(data, sort_keys=False)
            ).encode("utf-8")
            atomic_write(path, lambda stream: stream.write(contents))
        snapshots.clear()
        write_run_manifest(
            run_base,
            train_config=train_path,
            gym_config=gym_path,
            latest_checkpoint=summary["latest_checkpoint_path"],
            best_checkpoint=summary["best_checkpoint_path"],
        )

        if stop_on_checkpoint is not None:
            trainer._checkpoint_stop_requested = stop_on_checkpoint(
                Path(summary["latest_checkpoint_path"]).resolve(),
                int(summary["global_step"]),
            )

    trainer._checkpoint_callback = update_manifest


def _save_final_checkpoint(trainer) -> None:
    """Write the final update only if periodic/best saving has not written it."""
    if getattr(trainer, "_last_saved_update", None) != trainer.num_updates:
        trainer.save_checkpoint()
        return
    error = None
    if getattr(trainer, "rank", 0) == 0:
        try:
            _validate_saved_files(trainer)
        except Exception as exc:
            error = exc
    _sync_errors(error, getattr(trainer, "distributed", False))


def _resume_training(trainer, resume, run, scheduler: str) -> None:
    error = None
    path = None
    try:
        path = _resolve_resume(resume, run)
    except Exception as exc:
        error = exc
    _sync_errors(error, getattr(trainer, "distributed", False))
    if path is not None:
        trainer.load_checkpoint(path, resume_scheduler=scheduler)
        if getattr(trainer, "rank", 0) == 0:
            logger.log_info(
                f"Resumed step={trainer.global_step}, updates={trainer.num_updates}, "
                f"learning_rate={trainer.algorithm.current_learning_rate():.6g}, "
                f"scheduler={scheduler}"
            )


def cli(argv: Sequence[str] | None = None) -> None:
    """Command-line interface for RL training.

    Parses CLI arguments and launches training from a config file.

    Task packages are discovered (and init hooks executed) before training so
    that task environments registered in separate packages (e.g.
    ``embodichain.extensions.tasks``) are available to ``build_env``. This mirrors the
    ``run_task`` CLI.
    """
    args = parse_args(argv)

    # Discover all installed task packages and run init hooks (register custom
    # manager modules / asset resolvers) before building any environment.
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )

    discover_task_packages()
    execute_init_hooks()

    train_from_config(
        args.config,
        distributed=args.distributed,
        profile=args.profile,
        profile_output=args.profile_output,
        resume=args.resume,
        run=args.run,
        resume_scheduler=args.resume_scheduler,
        output=args.output,
        updates=args.updates,
        num_envs=args.num_envs,
        eval_cap=args.eval_cap,
        wm_checkpoint=args.wm_checkpoint,
        gym_config=args.gym_config,
    )


if __name__ == "__main__":
    cli()


__all__ = ["cli", "parse_args", "train_from_config"]
