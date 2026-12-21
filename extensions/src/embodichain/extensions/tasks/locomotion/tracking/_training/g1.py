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

"""Train a G1 motion policy through measured dynamics and shared APG Actor-Critic."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

import torch
import yaml
from embodichain.data import get_data_path
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from .world import OnlineWorld, build_algorithm
from .loop import run_loop, save_json, save_weights
from .checkpoint import capture_training, restore_training, validate_training
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.runtime import build_learning_policy_runtime
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config
from embodichain.extensions.models.dynamics.rwm import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
)
from embodichain.extensions.models.dynamics.rwm.robot_state import pack_robot_state
from embodichain.extensions.models.policy import (
    motion_tracking,
)  # Register tracking policy.
from embodichain.lab.gym.utils.registration import build_env
from embodichain.extensions.tasks.locomotion.tracking import (
    g1_motion,
)  # Register physical task.
from embodichain.extensions.tasks.locomotion.tracking.motion_model import (
    replay_motion_starts,
)

from .metadata import write_run_metadata
from .config import normalize_recipe, recipe_identity, validate_recipe

__all__: list[str] = []


def _load_gym(path: str, saved: dict | None) -> dict:
    """Inherit only the saved synchronization interval for packaged G1 presets."""
    gym = load_config(path)
    if not saved:
        return gym
    current = gym.get("physics_config", {}).get("solver_cfg", {})
    previous = saved.get("physics_config", {}).get("solver_cfg", {})
    solver = current.get("solver_type")
    if solver != previous.get("solver_type") or solver not in ("mujoco_warp", "dexuni"):
        return gym
    field = "physics_config.solver_cfg."
    if solver == "dexuni":
        previous = previous.get("mujoco_options", {})
        current = current.get("mujoco_options", {})
        field += "mujoco_options."
    interval = previous.get("update_data_interval")
    configured = current.get("update_data_interval")
    if interval is None or configured == interval:
        return gym
    preset = "env.dexuni.yaml" if solver == "dexuni" else "env.newton.yaml"
    default = resolve_config_path(
        f"embodichain/extensions/tasks/configs/tasks/locomotion/tracking/g1_motion/{preset}",
        base_dir=Path(__file__).parent,
    )
    if configured is None or resolve_config_path(path).resolve() != default.resolve():
        raise ValueError(
            f"{field}update_data_interval differs in {path}: saved={interval}, "
            f"current={configured}. Set update_data_interval to {interval} in "
            "the environment config or resume with the packaged G1 preset."
        )
    current["update_data_interval"] = interval
    return gym


def _optimizer_steps(optimizer: torch.optim.Optimizer) -> dict[str, int]:
    """Read actual Adam step ranges, including restored optimizer history."""
    steps = [
        int(state["step"]) for state in optimizer.state.values() if "step" in state
    ]
    return {
        "minimum": min(steps, default=0),
        "maximum": max(steps, default=0),
        "parameters_with_state": len(steps),
    }


class MotionTraining(OnlineWorld):
    """Compose G1/SuperMimic training with shared SL and differentiable RL.

    This entry fixes the kinematic world model, objective and replay schema,
    task-derived policy dimensions, and APG Actor-Critic with separate actor and
    critic optimizers. Recipe names are validated before environment allocation.
    """

    def __init__(
        self, config: dict[str, Any], output: Path, *, resume: Path | None = None
    ) -> None:
        self.invocation_started = time.perf_counter()
        self.invocation_started_at = datetime.now(timezone.utc).isoformat()
        self.sampled_peak_process_gpu_bytes = 0
        self.sampled_peak_device_used_bytes = 0
        self.config, self.output = normalize_recipe(config), output
        validate_recipe(self.config)
        config = self.workflow = self.config["workflow"]
        trainer_block = self.config["trainer"]
        if (
            config["kind"] not in ("test", "convergence")
            or config.get("learning_mode", "online")
            not in ("online", "fixed_world_model")
            or config["wm_batches"] < 0
            or (
                config.get("learning_mode", "online") == "online"
                and config["wm_batches"] == 0
            )
            or (
                config.get("learning_mode") == "fixed_world_model"
                and (config["wm_batches"] or config["warmup_updates"])
            )
            or config["lr_decay_iters"] <= 0
            or config["save_every"] < 0
            or not config["buffer_steps"]
            >= config["prefill_steps"]
            >= max(10, config["wm_horizon"])
        ):
            raise ValueError("Invalid training kind, replay capacity or update budget.")
        torch.manual_seed(config["seed"])
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = config.get("tf32", False)
        torch.backends.cudnn.allow_tf32 = config.get("tf32", False)
        # Solver synchronization is fixed when the environment is built.
        state = (
            torch.load(resume, map_location="cpu", weights_only=True) if resume else {}
        )
        saved_gym = state.get("gym_config")
        gym = _load_gym(config["collection_env"], saved_gym)
        self.evaluation_gym_config = _load_gym(
            config["evaluation_env"], state.get("evaluation_gym_config", saved_gym)
        )
        for name, environment in (
            ("collection_env", gym),
            ("evaluation_env", self.evaluation_gym_config),
        ):
            if environment.get("id") != "UnitreeG1MotionRL-v1":
                raise ValueError(
                    f"G1 motion training requires workflow.{name} to select "
                    f"UnitreeG1MotionRL-v1; got {environment.get('id')!r}."
                )
        gym["num_envs"] = config["num_envs"]
        gym["env"]["extensions"]["motion_tracking"]["clips"] = config.get("clips")
        gym["env"]["extensions"]["motion_tracking"].update(
            config.get("task_options", {})
        )
        gym["env"]["extensions"]["motion_tracking"].setdefault(
            "compile_mode", config.get("compile_mode")
        )
        self.gym_config = gym
        evaluation_options = self.evaluation_gym_config["env"]["extensions"][
            "motion_tracking"
        ]
        collection_options = gym["env"]["extensions"]["motion_tracking"]
        # The two goal layouts have identical widths but different normalizers.
        if saved_gym is not None:
            saved_options = saved_gym["env"]["extensions"]["motion_tracking"]
            collection_options["reference_displacement"] = saved_options.get(
                "reference_displacement", False
            )
        evaluation_options["reference_displacement"] = collection_options.setdefault(
            "reference_displacement", True
        )
        if (
            resolve_config_path(config["evaluation_env"]).resolve()
            == resolve_config_path(config["collection_env"]).resolve()
        ):
            evaluation_options.update(deepcopy(collection_options))
        else:
            # Independent evaluation selects its own clips, including all clips
            # when the selection is omitted. Explicit options take precedence.
            for name, value in collection_options.items():
                if name != "clips":
                    evaluation_options.setdefault(name, deepcopy(value))
        cfg = config_to_cfg(gym)
        cfg.episode_context_in_info = config.setdefault(
            "episode_context_in_info", False
        )
        cfg.init_rollout_buffer = False
        self.env = build_env(gym["id"], base_env_cfg=cfg)
        self.env.reset(seed=config["seed"])
        task = self.env.task
        device = self.env.device
        mimic = config.get("mimic")
        model_type, config_type = KinematicWorldModel, KinematicWorldModelCfg
        options = {}
        if mimic:
            from embodichain.extensions.models.dynamics.rwm._structured import (
                StructuredCfg,
                StructuredModel,
            )

            model_type, config_type = StructuredModel, StructuredCfg
            options = dict(
                hidden_norm=mimic["hidden_norm"],
                substeps=gym["physics_config"]["num_substeps"],
            )
        self.model = model_type(
            Path(cfg.robot.fpath).read_text(),
            config_type(
                **options,
                joint_names=self.env.motion_joint_names,
                resting_position=tuple(task.resting_position.cpu().tolist()),
                action_dim=task.dof,
                context_dim=task.dof + 4,
                hidden_dims=tuple(config["wm_hidden"]),
                amp_bfloat16=config["amp"],
            ),
        ).to(device)
        weights = yaml.safe_load(
            Path(__file__).with_name("world_model_weights.yaml").read_text()
        )
        w = torch.tensor(
            [weights[name] for name in self.env.motion_joint_names], device=device
        ).clamp(0.25, 4)
        w = w / w.mean()
        weights = tuple(torch.cat((w.new_ones(12), w, w)).cpu().tolist())
        self.setup_world(
            dict(
                config,
                wm_learning_rate=config["lr"],
                updates_per_collect=config["utd"],
                lr_final_fraction=config["lr_final_frac"],
                lr_decay_steps=config["lr_decay_iters"],
            ),
            seed=config["seed"],
            context_dim=task.dof + 4,
            error_weights=weights,
            extras={
                "frame": (None, torch.int64),
                "previous_action": (task.dof, torch.float32),
                "policy_action": (task.dof, torch.float32),
                "usable": (None, torch.bool),
            },
        )
        policy_block = deepcopy(self.config["policy"])
        policy_dimensions = {
            "history_dim": task.observation_dim * task.cfg.history_steps,
            "goal_dim": task.goal_dim,
            "critic_dim": self.model.feature_dim + task.goal_dim + task.dof + 5,
            "action_dim": task.dof,
        }
        for name, value in policy_dimensions.items():
            configured = policy_block.setdefault("cfg", {}).setdefault(name, value)
            if configured != value:
                raise ValueError(
                    f"Policy {name} differs from the motion task: {configured} != {value}"
                )
        runtime_config = {"trainer": deepcopy(trainer_block), "policy": policy_block}
        runtime_config["trainer"]["learning_env"].setdefault("cfg", {}).setdefault(
            "compile_mode", config.get("compile_mode")
        )
        learning_batch = int(trainer_block["num_envs"])
        self.learning_runtime = build_learning_policy_runtime(
            runtime_config,
            num_envs=learning_batch,
            device=device,
            resources={
                "model": self.model,
                "motion": self.env.motion,
                "task": task,
                "start_provider": lambda: replay_motion_starts(
                    self.replay, learning_batch, task, self.env.motion
                ),
            },
        )
        self.imagined, self.policy = (
            self.learning_runtime.env,
            self.learning_runtime.policy,
        )
        self.algorithm = build_algorithm(self.config["algorithm"], self.policy, device)
        self.ema = None
        if mimic:
            from ._mimic import HiddenMuon, Mirror

            self.mirror = Mirror(self.env.motion_joint_names, device)
            self.learner.optimizer = HiddenMuon(
                [self.model.net], config["lr"], (0.9, 0.95)
            )
            actor = self.policy.actor
            actor_group = self.algorithm.optimizer.param_groups[0]
            self.algorithm.optimizer = HiddenMuon(
                [actor.encoder, actor.decoder], actor_group["lr"], actor_group["betas"]
            )
            self.priority = None
            self.tied = None
            if mimic["name"] == "xmimic_v2":
                from ._symmetry import TiedActor, tilted_frames

                self.priority = tilted_frames(self.env.motion)
                self.tied = TiedActor(actor, self.mirror, task)
                self.algorithm.optimizer.register_step_pre_hook(
                    lambda *_: self.tied.project(gradients=True)
                )
                self.algorithm.optimizer.register_step_post_hook(
                    lambda *_: self.tied.project()
                )
            self.ema = torch.optim.swa_utils.AveragedModel(
                actor,
                use_buffers=True,
                multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(mimic["ema"]),
            )
        if config.get("compile_mode") is not None:
            self.policy.actor.compile(mode=config["compile_mode"], fullgraph=True)
        diff_cfg = {
            key: value
            for key, value in trainer_block.items()
            if key not in ("learning_env", "num_envs")
        }
        self.bind_imagination(
            DifferentiableTrainerCfg(**diff_cfg),
            self.imagined,
            self.policy,
            self.algorithm,
        )
        self.collection_steps = 0
        self.best = None
        self.training_s = 0.0
        self.construction_seconds = time.perf_counter() - self.invocation_started
        self.restore_seconds = 0.0
        self.resume_checkpoint: Path | None = None
        self.environment_metadata: str | None = None
        self.invalid_transitions = 0
        self.latest_collection = {}
        self.output.mkdir(parents=True, exist_ok=True)
        self._stream = None
        identity_gym = deepcopy(gym)
        identity_gym["env"]["extensions"]["motion_tracking"].pop("compile_mode", None)
        identity_task = self.env.motion_cfg.to_dict()
        identity_task.pop("compile_mode", None)
        self.identity = {
            "position_target_limits": "unclamped_pd",
            "gym": identity_gym,
            "task": identity_task,
            "motion": {
                "names": self.env.motion.names,
                "lengths": self.env.motion.lengths.cpu().tolist(),
                "fps": self.env.motion.fps,
                "content_digest": self.env.motion.content_digest,
            },
            "training": recipe_identity(self.config),
            "wm": self.model.cfg.to_dict(),
            "policy": self.policy.cfg.to_dict(),
        }

        if resume is not None:
            try:
                self._restore(resume, state)
            except BaseException:
                self.close()
                raise

    def _fit_windows(self, batch: int, horizon: int) -> dict[str, torch.Tensor]:
        mimic = self.workflow.get("mimic")
        if not mimic:
            return super()._fit_windows(batch, horizon)
        windows = self.replay.sample_complete_windows(
            batch,
            horizon,
            preferred_frames=self.priority,
            preferred_count=round(batch * mimic.get("hard_fraction", 0.0)),
        )
        self.mirror.augment(windows, round(batch * mimic["mirror_fraction"]))
        return windows

    def update_policy(self) -> dict[str, float]:
        """Update EMA once per committed policy step, never per collection."""
        metrics = super().update_policy()
        if self.ema is not None and not metrics.get("skipped_update", 0):
            self.ema.update_parameters(self.policy.actor)
        return metrics

    @torch.no_grad()
    def collect(
        self, *, update_normalization: bool = True, reference_control: bool = False
    ) -> int:
        """Collect measured transitions using the policy or reference joint targets.

        Args:
            update_normalization: Refresh actor statistics from measured observations.
            reference_control: Use reference joint targets for model diagnostics.

        Returns:
            Number of measured environment transitions.
        """
        start = time.perf_counter()
        # Physical data are copied into replay before the next learning phase.
        if self.workflow.get("compile_mode") is not None:
            torch.compiler.cudagraph_mark_step_begin()
        before = self.env.capture_transition_start()
        obs = self.env.get_obs()["policy"]
        if update_normalization:
            self.policy.update_actor_normalization(obs)
            if self.ema is not None and self.tied is not None:
                self.tied.normalize(self.policy.actor)
        if reference_control:
            task = self.env.task
            reference = self.env.motion.future(
                self.env.motion_frame, task.future_offsets.new_ones(1)
            )["q"][:, 0]
            action = (
                (reference - task.resting_position)
                / task.action_scale
                * (1 - task.reference_weight)
            )
        else:
            action = self.policy.actor(obs)
        noise = torch.randn_like(action) * self.workflow["action_noise"]
        noise[: round(self.env.num_envs * self.workflow["collect_det_frac"])] = 0
        _, reward, terminated, truncated, info = self.env.step(action + noise)
        after = info["transition"]
        state = pack_robot_state(before["state"])
        successor = pack_robot_state(after["state"])
        usable = after["usable"] & torch.isfinite(state).all(-1)
        self.replay.append(
            state,
            after["setpoint_action"],
            successor,
            context=before["context"],
            terminated=terminated,
            truncated=truncated,
            extras={
                "frame": before["frame"],
                "previous_action": before["previous_action"],
                "policy_action": after["action"],
                "usable": usable,
            },
        )
        self.invalid_transitions += int((~usable).sum())
        self.collection_steps += 1
        self.latest_collection = {
            "step_reward": float(reward.mean()),
            "terminated_fraction": float(terminated.float().mean()),
            "invalid_transitions": self.invalid_transitions,
        }
        elapsed = time.perf_counter() - start
        self.first_call_seconds.setdefault("collect", elapsed)
        self.phase_times["collect"] += elapsed
        return self.env.num_envs

    def save(self, path: Path) -> None:
        """Atomically save learning state; measured replay is refilled on resume."""
        started = time.perf_counter()
        state = {
            **capture_training(self, self.config),
            "gym_config": self.gym_config,
            "evaluation_gym_config": self.evaluation_gym_config,
            "model": self.learner.state_dict(),
            "schedule": self.schedule.state_dict(),
            "replay_rng": self.replay.generator.get_state(),
            "imagination_rng": self.imagined._generator.get_state(),
            "sampler": self.env.start_sampler.state_dict(),
            "environment_rng": {
                name: gen.get_state()
                for name, gen in self.env._component_generators.items()
            },
            "collection_steps": self.collection_steps,
            "phase_times": self.phase_times,
            "invalid_transitions": self.invalid_transitions,
        }
        if self.ema is not None:
            state["ema"] = self.ema.state_dict()
        save_weights(path, state)
        self.phase_times["checkpoint"] += time.perf_counter() - started

    def restore(self, path: Path) -> None:
        """Validate recipe and model state before restoring a saved learning boundary."""
        self._restore(path, torch.load(path, map_location="cpu", weights_only=True))

    def _restore(self, path: Path, state: dict) -> None:
        started = time.perf_counter()
        if (
            state.get("purpose") == "evaluation"
            or "config" not in state
            or "h1" in state
        ):
            raise ValueError("Expected a G1 training checkpoint, not a policy snapshot")
        saved_identity, current_identity = deepcopy(state["identity"]), deepcopy(
            self.identity
        )
        if "gym" in saved_identity:
            saved_identity["gym"]["env"]["extensions"]["motion_tracking"].setdefault(
                "reference_displacement", False
            )
            saved_identity["task"].setdefault("reference_displacement", False)
            for flag in (
                "randomize_com_once",
                "reference_orientation_history",
                "full_reference_residual",
                "xy_feedback",
            ):
                saved_identity["task"].setdefault(flag, False)
            saved_identity["task"]["task"].setdefault(
                "align_body_velocity_heading", False
            )
        # Normalize saved recipe fields while preserving the resolved task identity.
        saved_identity["training"] = recipe_identity(state["config"])
        current_identity["training"] = recipe_identity(self.config)
        if state["schema"] != 1 or saved_identity != current_identity:
            raise ValueError("Training checkpoint recipe or task identity differs.")
        if "trainer" not in state:
            raise ValueError("G1 resume requires a full training checkpoint")
        self.schedule.validate_state_dict(state["schedule"])
        self.env.start_sampler.validate_state_dict(state["sampler"])
        validate_training(self, state)
        candidate = deepcopy(self.policy)
        candidate.load_state_dict(state["policy"])
        del candidate
        candidate = deepcopy(self.learner)
        candidate.load_state_dict(state["model"])
        del candidate
        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])
        self.learner.load_state_dict(state["model"])
        restore_training(self, state)
        self.schedule.load_state_dict(state["schedule"])
        self.collection_steps = state["collection_steps"]
        self.invalid_transitions = state["invalid_transitions"]
        self.replay.generator.set_state(state["replay_rng"].cpu())
        self.imagined._generator.set_state(state["imagination_rng"].cpu())
        self.env.start_sampler.load_state_dict(state["sampler"])
        for name, rng in state["environment_rng"].items():
            self.env.get_generator(name).set_state(rng.cpu())
        self.env.reset()
        self.restore_seconds = time.perf_counter() - started
        self.resume_checkpoint = path.resolve()

    method = "rwm"

    @property
    def index(self) -> int:
        return self.schedule.iterations

    def snapshot(self) -> dict:
        weights = self.policy.state_dict()
        if self.ema is not None and self.trainer.num_updates:
            weights.update(
                {"actor." + k: v for k, v in self.ema.module.state_dict().items()}
            )
        return {
            "method": self.method,
            "num_updates": self.trainer.num_updates,
            "schema": 1,
            "purpose": "evaluation",
            "identity": self.identity,
            "config": self.config,
            "gym_config": self.gym_config,
            "evaluation_gym_config": self.evaluation_gym_config,
            "policy": weights,
            "schedule": self.schedule.state_dict(),
        }

    def save_policy(self, path: Path) -> None:
        started = time.perf_counter()
        save_weights(path, self.snapshot())
        self.phase_times["checkpoint"] += time.perf_counter() - started

    def checkpoint(self, path: Path) -> None:
        self.save(path)
        self.save_policy(self.output / f"policy-{self.index:06d}.pt")

    def resource_usage(self) -> dict[str, int | None]:
        """Sample device-wide usage and this process's Torch/native GPU allocation."""
        free, total = torch.cuda.mem_get_info(self.env.device)
        process_bytes = None
        try:
            output = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
            values = [
                int(memory.strip()) * 1024**2
                for pid, memory in (line.split(",", 1) for line in output.splitlines())
                if int(pid.strip()) == os.getpid() and memory.strip().isdigit()
            ]
            if values:
                process_bytes = sum(values)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        self.sampled_peak_process_gpu_bytes = max(
            self.sampled_peak_process_gpu_bytes, process_bytes or 0
        )
        self.sampled_peak_device_used_bytes = max(
            self.sampled_peak_device_used_bytes, total - free
        )
        return {
            "process_gpu_used_bytes": process_bytes,
            "device_used_bytes": total - free,
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
        }

    def record(self, phase: str, metrics: dict[str, Any]) -> None:
        log_resources = (
            phase != "online"
            or self.schedule.iterations % self.workflow["log_every"] == 0
        )
        record = {
            "phase": phase,
            "kind": self.workflow["kind"],
            "invocation_started_at": self.invocation_started_at,
            "environment_metadata": self.environment_metadata,
            "iteration": self.schedule.iterations,
            "counters": self.schedule.state_dict(),
            "imagined_transitions": self.trainer.global_step,
            "phase_seconds": dict(self.phase_times),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "invocation_seconds": time.perf_counter() - self.invocation_started,
            **metrics,
        }
        if log_resources:
            record["resources"] = self.resource_usage()
        if self._stream is None:
            with (self.output / "metrics.jsonl").open("a") as stream:
                print(json.dumps(record, allow_nan=False), file=stream)
        else:
            print(json.dumps(record, allow_nan=False), file=self._stream, flush=True)
        if log_resources:
            print(json.dumps(record), flush=True)

    def record_step(self, record: dict, stream: Any, *, final: bool) -> None:
        self._stream = stream
        record.update(
            elapsed_seconds=time.perf_counter() - self.online_start,
            allocated_bytes=torch.cuda.memory_allocated(),
            reserved_bytes=torch.cuda.memory_reserved(),
        )
        self.record("online", record)

    def update(self) -> dict:
        stats = self.advance(policy_boundary=False)
        return dict(
            **stats,
            **self.latest_collection,
            physical_steps=self.schedule.physical_transitions,
            imagined_steps=self.trainer.global_step,
            wm_updates=self.schedule.model_updates,
        )

    def evaluate(self, label: str, cap: int | None = None) -> dict:
        """Evaluate frozen weights in an isolated physical process."""
        checkpoint = self.output / f"policy-{self.index:06d}.pt"
        # Online evaluations use the policy already saved at the update boundary.
        if self.index == 0 or not checkpoint.is_file():
            self.save_policy(checkpoint)
        started = time.perf_counter()
        evaluation_path = self.output / f"evaluation-{label}.json"
        subprocess.run(
            [
                sys.executable,
                "-m",
                __package__ + ".evaluate_g1",
                str(checkpoint),
                "--output",
                str(evaluation_path),
                *(["--max-steps", str(cap - 1)] if cap is not None else []),
            ],
            check=True,
        )
        elapsed = time.perf_counter() - started
        self.phase_times["evaluation"] += elapsed
        evaluation = json.loads(evaluation_path.read_text())
        self.record(
            "evaluation",
            {
                "seconds": elapsed,
                "macro_normalized_return": evaluation["macro_normalized_return"],
                "failures": evaluation["failures"],
                "path": str(evaluation_path),
            },
        )

        return evaluation

    def _prepare_online(self) -> None:
        self.environment_metadata = write_run_metadata(
            self.output,
            invocation_started_at=self.invocation_started_at,
            config=self.workflow,
            gym_config=self.gym_config,
            motion=self.identity["motion"],
            motion_path=Path(get_data_path(self.env.motion_cfg.motion_path)),
            device=self.env.device,
            resume_checkpoint=self.resume_checkpoint,
        ).name
        config = self.workflow
        self.run_start = time.perf_counter()
        self.record(
            "constructed",
            {
                "construction_seconds": self.construction_seconds,
                "restore_seconds": self.restore_seconds,
            },
        )
        self.initialize_world()
        self.record(
            "prefill",
            {**self.latest_collection, "seconds": time.perf_counter() - self.run_start},
        )
        warmup_started = time.perf_counter()
        while self.schedule.warmup_updates < config["warmup_updates"]:
            values = self.schedule.warmup(self.update_model)
            if (
                self.schedule.warmup_updates % 25 == 0
                or self.schedule.warmup_updates == config["warmup_updates"]
            ):
                self.record("model_warmup", values)
        self.warmup_seconds = time.perf_counter() - warmup_started
        self.online_start = time.perf_counter()

    def run(self, *, cap: int | None = None, target: int | None = None) -> dict:
        config = self.workflow
        try:
            common = run_loop(
                self,
                self.output,
                self.config,
                target=target or config["iterations"],
                save_every=config["save_every"],
                eval_every=config["eval_every"],
                evaluate_final=config.get("evaluate_final", bool(config["eval_every"])),
                initial_eval=bool(config["eval_every"]),
                prepare_online=self._prepare_online,
                cap=cap,
            )
        finally:
            self._stream = None
        result = {
            **common,
            "kind": config["kind"],
            "invocation_started_at": self.invocation_started_at,
            "environment_metadata": self.environment_metadata,
            "counters": self.schedule.state_dict(),
            "imagined_transitions": self.trainer.global_step,
            "phase_seconds": self.phase_times,
            "optimizer_steps": {
                "world_model": _optimizer_steps(self.learner.optimizer),
                "actor": _optimizer_steps(self.algorithm.optimizer),
                "critic": _optimizer_steps(self.algorithm.critic_optimizer),
            },
            "first_call_seconds": self.first_call_seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "run_seconds": time.perf_counter() - self.run_start,
            "warmup_seconds": self.warmup_seconds,
            "construction_seconds": self.construction_seconds,
            "restore_seconds": self.restore_seconds,
            "resources_at_end": self.resource_usage(),
            "sampled_peak_process_gpu_bytes": self.sampled_peak_process_gpu_bytes
            or None,
            "sampled_peak_device_used_bytes": self.sampled_peak_device_used_bytes,
            "timing_scope": "Current invocation's host elapsed wall time; learner scalar metrics synchronize updates. APG contains policy_rollout_actor and critic. Construction and first calls include lazy runtime/kernel initialization. Group metrics by invocation_started_at to combine resumed runs.",
            "memory_scope": "Torch peaks cover this invocation. Process GPU usage includes native allocations from nvidia-smi; device usage includes other processes. Sampled maxima cover phase/log boundaries, not every allocation.",
            "replay_bytes": self.replay.allocated_bytes,
            "invalid_transitions": self.invalid_transitions,
        }
        save_json(self.output / "result.json", result)
        self.record("completed", result)
        return result

    def close(self) -> None:
        self.learning_runtime.close()
        self.env.close(exit_process=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--eval-cap", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--motion-path", type=Path)
    parser.add_argument("--quaternion-order", choices=("xyzw", "wxyz"))
    parser.add_argument(
        "--wm-checkpoint",
        type=Path,
        help="Initialize WM weights from a fitted or online-training checkpoint.",
    )
    parser.add_argument(
        "--evaluate-final", action=argparse.BooleanOptionalAction, default=None
    )
    args = parser.parse_args()
    config_path = resolve_config_path(args.config).resolve()
    recipe = normalize_recipe(load_config(config_path))
    config = recipe["workflow"]
    for key in ("collection_env", "evaluation_env"):
        config[key] = str(
            resolve_config_path(config[key], base_dir=config_path.parent).resolve()
        )
    if args.evaluate_final is not None:
        config["evaluate_final"] = args.evaluate_final
    if args.iterations is not None:
        config["iterations"] = args.iterations
    if args.seed is not None:
        config["seed"] = args.seed
    if args.motion_path is not None:
        config.setdefault("task_options", {})["motion_path"] = str(
            args.motion_path.resolve()
        )
    if args.quaternion_order is not None:
        config.setdefault("task_options", {})[
            "quaternion_order"
        ] = args.quaternion_order
    from .workflow import train

    try:
        train(
            recipe,
            config_path=config_path,
            output=args.output,
            resume=args.resume,
            wm_checkpoint=args.wm_checkpoint,
            eval_cap=args.eval_cap,
            num_envs=args.num_envs,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
