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

"""Train a motion policy through measured dynamics and shared APG Actor-Critic."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

import torch
from embodichain.data import get_data_path
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from .world import OnlineWorld, build_algorithm
from .artifacts import TrackingCheckpoints
from .loop import run_loop, save_json, save_weights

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

from .metadata import TrainingLog, write_run_metadata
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


class MotionTraining(OnlineWorld, TrackingCheckpoints, TrainingLog):
    """One measured-model and policy training session for both state layouts."""

    packed = False

    def __init__(
        self, config: dict[str, Any], output: Path, *, resume: Path | None = None
    ) -> None:
        self.invocation_started = time.perf_counter()
        self.invocation_started_at = datetime.now(timezone.utc).isoformat()
        self.sampled_peak_process_gpu_bytes = 0
        self.sampled_peak_device_used_bytes = 0
        self.output = output
        self.learning_runtime = None
        self.packed = "gym_config" in config.get("trainer", {})
        if self.packed:
            self._init_packed(config, resume)
            return
        self.config = normalize_recipe(config)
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
            if environment.get("id") not in (
                "UnitreeG1MotionRL-v1",
                "MotionTrackingRL-v1",
            ):
                raise ValueError(
                    f"Scene tracking requires workflow.{name} to select "
                    f"a scene tracking deployment, got {environment.get('id')!r}."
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
        self._build_world(
            dict(
                config,
                wm_learning_rate=config["lr"],
                updates_per_collect=config["utd"],
                lr_final_fraction=config["lr_final_frac"],
                lr_decay_steps=config["lr_decay_iters"],
            ),
            config["seed"],
            config["amp"],
            gym["physics_config"]["num_substeps"],
        )
        policy_block = deepcopy(self.config["policy"])
        self._bind_dimensions(policy_block)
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
        diff_cfg = {
            key: value
            for key, value in trainer_block.items()
            if key not in ("learning_env", "num_envs")
        }
        self.algorithm = build_algorithm(self.config["algorithm"], self.policy, device)
        self._bind(self.imagined, DifferentiableTrainerCfg(**diff_cfg))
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

    def _bind_dimensions(self, policy_block: dict) -> None:
        policy_dimensions = self.env.policy_dimensions
        for name, value in policy_dimensions.items():
            configured = policy_block.setdefault("cfg", {}).setdefault(name, value)
            if configured != value:
                raise ValueError(
                    f"Policy {name} differs from the motion task: {configured} != {value}"
                )

    def _init_packed(self, config: dict, resume: Path | None) -> None:
        from .packed_runtime import identity, make_env
        from .packed_rollout import _Imagined

        self.config = config
        trainer = config["trainer"]
        flow = self.workflow = trainer["workflow"]
        seed = trainer["seed"]
        torch.manual_seed(seed)
        self.env = e = make_env(
            trainer["num_envs"],
            seed=seed,
            motion=Path(trainer["motion"]) if trainer.get("motion") else None,
            clips=trainer.get("clips"),
            gym_config=trainer["gym_config"],
        )
        try:
            e.discount = config["algorithm"]["cfg"]["gamma"]
            self.identity = identity(e)
            # Preserve the initial RNG stream of previously published policies:
            # packed deployments initialize the actor before the dynamics model.
            self._bind_dimensions(config["policy"])
            self.policy = motion_tracking.MotionTrackingPolicy.from_config(
                config["policy"],
                obs_space=e.single_observation_space,
                action_space=e.single_action_space,
                device=e.device,
            )
            torch.nn.init.zeros_(self.policy.critic[-1].weight)
            self.algorithm = build_algorithm(config["algorithm"], self.policy, e.device)
            self._build_world(
                flow,
                seed,
                self.policy.actor.cfg.amp_bfloat16,
                e.cfg.sim_steps_per_control,
            )
            imagined = _Imagined(e, self.model, self.replay, flow["horizon"])
            imagined.num_envs = min(flow.get("learning_batch", e.num_envs), e.num_envs)
            imagined.graph_enabled = bool(
                flow.get("mimic")
                and flow.get("mimic_cuda_graph")
                and e.device.type == "cuda"
            )
            self._bind(
                imagined,
                DifferentiableTrainerCfg(
                    rollout_mode="complete",
                    segment_length=flow["horizon"],
                    deterministic_actions=True,
                    action_adjoint_max_norm=flow["action_adjoint_max_norm"],
                ),
            )
            self.best = None
            self.training_s = 0.0
            if resume is not None:
                self._restore_packed(resume)
            else:
                self.policy.train()
                self.initialize_world()
        except BaseException:
            e.close()
            raise

    def _build_world(self, flow: dict, seed: int, amp: bool, substeps: int) -> None:
        """Derive model dimensions, replay fields and error weights from the scene."""
        e = self.env
        model_type, config_type = KinematicWorldModel, KinematicWorldModelCfg
        options = {}
        if flow.get("mimic"):
            from embodichain.extensions.models.dynamics.rwm._structured import (
                StructuredCfg,
                StructuredModel,
            )

            model_type, config_type = StructuredModel, StructuredCfg
            options.update(hidden_norm=flow["mimic"]["hidden_norm"], substeps=substeps)
        if self.packed:
            options["step_dt"] = e.step_dt
        dof = e.task.dof
        self.model = model_type(
            e.urdf,
            config_type(
                **options,
                joint_names=e.names,
                resting_position=tuple(e.rest.tolist()),
                action_dim=dof,
                context_dim=e.context_dim,
                hidden_dims=tuple(flow["wm_hidden"]),
                amp_bfloat16=amp,
            ),
        ).to(e.device)
        weights = None
        if e.profile.model_weights:
            w = torch.tensor(e.profile.model_weights, device=e.device).clamp(0.25, 4)
            w = w / w.mean()
            weights = tuple(torch.cat((w.new_ones(12), w, w)).cpu().tolist())
        vector = (dof, torch.float32)
        extras = {"frame": (None, torch.int64)}
        if self.packed:
            extras.update(bias=vector, previous_action=vector)
        else:
            extras.update(
                previous_action=vector, policy_action=vector, usable=(None, torch.bool)
            )
        self.setup_world(
            flow,
            seed=seed,
            context_dim=e.context_dim,
            error_weights=weights,
            extras=extras,
        )

    def _bind(self, imagined: Any, cfg: DifferentiableTrainerCfg) -> None:
        self._configure_mimic(self.policy, self.algorithm)
        mode = self.workflow.get("compile_mode")
        if mode is not None:
            self.policy.actor.compile(mode=mode, fullgraph=True)
        self.deterministic_fraction = self.workflow.get(
            "deterministic_fraction", self.workflow.get("collect_det_frac")
        )
        self.bind_imagination(cfg, imagined, self.policy, self.algorithm)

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
            if self.tied is not None:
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
        noise[: round(self.env.num_envs * self.deterministic_fraction)] = 0
        step = self.env._measured_step(before, action + noise)
        self.replay.append(
            step.state,
            step.control,
            step.successor,
            context=before.get("context"),
            terminated=step.terminated,
            truncated=step.truncated,
            extras=step.extras,
        )
        if self.packed:
            self.reward = step.reward.mean()
            return self.env.num_envs
        reward, terminated, usable = step.reward, step.terminated, step.extras["usable"]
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

    method = "rwm"

    @property
    def index(self) -> int:
        return self.schedule.policy_updates if self.packed else self.schedule.iterations

    def record_step(self, record: dict, stream: Any, *, final: bool) -> None:
        if self.packed:
            print(json.dumps(record, allow_nan=False), file=stream, flush=True)
            interval = self.workflow.get("snapshot_updates")
            if interval and (self.index % interval == 0 or final):
                save_weights(
                    self.output / f"policy-{self.schedule.iterations:06d}.pt",
                    self.snapshot(),
                )
            if self.index == 1 or self.index % 50 == 0 or final:
                print("Update", record, flush=True)
            return
        self._stream = stream
        record.update(
            elapsed_seconds=time.perf_counter() - self.online_start,
            allocated_bytes=torch.cuda.memory_allocated(),
            reserved_bytes=torch.cuda.memory_reserved(),
        )
        self.record("online", record)

    def update(self) -> dict:
        if self.packed:
            self.policy.train()
        stats = self.advance(policy_boundary=self.packed)
        if self.packed:
            self.latest_collection = dict(mean_reward=float(self.reward))
        return dict(
            **stats,
            **self.latest_collection,
            physical_steps=self.schedule.physical_transitions,
            imagined_steps=self.trainer.global_step,
            wm_updates=self.schedule.model_updates,
        )

    def evaluate(self, label: str, cap: int | None = None) -> dict:
        """Evaluate frozen weights in an isolated physical process."""
        if self.packed:
            from .packed_evaluation import evaluate

            return evaluate(self.env, self.policy, cap=cap)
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
                __package__ + ".evaluation",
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
        trainer = self.config["trainer"]
        if self.packed:
            options = dict(
                target=target or trainer["iterations"],
                save_every=trainer["save_frequency_updates"],
                evaluate_final=not config.get("external_eval", False),
                first_eval=None if config.get("external_eval") else 1000,
            )
        else:
            options = dict(
                target=target or config["iterations"],
                save_every=config["save_every"],
                evaluate_final=config.get("evaluate_final", bool(config["eval_every"])),
                initial_eval=bool(config["eval_every"]),
                prepare_online=self._prepare_online,
            )
        try:
            common = run_loop(
                self,
                self.output,
                self.config,
                eval_every=config["eval_every"],
                cap=cap,
                **options,
            )
        finally:
            self._stream = None
        if self.packed:
            save_json(self.output / "result.json", common)
            return common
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
        if self.learning_runtime is not None:
            self.learning_runtime.close()
        self.env.close()
