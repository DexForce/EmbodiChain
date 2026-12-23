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
from pathlib import Path
import resource
import time
from typing import Any
from uuid import uuid4

import torch
from embodichain.extensions.models.policy import motion_tracking  # Register the policy.
from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainerCfg
from embodichain.learning.rl.policies import build_policy

from .backends import backend_type
from .config import recipe_identity
from .learning.online import OnlineWorld, build_algorithm
from .learning.method import TrackingMethod, build_model, model_error_weights
from .loop import run_loop, save_json
from .storage.checkpoint import TrackingCheckpoints
from .storage.metadata import TrainingLog, write_run_metadata

__all__: list[str] = []


def trainer_config(flow: dict) -> DifferentiableTrainerCfg:
    """Use the same complete-horizon APG settings for both imagination layouts."""
    return DifferentiableTrainerCfg(
        rollout_mode="complete",
        segment_length=flow["horizon"],
        deterministic_actions=True,
        action_adjoint_max_norm=flow.get("action_adjoint_max_norm", 0.0),
    )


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

    def __init__(
        self,
        config: dict[str, Any],
        gym: dict,
        output: Path,
        *,
        resume: Path | None = None,
        record_policy_actions: bool = False,
    ) -> None:
        self.invocation_started = time.perf_counter()
        self.invocation_started_at = datetime.now(timezone.utc).isoformat()
        self.sampled_peak_process_gpu_bytes = 0
        self.sampled_peak_device_used_bytes = 0
        self.output = output
        self.config = config
        self.workflow = config["workflow"]
        self.method = self.workflow.get("mimic", {}).get("name", "rwm")
        self.run_id = uuid4().hex
        self.gym_config = gym
        self.best = None
        self.training_s = 0.0
        self.restore_seconds = 0.0
        self.resume_checkpoint: Path | None = None
        self.environment_metadata: str | None = None
        self.invalid_transitions = 0
        self.latest_collection = {}
        self.output.mkdir(parents=True, exist_ok=True)
        self._stream = None
        torch.manual_seed(self.workflow["seed"])
        self._saved_policy: Path | None = None
        self.record_policy_actions = record_policy_actions
        layout = gym["env"]["extensions"]["motion_tracking"]["state_layout"]
        self.backend = backend_type(layout)(gym, self.workflow)
        self.env = self.backend.env
        try:
            self._setup_learning()
            self.identity = self._identity()
            self.construction_seconds = time.perf_counter() - self.invocation_started
            if resume is not None:
                self.restore(resume)
        except BaseException:
            self.close()
            raise

    def _identity(self) -> dict:
        gym = deepcopy(self.gym_config)
        gym["env"]["extensions"]["motion_tracking"].pop("compile_mode", None)
        motion = self.env.motion
        return {
            **self.backend.identity(),
            "gym": gym,
            "reflection": self.env.profile.reflection(),
            "model_weights": self.env.profile.model_weights,
            "motion": dict(
                names=motion.names,
                lengths=motion.lengths.cpu().tolist(),
                fps=motion.fps,
                content_digest=motion.content_digest,
            ),
            "training": recipe_identity(self.config),
            "wm": self.model.cfg.to_dict(),
            "policy": self.policy.cfg.to_dict(),
        }

    def _bind_dimensions(self, policy_block: dict) -> None:
        policy_dimensions = self.env.policy_dimensions
        for name, value in policy_dimensions.items():
            configured = policy_block.setdefault("cfg", {}).setdefault(name, value)
            if configured != value:
                raise ValueError(
                    f"Policy {name} differs from the motion task: {configured} != {value}"
                )

    def _setup_learning(self) -> None:
        """Preserve the recipe's random draw order independently of the simulator."""
        self.learning = TrackingMethod(self.workflow)
        block = deepcopy(self.config["policy"])
        self._bind_dimensions(block)
        if self.learning.policy_first:
            self._build_policy(block, self.env)
        self._build_world()
        imagined = self.backend.imagination(self.model, self.replay)
        if not self.learning.policy_first:
            self._build_policy(block, imagined)
        self.learning.bind(
            self.env,
            self.policy.actor,
            self.algorithm,
            self.learner,
            self.replay,
            consecutive_frames=self.backend.consecutive_frames,
        )
        flow = self.workflow
        mode = flow.get("compile_mode")
        if mode is not None:
            self.policy.actor.compile(mode=mode, fullgraph=True)
        self.deterministic_fraction = flow["deterministic_fraction"]
        self.bind_imagination(trainer_config(flow), imagined)
        self.policy.train()

    def _build_policy(self, block: dict, env: Any) -> None:
        self.policy = build_policy(
            block, env.single_observation_space, env.single_action_space, env.device
        )
        if self.learning.zero_critic_output:
            torch.nn.init.zeros_(self.policy.critic[-1].weight)
        self.algorithm = build_algorithm(
            self.config["algorithm"], self.policy, env.device
        )

    def _build_world(self) -> None:
        """Bind calibration, replay and learning dimensions from the measured world."""
        e = self.env
        dof = e.task.dof
        self.model = build_model(
            e, self.workflow, self.config["policy"]["cfg"]["amp_bfloat16"]
        )
        weights = model_error_weights(e.profile.model_weights, e.device)
        extras = dict(
            frame=(None, torch.int64),
            previous_action=(dof, torch.float32),
            **self.backend.replay_fields(),
        )
        if self.record_policy_actions:
            extras["policy_action"] = (dof, torch.float32)
        self.setup_world(
            error_weights=weights,
            extras=extras,
        )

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
            if self.learning.tied is not None:
                self.learning.tied.normalize(self.policy.actor)
        if reference_control:
            action = self.env._reference_action(before["frame"])
        else:
            action = self.policy.actor(obs)
        noise = torch.randn_like(action) * self.workflow["action_noise"]
        noise[: round(self.env.num_envs * self.deterministic_fraction)] = 0
        step = self.env._measured_step(before, action + noise)
        if self.record_policy_actions:
            step.extras["policy_action"] = step.policy_action
        self.replay.append(
            step.state,
            step.control,
            step.successor,
            context=before.get("context"),
            terminated=step.terminated,
            truncated=step.truncated,
            extras=step.extras,
        )
        usable = step.extras.get("usable")
        if usable is not None:
            self.invalid_transitions += int((~usable).sum())
        self.latest_collection = {
            "step_reward": step.reward.mean(),
            "terminated_fraction": step.terminated.float().mean(),
            "invalid_transitions": self.invalid_transitions,
        }
        elapsed = time.perf_counter() - start
        self.first_call_seconds.setdefault("collect", elapsed)
        self.phase_times["collect"] += elapsed
        return self.env.num_envs

    @property
    def index(self) -> int:
        """Physical collections, excluding replay prefill, for every deployment."""
        return self.schedule.iterations

    def record_step(self, record: dict, stream: Any, *, final: bool) -> None:
        self._stream = stream
        record.update(
            elapsed_seconds=time.perf_counter() - self.online_start,
            allocated_bytes=torch.cuda.memory_allocated(),
            reserved_bytes=torch.cuda.memory_reserved(),
        )
        self.record("online", record)

        interval = self.workflow["snapshot_every"]
        if final or (interval and self.index % interval == 0):
            self._export_policy()

    def _export_policy(self) -> Path:
        """Reuse a numbered snapshot only when this session wrote the current step."""
        checkpoint = self.output / f"policy-{self.index:06d}.pt"
        if self._saved_policy != checkpoint or not checkpoint.is_file():
            self.save_policy(checkpoint)
            self._saved_policy = checkpoint
        return checkpoint

    def update(self) -> dict:
        stats = self.advance(policy_boundary=self.learning.group_by_policy_update)
        return dict(
            **stats,
            **{k: float(v) for k, v in self.latest_collection.items()},
            physical_steps=self.schedule.physical_transitions,
            imagined_steps=self.trainer.global_step,
            wm_updates=self.schedule.model_updates,
        )

    def evaluate(self, label: str, cap: int | None = None) -> dict:
        """Score the exported actor with the physical deployment."""
        started = time.perf_counter()
        evaluation = self.backend.evaluate(
            actor=self.evaluation_actor(),
            export=self._export_policy,
            output=self.output / f"evaluation-{label}.json",
            cap=cap,
        )
        elapsed = time.perf_counter() - started
        self.phase_times["evaluation"] += elapsed
        self.record(
            "evaluation", {"seconds": elapsed, "metrics": evaluation["metrics"]}
        )
        return evaluation

    def _prepare_online(self) -> None:
        self.environment_metadata = write_run_metadata(
            self.output,
            invocation_started_at=self.invocation_started_at,
            config=dict(self.workflow, amp=self.model.cfg.amp_bfloat16),
            gym_config=self.gym_config,
            motion=self.identity["motion"],
            motion_path=self.backend.motion_path,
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
            {
                **{k: float(v) for k, v in self.latest_collection.items()},
                "seconds": time.perf_counter() - self.run_start,
            },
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

    def run(self, *, target: int, cap: int | None = None) -> dict:
        config = self.workflow
        try:
            common = run_loop(
                self,
                self.output,
                self.config,
                target=target,
                cap=cap,
                eval_every=config["eval_every"],
                save_every=config["checkpoint_every"],
                evaluate_final=config.get("evaluate_final", bool(config["eval_every"])),
                initial_eval=bool(
                    config["eval_every"] and not config.get("first_eval")
                ),
                first_eval=config.get("first_eval"),
                prepare_online=self._prepare_online,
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
        self.backend.close()
