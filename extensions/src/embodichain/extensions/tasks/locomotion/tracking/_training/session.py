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

from collections.abc import Callable
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import resource
import time
from typing import Any
from uuid import uuid4

import torch
from embodichain.extensions.models.policy import (
    motion_tracking as motion_tracking,
)  # Register the policy.
from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainerCfg
from embodichain.learning.rl.policies import build_policy

from embodichain.learning.rl.env import build_learning_env
from ..motion_model import MotionModelStart, model_error_weights, replay_motion_starts
from .learning.symmetry import actor_reflection
from .learning.execution import CyclePipeline
from .practice import Practice, mirror_pairs
from .._config import Deployment
from .._storage.identity import training_identity
from .learning.online import OnlineWorld, build_algorithm
from .learning.method import TrackingMethod
from .._world import (
    build_model,
    build_replay,
    build_measured_env,
    measure,
    publish,
    sample_transition,
    exploration_generator,
)
from .loop import run_loop, save_json
from .._storage.checkpoint import TrackingCheckpoints
from .._storage.metadata import TrainingLog, write_run_metadata

__all__: list[str] = []


def trainer_config(flow: dict) -> DifferentiableTrainerCfg:
    """Use the same complete-horizon APG settings for all robots."""
    return DifferentiableTrainerCfg(
        rollout_mode="complete",
        use_cuda_graph=flow.get("execution", {}).get("policy_cuda_graph", False),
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
    """One measured-model and policy training session for all deployments."""

    def __init__(
        self,
        config: dict[str, Any],
        deployment: Deployment,
        output: Path,
        *,
        resume: Path | None = None,
    ) -> None:
        self.invocation_started = time.perf_counter()
        self.invocation_started_at = datetime.now(timezone.utc).isoformat()
        self.sampled_peak_process_gpu_bytes = 0
        self.sampled_peak_device_used_bytes = 0
        self.output = output
        self.config = config
        self.workflow = config["workflow"]
        self.method = self.workflow["source_preset"] or "custom"
        self.run_id = uuid4().hex
        gym, corpus = deployment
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
        self._saved_policy: Path | None = None
        flow = self.workflow
        self.env = build_measured_env(gym, flow)
        self.imagined = None
        self._cycles: CyclePipeline | None = None
        self._target = flow["collections"]
        try:
            if corpus is not None:
                corpus.train.verify(
                    self.env.motion.content_digest,
                    self.env.motion.names,
                )
                if self.env.curriculum is not None:
                    self.env.curriculum.set_mirror_pairs(mirror_pairs(corpus.train))
            self.env.reset(seed=flow["seed"])
            self._setup_learning(corpus.train.sources if corpus is not None else ())
            self.identity = training_identity(
                self.env,
                gym,
                config,
                corpus_digest=corpus.digest if corpus is not None else None,
                reflection=self.learning.reflection,
                model=self.model.cfg.to_dict(),
                policy=self.policy.cfg.to_dict(),
            )
            self.construction_seconds = time.perf_counter() - self.invocation_started
            if resume is not None:
                self.restore(resume)
            # Restoring resets all process-local CUDA graphs. Count warmup
            # from this invocation, even if the saved policy is advanced.
            self._pipeline_start = self.schedule.policy_updates + 16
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

    def _setup_learning(self, sources: tuple[str, ...] = ()) -> None:
        """Preserve the recipe's random draw order independently of the simulator."""
        self.learning = TrackingMethod(self.workflow)
        block = deepcopy(self.config["policy"])
        self._bind_dimensions(block)
        e = self.env
        flow = self.workflow
        batch = flow["learning_batch"]
        # Linear layers initialize on CPU. Isolate world-model draws from
        # policy initialization and subsequent CPU draws (e.g. critic shuffles).
        with torch.random.fork_rng(devices=[], enabled=flow["paired_ablation"]):
            if flow["paired_ablation"]:
                torch.random.default_generator.manual_seed(flow["seed"] + 2)
            self._build_world()
        self.paired_generators = {}
        if flow["paired_ablation"]:
            self.paired_generators["starts"] = torch.Generator(
                device=e.device
            ).manual_seed(flow["seed"] + 3)
        if flow["paired_ablation"] or flow.get("lagged_actor"):
            self.paired_generators["exploration"] = exploration_generator(
                e.device, flow["seed"]
            )
        self.practice = Practice(self, sources)
        self.phase_times["screen"] = 0.0
        if flow["method"]["symmetry"]["average_actor"]:
            block["cfg"]["reflection"] = actor_reflection(
                e.task, e.profile.reflection()
            )
        self.imagined = build_learning_env(
            "MotionTrackingModelRL",
            num_envs=batch,
            device=e.device,
            horizon=flow["horizon"],
            compile_mode=flow["execution"]["compile_mode"],
            observation_noise=e.motion_cfg.observation_noise,
            actor_geometry=flow["execution"]["actor_geometry"],
            adjoint_clip=flow["method"]["adjoint_clip"],
            model=self.model,
            motion=e.motion,
            task=e.task,
            actor_cost=flow["method"]["actor_cost"],
            profile=e.profile,
            start_provider=self._sample_starts,
        )
        self._build_policy(block, self.imagined)
        self.learning.bind(
            self.env,
            self.policy.actor,
            self.algorithm,
            self.learner,
            self.replay,
        )
        if self.compile_mode is not None:
            self.policy.actor.compile(mode=self.compile_mode, fullgraph=True)
        self.bind_imagination(trainer_config(flow), self.imagined)
        self.policy.train()
        if flow.get("lagged_actor"):
            self._cycles = CyclePipeline(
                self.policy.actor, e.device, flow["execution"]["overlap_collection"]
            )

    def _sample_starts(self) -> MotionModelStart:
        start = replay_motion_starts(
            self.replay,
            self.workflow["learning_batch"],
            self.env.task,
            self.env.motion,
            generator=self.paired_generators.get("starts"),
        )
        starts = self.practice.starts
        return (
            start if starts is None else starts.mix(start, self.schedule.policy_updates)
        )

    def _build_policy(self, block: dict, env: Any) -> None:
        self.policy = build_policy(
            block, env.single_observation_space, env.single_action_space, env.device
        )
        algorithm = self.config["algorithm"]
        if self.workflow["method"]["bound_critic"]:
            cfg = algorithm["cfg"]
            limit = env.task.max_step_reward / (1.0 - cfg["gamma"])
            algorithm = dict(algorithm, cfg=dict(cfg, value_upper_bound=limit))
        self.algorithm = build_algorithm(algorithm, self.policy, env.device)

    def _build_world(self) -> None:
        """Bind calibration, replay and learning dimensions from the measured world."""
        e = self.env
        self.model = build_model(e, self.workflow["method"]["world_model"])
        self.setup_world(
            error_weights=model_error_weights(e.profile.model_weights, e.device),
            replay=build_replay(
                e,
                self.model,
                capacity=self.workflow["buffer_steps"],
                seed=self.workflow["seed"],
            ),
        )

    @torch.no_grad()
    def collect(self, *, before_publish: Callable[[], None] | None = None) -> int:
        """Publish one queued or freshly collected row and update normalization."""
        start = time.perf_counter()
        if self.compile_mode is not None:
            torch.compiler.cudagraph_mark_step_begin()
        queue = self._cycles.pending if self._cycles else None
        if queue:
            obs, before, step = queue.popleft()
        else:
            before = self.env.capture_transition_start()
            obs = self.env.policy_observation()
            step = None
        self.policy.update_actor_normalization(obs)
        if self.learning.tied is not None:
            self.learning.tied.normalize(self.policy.actor)
        collection = self.practice.collection
        if step is None:
            actor = self.policy.actor
            if self._cycles and self._cycles.deferred:
                # A durable boundary interrupted prefetch. Keep using the frozen
                # weights and statistics for the rest of that cycle.
                actor = self._cycles.actor
                self._cycles.deferred -= 1
            action = collection.actions(self, obs, actor(obs))
            step = measure(
                self.env,
                self.replay,
                before,
                action,
                self.workflow,
                self.paired_generators.get("exploration"),
                before_publish=before_publish,
            )
        else:
            publish(self.env, self.replay, before, step)
        collection.record(before, step, self.schedule.policy_updates)
        self.invalid_transitions += int((~step.extras["usable"]).sum())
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
    def pending_collections(self) -> int:
        """Rows whose simulator state must not be saved before publication."""
        return len(self._cycles.pending) if self._cycles else 0

    def _lookahead(self) -> tuple[int, int]:
        """Return prefetch and deferred counts for one frozen actor version."""
        cfg = self.workflow
        rate = self.schedule.cfg.updates_per_collect
        credit = self.schedule.credit + rate
        if credit < 1.0 - 1e-12 or self.schedule.policy_updates < self._pipeline_start:
            return 0, 0
        index = self.index + 1
        # Mirror the schedule's floating-point addition order. A closed
        # form can overshoot the next update by one row near the tolerance.
        credit = max(0.0, credit - 1.0)
        group = 0
        while index + group < self._target and credit < 1.0 - 1e-12:
            group += 1
            credit += rate
        # Near hand-in stop speculating without changing policy lag or dtype.
        if (
            time.perf_counter() + 15 >= self.practice.deadline
            or self.practice.needs_current_evidence(self.schedule.policy_updates + 1)
        ):
            return 0, group
        count = group
        # Policy-only snapshots do not serialize simulator or sampler state.
        for key in ("checkpoint_every", "eval_every"):
            period = cfg[key]
            if period:
                count = min(count, (-index) % period)
        first = cfg.get("first_eval")
        if first and first >= index:
            count = min(count, first - index)
        return count, group - count

    @torch.no_grad()
    def _prefetch(self, cycles: CyclePipeline, count: int) -> None:
        """Advance only the physical environment. No replay or learner writes."""
        start = time.perf_counter()
        for _ in range(count):
            before = self.env.capture_transition_start()
            obs = self.env.policy_observation()
            step = sample_transition(
                self.env,
                before,
                cycles.actor(obs),
                self.workflow,
                self.paired_generators["exploration"],
            )
            # Gym and action managers can reuse buffers on the next step.
            # Keep the packed states and copy all borrowed output vectors.
            step = step._replace(
                control=step.control.clone(),
                policy_action=step.policy_action.clone(),
                reward=step.reward.clone(),
                terminated=step.terminated.clone(),
                truncated=step.truncated.clone(),
            )
            cycles.pending.append((obs, before, step))
        self.phase_times["collect"] += time.perf_counter() - start

    def _cycle(self, cycles: CyclePipeline, count: int, deferred: int) -> dict:
        # Consume the current row before the worker starts reading the ring.
        committed = self.collect()
        cycles.snapshot(self.policy.actor)
        cycles.deferred = deferred
        if not count:
            return self.advance(collected_count=committed)
        if self.env.curriculum is not None:
            self.env.curriculum.set_progress(self.schedule.policy_updates + 1)
        return cycles.run(
            lambda: self.advance(collected_count=committed),
            lambda: self._prefetch(cycles, count),
        )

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
        previous = self.schedule.policy_updates
        self.practice.before(self)
        cycles = self._cycles
        count, deferred = self._lookahead() if cycles else (0, 0)
        stats = (
            self._cycle(cycles, count, deferred)
            if cycles and (count or deferred)
            else self.advance()
        )
        if cycles:
            # Curriculum evidence follows the simulator. Physical steps
            # count only published rows until the pending group drains.
            stats["physical/executed_steps"] = (
                self.schedule.physical_transitions
                + self.pending_collections * self.env.num_envs
            )
        if previous != self.schedule.policy_updates:
            self.practice.after(self, stats)
        if (
            self.env.curriculum is not None
            and self.index % self.workflow["log_every"] == 0
        ):
            stats.update(
                {
                    "physical/" + k: float(v)
                    for k, v in self.env.curriculum.statistics().items()
                }
            )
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
        from ..evaluation.physical import evaluate_isolated

        evaluation = evaluate_isolated(
            self._export_policy(), self.output / f"evaluation-{label}.json", cap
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
            config=dict(self.workflow, amp=self.policy.cfg.amp_bfloat16),
            gym_config=self.gym_config,
            motion=self.identity["motion"],
            motion_path=self.env.path,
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

    def run(
        self,
        *,
        target: int,
        cap: int | None = None,
        started_at: float | None = None,
        max_wall_seconds: float | None = None,
    ) -> dict:
        config = self.workflow
        self._target = target
        start = self.invocation_started if started_at is None else started_at
        if self.wall_clock is not None:
            self.wall_clock.started = start
        if max_wall_seconds is not None:
            self.practice.wall_fallback = start + max_wall_seconds * 0.8
            self.practice.deadline = start + max_wall_seconds
        try:
            common = run_loop(
                self,
                self.output,
                self.config,
                target=target,
                started_at=started_at,
                max_wall_seconds=max_wall_seconds,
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
            "practice": {
                k: v for k, v in self.practice.state_dict().items() if k != "snapshots"
            },
            "invocation_started_at": self.invocation_started_at,
            "environment_metadata": self.environment_metadata,
            "counters": self.schedule.state_dict(),
            "imagined_transitions": self.trainer.global_step,
            "phase_seconds": self.phase_times,
            "execution": self.execution_report(),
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
        if self._cycles is not None:
            self._cycles.close()
        if self._pipeline is not None:
            self._pipeline.close()
        if self.imagined is not None:
            self.imagined.close()
        self.env.close()
