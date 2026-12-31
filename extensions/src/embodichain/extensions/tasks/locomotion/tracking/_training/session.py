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
from functools import cached_property, partial
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

import torch

from embodichain.extensions.models.policy import (
    motion_tracking as motion_tracking,
)  # Register the policy.
from embodichain.learning.dynamics import (
    OnlineModelBasedLoop,
    OnlineModelBasedSchedule,
    OnlineModelBasedScheduleCfg,
)
from embodichain.learning.rl.differentiable_trainer import (
    DifferentiableTrainer,
    DifferentiableTrainerCfg,
)
from embodichain.learning.rl.runtime import build_learning_policy_runtime

from .._config import Deployment
from .._storage.checkpoint import (
    TrackingCheckpoints,
    RunMetadata,
    TrackingStreams,
    evaluation_weights,
    save_weights,
)
from .._storage.identity import training_identity
from .._storage.metadata import TrainingLog, write_run_metadata
from .._world import (
    build_measured_env,
    build_model,
    build_replay,
    exploration_generator,
)
from ..motion_model import model_error_weights, replay_motion_starts
from .collector import TrackingCollector
from .learning.method import TrackingMethod
from .learning.online import (
    TrackingUpdates,
    TrainingClock,
    build_algorithm,
    build_fitter,
)
from .learning.symmetry import actor_reflection
from .pipeline import TrackingPipeline
from .practice import Practice, actor_for, mirror_pairs
from .loop import run_loop, save_json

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


def algorithm_config(block: dict, *, max_step_reward: float | None) -> dict:
    """Apply an optional task-derived return bound without editing the recipe."""
    if max_step_reward is None:
        return block
    cfg = block["cfg"]
    limit = max_step_reward / (1.0 - cfg["gamma"])
    return dict(block, cfg=dict(cfg, value_upper_bound=limit))


class TrackingSession:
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
        self.output.mkdir(parents=True, exist_ok=True)
        self.wm_source_digests: tuple[str | None, ...] = ()
        self._saved_policy: Path | None = None
        flow = self.workflow
        self.env = build_measured_env(gym, flow)
        self.runtime = None
        self.pipeline = None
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
            self.log = TrainingLog(
                output,
                self.env.device,
                self.schedule,
                self.trainer,
                self.phase_times,
                kind=flow["kind"],
                log_every=flow["log_every"],
                started=self.invocation_started,
                started_at=self.invocation_started_at,
            )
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
                self._restore(resume)
        except BaseException:
            self.close()
            raise

    def _bind_dimensions(self, policy_block: dict) -> None:
        policy_dimensions = self.env.policy_dimensions
        if policy_block.get("cfg", {}).get("critic_bins"):
            gamma = self.config["algorithm"]["cfg"]["gamma"]
            if not 0 <= gamma < 1:
                raise ValueError("A distributional critic requires gamma in [0, 1)")
            policy_dimensions["critic_limit"] = (
                self.env.task.max_imagined_step_reward / (1 - gamma)
            )
        for name, value in policy_dimensions.items():
            configured = policy_block.setdefault("cfg", {}).setdefault(name, value)
            if configured != value:
                raise ValueError(
                    f"Policy {name} differs from the motion task: {configured} != {value}"
                )

    def _setup_learning(self, sources: tuple[str, ...]) -> None:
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
        self.practice = Practice(flow, e, sources)
        self.phase_times["screen"] = 0.0
        if flow["method"]["symmetry"]["average_actor"]:
            block["cfg"]["reflection"] = actor_reflection(
                e.task, e.profile.reflection()
            )
        env_config = dict(
            horizon=flow["horizon"],
            horizon_switch=flow.get("horizon_switch", 0),
            late_horizon=flow.get("late_horizon", 0),
            late_batch=flow.get("late_batch", 0),
            compile_mode=self.compile_mode,
            observation_noise=e.motion_cfg.observation_noise,
            actor_geometry=flow["execution"]["actor_geometry"],
            adjoint_clip=flow["method"]["adjoint_clip"],
            adjoint_clip_mode=flow["method"]["adjoint_clip_mode"],
            action_adjoint_rms_clip=flow["method"]["action_adjoint_rms_clip"],
        )
        replay, starts = self.replay, self.paired_generators.get("starts")
        bank, schedule = self.practice.starts, self.schedule

        def sample_starts():
            start = replay_motion_starts(
                replay,
                self.imagined.num_envs,
                e.task,
                e.motion,
                generator=starts,
                environment_weights=(
                    bank.replay_weights(schedule.policy_updates)
                    if bank is not None
                    else None
                ),
            )
            return start if bank is None else bank.mix(start, schedule.policy_updates)

        self.runtime = build_learning_policy_runtime(
            {
                "trainer": {
                    "learning_env": {"name": "MotionTrackingModelRL", "cfg": env_config}
                },
                "policy": block,
            },
            device=e.device,
            num_envs=batch,
            resources=dict(
                model=self.model,
                motion=e.motion,
                task=e.task,
                start_provider=sample_starts,
                actor_cost=flow["method"]["actor_cost"],
                profile=e.profile,
            ),
        )
        self.imagined, self.policy = self.runtime.env, self.runtime.policy
        block = algorithm_config(
            self.config["algorithm"],
            max_step_reward=(
                e.task.max_imagined_step_reward
                if flow["method"]["bound_critic"]
                else None
            ),
        )
        algorithm = build_algorithm(block, self.policy, e.device)
        self.learning.bind(
            self.env,
            self.policy.actor,
            algorithm,
            self.fitter.learner,
            self.replay,
        )
        if self.learning.tied_world is not None:
            self.fitter.project_statistics = self.learning.tied_world.normalize
        if self.compile_mode is not None:
            self.policy.actor.compile(mode=self.compile_mode, fullgraph=True)
        self.trainer = DifferentiableTrainer(
            trainer_config(flow), self.imagined, self.policy, algorithm
        )
        self.policy.train()
        collection = self.practice.collection
        self.select_actor = select = partial(
            actor_for, self.policy.actor, self.learning.ema
        )
        if bank is not None and bank.deployment is not None:
            bank.deployment.bind(self.model, select("ema"))
        self.collector = TrackingCollector(
            e,
            self.policy,
            self.replay,
            flow,
            self.paired_generators.get("exploration"),
            self.learning.tied,
            actions=lambda obs, action: collection.actions(
                obs, action, schedule.policy_updates, select
            ),
        )

        ema = flow["method"]["ema"]
        timed = flow.get("wm_switch_seconds") or (
            ema["enabled"] and (ema["start_seconds"] or ema["half_life_seconds"])
        )
        self.wall_clock = TrainingClock(self.invocation_started) if timed else None
        self.updates = TrackingUpdates(
            self.trainer,
            self.fitter,
            self.learning,
            self.schedule,
            flow["method"]["world_model"]["norm_update_every"],
            self.phase_times,
            self.first_call_seconds,
            wall_clock=self.wall_clock,
        )
        self.online = OnlineModelBasedLoop(
            self.schedule,
            collect=self.collect,
            update_model=self.updates.update_model,
            update_policy=self.updates.update_policy,
        )

        self.pipeline = TrackingPipeline(
            flow,
            self.collector,
            self.online,
            self.updates,
            self.practice,
            self.phase_times,
        )

    def _build_world(self) -> None:
        """Bind calibration, replay and learning dimensions from the measured world."""
        e = self.env
        self.model = build_model(e, self.workflow["method"]["world_model"])
        flow = self.workflow
        self.compile_mode = flow["execution"]["compile_mode"]
        self.replay = build_replay(
            e, self.model, capacity=flow["buffer_steps"], seed=flow["seed"]
        )
        self.fitter = build_fitter(
            self.model,
            flow,
            model_error_weights(e.profile.model_weights, e.device),
            e.device,
        )
        self.phase_times = dict.fromkeys(
            (
                "collect",
                "wm",
                "apg",
                "policy_rollout_actor",
                "critic",
                "checkpoint",
                "evaluation",
            ),
            0.0,
        )
        self.first_call_seconds: dict[str, float] = {}
        self.schedule = OnlineModelBasedSchedule(
            OnlineModelBasedScheduleCfg(
                warmup_updates=flow.get("warmup_updates", 0),
                updates_per_collect=flow["updates_per_collect"],
                model_updates_per_cycle=flow["wm_batches"],
                model_only_cycles=flow.get("wm_only_cycles", 0),
                switch_cycle=flow.get("wm_switch_cycle", 0),
                switch_seconds=flow.get("wm_switch_seconds", 0.0),
                later_model_updates=flow.get("wm_batches_after_switch", 0),
            ),
            metric_names=("wm", "apg"),
        )

    def execution_report(self) -> dict:
        return dict(
            self.updates.execution_report(
                self.env.device, self.env.motion_cfg.compile_mode
            ),
            overlapped_collections=self.pipeline.overlapped,
            actor_step=self.imagined.actor_step_status,
        )

    def evaluation_weights(self) -> dict[str, Any]:
        """Export the evaluation actor and buffers without mutating the live policy."""
        ema = self.learning.ema
        return evaluation_weights(
            self.policy.state_dict(),
            self.workflow["method"],
            ema.state_dict() if ema is not None else None,
            self.trainer.num_updates,
            self.trainer.num_skipped_updates,
            self.practice.snapshots.state_dict(),
        )

    def _run_metadata(self) -> RunMetadata:
        return RunMetadata(
            method=self.method,
            run_id=self.run_id,
            num_updates=self.trainer.num_updates,
            identity=self.identity,
            wm_source_digests=self.wm_source_digests,
            config=self.config,
            schedule=self.schedule.state_dict(),
            gym_config=self.gym_config,
            execution=self.execution_report(),
        )

    @cached_property
    def checkpoints(self) -> TrackingCheckpoints:
        """Bind state participants only when saving or restoring training."""
        return TrackingCheckpoints(
            trainer=self.trainer,
            learner=self.fitter.learner,
            schedule=self.schedule,
            sampler=self.env.start_sampler,
            ema=self.learning.ema,
            lessons=dict(
                practice=self.practice,
                wall_clock=self.wall_clock,
                course=self.env.curriculum,
                starts=self.practice.starts,
                archive=self.learning.archive,
                pipeline=self.pipeline if self.workflow.get("lagged_actor") else None,
            ),
            streams=TrackingStreams(
                device=self.env.device,
                replay=self.replay.generator,
                imagination=self.imagined.generator,
                paired=self.paired_generators,
                environment_states=self.env.generator_states,
                get_generator=self.env.get_generator,
            ),
        )

    def checkpoint(self, path: Path) -> None:
        started = time.perf_counter()
        if self.pending_collections:
            raise RuntimeError(
                "Publish queued physical transitions before checkpointing"
            )
        self.checkpoints.checkpoint(
            path,
            self._run_metadata(),
            best=self.best,
            training_s=self.training_s,
            invalid_transitions=self.collector.invalid_transitions,
        )
        self.phase_times["checkpoint"] += time.perf_counter() - started

    def _restore(self, path: Path) -> None:
        """Reset the measured environment only after recovering all random streams."""
        started = time.perf_counter()
        if self.replay.size or self._saved_policy is not None:
            raise RuntimeError("Resume requires a fresh tracking session")
        run = self.checkpoints.restore(path, self.identity)
        self.training_s = run.training_s
        self.run_id = run.run_id
        self.method = run.method
        self.workflow["source_preset"] = run.source_preset
        self.best = run.best
        self.wm_source_digests = run.wm_source_digests
        self.collector.invalid_transitions = run.invalid_transitions
        if self.env.curriculum is not None:
            self.env.curriculum.set_progress(self.schedule.policy_updates)
        self.env.reset()
        self.restore_seconds = time.perf_counter() - started
        self.resume_checkpoint = path.resolve()

    def snapshot(self) -> dict:
        return self._run_metadata().snapshot(
            self.evaluation_weights(),
            skipped=self.trainer.num_skipped_updates,
            snapshots=self.practice.snapshots.state_dict(),
        )

    def save_policy(self, path: Path) -> None:
        """Write the actor selected by the live evaluation recipe."""
        started = time.perf_counter()
        save_weights(path, self.snapshot())
        self.phase_times["checkpoint"] += time.perf_counter() - started

    def initialize_world(
        self,
        *,
        on_prefill: Callable[[], None] | None = None,
        on_warmup: Callable[[dict[str, float]], None] | None = None,
    ) -> None:
        """Refill only the missing rows without spending restored online credit."""
        self.online.prepare(
            max(0, self.workflow["prefill_steps"] - self.replay.size),
            on_prefill=on_prefill,
            on_warmup=on_warmup,
        )

    def _sync_exam_roles(self, previous: int, screened: bool) -> int:
        """Cut reset episodes before collecting any rows under their new roles."""
        updates = self.schedule.policy_updates
        course = self.env.curriculum
        if (
            course is None
            or course.cfg.kind != "exam"
            or updates < course.cfg.exam_start
        ):
            return 0
        first = previous < course.cfg.exam_start <= updates
        if not first and not screened:
            return 0
        changed = self.env.reset_exam_roles(updates)
        self.replay.truncate_episodes(changed)
        if not (first and len(changed) and course.cfg.refill_on_exam):
            return 0
        # Refill counts as physical interaction but earns no optimizer credit.
        for _ in range(self.replay.capacity):
            self.schedule.collect(self.collect, prefill=True)
        return self.replay.capacity

    def collect(self, *, before_publish: Callable[[], None] | None = None) -> int:
        """Time one collection, waiting for any replay reader before publishing."""
        start = time.perf_counter()
        count = self.collector.collect(before_publish=before_publish)
        elapsed = time.perf_counter() - start
        self.first_call_seconds.setdefault("collect", elapsed)
        self.phase_times["collect"] += elapsed
        return count

    @property
    def index(self) -> int:
        """Physical collections, excluding replay prefill, for every deployment."""
        return self.schedule.iterations

    def record_step(self, record: dict, stream: Any, *, final: bool) -> None:
        self.log.online(record, stream)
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

    @property
    def pending_collections(self) -> int:
        """Simulated rows awaiting publication to replay."""
        return self.pipeline.pending_collections

    def update(self) -> dict:
        previous = self.schedule.policy_updates
        self.imagined.actor_cost.failure_weight = self.practice.failure_weight(previous)
        self.learning.update_rates(
            self.schedule, boost=self.practice.learning_rate_multiplier(previous)
        )
        elapsed = (
            self.wall_clock.elapsed(time.perf_counter()) if self.wall_clock else None
        )
        with self.model.first_order_updates():
            stats = self.pipeline.step(elapsed_seconds=elapsed)
        if self.workflow.get("lagged_actor"):
            stats["physical/executed_steps"] = (
                self.schedule.physical_transitions
                + self.pending_collections * self.env.num_envs
            )
        if previous != self.schedule.policy_updates:
            screen = self.practice.after(
                self.schedule.policy_updates,
                skipped=bool(stats.get("apg/skipped_update", 0)),
                pending=self.pending_collections,
                select=self.select_actor,
                model=self.model,
            )
            if screen is not None:
                self.phase_times["screen"] += screen["seconds"]
                self.log.record("screen", screen)
            refill = self._sync_exam_roles(previous, screen is not None)
            if refill:
                stats["physical/exam_refill_steps"] = refill
        if (
            self.env.curriculum is not None
            and not self.pending_collections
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
            **{k: float(v) for k, v in self.collector.latest_collection.items()},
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
        self.log.record(
            "evaluation", {"seconds": elapsed, "metrics": evaluation["metrics"]}
        )
        return evaluation

    def _prepare_online(self) -> None:
        self.log.environment_metadata = write_run_metadata(
            self.output,
            invocation_started_at=self.invocation_started_at,
            config=dict(self.workflow, amp=self.policy.cfg.amp_bfloat16),
            gym_config=self.gym_config,
            motion=self.identity["motion"],
            motion_path=self.env.path,
            device=self.env.device,
            resume_checkpoint=self.resume_checkpoint,
        ).name
        self.log.start(self.construction_seconds, self.restore_seconds)
        self.initialize_world(
            on_prefill=lambda: self.log.prefilled(self.collector.latest_collection),
            on_warmup=self.log.warmed,
        )
        self.log.start_online()

    def run(
        self,
        *,
        target: int,
        cap: int | None = None,
        started_at: float | None = None,
        max_wall_seconds: float | None = None,
    ) -> dict:
        config = self.workflow
        self.pipeline.target = target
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
                self._run_metadata().fields()["config"],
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
            self.log.stream = None
        result = {
            **common,
            **self.log.summary(self.learning.optimizers),
            "practice": {
                k: v for k, v in self.practice.state_dict().items() if k != "snapshots"
            },
            "execution": self.execution_report(),
            "first_call_seconds": self.first_call_seconds,
            "construction_seconds": self.construction_seconds,
            "restore_seconds": self.restore_seconds,
            "replay_bytes": self.replay.allocated_bytes,
            "invalid_transitions": self.collector.invalid_transitions,
        }
        save_json(self.output / "result.json", result)
        self.log.record("completed", result)
        return result

    def close(self) -> None:
        try:
            try:
                if self.pipeline is not None:
                    self.pipeline.close()
            finally:
                if self.runtime is not None:
                    self.runtime.close()
        finally:
            self.env.close()
