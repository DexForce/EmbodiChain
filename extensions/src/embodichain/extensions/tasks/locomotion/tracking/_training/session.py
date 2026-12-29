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
from .._storage.checkpoint import TrackingCheckpoints, evaluation_weights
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
from .learning.online import TrackingUpdates, build_algorithm, build_fitter
from .loop import run_loop, save_json

__all__: list[str] = []


def trainer_config(flow: dict) -> DifferentiableTrainerCfg:
    """Use the same complete-horizon APG settings for all robots."""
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
        try:
            if corpus is not None:
                corpus.train.verify(
                    self.env.motion.content_digest,
                    self.env.motion.names,
                )
            self.env.reset(seed=flow["seed"])
            self._setup_learning()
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
            self.checkpoints = TrackingCheckpoints(self)
            self.construction_seconds = time.perf_counter() - self.invocation_started
            if resume is not None:
                self.checkpoints.restore(resume)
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

    def _setup_learning(self) -> None:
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
            self.paired_generators = {
                "starts": torch.Generator(device=e.device).manual_seed(
                    flow["seed"] + 3
                ),
                "exploration": exploration_generator(e.device, flow["seed"]),
            }
        env_config = dict(
            horizon=flow["horizon"],
            compile_mode=self.compile_mode,
            observation_noise=e.motion_cfg.observation_noise,
        )
        replay, starts = self.replay, self.paired_generators.get("starts")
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
                start_provider=lambda: replay_motion_starts(
                    replay, batch, e.task, e.motion, generator=starts
                ),
            ),
        )
        self.imagined, self.policy = self.runtime.env, self.runtime.policy
        self.algorithm = build_algorithm(
            self.config["algorithm"], self.policy, e.device
        )
        self.learning.bind(
            self.env,
            self.policy.actor,
            self.algorithm,
            self.learner,
            self.replay,
        )
        if self.compile_mode is not None:
            self.policy.actor.compile(mode=self.compile_mode, fullgraph=True)
        self.trainer = DifferentiableTrainer(
            trainer_config(flow), self.imagined, self.policy, self.algorithm
        )
        self.policy.train()
        self.collector = TrackingCollector(
            e,
            self.policy,
            self.replay,
            flow,
            self.paired_generators.get("exploration"),
            self.learning.tied,
        )

        self.updates = TrackingUpdates(
            self.trainer,
            self.fitter,
            self.learning,
            self.schedule,
            flow["method"]["world_model"]["norm_update_every"],
            self.phase_times,
            self.first_call_seconds,
        )
        self.online = OnlineModelBasedLoop(
            self.schedule,
            collect=self.collect,
            update_model=self.updates.update_model,
            update_policy=self.updates.update_policy,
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
        self.learner = self.fitter.learner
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
            )
        )

    def execution_report(self) -> dict:
        return self.updates.execution_report(
            self.env.device, self.env.motion_cfg.compile_mode
        )

    def evaluation_weights(self) -> dict[str, Any]:
        """Export the evaluation actor and buffers without mutating the live policy."""
        ema = self.learning.ema
        return evaluation_weights(
            self.policy.state_dict(),
            self.workflow["method"]["ema"],
            ema.state_dict() if ema is not None else None,
            self.trainer.num_updates,
            self.trainer.num_skipped_updates,
        )

    def checkpoint(self, path: Path) -> None:
        self.checkpoints.checkpoint(path)

    def snapshot(self) -> dict:
        return self.checkpoints.snapshot()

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

    def collect(self) -> int:
        start = time.perf_counter()
        count = self.collector.collect()
        elapsed = time.perf_counter() - start
        self.first_call_seconds.setdefault("collect", elapsed)
        self.phase_times["collect"] += elapsed
        return count

    @property
    def index(self) -> int:
        """Physical collections, excluding replay prefill, for every deployment."""
        return self.schedule.iterations

    def record_step(self, record: dict, stream: Any, *, final: bool) -> None:
        self.log.stream = stream
        record.update(
            elapsed_seconds=time.perf_counter() - self.online_start,
            allocated_bytes=torch.cuda.memory_allocated(),
            reserved_bytes=torch.cuda.memory_reserved(),
        )
        self.log.record("online", record)

        interval = self.workflow["snapshot_every"]
        if final or (interval and self.index % interval == 0):
            self._export_policy()

    def _export_policy(self) -> Path:
        """Reuse a numbered snapshot only when this session wrote the current step."""
        checkpoint = self.output / f"policy-{self.index:06d}.pt"
        if self._saved_policy != checkpoint or not checkpoint.is_file():
            self.checkpoints.save_policy(checkpoint)
            self._saved_policy = checkpoint
        return checkpoint

    def update(self) -> dict:
        self.updates.update_rates()
        stats = self.online.step()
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
        config = self.workflow
        self.run_start = time.perf_counter()
        self.log.record(
            "constructed",
            {
                "construction_seconds": self.construction_seconds,
                "restore_seconds": self.restore_seconds,
            },
        )

        def prefilled() -> None:
            self.log.record(
                "prefill",
                {
                    **{
                        k: float(v) for k, v in self.collector.latest_collection.items()
                    },
                    "seconds": time.perf_counter() - self.run_start,
                },
            )
            self.warmup_started = time.perf_counter()

        def warmed(values: dict[str, float]) -> None:
            if (
                self.schedule.warmup_updates % 25 == 0
                or self.schedule.warmup_updates == config["warmup_updates"]
            ):
                self.log.record("model_warmup", values)

        self.initialize_world(on_prefill=prefilled, on_warmup=warmed)
        self.warmup_seconds = time.perf_counter() - self.warmup_started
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
            self.log.stream = None
        result = {
            **common,
            "kind": config["kind"],
            "invocation_started_at": self.invocation_started_at,
            "environment_metadata": self.log.environment_metadata,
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
            "resources_at_end": self.log.resource_usage(),
            "sampled_peak_process_gpu_bytes": self.log.sampled_peak_process_gpu_bytes
            or None,
            "sampled_peak_device_used_bytes": self.log.sampled_peak_device_used_bytes,
            "timing_scope": "Current invocation's host elapsed wall time; learner scalar metrics synchronize updates. APG contains policy_rollout_actor and critic. Construction and first calls include lazy runtime/kernel initialization. Group metrics by invocation_started_at to combine resumed runs.",
            "memory_scope": "Torch peaks cover this invocation. Process GPU usage includes native allocations from nvidia-smi; device usage includes other processes. Sampled maxima cover phase/log boundaries, not every allocation.",
            "replay_bytes": self.replay.allocated_bytes,
            "invalid_transitions": self.collector.invalid_transitions,
        }
        save_json(self.output / "result.json", result)
        self.log.record("completed", result)
        return result

    def close(self) -> None:
        try:
            if self.runtime is not None:
                self.runtime.close()
        finally:
            self.env.close()
