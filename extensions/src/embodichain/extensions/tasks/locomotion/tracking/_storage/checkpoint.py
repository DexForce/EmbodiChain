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

"""Shared update-boundary state for motion training."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any
import torch

from .identity import canonical_recipe, resume_identity

from embodichain.learning.rl.checkpoint import _atomic_write, _capture_rng, _restore_rng

if TYPE_CHECKING:
    from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer

__all__: list[str] = []

SCHEMA = 9


def save_weights(path: Path, state: dict) -> None:
    _atomic_write(path, lambda stream: torch.save(state, stream))


def _ema_weights(
    policy: dict, cfg: dict, ema: dict | None, updates: int, skipped: int
) -> dict:
    """Validate EMA state and select exactly the same actor for exports and full runs."""
    if not 0 <= skipped <= updates or cfg["enabled"] != (ema is not None):
        raise ValueError("Averaged actor state differs from the training recipe")
    if ema is None:
        return policy
    successful = updates - skipped
    expected = {
        "module." + k.removeprefix("actor."): k
        for k in policy
        if k.startswith("actor.")
    }
    if (
        not expected
        or ema.keys() != expected.keys() | {"n_averaged"}
        or ema["n_averaged"].item() != successful
    ):
        raise ValueError(
            "Averaged actor parameters, buffers or successful update count differ"
        )
    weights = policy.copy()
    for key, live in expected.items():
        if ema[key].shape != policy[live].shape or ema[key].dtype != policy[live].dtype:
            raise ValueError(f"Averaged actor tensor mismatch for {live}")
        if successful and cfg["evaluation"] == "ema":
            weights[live] = ema[key]
    return weights


def check_schema(state: dict) -> None:
    """Reject implicit learning settings before attempting to load any weights."""
    if state.get("schema") != SCHEMA:
        raise ValueError(
            f"Expected a self-contained schema {SCHEMA} motion checkpoint. "
            "Use the original training revision to evaluate or resume older artifacts."
        )


def _check_recipe(state: dict) -> None:
    if state["identity"].get("training") != canonical_recipe(state["config"]):
        raise ValueError("Saved learning configuration and training identity differ")


def evaluation_weights(
    policy: dict,
    method: dict,
    ema: dict | None,
    updates: int,
    skipped: int,
    snapshots: list[dict] | None,
) -> dict:
    """Use one actor for training exports and offline evaluation of full states.

    Until a window is available, use the configured live or EMA actor. Retain
    the last snapshot's normalizers because moments fitted to different data
    distributions cannot be pooled by averaging their standard deviations.
    """
    policy = _ema_weights(policy, method["ema"], ema, updates, skipped)
    count = method["snapshots"]["count"]
    if snapshots is None:
        if count:
            raise ValueError("Missing actor snapshot window")
        return policy
    if len(snapshots) > count:
        raise ValueError("Too many actor snapshots")
    if not snapshots:
        return policy
    result = policy.copy()
    keys = {k.removeprefix("actor.") for k in policy if k.startswith("actor.")}
    if not keys or any(s.keys() != keys for s in snapshots):
        raise ValueError("Missing or extra actor snapshot tensors")
    for k in keys:
        name = "actor." + k
        tensors = [s[k] for s in snapshots]
        if any(
            t.shape != policy[name].shape or t.dtype != policy[name].dtype
            for t in tensors
        ):
            raise ValueError("Inconsistent actor snapshot shapes or precision")
        if not tensors[0].is_floating_point() or "_norm." in k:
            result[name] = tensors[-1]
        else:
            # Match the CUDA export on CPU. Even with the same sum order,
            # division by a non-power-of-two count can differ by one ULP
            # from multiplication by its rounded reciprocal.
            average = tensors[0].clone()
            for tensor in tensors[1:]:
                average.add_(tensor)
            result[name] = average.mul_(1.0 / len(tensors))
    return result


def _actor_source(cfg: dict, successful: int, snapshots: list[dict] | None) -> str:
    if snapshots:
        return "snapshots"
    return cfg["evaluation"] if successful and cfg["enabled"] else "live"


def _checkpoint_weights(state: dict, actor: str | None = None) -> tuple[dict, str]:
    """A skipped optimizer step never contributes to the averaged actor."""
    method = state["config"]["workflow"]["method"]
    updates, skipped = state["num_updates"], state["trainer"]["num_skipped_updates"]
    snapshots = state.get("practice", {}).get("snapshots")
    if actor is not None:
        if actor not in ("live", "ema"):
            raise ValueError("Expected --actor live or ema")
        if actor == "ema" and (not method["ema"]["enabled"] or updates <= skipped):
            raise ValueError("No successfully updated EMA actor in this checkpoint")
        # An explicit comparison bypasses the snapshot window without changing
        # the saved recipe or the identity used to match reports.
        method = dict(method, ema=dict(method["ema"], evaluation=actor))
        snapshots = []
    weights = evaluation_weights(
        state["policy"], method, state.get("ema"), updates, skipped, snapshots
    )
    return weights, _actor_source(method["ema"], updates - skipped, snapshots)


def load_evaluation_state(checkpoint: Path, *, actor: str | None = None) -> dict:
    """Use the exported actor by default, or select live/EMA from a full run."""
    # Map the full state lazily. Physical policy evaluation never needs optimizer tensors.
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    check_schema(state)
    if (
        state.get("purpose") not in ("evaluation", "training")
        or not {"config", "identity", "policy", "gym_config", "method"} <= state.keys()
        or not state.get("run_id")
        or type(state.get("schedule", {}).get("iterations")) is not int
    ):
        raise ValueError(
            "Expected a self-contained motion checkpoint with config, identity and policy"
        )
    _check_recipe(state)
    if state["purpose"] == "training":
        state["policy"], state["actor_source"] = _checkpoint_weights(state, actor)
    elif actor is not None:
        raise ValueError("--actor requires a full training checkpoint (latest.pt)")
    else:
        state.setdefault("actor_source", "exported")
    return state


def capture_training(session: Any, config: dict) -> dict:
    """Capture common trainer state once. Backends add replay or physical rows."""
    t: DifferentiableTrainer = session.trainer
    return dict(
        schema=SCHEMA,
        purpose="training",
        method=session.method,
        run_id=session.run_id,
        identity=session.identity,
        config=config,
        num_updates=t.num_updates,
        policy=t.policy.state_dict(),
        algorithm=t.algorithm.state_dict(),
        best=session.best,
        training_s=session.training_s,
        rng=_capture_rng(t.env.device),
        trainer=dict(
            global_step=t.global_step,
            num_updates=t.num_updates,
            rollout_index=t._rollout_index,
            num_skipped_updates=t.num_skipped_updates,
            bptt_state=t.bptt_strategy.state_dict(),
            episode_return=t._episode_return,
            episode_length=t._episode_length,
            returns=list(t.ret_window),
            lengths=list(t.len_window),
        ),
    )


def validate_training(session: Any, state: dict) -> None:
    """Validate before mutating policy, optimizer or environment state."""
    t = session.trainer
    saved = state["trainer"]
    count = saved["num_updates"]
    if (
        not state.get("run_id")
        or not state.get("method")
        or count != state["num_updates"]
    ):
        raise ValueError("Incompatible tracking checkpoint or update count")
    if state["schedule"]["policy_updates"] != count:
        raise ValueError("Checkpoint policy and world-model counters differ")
    t.bptt_strategy.validate_state_dict(saved["bptt_state"], t.cfg)
    _check_recipe(state)
    _checkpoint_weights(state)
    for optimizer, saved_opt in (
        (t.algorithm.optimizer, state["algorithm"]["optimizer"]),
        (t.algorithm.critic_optimizer, state["algorithm"]["critic_optimizer"]),
        (session.learner.optimizer, state["model"]["optimizer"]),
    ):
        groups = saved_opt["param_groups"]
        current = optimizer.state_dict()["param_groups"]
        if len(groups) != len(current) or any(
            a.get("param_names") != b["param_names"] or a["params"] != b["params"]
            for a, b in zip(groups, current)
        ):
            raise ValueError("Incompatible optimizer parameter layout")
        for saved_group, group in zip(groups, current, strict=True):
            # The schedule owns the current rate. All other optimizer choices are static.
            for key in (group.keys() | saved_group.keys()) - {
                "params",
                "param_names",
                "lr",
                "initial_lr",
            }:
                if (
                    key not in group
                    or key not in saved_group
                    or group[key] != saved_group[key]
                ):
                    raise ValueError(f"Incompatible optimizer parameter {key}")
    t.algorithm.validate_state_dict(state["algorithm"])


def restore_training(session: Any, state: dict) -> None:
    """Restore the validated trainer state."""
    t = session.trainer
    t.policy.load_state_dict(state["policy"])
    t.algorithm.load_state_dict(state["algorithm"])
    session.training_s = state["training_s"]
    session.run_id = state["run_id"]
    session.method = state["method"]
    session.workflow["source_preset"] = state["config"]["workflow"]["source_preset"]
    session.best = state["best"]
    saved = state["trainer"]
    t.global_step = saved["global_step"]
    t.num_updates = saved["num_updates"]
    t._rollout_index = saved["rollout_index"]
    t.num_skipped_updates = saved["num_skipped_updates"]
    t.bptt_strategy.load_state_dict(saved["bptt_state"], t.cfg)
    t._episode_return.copy_(saved["episode_return"])
    t._episode_length.copy_(saved["episode_length"])
    for window, key in ((t.ret_window, "returns"), (t.len_window, "lengths")):
        window.clear()
        window.extend(saved[key])
    _restore_rng(state["rng"], t.env.device)


class TrackingCheckpoints:
    """Restore the learner and random streams, then refill measured replay."""

    def snapshot(self) -> dict:
        return dict(
            schema=SCHEMA,
            purpose="evaluation",
            actor_source=_actor_source(
                self.workflow["method"]["ema"],
                self.trainer.num_updates - self.trainer.num_skipped_updates,
                self.practice.snapshots.state_dict(),
            ),
            method=self.method,
            run_id=self.run_id,
            num_updates=self.trainer.num_updates,
            identity=self.identity,
            config=self.config,
            schedule=self.schedule.state_dict(),
            policy=self.evaluation_weights(),
            gym_config=self.gym_config,
            execution=self.execution_report(),
        )

    def save_policy(self, path: Path) -> None:
        started = time.perf_counter()
        save_weights(path, self.snapshot())
        self.phase_times["checkpoint"] += time.perf_counter() - started

    def checkpoint(self, path: Path) -> None:
        started = time.perf_counter()
        state = capture_training(self, self.config)
        state.update(
            gym_config=self.gym_config,
            execution=self.execution_report(),
            model=self.learner.state_dict(),
            schedule=self.schedule.state_dict(),
            sampler=self.env.start_sampler.state_dict(),
            simulation=dict(
                replay_rng=self.replay.generator.get_state(),
                paired_rng={
                    name: g.get_state() for name, g in self.paired_generators.items()
                },
                imagination_rng=self.imagined._generator.get_state(),
                environment_rng={
                    name: gen.get_state()
                    for name, gen in getattr(
                        self.env, "_component_generators", {}
                    ).items()
                },
            ),
            invalid_transitions=self.invalid_transitions,
        )
        if self.learning.ema is not None:
            state["ema"] = self.learning.ema.state_dict()
        state.update(
            {
                key: component.state_dict()
                for key, component in self._lesson_state().items()
            }
        )
        save_weights(path, state)
        self.phase_times["checkpoint"] += time.perf_counter() - started

    def _lesson_state(self) -> dict:
        components = dict(
            wall_clock=self.wall_clock,
            practice=self.practice,
            course=self.env.curriculum,
            starts=self.practice.starts,
            archive=self.learning.archive,
        )
        return {k: v for k, v in components.items() if v is not None}

    def restore(self, path: Path) -> None:
        """Check task and schedule identity before replacing live training state."""
        started = time.perf_counter()
        state = torch.load(path, weights_only=True, map_location="cpu")
        check_schema(state)
        if resume_identity(state.get("identity", {})) != resume_identity(self.identity):
            raise ValueError(
                "Training checkpoint recipe, corpus or task identity differs."
            )
        if state.get("purpose") != "training":
            raise ValueError("Resume requires a full training checkpoint")
        sampler = self.env.start_sampler
        self.schedule.validate_state_dict(state["schedule"])
        sampler.validate_state_dict(state["sampler"])
        validate_training(self, state)
        components = self._lesson_state()
        if (
            state.keys() & {"course", "starts", "practice", "archive", "wall_clock"}
            != components.keys()
        ):
            raise ValueError("Checkpoint curriculum components differ")
        for k, v in components.items():
            v.validate_state_dict(state[k])
        streams = state["simulation"]
        if streams["paired_rng"].keys() != self.paired_generators.keys():
            raise ValueError("Incompatible paired ablation random streams")
        for module, key in ((self.policy, "policy"), (self.learner, "model")):
            deepcopy(module).load_state_dict(state[key])
        if self.learning.ema is not None:
            self.learning.ema.load_state_dict(state["ema"])
        self.learner.load_state_dict(state["model"])
        restore_training(self, state)
        self.schedule.load_state_dict(state["schedule"])
        sampler.load_state_dict(state["sampler"])
        for k, v in components.items():
            v.load_state_dict(state[k])
        if self.env.curriculum is not None:
            self.env.curriculum.set_progress(self.schedule.policy_updates)
        self.invalid_transitions = state["invalid_transitions"]
        for name, generator in self.paired_generators.items():
            generator.set_state(streams["paired_rng"][name].cpu())
        self.replay.generator.set_state(streams["replay_rng"].cpu())
        self.imagined._generator.set_state(streams["imagination_rng"].cpu())
        for name, rng in streams["environment_rng"].items():
            self.env.get_generator(name).set_state(rng.cpu())
        self.env.reset()
        self.restore_seconds = time.perf_counter() - started
        self.resume_checkpoint = path.resolve()
