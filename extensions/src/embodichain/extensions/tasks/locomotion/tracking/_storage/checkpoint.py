# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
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

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from pathlib import Path

import torch

from embodichain.learning.checkpoint import (
    TrainingState,
    atomic_write,
    capture_rng,
    restore_rng,
    validate_rng,
)

from .identity import (
    canonical_recipe,
    fixed_identity,
    fixed_metadata,
    resume_identity,
    wm_source_digests,
)

__all__: list[str] = []

SCHEMA = 8
LESSON_SCHEMA = 9
_LESSONS = {"course", "practice", "archive", "starts", "wall_clock", "pipeline"}


def save_weights(path: Path, state: dict) -> None:
    atomic_write(path, lambda stream: torch.save(state, stream))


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
        or not isinstance(ema["n_averaged"], torch.Tensor)
        or ema["n_averaged"].shape != ()
        or ema["n_averaged"].dtype != torch.long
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
    schema = state.get("schema")
    if type(schema) is not int or schema not in (SCHEMA, LESSON_SCHEMA):
        raise ValueError(
            f"Expected a self-contained schema {SCHEMA} or {LESSON_SCHEMA} motion checkpoint. "
            "Use the original training revision to evaluate or resume older artifacts."
        )
    if schema == SCHEMA and state.keys() & _LESSONS:
        raise ValueError("Schema 8 cannot restore curriculum state")

    saved = state.get("identity", {})
    if schema == SCHEMA and "corpus_digest" not in saved and "task" in saved:
        try:
            _upgrade_pre_corpus(state, saved)
        except (KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Incomplete pre-corpus schema 8 checkpoint") from exc


def _upgrade_pre_corpus(state: dict, saved: dict) -> None:
    """Recover the original standalone archive settings from the saved task."""
    task = saved["task"]
    path = task["motion_path"]
    samplers = [task["sampler"]]
    if "sampler" in state:
        samplers.append(state["sampler"]["config"])
    if (
        not isinstance(path, str)
        or not path
        or state["config"]["workflow"].get("corpus")
        or any("clusters" in cfg or "failure_fraction" in cfg for cfg in samplers)
    ):
        raise ValueError("Missing schema 8 motion path or corpus identity")

    # The original resolver filled only a copy of the deployment. An explicit
    # path must agree with the task that actually loaded the motion.
    for gym in (saved["gym"], state["gym_config"]):
        options = gym["env"]["extensions"]["motion_tracking"]
        if options.setdefault("motion_path", path) != path:
            raise ValueError("Saved motion path differs from the task identity")
        # Only this historical asset moved. Keep the saved physics digest.
        robot = gym["robot"]
        if robot.get("fpath") == "LAFAN1G1/robot/g1_29dof_rev_1_0.urdf":
            robot["fpath"] = "UnitreeG1Motion/g1_29dof_rev_1_0.urdf"

    saved["corpus_digest"] = None
    for sampler in samplers:
        sampler.update(clusters=0, failure_fraction=0.0)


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
    count = method.get("snapshots", {}).get("count", 0)
    if snapshots is None:
        if count:
            raise ValueError("Missing actor snapshot window")
        return policy
    if not isinstance(snapshots, list) or len(snapshots) > count:
        raise ValueError("Too many actor snapshots")
    if not snapshots:
        return policy
    result = policy.copy()
    keys = {k.removeprefix("actor.") for k in policy if k.startswith("actor.")}
    if not keys or any(not isinstance(s, dict) or s.keys() != keys for s in snapshots):
        raise ValueError("Missing or extra actor snapshot tensors")
    for k in keys:
        name = "actor." + k
        tensors = [s[k] for s in snapshots]
        if any(
            not torch.is_tensor(t)
            or t.shape != policy[name].shape
            or t.dtype != policy[name].dtype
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


def _check_stream(device: torch.device, state: torch.Tensor) -> None:
    """Decode a random stream on a temporary generator before touching live state."""
    if (
        not isinstance(state, torch.Tensor)
        or state.dtype != torch.uint8
        or state.ndim != 1
    ):
        raise ValueError("Invalid generator state")
    try:
        torch.Generator(device=device).set_state(state.cpu())
    except RuntimeError as exc:
        raise ValueError("Invalid generator state") from exc


@dataclass(frozen=True, kw_only=True)
class TrackingStreams:
    """The persistent generators used between physical resets."""

    device: torch.device
    replay: torch.Generator
    imagination: torch.Generator
    paired: dict[str, torch.Generator]
    environment_states: Callable[[], dict[str, torch.Tensor]]
    get_generator: Callable[[str], torch.Generator]

    def state_dict(self) -> dict:
        return dict(
            replay_rng=self.replay.get_state(),
            imagination_rng=self.imagination.get_state(),
            paired_rng={name: g.get_state() for name, g in self.paired.items()},
            environment_rng=self.environment_states(),
        )

    def validate_state_dict(self, streams: dict) -> None:
        if streams.keys() != {
            "replay_rng",
            "imagination_rng",
            "paired_rng",
            "environment_rng",
        }:
            raise ValueError("Incompatible tracking random streams")
        paired = streams["paired_rng"]
        if paired.keys() != self.paired.keys():
            raise ValueError("Incompatible paired ablation random streams")
        environment = streams["environment_rng"]
        # Some environment components create their streams only on the first step.
        if not self.environment_states().keys() <= environment.keys():
            raise ValueError("Missing environment random streams")
        _check_stream(self.replay.device, streams["replay_rng"])
        _check_stream(self.imagination.device, streams["imagination_rng"])
        for name, value in paired.items():
            _check_stream(self.paired[name].device, value)
        for name, value in environment.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Invalid environment generator name")
            _check_stream(self.device, value)

    def load_state_dict(self, streams: dict) -> None:
        for name, generator in self.paired.items():
            generator.set_state(streams["paired_rng"][name].cpu())
        self.replay.set_state(streams["replay_rng"].cpu())
        self.imagination.set_state(streams["imagination_rng"].cpu())
        for name, rng in streams["environment_rng"].items():
            self.get_generator(name).set_state(rng.cpu())


@dataclass(frozen=True, kw_only=True)
class RunMetadata:
    """Run metadata shared by policy exports and resumable checkpoints."""

    method: str
    run_id: str
    num_updates: int
    identity: dict
    wm_source_digests: tuple[str | None, ...]
    config: dict
    schedule: dict
    gym_config: dict
    execution: dict

    def fields(self) -> dict:
        """Select the oldest lossless format from the components, independent of preset names."""
        fixed = fixed_metadata(self.config, self.gym_config, self.identity)
        if fixed is not None:
            return dict(vars(self), schema=SCHEMA, **fixed)
        return dict(vars(self), schema=LESSON_SCHEMA)

    def snapshot(self, policy: dict, *, skipped: int, snapshots: list[dict]) -> dict:
        """Keep training-only components out of the evaluation artifact."""
        source = _actor_source(
            self.config["workflow"]["method"]["ema"],
            self.num_updates - skipped,
            snapshots,
        )
        return dict(
            self.fields(), purpose="evaluation", actor_source=source, policy=policy
        )


@dataclass(frozen=True, kw_only=True)
class RestoredRun:
    """Small session-owned fields read from a validated training checkpoint."""

    run_id: str
    method: str
    source_preset: str | None
    wm_source_digests: tuple[str | None, ...]
    best: tuple[float, float, float] | None
    training_s: float
    invalid_transitions: int


@dataclass(frozen=True, kw_only=True)
class TrackingCheckpoints:
    """Coordinate component state without persisting graphs or the physical replay."""

    trainer: TrainingState
    learner: TrainingState
    schedule: TrainingState
    sampler: TrainingState
    ema: torch.nn.Module | None
    streams: TrackingStreams
    lessons: dict[str, TrainingState | None] = field(default_factory=dict)

    def _participants(self, schema: int) -> dict[str, TrainingState]:
        components = {k: v for k, v in self.lessons.items() if v is not None}
        if schema == SCHEMA:
            # Fixed presets do not use the practice clock or actor history.
            components.pop("practice", None)
            if components:
                raise ValueError("Schema 8 cannot restore curriculum state")
        elif "practice" not in components or components.keys() - _LESSONS:
            raise ValueError("Incompatible curriculum components")
        return components

    def checkpoint(
        self,
        path: Path,
        run: RunMetadata,
        *,
        best: tuple[float, float, float] | None,
        training_s: float,
        invalid_transitions: int,
    ) -> None:
        """Keep the original top-level policy and algorithm keys for schema 8 readers."""
        trainer = dict(self.trainer.state_dict())
        state = dict(
            purpose="training",
            **run.fields(),
            policy=trainer.pop("policy"),
            algorithm=trainer.pop("algorithm"),
            trainer=trainer,
            model=self.learner.state_dict(),
            best=best,
            training_s=training_s,
            rng=capture_rng(self.streams.device),
            sampler=self.sampler.state_dict(),
            simulation=self.streams.state_dict(),
            invalid_transitions=invalid_transitions,
        )
        if self.ema is not None:
            state["ema"] = self.ema.state_dict()
        for key, component in self._participants(state["schema"]).items():
            state[key] = component.state_dict()
        save_weights(path, state)

    def _validate(
        self, state: dict, identity: dict
    ) -> tuple[dict, dict[str, TrainingState]]:
        """Validate the complete experiment and return the unpacked RL component."""
        check_schema(state)
        expected = fixed_identity(identity) if state["schema"] == SCHEMA else identity
        if expected is None or resume_identity(
            state.get("identity", {})
        ) != resume_identity(expected):
            raise ValueError(
                "Training checkpoint recipe, corpus or task identity differs."
            )
        if state.get("purpose") != "training":
            raise ValueError("Resume requires a full training checkpoint")
        required = {
            "config",
            "run_id",
            "method",
            "num_updates",
            "policy",
            "algorithm",
            "trainer",
            "model",
            "schedule",
            "sampler",
            "simulation",
            "rng",
            "training_s",
            "best",
            "invalid_transitions",
        }
        if missing := required - state.keys():
            raise ValueError(f"Missing tracking checkpoint fields: {sorted(missing)}")
        best = state["best"]
        if best is not None and (
            not isinstance(best, tuple)
            or len(best) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in best)
        ):
            raise ValueError("Invalid tracking checkpoint score")
        if (
            not isinstance(state["run_id"], str)
            or not state["run_id"]
            or not isinstance(state["method"], str)
            or not state["method"]
            or "source_preset" not in state["config"]["workflow"]
            or type(state["num_updates"]) is not int
            or type(state["invalid_transitions"]) is not int
            or state["invalid_transitions"] < 0
            or type(state["training_s"]) not in (int, float)
            or not math.isfinite(state["training_s"])
            or state["training_s"] < 0
        ):
            raise ValueError("Incompatible tracking checkpoint or update count")
        _check_recipe(state)
        if "_extra_state" in state["policy"]:
            # The policy serializes only enabled optional heads and reflection.
            policy = expected["policy"].copy()
            for key in (
                "twin_critic",
                "near_frames",
                "critic_bins",
                "body_dim",
                "critic_limit",
            ):
                if not policy.get(key):
                    policy.pop(key, None)
            if policy.get("reflection") is None:
                policy.pop("reflection", None)
            if state["policy"]["_extra_state"] != policy:
                raise ValueError("Tracking policy checkpoint configuration differs.")
        self.schedule.validate_state_dict(state["schedule"])
        self.sampler.validate_state_dict(state["sampler"])
        if {"policy", "algorithm"} & state["trainer"].keys():
            raise ValueError(
                "Duplicate policy or algorithm state in tracking checkpoint"
            )
        trainer = dict(
            state["trainer"], policy=state["policy"], algorithm=state["algorithm"]
        )
        self.trainer.validate_state_dict(trainer)
        self.learner.validate_state_dict(state["model"])
        if (
            state["num_updates"] != trainer["num_updates"]
            or state["schedule"]["policy_updates"] != trainer["num_updates"]
            or state["schedule"]["model_updates"] != state["model"]["num_updates"]
        ):
            raise ValueError("Checkpoint policy and world-model counters differ")
        _checkpoint_weights(state)
        validate_rng(state["rng"], self.streams.device)
        self.streams.validate_state_dict(state["simulation"])
        components = self._participants(state["schema"])
        # Original schema 9 runs predate both source ancestry and frozen tails.
        # They resumed from the live actor after refilling physical transitions.
        if "wm_source_digests" not in state and "pipeline" not in state:
            components.pop("pipeline", None)
        if state.keys() & _LESSONS != components.keys():
            raise ValueError("Checkpoint curriculum components differ")
        for key, component in components.items():
            component.validate_state_dict(state[key])
        if "course" in components and state["course"]["updates"] > state["num_updates"]:
            raise ValueError("Physical course is ahead of the saved policy")
        if "practice" in components:
            practice = state["practice"]
            if any(
                (practice[k] or 0) > state["num_updates"]
                for k in ("last_screen", "t0", "t1")
            ):
                raise ValueError("Practice is ahead of the saved policy")
        return trainer, components

    def restore(self, path: Path, identity: dict) -> RestoredRun:
        """Validate all participants and run fields before loading any component."""
        state = torch.load(path, weights_only=True, map_location="cpu")
        trainer, components = self._validate(state, identity)
        run = RestoredRun(
            run_id=state["run_id"],
            method=state["method"],
            source_preset=state["config"]["workflow"]["source_preset"],
            wm_source_digests=wm_source_digests(state),
            best=state["best"],
            training_s=state["training_s"],
            invalid_transitions=state["invalid_transitions"],
        )
        self.trainer.load_state_dict(trainer)
        self.learner.load_state_dict(state["model"])
        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])
        self.schedule.load_state_dict(state["schedule"])
        self.sampler.load_state_dict(state["sampler"])
        for key, component in components.items():
            component.load_state_dict(state[key])
        restore_rng(state["rng"], self.streams.device)
        self.streams.load_state_dict(state["simulation"])
        return run
