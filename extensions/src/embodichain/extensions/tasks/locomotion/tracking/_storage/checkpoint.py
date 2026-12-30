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
from dataclasses import dataclass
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

from .identity import canonical_recipe, resume_identity, wm_source_digests

__all__: list[str] = []

SCHEMA = 8


def save_weights(path: Path, state: dict) -> None:
    atomic_write(path, lambda stream: torch.save(state, stream))


def evaluation_weights(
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


def _prepare_schema8(state: dict) -> None:
    """Normalize a freshly loaded pre-corpus checkpoint before either reader uses it."""
    if state.get("schema") != SCHEMA:
        raise ValueError(
            f"Expected a self-contained schema {SCHEMA} motion checkpoint. "
            "Use the original training revision to evaluate or resume schema 7 artifacts."
        )

    saved = state.get("identity", {})
    if "corpus_digest" not in saved and "task" in saved:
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


def _checkpoint_weights(state: dict) -> dict:
    """A skipped optimizer step never contributes to the averaged actor."""
    return evaluation_weights(
        state["policy"],
        state["config"]["workflow"]["method"]["ema"],
        state.get("ema"),
        state["num_updates"],
        state["trainer"]["num_skipped_updates"],
    )


def load_evaluation_state(checkpoint: Path) -> dict:
    """Use the exported actor for either a policy snapshot or a resumable run."""
    # Map the full state lazily. Physical policy evaluation never needs optimizer tensors.
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    _prepare_schema8(state)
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
        state["policy"] = _checkpoint_weights(state)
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

    def snapshot(self, policy: dict) -> dict:
        """Keep training-only components out of the evaluation artifact."""
        return dict(schema=SCHEMA, purpose="evaluation", **vars(self), policy=policy)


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
    """Map participating components to schema 8 without persisting graphs or replay."""

    trainer: TrainingState
    learner: TrainingState
    schedule: TrainingState
    sampler: TrainingState
    ema: torch.nn.Module | None
    streams: TrackingStreams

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
            schema=SCHEMA,
            purpose="training",
            **vars(run),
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
        save_weights(path, state)

    def _validate(self, state: dict, identity: dict) -> dict:
        """Validate the complete experiment and return the unpacked RL component."""
        _prepare_schema8(state)
        if resume_identity(state.get("identity", {})) != resume_identity(identity):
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
        if (
            "_extra_state" in state["policy"]
            and state["policy"]["_extra_state"] != identity["policy"]
        ):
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
        return trainer

    def restore(self, path: Path, identity: dict) -> RestoredRun:
        """Validate all participants and run fields before loading any component."""
        state = torch.load(path, weights_only=True, map_location="cpu")
        trainer = self._validate(state, identity)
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
        restore_rng(state["rng"], self.streams.device)
        self.streams.load_state_dict(state["simulation"])
        return run
