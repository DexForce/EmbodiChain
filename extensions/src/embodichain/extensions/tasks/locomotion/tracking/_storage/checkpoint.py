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

import math
from pathlib import Path
import time
from typing import TYPE_CHECKING

import torch

from embodichain.learning.checkpoint import (
    atomic_write,
    capture_rng,
    restore_rng,
    validate_rng,
)

from .identity import canonical_recipe, normalize_corpus_paths, wm_source_digests

if TYPE_CHECKING:
    from .._training.session import TrackingSession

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


def check_schema(state: dict) -> None:
    """Reject implicit learning settings before attempting to load any weights."""
    if state.get("schema") != SCHEMA:
        raise ValueError(
            f"Expected a self-contained schema {SCHEMA} motion checkpoint. "
            "Use the original training revision to evaluate or resume schema 7 artifacts."
        )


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
        state["policy"] = _checkpoint_weights(state)
    return state


def _validate_streams(session: TrackingSession, streams: dict) -> None:
    """Decode named RNGs on temporary generators before applying any learner state."""
    if streams.keys() != {
        "replay_rng",
        "imagination_rng",
        "paired_rng",
        "environment_rng",
    }:
        raise ValueError("Incompatible tracking random streams")
    paired = streams["paired_rng"]
    if paired.keys() != session.paired_generators.keys():
        raise ValueError("Incompatible paired ablation random streams")
    environment = streams["environment_rng"]
    # Some environment components create their streams only on the first step.
    if (
        not getattr(session.env, "_component_generators", {}).keys()
        <= environment.keys()
    ):
        raise ValueError("Missing environment random streams")

    def check(device: torch.device, state: torch.Tensor) -> None:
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

    check(session.replay.generator.device, streams["replay_rng"])
    check(session.imagined._generator.device, streams["imagination_rng"])
    for name, value in paired.items():
        check(session.paired_generators[name].device, value)
    for name, value in environment.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Invalid environment generator name")
        check(session.env.device, value)


class TrackingCheckpoints:
    """Map component state to schema 8 without persisting live graphs or replay."""

    def __init__(self, session: TrackingSession) -> None:
        self.session = session

    def _common(self, purpose: str) -> dict:
        s = self.session
        return dict(
            schema=SCHEMA,
            purpose=purpose,
            method=s.method,
            run_id=s.run_id,
            num_updates=s.trainer.num_updates,
            identity=s.identity,
            wm_source_digests=s.wm_source_digests,
            config=s.config,
            schedule=s.schedule.state_dict(),
            gym_config=s.gym_config,
            execution=s.execution_report(),
        )

    def snapshot(self) -> dict:
        """Select the configured evaluation actor without training-only components."""
        return dict(
            self._common("evaluation"), policy=self.session.evaluation_weights()
        )

    def save_policy(self, path: Path) -> None:
        started = time.perf_counter()
        save_weights(path, self.snapshot())
        self.session.phase_times["checkpoint"] += time.perf_counter() - started

    def checkpoint(self, path: Path) -> None:
        """Keep the original top-level policy and algorithm keys for schema 8 readers."""
        started = time.perf_counter()
        s = self.session
        trainer = s.trainer.state_dict()
        state = self._common("training")
        state.update(
            policy=trainer.pop("policy"),
            algorithm=trainer.pop("algorithm"),
            trainer=trainer,
            model=s.learner.state_dict(),
            best=s.best,
            training_s=s.training_s,
            rng=capture_rng(s.env.device),
            sampler=s.env.start_sampler.state_dict(),
            simulation=dict(
                replay_rng=s.replay.generator.get_state(),
                paired_rng={
                    name: g.get_state() for name, g in s.paired_generators.items()
                },
                imagination_rng=s.imagined._generator.get_state(),
                environment_rng={
                    name: gen.get_state()
                    for name, gen in getattr(s.env, "_component_generators", {}).items()
                },
            ),
            invalid_transitions=s.collector.invalid_transitions,
        )
        if s.learning.ema is not None:
            state["ema"] = s.learning.ema.state_dict()
        save_weights(path, state)
        s.phase_times["checkpoint"] += time.perf_counter() - started

    def _validate(self, state: dict) -> dict:
        """Validate the complete experiment and return the unpacked RL component."""
        s = self.session
        check_schema(state)
        normalize_corpus_paths(state.get("identity", {}))
        if state.get("identity") != s.identity:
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
            and state["policy"]["_extra_state"] != s.identity["policy"]
        ):
            raise ValueError("Tracking policy checkpoint configuration differs.")
        s.schedule.validate_state_dict(state["schedule"])
        s.env.start_sampler.validate_state_dict(state["sampler"])
        if {"policy", "algorithm"} & state["trainer"].keys():
            raise ValueError(
                "Duplicate policy or algorithm state in tracking checkpoint"
            )
        trainer = dict(
            state["trainer"], policy=state["policy"], algorithm=state["algorithm"]
        )
        s.trainer.validate_state_dict(trainer)
        s.learner.validate_state_dict(state["model"])
        if (
            state["num_updates"] != trainer["num_updates"]
            or state["schedule"]["policy_updates"] != trainer["num_updates"]
            or state["schedule"]["model_updates"] != state["model"]["num_updates"]
        ):
            raise ValueError("Checkpoint policy and world-model counters differ")
        _checkpoint_weights(state)
        validate_rng(state["rng"], s.env.device)
        _validate_streams(s, state["simulation"])
        return trainer

    def restore(self, path: Path) -> None:
        """Restore validated components, then random streams before the physical reset."""
        started = time.perf_counter()
        s = self.session
        state = torch.load(path, weights_only=True, map_location="cpu")
        trainer = self._validate(state)
        sources = wm_source_digests(state)
        s.trainer.load_state_dict(trainer)
        s.learner.load_state_dict(state["model"])
        if s.learning.ema is not None:
            s.learning.ema.load_state_dict(state["ema"])
        s.schedule.load_state_dict(state["schedule"])
        s.env.start_sampler.load_state_dict(state["sampler"])
        s.training_s = state["training_s"]
        s.run_id = state["run_id"]
        s.method = state["method"]
        s.workflow["source_preset"] = state["config"]["workflow"]["source_preset"]
        s.best = state["best"]
        s.wm_source_digests = sources
        s.collector.invalid_transitions = state["invalid_transitions"]
        streams = state["simulation"]
        restore_rng(state["rng"], s.env.device)
        for name, generator in s.paired_generators.items():
            generator.set_state(streams["paired_rng"][name].cpu())
        s.replay.generator.set_state(streams["replay_rng"].cpu())
        s.imagined._generator.set_state(streams["imagination_rng"].cpu())
        for name, rng in streams["environment_rng"].items():
            s.env.get_generator(name).set_state(rng.cpu())
        s.env.reset()
        s.restore_seconds = time.perf_counter() - started
        s.resume_checkpoint = path.resolve()
