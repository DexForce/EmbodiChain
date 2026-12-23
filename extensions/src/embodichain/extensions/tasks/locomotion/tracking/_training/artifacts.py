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

"""Read and write full-replay checkpoints, including the original H1 layout."""

from __future__ import annotations

import time
from copy import deepcopy
from .config import recipe_identity, normalize_recipe
from pathlib import Path
import torch
from .._packed import _state
from .checkpoint import capture_training, restore_training, validate_training
from .loop import save_weights
from .packed_runtime import CONFIG as LEGACY_PACKED_CONFIG, reference_displacement
from .presets import _ROOT

__all__: list[str] = []

_CURSORS = ("x", "frame", "prev", "history", "bias", "first", "gain", "_elapsed_steps")


def _canonical_scene(gym: dict) -> None:
    """Normalize the legacy registration on an identity copy, keeping every option."""
    if gym.get("id") == "UnitreeG1MotionRL-v1":
        options = gym["env"]["extensions"]["motion_tracking"]
        options.setdefault("profile", "unitree/g1")
        options.setdefault("state_layout", "scene")
        gym["id"] = "MotionTrackingRL-v1"


class TrackingCheckpoints:
    """Read and write both training boundaries without changing legacy identities."""

    def _packed_snapshot(self) -> dict:
        return dict(
            schema=1,
            purpose="evaluation",
            deployment={
                k: v
                for k, v in self.config["trainer"].items()
                if k in ("gym_config", "motion", "clips")
            },
            num_updates=self.index,
            policy=self.evaluation_weights(),
            h1=self.identity,
            method=self.method,
        )

    def _packed_checkpoint(self, path: Path) -> None:
        e = self.env
        data = dict(
            **capture_training(self, self.config),
            h1=self.identity,
            recipe=self.config,
            sampler=e.sampler.state_dict(),
            env_rng=e.rng.get_state(),
            rows={name: getattr(e, name).detach() for name in _CURSORS},
            world=self._world_state(),
        )
        save_weights(path, data)

    def _restore_packed(self, path: Path) -> None:
        e = self.env
        data = torch.load(path, weights_only=True, map_location="cpu")
        if "recipe" not in data or "trainer" not in data or "h1" not in data:
            raise ValueError(
                "Expected an H1 training checkpoint, not a policy snapshot"
            )
        # A resume must retain the observation contract used to fit the
        # normalizers, including for runs saved before goals were versioned.
        use_reference = reference_displacement(data["h1"])
        expected = self.identity.copy()
        if not use_reference:
            expected.pop("actor_goal", None)
        # Capture is an execution choice. Pre-graph checkpoints omit this key.
        saved_recipe, current_recipe = map(
            normalize_recipe, (data["recipe"], self.config)
        )
        for recipe in (saved_recipe, current_recipe):
            trainer = recipe["trainer"]
            trainer.setdefault("eval_cap", None)
            if trainer["gym_config"] == LEGACY_PACKED_CONFIG + "/env.dexuni.yaml":
                trainer["gym_config"] = _ROOT + "/env.h1.dexuni.yaml"
            flow = recipe.get("workflow", trainer.get("workflow"))
            # Older short runs capped the batch only when constructing the rollout.
            if "learning_batch" in flow:
                flow["learning_batch"] = min(
                    flow["learning_batch"], trainer["num_envs"]
                )
            for flag in ("wm_cuda_graph", "mimic_cuda_graph"):
                flow.pop(flag, None)
        if saved_recipe != current_recipe or data["h1"] != expected:
            raise ValueError(
                "H1 recipe, training batch, motion or physical model mismatch"
            )
        validate_training(self, data)
        e.sampler.validate_state_dict(data["sampler"])
        restore_training(self, data)
        e.options.reference_displacement = e.task.reference_displacement = use_reference
        self.identity = expected
        for name in _CURSORS:
            setattr(e, name, data["rows"][name].to(e.device))
        e.rng.set_state(data["env_rng"])
        e.sampler.load_state_dict(data["sampler"])
        e.obs = e.observe(_state(e.x), e.frame, e.history)
        self._load_world_state(data["world"])

    def _world_state(self) -> dict:
        state = dict(
            learner=self.learner.state_dict(),
            replay=self.replay.state_dict(),
            schedule=self.schedule.state_dict(),
        )

        if self.ema is not None:
            state["ema"] = self.ema.state_dict()
        return state

    def _load_world_state(self, state: dict) -> None:
        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])
        self.learner.load_state_dict(state["learner"])
        self.replay.load_state_dict(state["replay"])
        self.schedule.load_state_dict(state["schedule"])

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
        if self.packed:
            self._restore_packed(path)
            return
        self._restore(path, torch.load(path, map_location="cpu", weights_only=True))

    def _restore(self, path: Path, state: dict) -> None:
        started = time.perf_counter()
        if (
            state.get("purpose") == "evaluation"
            or "config" not in state
            or "h1" in state
        ):
            raise ValueError(
                "Expected a managed-scene training checkpoint, not a policy snapshot"
            )
        saved_identity, current_identity = deepcopy(state["identity"]), deepcopy(
            self.identity
        )
        for identity in (saved_identity, current_identity):
            if "gym" in identity:
                _canonical_scene(identity["gym"])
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
            raise ValueError("Managed-scene resume requires a full training checkpoint")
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

    def snapshot(self) -> dict:
        if self.packed:
            return self._packed_snapshot()
        weights = self.evaluation_weights()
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
        if self.packed:
            self._packed_checkpoint(path)
            return
        self.save(path)
        self.save_policy(self.output / f"policy-{self.index:06d}.pt")
