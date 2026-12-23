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

"""Save tracking snapshots and validate exact training boundaries."""

from __future__ import annotations

import time
from copy import deepcopy
from pathlib import Path
import torch
from .._packed import _state
from .checkpoint import capture_training, restore_training, validate_training
from .loop import save_weights

__all__: list[str] = []

_CURSORS = ("x", "frame", "prev", "history", "bias", "first", "gain", "_elapsed_steps")


class TrackingCheckpoints:
    """Store one policy and trainer schema with layout-specific simulation state."""

    def _deployment(self) -> dict:
        if self.packed:
            return {}
        return dict(
            gym_config=self.gym_config, evaluation_gym_config=self.evaluation_gym_config
        )

    def snapshot(self) -> dict:
        return dict(
            schema=1,
            purpose="evaluation",
            method=self.method,
            num_updates=self.trainer.num_updates,
            identity=self.identity,
            config=self.config,
            schedule=self.schedule.state_dict(),
            policy=self.evaluation_weights(),
            **self._deployment(),
        )

    def save_policy(self, path: Path) -> None:
        started = time.perf_counter()
        save_weights(path, self.snapshot())
        if not self.packed:
            self.phase_times["checkpoint"] += time.perf_counter() - started

    def checkpoint(self, path: Path) -> None:
        """Packed environments retain replay contents. Managed scenes refill on resume."""
        started = time.perf_counter()
        e = self.env
        state = capture_training(self, self.config)
        state.update(
            **self._deployment(),
            model=self.learner.state_dict(),
            schedule=self.schedule.state_dict(),
            sampler=(
                e.start_sampler.state_dict()
                if not self.packed
                else e.sampler.state_dict()
            ),
        )
        if self.ema is not None:
            state["ema"] = self.ema.state_dict()
        if self.packed:
            state.update(
                replay=self.replay.state_dict(),
                env_rng=e.rng.get_state(),
                rows={name: getattr(e, name).detach() for name in _CURSORS},
            )
        else:
            state.update(
                replay_rng=self.replay.generator.get_state(),
                imagination_rng=self.imagined._generator.get_state(),
                environment_rng={
                    name: gen.get_state()
                    for name, gen in e._component_generators.items()
                },
                collection_steps=self.collection_steps,
                phase_times=self.phase_times,
                invalid_transitions=self.invalid_transitions,
            )
        save_weights(path, state)
        if not self.packed:
            self.phase_times["checkpoint"] += time.perf_counter() - started
            self.save_policy(self.output / f"policy-{self.index:06d}.pt")

    def restore(self, path: Path) -> None:
        """Validate before replacing the learner, random streams or simulator state."""
        started = time.perf_counter()
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state.get("schema") != 1 or state.get("identity") != self.identity:
            raise ValueError("Training checkpoint recipe or task identity differs.")
        if state.get("purpose") != "training":
            raise ValueError("Resume requires a full training checkpoint")
        if self.packed and state["config"] != self.config:
            raise ValueError("Packed training recipe differs")
        e = self.env
        sampler = e.sampler if self.packed else e.start_sampler
        self.schedule.validate_state_dict(state["schedule"])
        sampler.validate_state_dict(state["sampler"])
        validate_training(self, state)
        if not self.packed:
            for module, key in ((self.policy, "policy"), (self.learner, "model")):
                deepcopy(module).load_state_dict(state[key])
        if self.ema is not None:
            self.ema.load_state_dict(state["ema"])
        self.learner.load_state_dict(state["model"])
        restore_training(self, state)
        self.schedule.load_state_dict(state["schedule"])
        sampler.load_state_dict(state["sampler"])
        if self.packed:
            self.replay.load_state_dict(state["replay"])
            for name in _CURSORS:
                setattr(e, name, state["rows"][name].to(e.device))
            e.rng.set_state(state["env_rng"])
            e.obs = e.observe(_state(e.x), e.frame, e.history)
            return
        self.collection_steps = state["collection_steps"]
        self.invalid_transitions = state["invalid_transitions"]
        self.replay.generator.set_state(state["replay_rng"].cpu())
        self.imagined._generator.set_state(state["imagination_rng"].cpu())
        for name, rng in state["environment_rng"].items():
            e.get_generator(name).set_state(rng.cpu())
        e.reset()
        self.restore_seconds = time.perf_counter() - started
        self.resume_checkpoint = path.resolve()
