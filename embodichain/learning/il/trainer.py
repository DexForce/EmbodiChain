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

"""Round-based DAgger orchestration reusing the shared supervised learner."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
from contextlib import suppress
from dataclasses import asdict
import json
from pathlib import Path
import random
from typing import Any
import uuid
import numpy as np
import torch
from torch import nn

from embodichain.data_pipeline.datasets.tensor_shards import _atomic_write
from embodichain.learning.sl import SupervisedLearner
from embodichain.learning.sl.types import SupervisedTrainingState
from .dataset import DaggerDataset
from .phases import DaggerPhaseController
from .types import (
    CollectionBackend,
    CollectionRequest,
    DaggerCfg,
    ExpertPolicy,
    PolicyAdapter,
    TorchPolicyAdapter,
)

__all__ = ["DaggerTrainer"]


def _rng_state() -> dict[str, Any]:
    numpy = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(numpy[0], numpy[1].tolist(), *numpy[2:]),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    )


def _restore_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.asarray(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def _training_states(
    states: Mapping[str, SupervisedTrainingState] | None,
    phase: DaggerPhaseController | None,
) -> dict[str, SupervisedTrainingState]:
    result = dict(states or {})
    if phase is not None:
        if "dagger_phase" in result and result["dagger_phase"] is not phase:
            raise ValueError("dagger_phase is reserved for the phase controller")
        result["dagger_phase"] = phase
    if any(not isinstance(name, str) or not name for name in result):
        raise ValueError("Training state names must be nonempty strings")
    for component in result.values():
        if not all(
            callable(getattr(component, name, None))
            for name in (
                "on_update",
                "state_dict",
                "validate_state_dict",
                "load_state_dict",
            )
        ):
            raise TypeError(
                "Training states must implement the update/recovery protocol"
            )
    return result


class _RecentHistorySampler:
    """Sample a configurable recent-episode fraction plus uniform complete history."""

    def __init__(self, recent_fraction: float = 0.0, recent_episodes: int = 10) -> None:
        if (
            not isinstance(recent_fraction, (int, float))
            or isinstance(recent_fraction, bool)
            or not torch.isfinite(torch.tensor(float(recent_fraction)))
            or not 0.0 <= float(recent_fraction) <= 1.0
        ):
            raise ValueError("recent_fraction must lie in [0, 1]")
        if type(recent_episodes) is not int or recent_episodes < 1:
            raise ValueError("recent_episodes must be a positive integer")
        self.recent_fraction = float(recent_fraction)
        self.recent_episodes = recent_episodes
        self._cached_view: Any = None
        self._recent_pool: torch.Tensor | None = None

    def _pool(self, view: Any) -> torch.Tensor:
        if self._cached_view is view and self._recent_pool is not None:
            return self._recent_pool
        rounds = view.index["round_index"].tolist()
        episodes = view.index["episode_id"].tolist()
        seen: set[tuple[int, int]] = set()
        selected: list[int] = []
        latest_round = rounds[-1] if rounds else None
        for idx in range(len(rounds) - 1, -1, -1):
            key = (rounds[idx], episodes[idx])
            if key not in seen:
                if len(seen) >= self.recent_episodes and rounds[idx] != latest_round:
                    break
                seen.add(key)
            selected.append(idx)
        selected.reverse()
        pool = torch.tensor(selected, dtype=torch.long, device="cpu")
        self._cached_view = view
        self._recent_pool = pool
        return pool

    def sample(
        self, view: Any, batch_size: int, generator: torch.Generator
    ) -> torch.Tensor:
        if self.recent_fraction <= 0.0:
            return torch.randint(
                view.size, (batch_size,), generator=generator, device="cpu"
            )
        n_recent = min(
            batch_size, max(0, int(round(batch_size * self.recent_fraction)))
        )
        n_hist = batch_size - n_recent
        parts: list[torch.Tensor] = []
        if n_recent > 0:
            pool = self._pool(view)
            if len(pool) > 0:
                pick = torch.randint(
                    len(pool), (n_recent,), generator=generator, device="cpu"
                )
                parts.append(pool[pick])
            else:
                n_hist += n_recent
        if n_hist > 0:
            parts.append(
                torch.randint(view.size, (n_hist,), generator=generator, device="cpu")
            )
        return parts[0] if len(parts) == 1 else torch.cat(parts)


def _state_types(
    states: Mapping[str, SupervisedTrainingState],
) -> list[tuple[str, str]]:
    return [
        (name, f"{type(value).__module__}.{type(value).__qualname__}")
        for name, value in states.items()
    ]


def _validate_training_states(
    components: Mapping[str, SupervisedTrainingState], state: Mapping[str, Any]
) -> None:
    stored = state.get("training_states", {})
    if not isinstance(stored, Mapping) or list(stored) != list(components):
        raise ValueError("Checkpoint training state names or order differ")
    for name, component in components.items():
        component.validate_state_dict(stored[name])


class DaggerTrainer:
    """Collect, aggregate, fit and atomically publish complete DAgger rounds.

    Args:
        cfg: Explicit round and update budgets.
        collector: Local or optional ODS collection backend.
        expert: Expert covering every active collecting state.
        learner: Existing supervised learner owning model, objective and optimizer.
        dataset: Complete historical data with a bounded resident cache.
        output: Checkpoint directory for this run.
        policy_factory: Convert an owned frozen model to a policy adapter.
        evaluate: Optional pure-student evaluation on independent environments.
        signature: JSON recipe identity, including fixed normalization and action contracts.
        replay_policy: Optional stage-allocation experiment; None is uniform sampling.
        calibrate: Independent development-stage outcomes for the replay experiment.
        training_states: Optional successful-update/checkpoint participants.
        phase_controller: Optional fixed-update warm-up and beta controller. It is
            registered as ``dagger_phase`` in training_states automatically.

    Restore is supported only at round boundaries. A failed round cannot be
    retried on its partially updated optimizer; call resume on the last committed
    checkpoint. The simulator is reset from the next deterministic request.
    """

    def __init__(
        self,
        cfg: DaggerCfg,
        collector: CollectionBackend,
        expert: ExpertPolicy,
        learner: SupervisedLearner,
        dataset: DaggerDataset,
        output: str | Path,
        *,
        policy_factory: Callable[[nn.Module], PolicyAdapter] = TorchPolicyAdapter,
        evaluate: Callable[[PolicyAdapter], Mapping[str, float]] | None = None,
        signature: Mapping[str, Any] | None = None,
        replay_policy: Any = None,
        calibrate: (
            Callable[[PolicyAdapter], Mapping[int, tuple[int, int]]] | None
        ) = None,
        training_states: Mapping[str, SupervisedTrainingState] | None = None,
        phase_controller: DaggerPhaseController | None = None,
    ) -> None:
        cfg.validate()
        for key in ("rounds", "episodes_per_round", "updates_per_round", "batch_size"):
            if type(getattr(cfg, key)) is not int or getattr(cfg, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(cfg.seed) is not int or cfg.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if (
            type(cfg.collection_round_offset) is not int
            or cfg.collection_round_offset < 0
            or cfg.collection_round_offset + cfg.rounds > 2**31
        ):
            raise ValueError("Collection round offset exceeds the episode namespace")
        cfg.beta.value(0)
        if torch.distributed.is_initialized():
            raise ValueError(
                "The standard DAgger runner currently supports one learner process"
            )
        if not isinstance(expert.expert_id, str) or not expert.expert_id:
            raise ValueError("The expert must have a stable nonempty identity")
        self.cfg = copy.deepcopy(cfg)
        self.collector, self.expert, self.learner, self.dataset = (
            collector,
            expert,
            learner,
            dataset,
        )
        self.output = Path(output).resolve()
        self.policy_factory, self.evaluate = policy_factory, evaluate
        self.replay_policy, self.calibrate = replay_policy, calibrate
        self.training_states = _training_states(training_states, phase_controller)
        self.phase_controller = phase_controller
        if phase_controller is not None and (
            phase_controller.successful_updates != learner.num_updates
        ):
            raise ValueError("Phase and learner successful-update counts differ")
        if phase_controller is not None and (
            learner.num_updates + cfg.rounds * cfg.updates_per_round
            > phase_controller.cfg.total_updates
        ):
            raise ValueError("Round budget exceeds the phase controller update budget")
        self.signature = json.loads(
            json.dumps(dict(signature or {}), sort_keys=True, allow_nan=False)
        )
        self.round_index = 0
        self._initial_updates = learner.num_updates
        self._recent_sampler = _RecentHistorySampler(
            cfg.recent_fraction, cfg.recent_episodes
        )
        self.sampler = torch.Generator(device="cpu").manual_seed(cfg.seed + 104729)
        self.history: list[dict[str, Any]] = []
        self._boundary, self._failed = True, False
        self._run_id = uuid.uuid4().hex

    def _contract(self) -> dict[str, Any]:
        configuration = self.cfg.to_dict()
        if self.cfg.collection_round_offset == 0:
            # Preserve the identity of checkpoints predating optional offsets.
            configuration.pop("collection_round_offset")
        if self.cfg.recent_fraction == 0.0 and self.cfg.recent_episodes == 10:
            configuration.pop("recent_fraction", None)
            configuration.pop("recent_episodes", None)
        contract = dict(
            cfg=configuration,
            schema=self.dataset.schema,
            encoder_id=self.dataset.encoder_id,
            expert_id=self.expert.expert_id,
            signature=self.signature,
            replay=(
                None if self.replay_policy is None else self.replay_policy.cfg.to_dict()
            ),
        )
        if self.training_states:
            contract["training_state_types"] = _state_types(self.training_states)
        return contract

    def _snapshot(self) -> PolicyAdapter:
        return self.policy_factory(
            copy.deepcopy(self.learner.model).eval().requires_grad_(False)
        )

    def run(self, *, stop_after: int | None = None) -> dict[str, Any]:
        """Run through an optional absolute committed-round boundary.

        Args:
            stop_after: Stop after this many rounds; defaults to the configured budget.

        Returns:
            Committed round, update count, data size and round history.
        """
        if self._failed:
            raise RuntimeError(
                "Restore the last committed checkpoint after a failed round"
            )
        end = self.cfg.rounds if stop_after is None else stop_after
        if type(end) is not int or not self.round_index <= end <= self.cfg.rounds:
            raise ValueError("stop_after must lie between the current and final round")
        last = self.output / "last.pt"
        if last.exists():
            previous = torch.load(last, map_location="cpu", weights_only=True)
            if previous.get("run_id") != self._run_id:
                raise ValueError(
                    "Output belongs to another run; explicitly resume or use a fresh directory"
                )
            if previous["round_index"] > self.round_index:
                raise ValueError(
                    "Output has a newer checkpoint; resume into a fresh directory"
                )
        while self.round_index < end:
            index = self.round_index
            self._boundary = False
            try:
                request = CollectionRequest(
                    self.cfg.collection_round_offset + index,
                    index,
                    self.cfg.episodes_per_round,
                    (
                        self.cfg.beta.value(index)
                        if self.phase_controller is None
                        else self.phase_controller.beta_for_collection(index)
                    ),
                    self.cfg.seed + 1009 * index,
                    (
                        ()
                        if self.replay_policy is None
                        else self.replay_policy.collection_probabilities(
                            self.dataset.view()
                        )
                    ),
                )
                if self.phase_controller is not None:
                    self.phase_controller.record_policy_version(request.policy_version)
                # Acquisition must not perturb learner dropout or evaluation randomness.
                rng = _rng_state()
                try:
                    self.collector.collect_into(
                        self._snapshot(), self.expert, request, self.dataset
                    )
                finally:
                    _restore_rng(rng)
                view = self.dataset.view()
                if not view.size:
                    raise ValueError("Collection returned no expert labels")
                device = next(self.learner.model.parameters()).device
                metrics: dict[str, Any] = {}
                for _ in range(self.cfg.updates_per_round):
                    candidate = torch.Generator(device="cpu")
                    candidate.set_state(self.sampler.get_state())
                    if self.replay_policy is None:
                        indices = self._recent_sampler.sample(
                            view, self.cfg.batch_size, candidate
                        )
                    else:
                        indices = self.replay_policy.sample_indices(
                            view, self.cfg.batch_size, candidate
                        )
                    record = view.read(indices)
                    batch = view.encoder(record).to(device)
                    metrics = self.learner.update(batch)
                    for component in self.training_states.values():
                        component.on_update(self.learner)
                    record_update = getattr(self.collector, "record_update", None)
                    if record_update:
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        record_update(record, update=self.learner.num_updates)
                    self.sampler.set_state(candidate.get_state())
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                evaluation = {}
                if self.calibrate and self.replay_policy is not None:
                    rng = _rng_state()
                    try:
                        self.replay_policy.calibrate(self.calibrate(self._snapshot()))
                    finally:
                        _restore_rng(rng)
                if self.evaluate:
                    rng = _rng_state()
                    try:
                        evaluation = dict(self.evaluate(self._snapshot()))
                        json.dumps(evaluation, allow_nan=False)
                    finally:
                        _restore_rng(rng)
                self.round_index = index + 1
                row = dict(
                    round=self.round_index,
                    beta=request.beta,
                    samples=view.size,
                    **metrics,
                    evaluation=evaluation,
                )
                if self.phase_controller is not None:
                    row["phase"] = self.phase_controller.state_dict()
                self.history.append(row)
                self._boundary = True
                self.save(last)
            except BaseException:
                self._failed, self._boundary = True, False
                close = getattr(self.collector, "close", None)
                if close:
                    with suppress(Exception):
                        close()
                raise
        close = getattr(self.collector, "close", None)
        if close:
            close()
        return dict(
            round=self.round_index,
            updates=self.learner.num_updates,
            samples=self.dataset.view().size,
            history=copy.deepcopy(self.history),
            checkpoint=str(last),
        )

    def save(self, path: str | Path) -> None:
        """Atomically save a complete boundary including data and RNG identities.

        Args:
            path: Destination checkpoint.
        """
        if not self._boundary or self._failed:
            raise RuntimeError("Checkpoints require a successful round boundary")
        if Path(path).exists():
            existing = torch.load(path, map_location="cpu", weights_only=True)
            if (
                existing.get("run_id") != self._run_id
                or existing.get("round_index", -1) > self.round_index
            ):
                raise ValueError(
                    "Checkpoint destination belongs to another or newer run"
                )
        manifest = self.dataset.commit()
        state = dict(
            version=1,
            initial_updates=self._initial_updates,
            run_id=self._run_id,
            contract=self._contract(),
            round_index=self.round_index,
            learner=self.learner.state_dict(),
            manifest=manifest,
            sampler=self.sampler.get_state(),
            rng=_rng_state(),
            history=self.history,
            replay=(
                None if self.replay_policy is None else self.replay_policy.state_dict()
            ),
        )
        if self.training_states:
            state["training_states"] = {
                name: component.state_dict()
                for name, component in self.training_states.items()
            }
        _atomic_write(Path(path), lambda f: torch.save(state, f))

    def resume(self, path: str | Path) -> None:
        """Restore a validated committed boundary, leaving orphan shards untouched.

        Args:
            path: Trusted local checkpoint from this recipe.
        """
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("version") != 1 or state.get("contract") != self._contract():
            raise ValueError("DAgger recipe, budgets or expert identity differs")
        destination = self.output / "last.pt"
        if destination.exists():
            existing = torch.load(destination, map_location="cpu", weights_only=True)
            if (
                existing.get("run_id") != state.get("run_id")
                or existing["round_index"] > state["round_index"]
            ):
                raise ValueError(
                    "Output has another or newer checkpoint; use a fresh directory"
                )
        index = state.get("round_index")
        if type(index) is not int or not 0 <= index <= self.cfg.rounds:
            raise ValueError("Invalid committed DAgger round")
        initial_updates = state.get("initial_updates")
        if (
            type(initial_updates) is not int
            or initial_updates < 0
            or state["learner"]["num_updates"]
            != initial_updates + index * self.cfg.updates_per_round
        ):
            raise ValueError("Checkpoint update count differs from its round boundary")
        self.dataset.validate_manifest(state["manifest"])
        self.learner._validate_state_dict(state["learner"])
        _validate_training_states(self.training_states, state)
        if self.phase_controller is not None and (
            state["training_states"]["dagger_phase"]["successful_updates"]
            != state["learner"]["num_updates"]
        ):
            raise ValueError("Phase checkpoint differs from the learner update count")
        if self.replay_policy is not None:
            self.replay_policy.validate_state_dict(state["replay"])
        probe = torch.Generator(device="cpu")
        probe.set_state(state["sampler"])
        if (
            state["rng"]["cuda"]
            and len(state["rng"]["cuda"]) != torch.cuda.device_count()
        ):
            raise ValueError("CUDA RNG layout differs from the checkpoint")
        self.learner.load_state_dict(state["learner"])
        for name, component in self.training_states.items():
            component.load_state_dict(state["training_states"][name])
        self.dataset.restore(state["manifest"])
        self.sampler.set_state(state["sampler"])
        self.round_index, self.history = index, copy.deepcopy(state["history"])
        self._initial_updates = initial_updates
        self._run_id = state["run_id"]
        if self.replay_policy is not None:
            self.replay_policy.load_state_dict(state["replay"])
        _restore_rng(state["rng"])
        self._failed, self._boundary = False, True
