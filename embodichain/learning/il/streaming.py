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

"""Explicit single-producer streaming DAgger variant with bounded policy age."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
from dataclasses import MISSING
from pathlib import Path
from typing import Any
import torch
from torch import nn
from embodichain.utils import configclass
from embodichain.learning.sl import SupervisedLearner
from embodichain.learning.sl.types import SupervisedTrainingState
from embodichain.data_pipeline.datasets.tensor_shards import _atomic_write
from .types import (
    BetaScheduleCfg,
    CollectionRequest,
    ExpertPolicy,
    PolicyAdapter,
    TorchPolicyAdapter,
)
from .phases import DaggerPhaseController
from .trainer import (
    _RecentHistorySampler,
    _rng_state,
    _restore_rng,
    _training_states,
    _state_types,
)

__all__ = ["StreamingDaggerCfg", "StreamingDaggerTrainer"]


@configclass
class StreamingDaggerCfg:
    """Budgets for the opt-in asynchronous variant, distinct from standard rounds.

    Args:
        total_updates: Successful optimizer updates in this invocation.
        max_updates_per_snapshot: Maximum updates before finishing a pending
            collection group and refreshing the frozen collecting policy.
        batch_size: Anchors per update.
        seed: Collection and sampling RNG root.
        beta: Expert execution schedule over collecting snapshots.
        drain_pending_on_completion: Finish and durably archive the already
            requested producer group before the final checkpoint. It earns no
            optimizer credit and starts no additional snapshot.
    """

    total_updates: int = MISSING
    max_updates_per_snapshot: int = 1000
    batch_size: int = 32
    seed: int = 0
    beta: BetaScheduleCfg = BetaScheduleCfg()
    drain_pending_on_completion: bool = False
    recent_fraction: float = 0.0
    recent_episodes: int = 10


class StreamingDaggerTrainer:
    """Overlap one ODS producer group with training from complete archived history.

    Args:
        cfg: Explicit streaming budgets.
        backend: ODSDaggerCollector; one producer group is collected per snapshot.
        expert: Oracle identity for the worker.
        learner: Shared supervised learner.
        output: Fresh run directory for a final warm-start snapshot.
        policy_factory: Wrap an owned model for frozen collection.
        training_states: Optional successful-update/checkpoint participants.
        phase_controller: Optional fixed-update activation and beta controller,
            automatically registered under ``dagger_phase``.

    A native collecting snapshot is replaced only between groups. Excess policy
    age causes a bounded wait, not unbounded updates on increasingly stale data.
    Final checkpoints are warm-start artifacts, not exact live-worker recovery.
    """

    def __init__(
        self,
        cfg: StreamingDaggerCfg,
        backend: Any,
        expert: ExpertPolicy,
        learner: SupervisedLearner,
        output: str | Path,
        *,
        policy_factory: Callable[[nn.Module], PolicyAdapter] = TorchPolicyAdapter,
        training_states: Mapping[str, SupervisedTrainingState] | None = None,
        phase_controller: DaggerPhaseController | None = None,
    ) -> None:
        cfg.validate()
        if any(
            type(v) is not int or v < 1
            for v in (cfg.total_updates, cfg.max_updates_per_snapshot, cfg.batch_size)
        ):
            raise ValueError("Streaming update and batch budgets must be positive")
        if type(cfg.seed) is not int or cfg.seed < 0:
            raise ValueError("Streaming seed must be nonnegative")
        if type(cfg.drain_pending_on_completion) is not bool:
            raise ValueError("Completion drain must be a Boolean declaration")
        cfg.beta.value(0)
        if torch.distributed.is_initialized():
            raise ValueError("Streaming DAgger currently uses a single learner process")
        self.cfg, self.backend, self.expert, self.learner = (
            copy.deepcopy(cfg),
            backend,
            expert,
            learner,
        )
        self.output = Path(output)
        self.policy_factory = policy_factory
        self.training_states = _training_states(training_states, phase_controller)
        self.phase_controller = phase_controller
        if phase_controller is not None and (
            phase_controller.successful_updates != learner.num_updates
        ):
            raise ValueError("Phase and learner successful-update counts differ")
        if phase_controller is not None and (
            learner.num_updates + cfg.total_updates > phase_controller.cfg.total_updates
        ):
            raise ValueError(
                "Streaming budget exceeds the phase controller update budget"
            )
        self._recent_sampler = _RecentHistorySampler(
            cfg.recent_fraction, cfg.recent_episodes
        )

    def run(self) -> dict[str, Any]:
        """Train an explicitly asynchronous variant and close its producer.

        Returns:
            Successful update, archive and checkpoint receipts.
        """
        self.output.mkdir(parents=True, exist_ok=False)
        dataset = self.backend.dataset
        view = dataset.view()
        version = int(view.index["round_index"].max()) + 1 if view.size else 0
        schedule_round = 0
        sampler = torch.Generator(device="cpu").manual_seed(self.cfg.seed + 104729)
        started = self.learner.num_updates
        boundary = started
        metrics: dict[str, Any] = {}
        collecting_phase: str | None = None

        def snapshot() -> PolicyAdapter:
            return self.policy_factory(
                copy.deepcopy(self.learner.model).eval().requires_grad_(False)
            )

        def publish() -> None:
            nonlocal version, schedule_round, boundary, collecting_phase
            rng = _rng_state()
            try:
                policy = snapshot()
                request = CollectionRequest(
                    version,
                    version,
                    self.backend.num_envs,
                    (
                        self.cfg.beta.value(schedule_round)
                        if self.phase_controller is None
                        else self.phase_controller.beta_for_collection(schedule_round)
                    ),
                    self.cfg.seed + 1009 * schedule_round,
                )
                self.backend.begin(policy, self.expert, request)
                if self.phase_controller is not None:
                    self.phase_controller.record_policy_version(request.policy_version)
                    collecting_phase = self.phase_controller.state_dict()["phase"]
            finally:
                _restore_rng(rng)
            version += 1
            schedule_round += 1
            boundary = self.learner.num_updates

        def ingest(receipt: Mapping[str, Any] | None) -> None:
            nonlocal view
            if receipt is None:
                return
            self.backend.acknowledge(receipt["generation"])
            view = dataset.view()

        try:
            publish()
            ingest(self.backend.poll(wait=not view.size))
            device = next(self.learner.model.parameters()).device
            while self.learner.num_updates - started < self.cfg.total_updates:
                ingest(self.backend.poll())
                if (
                    self.learner.num_updates - boundary
                    >= self.cfg.max_updates_per_snapshot
                    or (
                        self.phase_controller is not None
                        and collecting_phase
                        != self.phase_controller.state_dict()["phase"]
                    )
                ):
                    if not self.backend.complete:
                        receipt = self.backend.poll(wait=True)
                        if receipt is None:
                            raise RuntimeError(
                                "Retention blocked a required policy refresh"
                            )
                        ingest(receipt)
                    publish()
                    ingest(self.backend.poll())
                if not view.size:
                    ingest(self.backend.poll(wait=True))
                    if not view.size:
                        raise RuntimeError(
                            "Streaming source has no archived supervision"
                        )
                candidate = torch.Generator(device="cpu")
                candidate.set_state(sampler.get_state())
                indices = self._recent_sampler.sample(
                    view, self.cfg.batch_size, candidate
                )
                record = view.read(indices)
                batch = view.encoder(record)
                metrics = self.learner.update(batch.to(device))
                for component in self.training_states.values():
                    component.on_update(self.learner)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                sampler.set_state(candidate.get_state())
                self.backend.record_update(record, update=self.learner.num_updates)
            completion_drain = dict(generations=[], samples_added=0)
            if self.cfg.drain_pending_on_completion:
                previous_size = view.size
                while not self.backend.complete:
                    receipt = self.backend.poll(wait=True)
                    if receipt is None:
                        raise RuntimeError(
                            "The pending completion group could not be archived"
                        )
                    ingest(receipt)
                    completion_drain["generations"].append(receipt["generation"])
                completion_drain["samples_added"] = view.size - previous_size
            state = dict(
                kind="streaming-dagger-warm-start-v1",
                learner=self.learner.state_dict(),
                manifest=dataset.commit(),
                cfg=self.cfg.to_dict(),
                schema=dataset.schema,
                encoder_id=dataset.encoder_id,
                expert_id=self.expert.expert_id,
                sampler=sampler.get_state(),
                last_metrics=metrics,
            )
            if self.cfg.drain_pending_on_completion:
                state["completion_drain"] = completion_drain
            if self.training_states:
                state["training_state_types"] = _state_types(self.training_states)
                state["training_states"] = {
                    name: component.state_dict()
                    for name, component in self.training_states.items()
                }
            path = self.output / "streaming.pt"
            _atomic_write(path, lambda f: torch.save(state, f))
            return dict(
                updates=self.learner.num_updates - started,
                samples=view.size,
                snapshots=schedule_round,
                checkpoint=str(path),
                metrics=metrics,
                **(
                    {"completion_drain": completion_drain}
                    if self.cfg.drain_pending_on_completion
                    else {}
                ),
            )
        finally:
            self.backend.close()
