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
from embodichain.data_pipeline.datasets.tensor_shards import _atomic_write
from .types import (
    BetaScheduleCfg,
    CollectionRequest,
    ExpertPolicy,
    PolicyAdapter,
    TorchPolicyAdapter,
)
from .experiments import CoverageReleaseCfg, CoverageReleaseLedger, StageReplayPolicy
from .trainer import _rng_state, _restore_rng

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
    """

    total_updates: int = MISSING
    max_updates_per_snapshot: int = 1000
    batch_size: int = 32
    seed: int = 0
    beta: BetaScheduleCfg = BetaScheduleCfg()


class StreamingDaggerTrainer:
    """Overlap one ODS producer group with training from complete archived history.

    Args:
        cfg: Explicit streaming budgets.
        backend: ODSDaggerCollector; one producer group is collected per snapshot.
        expert: Oracle identity for the worker.
        learner: Shared supervised learner.
        output: Fresh run directory for a final warm-start snapshot.
        policy_factory: Wrap an owned model for frozen collection.
        replay_policy: Optional stage-directed experiment; defaults to uniform.
        coverage: Optional effective-coverage retention experiment.
        calibrate: Optional independent stage calibration at snapshot boundaries.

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
        replay_policy: StageReplayPolicy | None = None,
        coverage: CoverageReleaseCfg | None = None,
        calibrate: (
            Callable[[PolicyAdapter], Mapping[int, tuple[int, int]]] | None
        ) = None,
    ) -> None:
        cfg.validate()
        if any(
            type(v) is not int or v < 1
            for v in (cfg.total_updates, cfg.max_updates_per_snapshot, cfg.batch_size)
        ):
            raise ValueError("Streaming update and batch budgets must be positive")
        if type(cfg.seed) is not int or cfg.seed < 0:
            raise ValueError("Streaming seed must be nonnegative")
        cfg.beta.value(0)
        if (
            coverage is not None
            and coverage.enabled
            and coverage.max_resident_updates > cfg.max_updates_per_snapshot
        ):
            raise ValueError(
                "Coverage age bound must fit the policy-refresh update budget"
            )
        if torch.distributed.is_initialized():
            raise ValueError("Streaming DAgger currently uses a single learner process")
        self.cfg, self.backend, self.expert, self.learner = (
            copy.deepcopy(cfg),
            backend,
            expert,
            learner,
        )
        self.output = Path(output)
        self.policy_factory, self.calibrate = policy_factory, calibrate
        self.replay = replay_policy or StageReplayPolicy()
        self.coverage = (
            CoverageReleaseLedger(coverage)
            if coverage is not None and coverage.enabled
            else None
        )

    def run(self) -> dict[str, Any]:
        """Train an explicitly asynchronous variant and close its producer.

        Returns:
            Successful update, archive, coverage and checkpoint receipts.
        """
        self.output.mkdir(parents=True, exist_ok=False)
        dataset = self.backend.dataset
        view = dataset.view()
        version = int(view.index["round_index"].max()) + 1 if view.size else 0
        schedule_round = 0
        sampler = torch.Generator(device="cpu").manual_seed(self.cfg.seed + 104729)
        started = self.learner.num_updates
        boundary = started
        pending: set[int] = set()
        releases = []
        metrics: dict[str, Any] = {}

        def snapshot() -> PolicyAdapter:
            return self.policy_factory(
                copy.deepcopy(self.learner.model).eval().requires_grad_(False)
            )

        def publish() -> None:
            nonlocal version, schedule_round, boundary
            rng = _rng_state()
            try:
                policy = snapshot()
                if self.calibrate:
                    self.replay.calibrate(self.calibrate(snapshot()))
                request = CollectionRequest(
                    version,
                    version,
                    self.backend.num_envs,
                    self.cfg.beta.value(schedule_round),
                    self.cfg.seed + 1009 * schedule_round,
                    self.replay.collection_probabilities(view),
                )
                self.backend.begin(policy, self.expert, request)
            finally:
                _restore_rng(rng)
            version += 1
            schedule_round += 1
            boundary = self.learner.num_updates

        def ingest(receipt: Mapping[str, Any] | None) -> None:
            nonlocal view
            if receipt is None:
                return
            if self.coverage:
                self.coverage.register(
                    receipt["generation"],
                    receipt["frames"],
                    archived_manifest=receipt["manifest"],
                    update=self.learner.num_updates,
                )
                pending.add(receipt["generation"])
            else:
                self.backend.acknowledge(receipt["generation"])
            view = dataset.view()

        def release_ready() -> None:
            if self.coverage:
                for generation in sorted(pending):
                    if self.coverage.ready(generation, update=self.learner.num_updates):
                        self.backend.acknowledge(generation)
                        releases.append(
                            self.coverage.release(
                                generation, update=self.learner.num_updates
                            )
                        )
                        pending.remove(generation)

        try:
            publish()
            ingest(self.backend.poll(wait=not view.size))
            device = next(self.learner.model.parameters()).device
            while self.learner.num_updates - started < self.cfg.total_updates:
                release_ready()
                ingest(self.backend.poll())
                if (
                    self.learner.num_updates - boundary
                    >= self.cfg.max_updates_per_snapshot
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
                indices = self.replay.sample_indices(
                    view, self.cfg.batch_size, candidate
                )
                record = view.read(indices)
                batch = view.encoder(record)
                metrics = self.learner.update(batch.to(device))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                sampler.set_state(candidate.get_state())
                self.backend.record_update(record, update=self.learner.num_updates)
                if self.coverage:
                    consumed = batch.masks["valid"].reshape(len(indices), -1)
                    self.coverage.commit(
                        {**record, "label_valid": consumed},
                        update=self.learner.num_updates,
                    )
            release_ready()
            state = dict(
                kind="streaming-dagger-warm-start-v1",
                learner=self.learner.state_dict(),
                manifest=dataset.commit(),
                cfg=self.cfg.to_dict(),
                schema=dataset.schema,
                encoder_id=dataset.encoder_id,
                replay=self.replay.state_dict(),
                coverage=None if self.coverage is None else self.coverage.cfg.to_dict(),
                expert_id=self.expert.expert_id,
                sampler=sampler.get_state(),
                last_metrics=metrics,
                releases=releases,
                resident_generations=sorted(pending),
            )
            path = self.output / "streaming.pt"
            _atomic_write(path, lambda f: torch.save(state, f))
            return dict(
                updates=self.learner.num_updates - started,
                samples=view.size,
                snapshots=schedule_round,
                releases=releases,
                checkpoint=str(path),
                metrics=metrics,
            )
        finally:
            self.backend.close()
