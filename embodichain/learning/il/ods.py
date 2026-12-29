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

"""Optional grouped ODS transport for the same standard DAgger collector."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import asdict
import importlib
import json
import time
import uuid
from pathlib import Path
from typing import Any
import torch

from embodichain.data_pipeline.datasets.tensor_shards import (
    _hash,
    _json,
    _map,
)
from embodichain.learning.checkpoint import atomic_write
from .dataset import DaggerDataset, _cat
from .types import CollectionRequest, ExpertPolicy, PolicyAdapter

__all__ = ["ODSDaggerCollector", "dagger_record_spec", "fill_dagger_group"]


def _append_event(path: Path, event: Mapping[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(dict(event), allow_nan=False) + "\n")


def dagger_record_spec(
    observation: Mapping[str, Any],
    action_shape: tuple[int, ...],
    *,
    action_dtype: str = "float32",
    expert_horizon: int = 1,
) -> dict[str, Any]:
    """Declare numeric records without constructing a simulator.

    Args:
        observation: Nested observation declaration; leaves contain shape and dtype.
        action_shape: Physical single-step action shape, excluding the batch axis.
        action_dtype: Torch dtype name for actions.
        expert_horizon: Number of directly proposed expert targets per anchor.

    Returns:
        Record declaration used to allocate optional ODS payload fields.
    """
    if type(expert_horizon) is not int or expert_horizon < 1:
        raise ValueError("expert_horizon must be positive")

    def field(shape, dtype):
        return dict(shape=list(shape), dtype=dtype)

    scalar = {
        k: field((), "int64")
        for k in (
            "episode_id",
            "frame_index",
            "segment_id",
            "round_index",
            "policy_version",
            "target_kind",
            "source_kind",
            "stage_id",
            "collection_index",
        )
    }
    return dict(
        obs=copy.deepcopy(dict(observation)),
        targets=field((expert_horizon, *action_shape), action_dtype),
        label_valid=field((expert_horizon,), "bool"),
        executed=field(action_shape, action_dtype),
        control_source=field((), "bool"),
        terminated=field((), "bool"),
        truncated=field((), "bool"),
        task_success=field((), "bool"),
        outcome_known=field((), "bool"),
        **scalar,
    )


def _fields(spec: Mapping[str, Any], path: tuple[str, ...] = ()):
    if set(spec) == {"shape", "dtype"}:
        yield path, dict(spec)
    else:
        for key, child in sorted(spec.items()):
            yield from _fields(child, (*path, key))


def _get(tree: Any, path: tuple[str, ...]) -> Any:
    for key in path:
        tree = tree[key]
    return tree


def _unpack(buffer: Any, spec: Mapping[str, Any], mask: torch.Tensor) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for i, (path, _) in enumerate(_fields(spec)):
        parent = result
        for key in path[:-1]:
            parent = parent.setdefault(key, {})
        parent[path[-1]] = buffer[f"il_record_{i}"][mask]
    return result


class ODSDaggerCollector:
    """Collect through a caller-declared worker factory and durable acknowledgements.

    Args:
        cfg: OnlineDataEngineCfg for a physical environment. The adapter selects
            manual grouped consumer acknowledgement and its labelled runner.
        dataset: The same cumulative dataset passed to DaggerTrainer.
        snapshot_dir: Run-local directory for immutable weights and requests.
        worker_factory: Importable module:function returning (collector, student,
            expert), called with (env, policy_state, factory_options).
        record_spec: Numeric record declaration from dagger_record_spec.
        factory_options: JSON model, normalization, expert and collector settings.
        timeout: Maximum seconds waiting for each publication.
        copy_frames: Maximum frames copied per row at once.
        telemetry: Record same-host monotonic label/publication/first-update events.

    The factory is explicit so policy construction is installable and does not
    pickle arbitrary live models. ODS generation and policy version are separate.
    All records are archived before a group is acknowledged. The adapter owns
    its engine; close stops it and is also used at trainer boundaries.
    """

    def __init__(
        self,
        cfg: Any,
        dataset: DaggerDataset,
        snapshot_dir: str | Path,
        *,
        worker_factory: str,
        record_spec: Mapping[str, Any],
        factory_options: Mapping[str, Any] | None = None,
        timeout: float = 600.0,
        copy_frames: int = 32,
        telemetry: bool = True,
        retain_snapshots: int | None = None,
    ) -> None:
        if worker_factory.count(":") != 1 or not all(worker_factory.split(":")):
            raise ValueError("Worker factory must be module:function")
        if (
            timeout <= 0
            or not torch.isfinite(torch.tensor(timeout))
            or type(copy_frames) is not int
            or copy_frames < 1
        ):
            raise ValueError("Expected finite wait and copy bounds")
        self.cfg, self.dataset = copy.deepcopy(cfg), dataset
        self.directory = Path(snapshot_dir).resolve()
        self.worker_factory, self.spec = worker_factory, copy.deepcopy(
            dict(record_spec)
        )
        self.options = json.loads(_json(dict(factory_options or {})))
        if retain_snapshots is not None and (
            type(retain_snapshots) is not int or retain_snapshots < 1
        ):
            raise ValueError("retain_snapshots must be None or a positive integer")
        self.timeout, self.copy_frames = timeout, copy_frames
        self.telemetry = telemetry
        self.retain_snapshots = retain_snapshots
        self._snapshot_files: list[Path] = []
        self._session_id = uuid.uuid4().hex
        self._first_updates: set[tuple[int, int]] = set()
        self.engine: Any = None
        self._generation = 0
        self._remaining = 0
        self._inflight = False
        self._unacknowledged: set[int] = set()
        self.cfg.refill_policy = "manual"
        self.cfg.group_release_policy = "consumer_ack"
        self.cfg.group_min_draws = None
        self.cfg.episode_runner = None
        self.cfg.include_provenance = True
        self.cfg.labelled_group_runner = "embodichain.learning.il.ods:fill_dagger_group"
        self.cfg.payload_fields = {
            f"il_record_{i}": declaration
            for i, (_, declaration) in enumerate(_fields(self.spec))
        }
        self.cfg.producer_context = {
            "request_path": str(self.directory / "request.json")
        }

    def collect_into(
        self,
        policy: PolicyAdapter,
        expert: ExpertPolicy,
        request: CollectionRequest,
        dataset: DaggerDataset,
    ) -> None:
        """Archive one frozen request before training starts.

        Args:
            policy: Frozen adapter exposing its model state_dict.
            expert: Owner-side expert identity, checked against the worker expert.
            request: Full round request, divisible by producer width.
            dataset: Must be this adapter's configured cumulative dataset.
        """
        from embodichain.data_pipeline.engine import OnlineDataEngine

        request.validate()
        if dataset is not self.dataset:
            raise ValueError("ODS acknowledgement must use the receiving dataset")
        self.begin(policy, expert, request)
        while not self.complete:
            receipt = self.poll(wait=True)
            if receipt is None:
                raise RuntimeError("An unacknowledged group blocks standard collection")
            self.acknowledge(receipt["generation"])

    @property
    def num_envs(self) -> int:
        """Producer width resolved without starting its simulation worker."""
        if self.engine is None:
            from embodichain.data_pipeline.engine import OnlineDataEngine

            self.engine = OnlineDataEngine(self.cfg)
        return self.engine.resolved_gym_config.get("num_envs", 1)

    @property
    def complete(self) -> bool:
        """Whether all groups of the last request have been durably ingested."""
        return self._remaining == 0

    def begin(
        self, policy: PolicyAdapter, expert: ExpertPolicy, request: CollectionRequest
    ) -> None:
        """Publish a frozen request, initially starting the owned worker.

        Args:
            policy: Frozen student with an exportable model.
            expert: Expected worker expert identity.
            request: Complete producer-group episode quotas.
        """
        from embodichain.data_pipeline.engine import OnlineDataEngine

        request.validate()
        if not self.complete:
            raise RuntimeError("Cannot replace an incomplete collecting policy request")
        if self.engine is None:
            self.engine = OnlineDataEngine(self.cfg)
        width = self.engine.resolved_gym_config.get("num_envs", 1)
        if request.episodes % width:
            raise ValueError(
                "ODS standard collection requires whole producer-group episode quotas"
            )
        weights = self.directory / f"policy_{request.round_index}.pt"
        state = {
            k: (
                v.detach().cpu().clone()
                if isinstance(v, torch.Tensor)
                else copy.deepcopy(v)
            )
            for k, v in policy.model.state_dict().items()
        }
        atomic_write(weights, lambda f: torch.save(state, f))
        if weights not in self._snapshot_files:
            self._snapshot_files.append(weights)
        if self.retain_snapshots is not None:
            while len(self._snapshot_files) > self.retain_snapshots:
                stale = self._snapshot_files.pop(0)
                if stale != weights and stale.exists():
                    stale.unlink()
        description = dict(
            request=asdict(request),
            weights=str(weights),
            sha256=_hash(weights),
            expert_id=expert.expert_id,
            factory=self.worker_factory,
            options=self.options,
            record_spec=self.spec,
            label_events=(
                str(self.directory / "label_events.jsonl") if self.telemetry else None
            ),
            session_id=self._session_id,
        )
        atomic_write(
            self.directory / "request.json", lambda f: f.write(_json(description))
        )
        if self.telemetry:
            _append_event(
                self.directory / "events.jsonl",
                dict(
                    event="snapshot",
                    session_id=self._session_id,
                    policy_version=request.policy_version,
                    monotonic_ns=time.monotonic_ns(),
                    policy_sha256=description["sha256"],
                ),
            )
        self._remaining = request.episodes // width
        if self._generation == 0:
            self.engine.start()
            self._generation = 1
            self._inflight = True

    def poll(self, *, wait: bool = False) -> dict[str, Any] | None:
        """Ingest a ready group without implicitly acknowledging its storage.

        Args:
            wait: Wait within the configured timeout for an authorized publication.

        Returns:
            Durable manifest, generation and eligible original frame IDs, or None
            when no group is ready or a consumer-held group prevents production.
        """
        if self.complete:
            return None
        if not self._inflight:
            generation = self.engine.try_refill_group()
            if generation is None:
                return None
            self._generation, self._inflight = generation, True
        deadline = time.monotonic() + self.timeout
        while True:
            events = self.engine.drain_lifecycle_events()
            if events:
                with (self.directory / "lifecycle.jsonl").open("a") as stream:
                    for event in events:
                        stream.write(json.dumps(event) + "\n")
            if (
                self.engine.get_flow_status()["completed_generation"]
                >= self._generation
            ):
                break
            if not wait:
                return None
            if time.monotonic() >= deadline:
                raise TimeoutError("DAgger publication exceeded its finite wait budget")
            time.sleep(min(0.01, max(0.0, deadline - time.monotonic())))
        keys = ["valid", *self.cfg.payload_fields]
        timestamp_key = "ods_published_at_monotonic_ns"
        if timestamp_key in self.engine.shared_buffer.keys():
            keys.append(timestamp_key)
        received_ns = time.monotonic_ns()
        published_ns = None
        width = self.engine.resolved_gym_config.get("num_envs", 1)
        capacity = self.engine.shared_buffer.shape[1]
        eligible: dict[int, list[int]] = {}
        for row in range(width):
            for begin in range(0, capacity, self.copy_frames):
                block = self.engine.snapshot_group(
                    self._generation,
                    keys,
                    rows=slice(row, row + 1),
                    frames=slice(begin, min(begin + self.copy_frames, capacity)),
                )[0]
                mask = block["valid"].bool()
                if mask.any():
                    if timestamp_key in block.keys():
                        published_ns = int(block[timestamp_key][mask][0])
                    records = _unpack(block, self.spec, mask)
                    self.dataset.append(records)
                    for episode, frame in zip(
                        records["episode_id"].tolist(), records["frame_index"].tolist()
                    ):
                        eligible.setdefault(episode, []).append(frame)
        manifest = self.dataset.commit()
        self._remaining -= 1
        self._inflight = False
        self._unacknowledged.add(self._generation)
        if self.telemetry:
            _append_event(
                self.directory / "events.jsonl",
                dict(
                    event="archived",
                    session_id=self._session_id,
                    generation=self._generation,
                    published_monotonic_ns=published_ns,
                    received_monotonic_ns=received_ns,
                    monotonic_ns=time.monotonic_ns(),
                    manifest=manifest,
                    episode_ids=list(eligible),
                ),
            )
        return dict(generation=self._generation, manifest=manifest, frames=eligible)

    def record_update(self, record: Mapping[str, Any], *, update: int) -> None:
        """Record each anchor's first successful optimizer use in this session.

        Args:
            record: Sample identities from the owned dataset batch.
            update: Successful synchronized optimizer update counter.

        Session identity distinguishes recovery and repeated evaluation runs.
        This diagnostic does not grant ODS recycling credits.
        """
        if not self.telemetry:
            return
        identities = dict.fromkeys(
            zip(record["episode_id"].tolist(), record["frame_index"].tolist())
        )
        fresh = [
            identity for identity in identities if identity not in self._first_updates
        ]
        if fresh:
            _append_event(
                self.directory / "events.jsonl",
                dict(
                    event="first_update",
                    session_id=self._session_id,
                    monotonic_ns=time.monotonic_ns(),
                    update=update,
                    sample_ids=fresh,
                ),
            )
            self._first_updates.update(fresh)

    def acknowledge(self, generation: int) -> None:
        """Release a durably ingested group, after any caller-owned coverage gate.

        Args:
            generation: Publication returned by poll.
        """
        if generation not in self._unacknowledged:
            raise ValueError("No unacknowledged archive receipt for this generation")
        self.engine.acknowledge_group(generation)
        self._unacknowledged.remove(generation)

    def close(self) -> None:
        """Stop the owned worker, including after failed collection."""
        if self.engine is not None:
            # Retain ownership if shutdown fails so a caller can retry stop().
            self.engine.stop()
            self.engine = None
            self._generation = 0
            self._remaining = 0
            self._inflight = False
            self._unacknowledged.clear()


def fill_dagger_group(
    env: Any,
    *,
    buffer: Any,
    generation: int,
    should_stop: Any,
    context: Mapping[str, Any] | None = None,
) -> Any:
    """ODS runner publishing complete labelled episodes from a standard collector.

    Args:
        env: Worker-owned physical environment.
        buffer: Reserved producer-width tensor rows.
        generation: Data publication identity.
        should_stop: Cancellation callback.
        context: Caller-owned request path supplied by ODS.

    Returns:
        A validated LabelledGroup, or None on shutdown.

    The worker factory must return the same collection semantics as the local
    backend. Stored record order is recovered using collection_index, independent
    of episode completion order.
    """
    from embodichain.data_pipeline.engine import LabelledGroup

    obj = env.unwrapped
    if context is None:
        raise ValueError("DAgger producer requires its request context")
    description = json.loads(Path(context["request_path"]).read_text())
    identity = (description["sha256"], description["request"]["round_index"])
    session = getattr(obj, "_il_dagger_session", None)
    if session is None or session["identity"] != identity:
        if session is not None and session["published"] != session["request"].episodes:
            raise RuntimeError("Cannot replace an unfinished collection request")
        weights = Path(description["weights"])
        if _hash(weights) != description["sha256"]:
            raise ValueError("Collecting policy snapshot changed")
        module, name = description["factory"].split(":")
        factory = getattr(importlib.import_module(module), name)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        collector, policy, expert = factory(env, state, description["options"])
        if expert.expert_id != description["expert_id"]:
            raise ValueError("Worker expert identity differs from the requested expert")
        request = CollectionRequest(**description["request"])
        original_observer = collector.on_labels
        if description.get("label_events"):
            previous_observer = collector.on_labels

            def observe_labels(event: Mapping[str, Any]) -> None:
                _append_event(
                    Path(description["label_events"]),
                    {**event, "session_id": description["session_id"]},
                )
                if previous_observer:
                    previous_observer(event)

            collector.on_labels = observe_labels
        session = dict(
            identity=identity,
            request=request,
            pending={},
            ready=[],
            iterator=iter(collector.collect(policy, expert, request)),
            published=0,
            collector=collector,
            original_observer=original_observer,
        )
        obj._il_dagger_session = session
    old_buffer = getattr(obj, "rollout_buffer", None)
    obj.rollout_buffer = None
    try:
        while len(session["ready"]) < len(buffer):
            if should_stop():
                return None
            try:
                records = next(session["iterator"])
            except StopIteration as error:
                raise RuntimeError(
                    "Collector ended before the requested group was complete"
                ) from error
            for i, episode in enumerate(records["episode_id"].tolist()):
                row = _map(records, lambda t: t[i : i + 1].clone())
                session["pending"].setdefault(episode, []).append(row)
                if bool(records["terminated"][i] | records["truncated"][i]):
                    session["ready"].append(_cat(session["pending"].pop(episode)))
    finally:
        obj.rollout_buffer = old_buffer
    accepted = session["ready"][: len(buffer)]
    del session["ready"][: len(buffer)]
    buffer["valid"].zero_()
    buffer["continuity_id"].fill_(-1)
    lengths = []
    for row, record in enumerate(accepted):
        frames = record["frame_index"]
        length = len(frames)
        if length > buffer.shape[1] or not torch.equal(frames, torch.arange(length)):
            raise ValueError(
                "Collected episode exceeds or disagrees with ODS time coordinates"
            )
        for i, (path, _) in enumerate(_fields(description["record_spec"])):
            value = _get(record, path)
            destination = buffer[f"il_record_{i}"][row, :length]
            if value.shape != destination.shape or value.dtype != destination.dtype:
                raise ValueError(
                    "Collected record does not match the declared tensor payload"
                )
            destination.copy_(value)
        buffer["actions"][row, :length].copy_(
            record["targets"][:, 0].reshape(length, -1)
        )
        buffer["valid"][row, :length] = True
        buffer["continuity_id"][row, :length] = row
        lengths.append(length)
    session["published"] += len(accepted)
    if session["published"] == session["request"].episodes:
        session["iterator"].close()
        session.pop("collector").on_labels = session.pop("original_observer")
    return LabelledGroup(
        tuple(lengths),
        tuple(bool(record["task_success"][-1]) for record in accepted),
        "DAgger expert supervision",
    )
