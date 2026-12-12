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

"""One task/model factory and the shared offline, roundwise and streaming trainers."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
from functools import partial
import hashlib
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from embodichain.learning.il import (
    CollectionRequest,
    DaggerCfg,
    DaggerDataset,
    DaggerTrainer,
)
from embodichain.learning.il.phases import DaggerPhaseCfg, DaggerPhaseController
from embodichain.learning.il.streaming import StreamingDaggerCfg, StreamingDaggerTrainer
from embodichain.learning.il.ods import ODSDaggerCollector, dagger_record_spec
from embodichain.learning.il.trainer import _rng_state, _restore_rng
from embodichain.data_pipeline.engine import OnlineDataEngineCfg

from ._factory import (
    CAMERAS,
    CONFIGS,
    ModelFactory,
    _encoder_id,
    panda_tcp_fk,
    make_collector,
    make_environment,
)
from ._protocol import digest, disk_gate, journal, read, write, verify_source

__all__ = ["bootstrap", "train", "main"]


def _phase_cfg(
    protocol: dict[str, Any], *, feedback_enabled: bool = True
) -> DaggerPhaseCfg:
    """Bind the protocol's optional decay and nominal interleaving to DaggerPhaseCfg."""
    return DaggerPhaseCfg(
        total_updates=protocol["total_updates"],
        warmup_updates=protocol["warmup_updates"],
        feedback_enabled=feedback_enabled,
        beta_kind=protocol.get("beta_kind", "linear"),
        beta_start=float(protocol.get("beta_start", 0.5)),
        beta_end=float(protocol.get("beta_end", 0.0)),
        beta_rampdown_updates=protocol.get("beta_rampdown_updates", 4000),
        nominal_interleave_ratio=(
            float(protocol.get("nominal_interleave_ratio", 0.0))
            if feedback_enabled
            else 0.0
        ),
    )


def _stage_weights(protocol: dict[str, Any], task: str) -> dict[int, float] | None:
    raw = protocol.get("stage_weights")
    if not isinstance(raw, dict):
        return None
    task_map = raw.get(task)
    if not isinstance(task_map, dict) or not task_map:
        return None
    return {int(k): float(v) for k, v in task_map.items()}


def _seed(seed: int) -> None:
    torch.set_num_threads(2)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _schema(task: str, expert_id: str, env: Any) -> dict[str, Any]:
    return dict(
        task=task,
        expert_id=expert_id,
        supervision="current-step-H1",
        action="full-joint-position",
        controller=dict(device=str(env.device), dtype=str(env.robot.get_qpos().dtype)),
        horizon=300,
        joint_names=list(env.robot.joint_names),
        control_dt=env.step_dt,
        camera_ids=list(CAMERAS[task]),
        source_rgb_shape=[256, 256, 3] if task == "stack" else [224, 224, 3],
        recorded_success="reference final predicate; strict stability evaluated independently",
    )


def _dataset(
    path: Path,
    schema: dict[str, Any],
    factory: ModelFactory | None = None,
    *,
    action_reference: str | None = None,
    include_tcp_fk: bool = False,
    two_view_mosaic: bool = False,
) -> DaggerDataset:
    options = {} if factory is None else {"encoder": factory.encoder()}
    if factory is not None:
        identity = factory.encoder_id
    else:
        identity = _encoder_id(
            action_reference or "absolute",
            include_tcp_fk=include_tcp_fk,
            two_view_mosaic=two_view_mosaic,
        )
    if factory is not None and factory.encoder_id != identity:
        raise ValueError("Dataset codec differs from its model factory")
    return DaggerDataset(
        path,
        schema=schema,
        encoder_id=identity,
        cache_bytes=40 << 30,
        shard_bytes=16 << 20,
        codec="gzip",
        **options,
    )


class _HoldPolicy:
    def begin_collection(self, request: CollectionRequest) -> None:
        pass

    def reset(self, env_ids: torch.Tensor) -> None:
        pass

    def act(self, observation: Any, env_ids: torch.Tensor) -> torch.Tensor:
        return observation["qpos"].clone()


class _Schedule:
    """Checkpoint a declared update-based rate and report committed updates."""

    def __init__(
        self,
        learner: Any,
        total: int,
        path: Path,
        *,
        factory: ModelFactory | None = None,
        checkpoint_updates: list[int] | None = None,
    ) -> None:
        self.learner, self.total, self.path = learner, total, path
        self.codec = {} if factory is None else factory._checkpoint_metadata()
        self.checkpoint_updates = (
            None
            if checkpoint_updates is None
            else (set(int(u) for u in checkpoint_updates) | {total})
        )
        self.count = learner.num_updates
        self.first_update = self.count + 1
        self.started = time.monotonic()
        self._set_rate()

    def _set_rate(self) -> None:
        import math

        update = self.count + 1
        factor = min(1.0, update / 300) * (
            0.2 + 0.8 * (1 + math.cos(math.pi * min(1.0, update / self.total))) / 2
        )
        for group, base in zip(
            self.learner.optimizer.param_groups, (2e-4, 5e-5), strict=True
        ):
            group["lr"] = base * factor

    def on_update(self, learner: Any) -> None:
        self.count = learner.num_updates
        self._set_rate()
        if self.count == self.first_update or self.count % 100 == 0:
            if next(learner.model.parameters()).is_cuda:
                torch.cuda.synchronize()
            disk_gate(self.path.parent)
            journal(
                self.path,
                dict(
                    event="successful_update",
                    update=self.count,
                    elapsed=time.monotonic() - self.started,
                    monotonic_ns=time.monotonic_ns(),
                ),
            )
        should_save = (
            self.count in self.checkpoint_updates
            if self.checkpoint_updates is not None
            else (self.count % 6000 == 0 or self.count == self.total)
        )
        if should_save:
            target = self.path.parent / "checkpoints" / f"update-{self.count:05d}.pt"
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(target)
            from embodichain.data_pipeline.datasets.tensor_shards import _atomic_write

            _atomic_write(
                target,
                lambda stream: torch.save(
                    dict(
                        kind="evaluation-policy-only",
                        num_updates=self.count,
                        learner={"model": learner.model.state_dict()},
                        **self.codec,
                    ),
                    stream,
                ),
            )

    def state_dict(self) -> dict[str, Any]:
        return dict(total=self.total, count=self.count, **self.codec)

    def validate_state_dict(self, state: Any) -> None:
        if (
            state.get("total") != self.total
            or type(state.get("count")) is not int
            or not 0 <= state["count"] <= self.total
            or state.get("action_reference", "absolute")
            != self.codec.get("action_reference", "absolute")
            or state.get("encoder_id", _encoder_id("absolute"))
            != self.codec.get("encoder_id", _encoder_id("absolute"))
        ):
            raise ValueError("Incompatible learning-rate state")

    def load_state_dict(self, state: Any) -> None:
        self.validate_state_dict(state)
        self.count = state["count"]
        self._set_rate()


def _normalizer(
    dataset: DaggerDataset,
    env: Any,
    task: str,
    *,
    action_reference: str = "absolute",
    include_tcp_fk: bool = False,
    two_view_mosaic: bool = False,
) -> dict[str, Any]:
    effective_mosaic = bool(two_view_mosaic and len(CAMERAS[task]) == 2)
    _encoder_id(
        action_reference,
        include_tcp_fk=include_tcp_fk,
        two_view_mosaic=effective_mosaic,
    )
    view = dataset.view()
    qpos, action = [], []
    for start in range(0, view.size, 64):
        record = view.read(torch.arange(start, min(start + 64, view.size)))
        qpos.append(record["obs"]["qpos"])
        action.append(record["targets"][:, 0])
    qpos, action = torch.cat(qpos).float(), torch.cat(action).float()
    fingers = env.robot.get_joint_ids("hand" if task == "stack" else "eef")
    floor = torch.full((qpos.shape[-1],), 0.1)
    floor[fingers] = 0.02
    limits = (
        env.robot.get_qpos_limits().detach().cpu().reshape(-1, qpos.shape[-1], 2)[0]
    )
    result = dict(
        qpos_mean=qpos.mean(0).tolist(),
        qpos_std=qpos.std(0).clamp_min(floor).tolist(),
        action_mean=action.mean(0).tolist(),
        action_std=action.std(0).clamp_min(floor).tolist(),
        joint_low=limits[:, 0].tolist(),
        joint_high=limits[:, 1].tolist(),
        finger_indices=list(fingers),
    )
    if action_reference == "arm_current_q_delta":
        delta = action - qpos
        arms = [i for i in range(qpos.shape[-1]) if i not in fingers]
        delta_std = torch.full((qpos.shape[-1],), 0.02)
        delta_std[arms] = delta[:, arms].std(0).clamp_min(0.01)
        result["action_delta_std"] = delta_std.tolist()
    if action_reference != "absolute":
        result["action_reference"] = action_reference
    if include_tcp_fk:
        arms = [i for i in range(qpos.shape[-1]) if i not in fingers]
        tcp_pos = panda_tcp_fk(qpos[:, arms])[:, :3, 3]
        result["tcp_pos_mean"] = tcp_pos.mean(0).tolist()
        result["tcp_pos_std"] = tcp_pos.std(0).clamp_min(0.02).tolist()
        result["include_tcp_fk"] = True
    if effective_mosaic:
        result["two_view_mosaic"] = True
    return result


def _link_data(source: Path, destination: Path) -> None:
    for directory in ("shards", "manifests"):
        (destination / directory).mkdir(parents=True, exist_ok=True)
        for path in (source / directory).iterdir():
            target = destination / directory / path.name
            if target.exists():
                raise FileExistsError(target)
            os.link(path, target)


def bootstrap(root: Path, task: str, seed: int) -> None:
    """Collect one new common corpus, freeze normalization and fit common BC."""
    _seed(seed)
    protocol = read(root / "protocol.json")
    reference = protocol.get("action_reference", "absolute")
    include_tcp_fk = bool(protocol.get("include_tcp_fk", False))
    two_view_mosaic = bool(
        protocol.get("two_view_mosaic", False) and len(CAMERAS[task]) == 2
    )
    _encoder_id(
        reference, include_tcp_fk=include_tcp_fk, two_view_mosaic=two_view_mosaic
    )
    directory = root / task / str(seed) / "bootstrap"
    directory.mkdir(parents=True, exist_ok=False)
    env = make_environment(task, seed=seed)
    collector, expert = make_collector(
        task,
        env,
        collection_manifest=root / "manifests" / task / f"collection-{seed}.json",
        bootstrap_episodes=protocol["bootstrap_episodes"],
        scene_audit=directory / "scene-resets.jsonl",
    )
    qualified = protocol.get("qualified_expert_ids", {}).get(task)
    if qualified is not None and expert.expert_id != qualified:
        expert.close()
        env.close(exit_process=False)
        raise ValueError("The bootstrap expert differs from the qualified oracle")
    dataset = _dataset(
        directory / "data",
        _schema(task, expert.expert_id, env),
        action_reference=reference,
        include_tcp_fk=include_tcp_fk,
        two_view_mosaic=two_view_mosaic,
    )
    started = time.monotonic()
    try:
        request = CollectionRequest(0, 0, protocol["bootstrap_episodes"], 1.0, seed)
        collector.collect_into(_HoldPolicy(), expert, request, dataset)
        manifest = dataset.commit()
        expected_frames = protocol["bootstrap_episodes"] * 300
        if dataset.view().size != expected_frames:
            raise RuntimeError(
                f"Nominal bootstrap expected {expected_frames} frames, got {dataset.view().size}"
            )
        normalizer = _normalizer(
            dataset,
            env,
            task,
            action_reference=reference,
            include_tcp_fk=include_tcp_fk,
            two_view_mosaic=two_view_mosaic,
        )
        write(directory / "normalizer.json", normalizer)
        write(
            directory / "data.json",
            dict(
                manifest=manifest,
                schema=dataset.schema,
                frames=dataset.view().size,
                expert_id=expert.expert_id,
            ),
        )
    finally:
        expert.close()
        env.close(exit_process=False)
    factory = ModelFactory(
        task,
        normalizer,
        action_reference=reference,
        include_tcp_fk=include_tcp_fk,
        two_view_mosaic=two_view_mosaic,
    )
    _fit_bootstrap(
        directory, dataset, factory, protocol, seed, manifest=manifest, started=started
    )


def _fit_bootstrap(
    directory: Path,
    dataset: DaggerDataset,
    factory: ModelFactory,
    protocol: dict[str, Any],
    seed: int,
    *,
    initial_state: dict[str, Any] | None = None,
    initial_rng: dict[str, Any] | None = None,
    manifest: str | None = None,
    started: float | None = None,
) -> None:
    """Fit the same BC loop from cold initialization or a paired untrained state.

    The caller builds a codec-correct raw-data manifest through public read/append
    operations. An imported initial state and complete RNG must be paired; trained
    task policies are rejected. This is initialization, not exact phase recovery.
    """
    if (initial_state is None) != (initial_rng is None):
        raise ValueError("Paired initialization requires both initial state and RNG")
    if initial_state is not None and (
        type(initial_state.get("num_updates")) is not int
        or initial_state["num_updates"] != 0
    ):
        raise ValueError(
            "Bootstrap imports must contain an untrained zero-update learner"
        )
    if dataset.encoder_id != factory.encoder_id:
        raise ValueError("Bootstrap data manifest uses another target encoder")
    if protocol.get("action_reference", "absolute") != factory.action_reference:
        raise ValueError("Bootstrap protocol and normalization codecs differ")
    started = time.monotonic() if started is None else started
    manifest = dataset.commit() if manifest is None else manifest
    _seed(seed)
    learner = factory.learner(
        factory.model(pretrained=initial_state is None),
        stage_weights=_stage_weights(protocol, factory.task),
    )
    if initial_state is not None:
        learner.load_state_dict(initial_state)
        _restore_rng(initial_rng)
    initial = learner.state_dict()
    if factory.action_reference != "absolute":
        initial = dict(learner=initial, **factory._checkpoint_metadata())
    torch.save(initial, directory / "initial.pt")
    torch.save(_rng_state(), directory / "initial_rng.pt")
    dataset.encoder = factory.encoder()
    phase = DaggerPhaseController(_phase_cfg(protocol))
    phase.finish_bootstrap()
    schedule = _Schedule(
        learner,
        protocol["total_updates"],
        directory / "updates.jsonl",
        factory=factory,
        checkpoint_updates=protocol.get("checkpoint_updates"),
    )
    sampler = torch.Generator().manual_seed(seed + 104729)
    view = dataset.view()
    for _ in range(protocol["warmup_updates"]):
        learner.update(
            view.sample(protocol["batch_size"], generator=sampler).to(
                next(learner.model.parameters()).device
            )
        )
        phase.on_update(learner)
        schedule.on_update(learner)
    torch.save(
        dict(
            learner=learner.state_dict(),
            phase=phase.state_dict(),
            schedule=schedule.state_dict(),
            manifest=manifest,
            rng=_rng_state(),
            sampler=sampler.get_state(),
            **factory._checkpoint_metadata(),
        ),
        directory / "warmup.pt",
    )
    write(
        directory / "complete.json",
        dict(
            updates=learner.num_updates,
            frames=view.size,
            seconds=time.monotonic() - started,
            initial_sha256=digest(directory / "initial.pt"),
            initial_rng_sha256=digest(directory / "initial_rng.pt"),
            warmup_sha256=digest(directory / "warmup.pt"),
            normalizer_sha256=digest(directory / "normalizer.json"),
        ),
    )


class _AuditBackend:
    def __init__(
        self, backend: Any, directory: Path, learner: Any, phase: DaggerPhaseController
    ) -> None:
        self.backend, self.directory, self.learner, self.phase = (
            backend,
            directory,
            learner,
            phase,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.backend, name)

    def collect_into(self, *args: Any) -> None:
        disk_gate(self.directory)
        if not isinstance(self.backend, _OfflineBackend):
            self._snapshot_event(args[2])
        self.backend.collect_into(*args)

    def _snapshot_event(self, request: CollectionRequest) -> None:
        journal(
            self.directory / "policy-snapshots.jsonl",
            dict(
                monotonic_ns=time.monotonic_ns(),
                successful_updates=self.learner.num_updates,
                request=asdict(request),
                phase=self.phase.state_dict(),
            ),
        )

    def begin(self, policy: Any, expert: Any, request: CollectionRequest) -> None:
        disk_gate(self.directory)
        self._snapshot_event(request)
        self.backend.begin(policy, expert, request)

    def record_update(self, record: Any, *, update: int) -> None:
        identity = torch.stack(
            [record[key] for key in ("round_index", "collection_index")], dim=1
        ).contiguous()
        journal(
            self.directory / "sampling.jsonl",
            dict(
                update=update,
                count=len(identity),
                sha256=hashlib.sha256(identity.numpy().tobytes()).hexdigest(),
                identities=identity.tolist(),
            ),
        )
        callback = getattr(self.backend, "record_update", None)
        if callback:
            callback(record, update=update)


class _OfflineBackend:
    def collect_into(self, *args: Any) -> None:
        pass


class _ExpertIdentity:
    """Owner-side identity; the ODS worker constructs and validates the live expert."""

    def __init__(self, expert_id: str) -> None:
        self.expert_id = expert_id

    def close(self) -> None:
        pass


def _ods(
    root: Path, task: str, seed: int, directory: Path, dataset: Any, normalizer: Any
) -> ODSDaggerCollector:
    from ._factory import _declaration

    raw, path = _declaration(task)
    write(directory / "deployment.json", raw)
    dof = len(normalizer["qpos_mean"])
    shape = (256, 256, 3) if task == "stack" else (224, 224, 3)
    obs_spec = dict(
        images={camera: dict(shape=shape, dtype="uint8") for camera in CAMERAS[task]},
        qpos=dict(shape=(dof,), dtype="float32"),
        tick=dict(shape=(1,), dtype="float32"),
    )
    cfg = OnlineDataEngineCfg(
        buffer_size=2,
        max_episode_steps=300,
        state_dim=dof,
        action_dim=dof,
        gym_config=raw,
        max_generation_attempts=1,
        camera_color_channels=3,
        initialization_timeout=600,
        shutdown_timeout=30,
        lifecycle_event_capacity=32,
    )
    manifest = root / "manifests" / task / f"collection-{seed}.json"
    proto_ods = read(root / "protocol.json")
    reference = proto_ods.get("action_reference", "absolute")
    include_tcp_fk = bool(proto_ods.get("include_tcp_fk", False))
    two_view_mosaic = bool(
        proto_ods.get("two_view_mosaic", False) and len(CAMERAS[task]) == 2
    )
    factory = ModelFactory(
        task,
        normalizer,
        action_reference=reference,
        include_tcp_fk=include_tcp_fk,
        two_view_mosaic=two_view_mosaic,
    )
    _encoder_id(
        reference, include_tcp_fk=include_tcp_fk, two_view_mosaic=two_view_mosaic
    )
    adapter = ODSDaggerCollector(
        cfg,
        dataset,
        directory / "transport",
        worker_factory="scripts.benchmark.learning.ods_dagger._factory:worker_factory",
        record_spec=dagger_record_spec(obs_spec, (dof,)),
        factory_options=dict(
            task=task,
            normalizer=normalizer,
            action_reference=reference,
            include_tcp_fk=include_tcp_fk,
            two_view_mosaic=two_view_mosaic,
            encoder_id=factory.encoder_id,
            collection_manifest=str(manifest),
            collection_manifest_sha256=digest(manifest),
            bootstrap_episodes=read(root / "protocol.json")["bootstrap_episodes"],
            scene_audit=str(directory / "producer-scene-resets.jsonl"),
            controller=dataset.schema["controller"],
        ),
        copy_frames=16,
        retain_snapshots=read(root / "protocol.json").get("retain_snapshots", 2),
    )
    adapter.cfg.labelled_group_runner = (
        "scripts.benchmark.learning.ods_dagger._worker:fill_dagger_group"
    )
    return adapter


def train(root: Path, task: str, seed: int, arm: str) -> None:
    """Select A–E while retaining the common learner and existing trainer paths."""
    _seed(seed)
    protocol = read(root / "protocol.json")
    common = root / task / str(seed) / "bootstrap"
    directory = root / task / str(seed) / arm
    directory.mkdir(parents=True, exist_ok=False)
    reference = read(common / "data.json")
    controller = reference["schema"].get("controller")
    if not isinstance(controller, dict) or set(controller) != {"device", "dtype"}:
        raise ValueError(
            "Bootstrap lacks an explicit controller schema; collect a new versioned bootstrap"
        )
    dtype = getattr(torch, controller["dtype"].removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("Bootstrap declares an invalid native controller dtype")
    action_reference = protocol.get("action_reference", "absolute")
    include_tcp_fk = bool(protocol.get("include_tcp_fk", False))
    two_view_mosaic = bool(
        protocol.get("two_view_mosaic", False) and len(CAMERAS[task]) == 2
    )
    _encoder_id(
        action_reference,
        include_tcp_fk=include_tcp_fk,
        two_view_mosaic=two_view_mosaic,
    )
    factory = ModelFactory(
        task,
        read(common / "normalizer.json"),
        action_reference=action_reference,
        include_tcp_fk=include_tcp_fk,
        two_view_mosaic=two_view_mosaic,
    )
    policy_factory = partial(
        factory.policy,
        controller_device=controller["device"],
        controller_dtype=dtype,
    )
    learner = factory.learner(
        factory.model(pretrained=False),
        stage_weights=_stage_weights(protocol, task),
    )
    warmup = torch.load(common / "warmup.pt", map_location="cpu", weights_only=True)
    factory._validate_checkpoint(warmup)
    learner.load_state_dict(warmup["learner"])
    phase = DaggerPhaseController(
        _phase_cfg(protocol, feedback_enabled=arm in "CDE"),
        initial_updates=learner.num_updates,
        bootstrap_complete=True,
    )
    schedule = _Schedule(
        learner,
        protocol["total_updates"],
        directory / "updates.jsonl",
        factory=factory,
        checkpoint_updates=protocol.get("checkpoint_updates"),
    )
    schedule.load_state_dict(warmup["schedule"])
    _link_data(common / "data", directory / "data")
    dataset = _dataset(directory / "data", reference["schema"], factory)
    dataset.restore(reference["manifest"])
    env = None
    local = None
    if arm in "AC":
        env = make_environment(task, seed=seed)
        if (
            dict(device=str(env.device), dtype=str(env.robot.get_qpos().dtype))
            != controller
        ):
            env.close(exit_process=False)
            raise ValueError(
                "Native controller differs from the frozen bootstrap schema"
            )
        local, expert = make_collector(
            task,
            env,
            collection_manifest=root / "manifests" / task / f"collection-{seed}.json",
            bootstrap_episodes=protocol["bootstrap_episodes"],
            scene_audit=directory / "scene-resets.jsonl",
        )
    else:
        expert = _ExpertIdentity(reference["expert_id"])
    if expert.expert_id != reference["expert_id"]:
        raise ValueError("Expert identity changed since bootstrap")
    remaining = protocol["total_updates"] - protocol["warmup_updates"]
    rounds = remaining // protocol["updates_per_round"]
    started = time.monotonic()
    try:
        if arm == "A":
            acquisition = _AuditBackend(local, directory, learner, phase)
            for group in range(rounds * protocol["episodes_per_round"]):
                acquisition.collect_into(
                    policy_factory(copy.deepcopy(learner.model)),
                    expert,
                    CollectionRequest(
                        1 + group, 1 + group, 1, 1.0, seed + 1009 * group
                    ),
                    dataset,
                )
            dataset.commit()
            backend = _OfflineBackend()
        elif arm == "C":
            backend = local
        else:
            backend = _ods(root, task, seed, directory, dataset, factory.normalizer)
        audited = _AuditBackend(backend, directory, learner, phase)
        # Model construction, native startup and all expert-only collection are
        # outside the shared post-warmup dropout RNG stream.
        _restore_rng(warmup["rng"])
        if arm in "ACD":
            recent_fraction = (
                float(protocol.get("recent_fraction", 0.0)) if arm in "BCDE" else 0.0
            )
            recent_episodes = int(protocol.get("recent_episodes", 10))
            cfg = DaggerCfg(
                rounds=rounds,
                episodes_per_round=protocol["episodes_per_round"],
                updates_per_round=protocol["updates_per_round"],
                batch_size=protocol["batch_size"],
                seed=seed,
                collection_round_offset=2 if arm == "A" else 1,
                recent_fraction=recent_fraction,
                recent_episodes=recent_episodes,
            )
            runner = DaggerTrainer(
                cfg,
                audited,
                expert,
                learner,
                dataset,
                directory / "trainer",
                policy_factory=policy_factory,
                signature=dict(
                    normalizer_sha256=digest(common / "normalizer.json"),
                    protocol_sha256=digest(root / "protocol.json"),
                ),
                phase_controller=phase,
                training_states={"schedule": schedule},
            )
            result = runner.run()
        else:
            recent_fraction = float(protocol.get("recent_fraction", 0.0))
            recent_episodes = int(protocol.get("recent_episodes", 10))
            cfg = StreamingDaggerCfg(
                total_updates=remaining,
                max_updates_per_snapshot=protocol["updates_per_stream_snapshot"],
                batch_size=protocol["batch_size"],
                seed=seed,
                drain_pending_on_completion=True,
                recent_fraction=recent_fraction,
                recent_episodes=recent_episodes,
            )
            runner = StreamingDaggerTrainer(
                cfg,
                audited,
                expert,
                learner,
                directory / "streaming",
                policy_factory=policy_factory,
                phase_controller=phase,
                training_states={"schedule": schedule},
            )
            result = runner.run()
        if learner.num_updates != protocol["total_updates"]:
            raise AssertionError("The formal successful-update budget was not met")
        write(
            directory / "complete.json",
            dict(
                result=result,
                seconds=time.monotonic() - started,
                phase=phase.state_dict(),
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                normalizer_sha256=digest(common / "normalizer.json"),
            ),
        )
    finally:
        expert.close()
        if env is not None:
            env.close(exit_process=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=CONFIGS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=list("ABCDE"))
    args = parser.parse_args()
    verify_source(args.root)
    disk_gate(args.root)
    if args.arm:
        train(args.root, args.task, args.seed, args.arm)
    else:
        bootstrap(args.root, args.task, args.seed)


if __name__ == "__main__":
    main()
