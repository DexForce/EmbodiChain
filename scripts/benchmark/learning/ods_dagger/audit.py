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

"""Read-only bounded data and sampling audit for the two-task study.

Example:
    python -m scripts.benchmark.learning.ods_dagger.audit --root /run/study \
        --task stack --seed 615202 --arm D --output /run/audits/stack-D.json

The only write is the explicitly selected, previously absent output file. This
entry point imports no task factory, simulator, policy model or GPU runtime.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import traceback
from typing import Any

import numpy as np
import torch

from embodichain.learning.il.dataset import DaggerDataset

__all__: list[str] = []

_PHASES = {"stack": ("G", "T", "S"), "push": ("approach", "descend", "push", "settle")}
_FIELDS = (
    "round_index",
    "collection_index",
    "episode_id",
    "frame_index",
    "stage_id",
    "source_kind",
    "control_source",
    "target_kind",
    "policy_version",
)


def _json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _file(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return dict(path=str(path.resolve()), sha256=_sha(path), bytes=path.stat().st_size)


def _checkpoint(path: Path) -> dict[str, Any]:
    """Retain audit metadata only; promptly release model and optimizer tensors."""
    before = _sha(path)
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if _sha(path) != before:
        raise ValueError(f"Checkpoint changed while loading: {path}")
    result = {
        key: loaded[key]
        for key in (
            "manifest",
            "sampler",
            "contract",
            "phase",
            "training_states",
            "round_index",
            "initial_updates",
            "kind",
        )
        if key in loaded
    }
    if "learner" not in loaded or type(loaded["learner"].get("num_updates")) is not int:
        raise ValueError(f"Checkpoint has no committed learner count: {path}")
    result["num_updates"] = loaded["learner"]["num_updates"]
    result["loaded_file_sha256"] = before
    del loaded
    return result


def _dataset(path: Path, meta: Mapping[str, Any], manifest: str) -> DaggerDataset:
    payload = _json(path / "manifests" / f"{manifest}.json")
    refs = payload["shards"]
    if not refs:
        raise ValueError("An audited manifest cannot be empty")
    # The shard's own immutable reference defines its encoding, not this CLI.
    encoder = refs[0]["metadata"]["encoder_id"]
    shard_bytes = max(int(ref["tensor_bytes"]) for ref in refs)
    data = DaggerDataset(
        path,
        schema=meta["schema"],
        encoder_id=encoder,
        cache_bytes=0,
        shard_bytes=shard_bytes,
    )
    data.restore(manifest)  # Validates complete manifest/shard hashes and schema.
    return data


def _scan(
    data: DaggerDataset, task: str, fingers: Sequence[int], *, block_rows: int
) -> tuple[dict[str, Any], dict[tuple[int, int], dict[str, Any]]]:
    """Scan each real shard sequentially, retaining scalar metadata only."""
    view = data.view()
    names = _PHASES[task]
    stages: Counter[str] = Counter()
    controls: Counter[str] = Counter()
    prefixes: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    policy_versions: Counter[str] = Counter()
    records: dict[tuple[int, int], dict[str, Any]] = {}
    episodes: dict[int, dict[int, dict[str, int]]] = {}
    errors: Counter[str] = Counter()
    special: Counter[str] = Counter()
    schema = data.schema
    horizon = int(schema.get("horizon", 300))
    valid_actions = rows = 0
    chunks = 0
    rgb_shape = tuple(schema.get("source_rgb_shape", ()))
    expected_cameras = set(schema.get("camera_ids", ()))
    for ref in view._refs:
        for start in range(0, ref["rows"], block_rows):
            indices = torch.arange(start, min(start + block_rows, ref["rows"]))
            record = data.store.read(ref, indices)
            count = len(indices)
            chunks += 1
            required = {
                "obs",
                "targets",
                "label_valid",
                "executed",
                "terminated",
                "truncated",
                *_FIELDS,
            }
            if not required <= set(record):
                raise ValueError(
                    f"Missing record fields: {sorted(required - set(record))}"
                )
            targets, mask, executed = (
                record["targets"],
                record["label_valid"],
                record["executed"],
            )
            if targets.ndim != 3 or targets.shape[1] != 1 or mask.shape != (count, 1):
                raise ValueError(
                    "The primary study requires current-step H1 targets/masks"
                )
            if mask.dtype != torch.bool:
                raise ValueError("label_valid must be a Boolean mask")
            if executed.shape != targets[:, 0].shape:
                raise ValueError(
                    "Executed actions and expert targets have different layouts"
                )
            for key in _FIELDS:
                if record[key].shape != (count,) or (
                    key != "control_source" and record[key].dtype != torch.long
                ):
                    raise ValueError(f"Invalid scalar record column: {key}")
            if record["control_source"].dtype != torch.bool:
                raise ValueError(
                    "control_source must be the recorded expert-execution Boolean"
                )
            if set(record["obs"]) != {"images", "qpos", "tick"}:
                errors["unexpected_student_observation_keys"] += count
            for key in ("terminated", "truncated"):
                if record[key].dtype != torch.bool or record[key].shape != (count,):
                    raise ValueError(f"Invalid terminal record column: {key}")
            qpos = record["obs"]["qpos"]
            if qpos.shape != targets[:, 0].shape:
                raise ValueError(
                    "Proprioception and full-joint targets differ in width"
                )
            if expected_cameras and set(record["obs"]["images"]) != expected_cameras:
                errors["camera_identity_mismatch"] += count
            for image in record["obs"]["images"].values():
                if image.dtype != torch.uint8 or (
                    rgb_shape and tuple(image.shape[1:]) != rgb_shape
                ):
                    errors["rgb_layout_or_dtype_mismatch"] += count
            errors["invalid_current_labels"] += int((~mask[:, 0]).sum())
            errors["nonfinite_valid_targets"] += int(
                (~torch.isfinite(targets[mask]).all(-1)).sum()
            )
            errors["nonfinite_executed_actions"] += int(
                (~torch.isfinite(executed).all(-1)).sum()
            )
            errors["nonfinite_proprioception"] += int(
                (~torch.isfinite(qpos).all(-1)).sum()
            )
            valid_actions += int(mask.sum())
            tick = record["obs"]["tick"]
            if tick.shape != (count, 1) or not torch.equal(
                tick[:, 0], record["frame_index"].to(tick)
            ):
                errors["observation_control_index_mismatch"] += count
            # Equality is an execution-receipt check, not evidence of oracle origin.
            expert_exec = record["control_source"]
            mismatch = (executed != targets[:, 0]).any(-1) & expert_exec
            errors["expert_execution_differs_from_recorded_label"] += int(
                mismatch.sum()
            )
            closed_open = torch.zeros(count, dtype=torch.bool)
            student_close = torch.zeros_like(closed_open)
            if task == "stack":
                if len(fingers) != 2 or any(
                    not 0 <= index < qpos.shape[-1] for index in fingers
                ):
                    raise ValueError(
                        "Stack audit requires the two declared full-joint finger indices"
                    )
                closed_open = (
                    (record["stage_id"] == 2)
                    & (qpos[:, list(fingers)] < 0.039).all(-1)
                    & (targets[:, 0, list(fingers)] > 0.039).all(-1)
                    & mask[:, 0]
                )
                student_close = (
                    closed_open
                    & ~expert_exec
                    & (executed[:, list(fingers)] < 0.039).all(-1)
                )
                special["recorded_S_closed_actual_teacher_open"] += int(
                    closed_open.sum()
                )
                special[
                    "recorded_S_closed_actual_student_executes_close_teacher_open"
                ] += int(student_close.sum())
                special["negative_finger_values"] += int(
                    (qpos[:, list(fingers)] < -0.001).any(-1).sum()
                )
            scalars = {key: record[key].tolist() for key in _FIELDS}
            done = (record["terminated"] | record["truncated"]).tolist()
            for i in range(count):
                item = {key: int(scalars[key][i]) for key in _FIELDS}
                stage = item["stage_id"]
                phase = names[stage] if 0 <= stage < len(names) else f"invalid:{stage}"
                stages[phase] += 1
                if not 0 <= stage < len(names):
                    errors["invalid_stage_id"] += 1
                kind = item["target_kind"]
                kinds[str(kind)] += 1
                if kind != 0:
                    errors["non_step_target_kind"] += 1
                if item["source_kind"] not in (0, 1):
                    errors["invalid_source_kind"] += 1
                prefix = "student_prefix" if item["source_kind"] else "no_prior_student"
                source = "expert" if item["control_source"] else "student"
                prefixes[prefix] += 1
                controls[source] += 1
                policy_versions[str(item["policy_version"])] += 1
                key = (item["round_index"], item["collection_index"])
                if key in records:
                    errors["duplicate_collection_identity"] += 1
                if item["episode_id"] >> 32 != item["round_index"]:
                    errors["episode_round_namespace_mismatch"] += 1
                item.update(
                    phase=phase,
                    closed_open=bool(closed_open[i]),
                    student_close=bool(student_close[i]),
                )
                records[key] = item
                frames = episodes.setdefault(item["episode_id"], {})
                frame = item["frame_index"]
                if frame in frames:
                    errors["duplicate_episode_frame"] += 1
                frames[frame] = dict(
                    source=item["control_source"],
                    prefix=item["source_kind"],
                    done=int(done[i]),
                )
            rows += count
            image = None  # Release the final loop binding as well as its record.
            del record, targets, mask, executed, qpos, image, tick
    incomplete = []
    student_truncated = []
    for episode, frames in episodes.items():
        ordered = sorted(frames)
        length = len(ordered)
        has_student = any(not bool(item["source"]) for item in frames.values())
        honest_student_truncation = (
            has_student
            and 1 <= length < horizon
            and ordered == list(range(length))
            and bool(frames[length - 1]["done"])
            and all(not bool(frames[f]["done"]) for f in range(length - 1))
        )
        if honest_student_truncation:
            student_truncated.append(dict(episode_id=episode, frames=length))
        elif ordered != list(range(horizon)):
            incomplete.append(
                dict(
                    episode_id=episode,
                    frames=length,
                    missing=[i for i in range(horizon) if i not in frames],
                    extra=[i for i in frames if not 0 <= i < horizon],
                )
            )
        prefix = False
        final_index = (length - 1) if honest_student_truncation else (horizon - 1)
        for frame, item in sorted(frames.items()):
            if bool(item["prefix"]) != prefix:
                errors["student_prefix_history_mismatch"] += 1
            prefix |= not bool(item["source"])
            if item["done"] and frame != final_index:
                errors["early_terminal_record"] += 1
        if final_index in frames and not frames[final_index]["done"]:
            errors["missing_final_terminal_record"] += 1
    errors["incomplete_episodes"] += len(incomplete)
    result = dict(
        rows=rows,
        valid_target_actions=valid_actions,
        episodes=len(episodes),
        phases=dict(stages),
        control_source_steps=dict(controls),
        source_kind_steps=dict(prefixes),
        target_kind_counts=dict(kinds),
        policy_version_steps=dict(policy_versions),
        stack_corrections=dict(special),
        episode_horizon=horizon,
        complete_episodes=len(episodes) - len(incomplete) - len(student_truncated),
        student_truncated_episodes=len(student_truncated),
        student_truncated_details=student_truncated[:100],
        incomplete_episode_details=incomplete[:100],
        errors={k: v for k, v in errors.items() if v},
        scan=dict(
            cache_bytes=0,
            block_rows=block_rows,
            shard_count=len(view._refs),
            blocks=chunks,
            retained_rgb_across_blocks=False,
        ),
    )
    if rows != view.size:
        result["errors"]["view_scan_count_mismatch"] = rows - view.size
    return result, records


def _exposure(
    counts: Counter[tuple[int, int]],
    records: Mapping[tuple[int, int], Mapping[str, Any]],
) -> dict[str, Any]:
    phases: Counter[str] = Counter()
    control: Counter[str] = Counter()
    prefix: Counter[str] = Counter()
    closed_open = student_close = unknown = 0
    for key, count in counts.items():
        item = records.get(key)
        if item is None:
            unknown += count
            continue
        phases[item["phase"]] += count
        control["expert" if item["control_source"] else "student"] += count
        prefix["student_prefix" if item["source_kind"] else "no_prior_student"] += count
        closed_open += count * int(item["closed_open"])
        student_close += count * int(item["student_close"])
    total = sum(counts.values())
    return dict(
        anchors=total,
        unique_anchors=len(counts),
        repeated_anchor_draws=total - len(counts),
        draws_per_unique_anchor=total / len(counts) if counts else 0.0,
        draws_per_available_anchor=total / len(records) if records else 0.0,
        phase_anchor_draws=dict(phases),
        control_source_anchor_draws=dict(control),
        source_kind_anchor_draws=dict(prefix),
        unmapped_anchor_draws=unknown,
        recorded_S_closed_actual_teacher_open_draws=closed_open,
        recorded_S_closed_actual_student_executes_close_teacher_open_draws=student_close,
    )


def _bootstrap_sampling(
    checkpoint: Mapping[str, Any], data: DaggerDataset, seed: int, batch: int
) -> tuple[dict[str, Any], Counter[tuple[int, int]]]:
    if "sampler" not in checkpoint:
        raise ValueError("The common warm-up checkpoint has no sampler state to verify")
    view = data.view()
    generator = torch.Generator(device="cpu").manual_seed(seed + 104729)
    counts: Counter[tuple[int, int]] = Counter()
    for _ in range(checkpoint["num_updates"]):
        selected = torch.randint(view.size, (batch,), generator=generator, device="cpu")
        counts.update(
            zip(
                view.index["round_index"][selected].tolist(),
                view.index["collection_index"][selected].tolist(),
            )
        )
    verified = torch.equal(generator.get_state(), checkpoint["sampler"])
    return (
        dict(
            method=(
                "computed-and-verified"
                if verified
                else "computed-but-verification-failed"
            ),
            successful_updates=checkpoint["num_updates"],
            batch_size=batch,
            anchors=checkpoint["num_updates"] * batch,
            fixed_view_size=view.size,
            generator_seed=seed + 104729,
            final_sampler_state_exact_match=verified,
        ),
        counts,
    )


def _sampling(
    path: Path, updates: int, warmup: int, batch: int
) -> tuple[dict[str, Any], Counter[tuple[int, int]]]:
    counts: Counter[tuple[int, int]] = Counter()
    errors: Counter[str] = Counter()
    observed: list[int] = []
    excluded = 0
    file_bytes = path.stat().st_size if path.is_file() else 0
    snapshot_hash = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as stream:
            remaining = file_bytes
            while remaining:
                raw = stream.readline(remaining)
                if not raw:
                    raise ValueError("Sampling log was truncated during the audit")
                remaining -= len(raw)
                snapshot_hash.update(raw)
                if not raw.endswith(b"\n"):
                    raise ValueError(
                        "Sampling log snapshot ends in an incomplete JSON line"
                    )
                row = json.loads(raw)
                index = row["update"]
                if type(index) is not int:
                    raise ValueError("Sampling update indices must be integers")
                if index > updates:
                    excluded += 1
                    continue
                identity = np.asarray(row["identities"], dtype=np.int64)
                if identity.shape != (row["count"], 2):
                    errors["identity_layout"] += 1
                    continue
                if row["count"] != batch:
                    errors["batch_size"] += 1
                if hashlib.sha256(identity.tobytes()).hexdigest() != row["sha256"]:
                    errors["identity_sha256"] += 1
                observed.append(index)
                counts.update((int(a), int(b)) for a, b in identity)
    if observed != list(range(warmup + 1, updates + 1)):
        errors["noncontiguous_or_missing_successful_update_log"] += 1
    return (
        dict(
            method="explicit-sampling-log",
            successful_updates=len(observed),
            expected_successful_updates=max(0, updates - warmup),
            first_update=observed[0] if observed else None,
            last_update=observed[-1] if observed else None,
            batch_size=batch,
            anchors=sum(counts.values()),
            excluded_after_checkpoint_updates=excluded,
            log_snapshot_bytes=file_bytes,
            log_snapshot_sha256=snapshot_hash.hexdigest(),
            errors=dict(errors),
        ),
        counts,
    )


def _source_inventory(root: Path) -> dict[str, Any]:
    inventory_path, source = root / "source_receipt.json", root / "src"
    if not inventory_path.is_file() or not source.is_dir():
        return dict(
            status="unavailable",
            checked_files=0,
            mismatches=[],
            limitation="No source directory/inventory pair to independently verify",
        )
    inventory = _json(inventory_path)
    mismatches = []
    for relative, expected in inventory.items():
        path = (source / relative).resolve()
        if (
            not path.is_relative_to(source.resolve())
            or not path.is_file()
            or _sha(path) != expected
        ):
            mismatches.append(relative)
    return dict(
        status="verified" if not mismatches else "failed",
        checked_files=len(inventory),
        mismatch_count=len(mismatches),
        mismatches=mismatches[:100],
    )


def _disk(paths: Sequence[Path]) -> dict[str, int]:
    files: set[Path] = set()
    for root in paths:
        if root.is_dir():
            files.update(path for path in root.rglob("*") if path.is_file())
    inodes: dict[tuple[int, int], os.stat_result] = {}
    logical = 0
    for path in files:
        stat = path.stat()
        logical += stat.st_size
        inodes[(stat.st_dev, stat.st_ino)] = stat
    return dict(
        files=len(files),
        logical_path_bytes=logical,
        unique_file_inodes=len(inodes),
        unique_inode_logical_bytes=sum(s.st_size for s in inodes.values()),
        unique_inode_allocated_bytes=sum(s.st_blocks * 512 for s in inodes.values()),
    )


def _audit(
    root: Path, task: str, seed: int, arm: str, *, block_rows: int = 256
) -> dict[str, Any]:
    root = root.resolve(strict=True)
    protocol_path = root / "protocol.json"
    protocol = _json(protocol_path)
    directory = root / task / str(seed) / arm
    common = root / task / str(seed) / "bootstrap"
    meta = _json(common / "data.json")
    normalizer_path = common / "normalizer.json"
    normalizer = _json(normalizer_path)
    common_path = common / "warmup.pt"
    warmup = _checkpoint(common_path)
    bootstrap = _dataset(common / "data", meta, meta["manifest"])
    data = bootstrap
    checkpoint = warmup
    checkpoint_path = common_path
    complete_path = directory / "complete.json"
    complete = _json(complete_path) if complete_path.is_file() else None
    checkpoint_candidates = [
        directory / "trainer/last.pt",
        directory / "streaming/streaming.pt",
    ]
    if complete and isinstance(complete.get("result"), Mapping):
        declared = complete["result"].get("checkpoint")
        if declared:
            checkpoint_candidates.insert(0, Path(declared))
    if arm != "bootstrap":
        for candidate in checkpoint_candidates:
            if candidate.is_file():
                checkpoint_path = candidate
                checkpoint = _checkpoint(candidate)
                data = _dataset(directory / "data", meta, checkpoint["manifest"])
                break
    scan, records = _scan(
        data, task, normalizer["finger_indices"], block_rows=block_rows
    )
    warm, warm_counts = _bootstrap_sampling(
        warmup, bootstrap, seed, protocol["batch_size"]
    )
    updates = checkpoint["num_updates"]
    logs, post_counts = _sampling(
        directory / "sampling.jsonl",
        updates,
        warmup["num_updates"],
        protocol["batch_size"],
    )
    combined = warm_counts + post_counts
    errors = dict(scan["errors"])
    source = _source_inventory(root)
    if source["status"] == "failed":
        errors["frozen_source_inventory_mismatch"] = source["mismatch_count"]
    if meta.get("frames") != bootstrap.view().size:
        errors["bootstrap_metadata_frame_count_mismatch"] = 1
    if not warm["final_sampler_state_exact_match"]:
        errors["bootstrap_sampler_state_mismatch"] = 1
    errors.update({"sampling_" + k: v for k, v in logs["errors"].items()})
    exposure = _exposure(combined, records)
    if exposure["unmapped_anchor_draws"]:
        errors["unmapped_sampled_identities"] = exposure["unmapped_anchor_draws"]
    bootstrap_complete = (
        _json(common / "complete.json")
        if (common / "complete.json").is_file()
        else None
    )
    if warmup.get("manifest") != meta["manifest"]:
        errors["bootstrap_manifest_mismatch"] = 1
    if (
        meta["schema"].get("task") != task
        or meta["schema"].get("supervision") != "current-step-H1"
        or meta["schema"].get("action") != "full-joint-position"
    ):
        errors["schema_task_or_supervision_mismatch"] = 1
    if meta.get("expert_id") != meta["schema"].get("expert_id"):
        errors["schema_expert_identity_mismatch"] = 1
    if bootstrap_complete and (
        bootstrap_complete.get("frames") != bootstrap.view().size
        or bootstrap_complete.get("updates") != warmup["num_updates"]
    ):
        errors["bootstrap_completion_counts_mismatch"] = 1
    norm_sha = _sha(normalizer_path)
    for origin, receipt in (("bootstrap", bootstrap_complete), ("arm", complete)):
        if receipt and receipt.get("normalizer_sha256") != norm_sha:
            errors[origin + "_normalizer_identity_mismatch"] = 1
    for field, filename in (
        ("initial_sha256", "initial.pt"),
        ("warmup_sha256", "warmup.pt"),
    ):
        if bootstrap_complete and bootstrap_complete.get(field) != _sha(
            common / filename
        ):
            errors["bootstrap_" + field + "_mismatch"] = 1
    contract = checkpoint.get("contract", {})
    signature = contract.get("signature", {})
    if signature and (
        signature.get("protocol_sha256") != _sha(protocol_path)
        or signature.get("normalizer_sha256") != norm_sha
    ):
        errors["arm_checkpoint_recipe_identity_mismatch"] = 1
    if contract and (
        contract.get("schema") != meta["schema"]
        or contract.get("expert_id") != meta["expert_id"]
    ):
        errors["arm_checkpoint_schema_or_expert_mismatch"] = 1
    if _sha(checkpoint_path) != checkpoint["loaded_file_sha256"]:
        errors["checkpoint_changed_during_audit"] = 1
    if _sha(common_path) != warmup["loaded_file_sha256"]:
        errors["bootstrap_checkpoint_changed_during_audit"] = 1
    phase = checkpoint.get("training_states", {}).get(
        "dagger_phase", checkpoint.get("phase")
    )
    if phase and phase.get("successful_updates") != updates:
        errors["checkpoint_phase_update_mismatch"] = 1
    if (
        complete
        and arm != "bootstrap"
        and complete.get("phase", {}).get("successful_updates") != updates
    ):
        errors["completion_update_mismatch"] = 1
    protocol_updates = int(protocol["total_updates"])
    budget_met = (
        arm != "bootstrap"
        and checkpoint_path != common_path
        and bool(complete)
        and updates == protocol_updates
        and exposure["anchors"] == updates * protocol["batch_size"]
        and logs["successful_updates"] == updates - warmup["num_updates"]
    )
    formal_met = (
        budget_met
        and updates == 24000
        and exposure["anchors"] == 768000
        and protocol["batch_size"] == 32
    )
    if warmup["num_updates"] != protocol["warmup_updates"]:
        errors["common_warmup_budget_mismatch"] = 1
    status = "failed" if errors else "complete" if budget_met else "partial"
    provenance = dict(
        protocol=_file(protocol_path),
        source_receipt=_file(root / "source_receipt.json"),
        bootstrap_metadata=_file(common / "data.json"),
        normalizer=_file(normalizer_path),
        bootstrap_manifest=_file(
            common / "data/manifests" / f"{meta['manifest']}.json"
        ),
        bootstrap_initial=_file(common / "initial.pt"),
        bootstrap_checkpoint=_file(common_path),
        audited_checkpoint=_file(checkpoint_path),
        completion=_file(complete_path),
        audited_manifest=_file(
            data.store.root / "manifests" / f"{checkpoint['manifest']}.json"
        ),
        sampling_log=_file(directory / "sampling.jsonl"),
        audit_source=_file(Path(__file__)),
    )
    return dict(
        kind="ods-dagger-data-sampling-audit-v1",
        status=status,
        audited_at=datetime.now(timezone.utc).isoformat(),
        root=str(root),
        task=task,
        seed=seed,
        arm=arm,
        successful_updates=updates,
        protocol_total_updates=protocol_updates,
        formal_24000_updates_768000_anchors_met=formal_met and not errors,
        protocol_budget_met=budget_met and not errors,
        data=scan,
        sampling=dict(
            bootstrap=warm,
            postwarmup=logs,
            bootstrap_exposure=_exposure(warm_counts, records),
            postwarmup_exposure=_exposure(post_counts, records),
            total_exposure=exposure,
        ),
        supervision_evidence=dict(
            schema=meta["schema"],
            encoder_id=data.encoder_id,
            current_labels_only=True,
            oracle_provenance="Only schema/expert identity/target kind/validity and expert-execution receipts are checked; action equality does not establish label origin.",
            stage_provenance="Recorded stage_id is audited, not independently recomputed physical support from archived images.",
            closed_finger_convention="Raw full-joint Panda finger positions <0.039; teacher labels >0.039 on both declared finger indices.",
            prefix_convention="source_kind records earlier student execution in the same episode; first student-executed frame can still have no_prior_student source_kind.",
        ),
        errors=errors,
        source_inventory=source,
        provenance=provenance,
        disk=_disk((common, directory)),
        limitations=[
            "No simulation or learned-policy success is inferred from data or program completion.",
            "Only metadata counters and per-anchor identities are retained; RGB stays within bounded shard/block reads.",
            "Post-warmup exposure follows explicit verified identity logs; uniform random sampling is not reconstructed from the final corpus.",
            "A partial checkpoint audit covers its committed manifest; later log entries are excluded and remain reported.",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=tuple(_PHASES), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=(*"ABCDE", "bootstrap"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-rows", type=int, default=256)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new audit output path: {output}")
    if args.block_rows < 1:
        raise ValueError("block-rows must be positive")
    for data_root in (
        args.root / args.task / str(args.seed) / "bootstrap/data",
        args.root / args.task / str(args.seed) / args.arm / "data",
    ):
        if output.is_relative_to(data_root.resolve()):
            raise ValueError("The audit output must not enter a source dataset")
    try:
        result = _audit(
            args.root, args.task, args.seed, args.arm, block_rows=args.block_rows
        )
    except Exception as error:
        result = dict(
            kind="ods-dagger-data-sampling-audit-v1",
            status="failed",
            root=str(args.root.resolve()),
            task=args.task,
            seed=args.seed,
            arm=args.arm,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
            formal_24000_updates_768000_anchors_met=False,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".{os.getpid()}.tmp")
    with temporary.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, output)
    print(
        json.dumps(
            dict(status=result["status"], output=str(output)), ensure_ascii=False
        )
    )
    if result["status"] == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
