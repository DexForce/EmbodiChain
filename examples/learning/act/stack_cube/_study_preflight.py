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
"""Independent small fixtures and real-simulation admission for the five arms."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import time
from typing import Any

import torch

from ._producer import RGB, STATE
from ._study_data import ResidentReplay, read_group, write_group, training_digest
from ._study_protocol import allowance, digest, read, schedule, snapshot_step, write

__all__ = ["fixtures", "qualify", "run"]
MODULE = "examples.learning.act.stack_cube"


def fixtures(root: Path) -> None:
    """Check byte preservation, H1/H20 boundaries, failed commits and GPU denial."""
    from . import _study_gpu as gpu
    from ._study_collect import _canonical_zeros

    parent = root / "fixtures"
    directory = parent / f"attempt_{len(list(parent.glob('attempt_*'))) + 1}"
    directory.mkdir(parents=True, exist_ok=True)
    episodes = []
    for episode, (begin, count, horizon) in enumerate([(0, 3, 20), (5, 2, 1)]):
        values = {
            key: torch.full((count, 256, 256, 3), 123 + episode, dtype=torch.uint8)
            for key in RGB
        }
        target = torch.full((count, 7), 0.02)
        values.update(
            {
                STATE: torch.arange(count * 8).reshape(count, 8).float(),
                "actions": target.clone(),
                "queried_actions": target.clone(),
                "executed_actions": torch.zeros_like(target),
                "phase": torch.arange(count, dtype=torch.int8),
                "ods_frame_index": torch.arange(begin, begin + count),
                "label_valid": torch.ones(count, dtype=torch.bool),
            }
        )
        episodes.append(
            (
                {
                    "episode_id": episode,
                    "source": "nominal" if horizon == 20 else "student_labels",
                    "supervision_horizon": horizon,
                    "begin": begin,
                    "end": begin + count,
                },
                values,
            )
        )
    write_group(directory, 1, episodes)
    restored = read_group(directory, 1)
    for (_, before), (_, after) in zip(episodes, restored, strict=True):
        assert all(torch.equal(before[key], after[key]) for key in before)
    signed = torch.tensor([-0.0, 0.0, -1.0, 1.0])
    canonical = _canonical_zeros(signed)
    assert torch.equal(canonical, signed)
    assert not canonical[:2].signbit().any()
    assert torch.equal(canonical[2:].view(torch.uint8), signed[2:].view(torch.uint8))
    original = restored[0][1]
    changed = {**original, STATE: original[STATE].clone()}
    changed[STATE][0, 0] = -0.0
    assert training_digest(changed) != training_digest(original)
    replay = ResidentReplay(directory, 614200, offline=True)
    replay.ingest(restored)
    replay.rng = random.Random(1)
    nominal = replay.anchor(0)
    assert int(nominal["ods_frame_index"][0]) == 0
    assert int((~nominal["action_is_pad"]).sum()) == 3
    replay.rng = random.Random(1)
    corrective = replay.anchor(1)
    assert int(corrective["ods_frame_index"][0]) == 5
    valid = ~corrective["action_is_pad"] & (
        torch.arange(20)[None] < corrective["supervision_horizon"][:, None]
    )
    assert int(valid.sum()) == 1
    try:
        with replay.draw():
            raise RuntimeError("synthetic optimizer failure")
    except RuntimeError:
        pass
    assert replay.updates == 0 and replay.history_draws == 0 and not replay.steps
    with replay.draw():
        pass
    assert replay.updates == 1 and replay.history_draws == 32
    bad = [
        (
            dict(episodes[0][0]),
            {**episodes[0][1], "actions": episodes[0][1]["executed_actions"]},
        )
    ]
    rejected = False
    try:
        write_group(directory, 2, bad)
    except AssertionError:
        rejected = True
    assert rejected
    protocol = read(root / "protocol.json")
    fake = [
        ["5", "allowed5", "0", "0"],
        ["6", protocol["excluded_gpu_uuids"][0], "0", "0"],
        ["7", protocol["excluded_gpu_uuids"][1], "0", "0"],
        ["0", protocol["excluded_gpu_uuids"][1], "0", "0"],
    ]
    assert [row["index"] for row in gpu.eligible_devices(fake, set(), protocol)] == [5]
    assert not gpu.eligible_devices(fake, {"allowed5"}, protocol)
    original = gpu._smi
    try:
        gpu._smi = lambda *args: f"6, {protocol['excluded_gpu_uuids'][0]}\n"
        denied = False
        try:
            gpu.validate_visible_device(protocol, protocol["excluded_gpu_uuids"][0])
        except RuntimeError:
            denied = True
        assert denied
    finally:
        gpu._smi = original
    assert schedule(protocol, "B") == schedule(protocol, "D")
    assert allowance(protocol, "N", protocol["nominal_episodes"]) == protocol["updates"]
    _publication_fixture(directory)
    write(
        root / "fixtures_passed.json",
        {
            "passed": True,
            "directory": str(directory),
            "source_receipt_sha256": digest(root / "source_receipt.json"),
            "lossless_archive": True,
            "H1_H20_original_ticks_and_padding": True,
            "failed_update_not_committed": True,
            "student_actions_rejected_as_expert_labels": True,
            "GPU6_7_and_UUID_alias_denied": True,
            "publication_between_refresh_and_live_copy": True,
        },
    )
    print("Independent fixture admission passed", flush=True)


def _publication_fixture(directory: Path) -> None:
    """Publish a new group exactly between replay refresh and live copying."""
    from contextlib import contextmanager
    from ._study_train import OnlineReplay

    path = directory / "publication_race"
    groups = {}
    phase = torch.full((10, 300), -1, dtype=torch.int8)
    phase[:, :3] = torch.tensor([0, 1, 2], dtype=torch.int8)
    reference = ResidentReplay(path, 614200)
    for generation in [1, 2]:
        payload = []
        for lane in range(10):
            data = {
                key: torch.full((3, 256, 256, 3), 100 + generation, dtype=torch.uint8)
                for key in RGB
            }
            data.update(
                {
                    STATE: torch.zeros(3, 8),
                    "actions": torch.ones(3, 7),
                    "queried_actions": torch.ones(3, 7),
                    "phase": phase[lane, :3].clone(),
                    "ods_frame_index": torch.arange(3),
                    "label_valid": torch.ones(3, dtype=torch.bool),
                }
            )
            payload.append(
                (
                    {
                        "episode_id": (generation - 1) * 10 + lane,
                        "source": "nominal",
                        "begin": 0,
                        "end": 3,
                        "supervision_horizon": 20,
                    },
                    data,
                )
            )
        write_group(path, generation, payload)
        torch.save(phase, path / f"phases_{generation}.pt")
        decoded = read_group(path, generation)
        reference.ingest(decoded)
        values = {
            key: torch.stack([data[key] for _, data in decoded])
            for key in (*RGB, STATE, "actions", "ods_frame_index")
        }
        values["valid"] = torch.ones(10, 3, dtype=torch.bool)
        values["ods_episode_id"] = torch.arange((generation - 1) * 10, generation * 10)[
            :, None
        ].expand(10, 3)
        groups[generation] = values

    class PublishingEngine:
        completed = 1

        def get_flow_status(self) -> dict[str, int]:
            return {"completed_generation": self.completed}

        def snapshot_group(
            self, generation: int, fields: Any
        ) -> dict[Any, torch.Tensor]:
            return groups[generation]

        @contextmanager
        def group_batch(self, *args: Any, **kwargs: Any) -> Any:
            self.completed = 2
            batch = torch.cat([reference.anchor(10) for _ in range(8)])
            del batch["future_phase"]
            del batch["supervision_horizon"]
            yield batch

    engine = PublishingEngine()
    replay = OnlineReplay(path, 614200, engine, {}, "D")
    with replay.draw() as batch:
        assert batch["ods_episode_id"][:8].tolist() == [10] * 8
        assert len(replay.ids) == 20
    assert replay.updates == 1 and replay.recent_draws == 8

    class AtQuotaEngine(PublishingEngine):
        def try_refill_group(self) -> Any:
            raise AssertionError(
                "A final authorized request must never be followed by an extra one"
            )

    at_quota = OnlineReplay(
        path,
        614200,
        AtQuotaEngine(),
        {
            "nominal_episodes": 20,
            "corrective_episodes": 20,
            "updates": 1800,
            "collection_cutoff_update": 1600,
        },
        "N",
    )
    at_quota.requested = 2
    at_quota.refill()


def qualify(root: Path, seed: int) -> None:
    """Require at least48/50 rendered physical expert successes."""
    from ._policy import init
    from ._study_collect import configure, create_env, rollout
    from ._study_gpu import validate_visible_device

    protocol = read(root / "protocol.json")
    validate_visible_device(protocol)
    init(0)
    torch.set_float32_matmul_precision("highest")
    path = configure(root, seed, "qualification")
    env = create_env(path)
    requests = read(root / "manifests/calibration.json")["requests"]
    flags, records = [], []
    try:
        for offset in range(0, 50, 10):
            for _ in range(2):
                env.get_obs()
            spec = {
                **env.cfg.extensions["stack_ods"],
                "beta_end_update": protocol["beta_end_update"],
            }
            success, data = rollout(
                env,
                requests[offset : offset + 10],
                spec,
                None,
                lambda: False,
                record_images=False,
            )
            flags.extend(success)
            records.extend(
                {"request_id": row["request_id"], "final_stable": bool(ok)}
                for row, ok in zip(requests[offset : offset + 10], success, strict=True)
            )
            torch.save(data, root / f"{seed}/qualification/trace_{offset}.pt")
            write(
                root / f"{seed}/qualification/progress.json",
                {"completed": len(flags), "stable": sum(flags)},
            )
    finally:
        env.close(exit_process=False)
    write(
        root / f"{seed}/qualification/score.json",
        {"scenes": 50, "stable": sum(flags), "records": records},
    )
    if sum(flags) < 48:
        raise RuntimeError("Expert qualification did not reach48/50stable")


def _native_audit(root: Path, seed: int) -> dict[str, Any]:
    from ._study_report import audit_training

    qualification = read(root / f"{seed}/qualification/score.json")
    assert qualification["scenes"] == 50 and qualification["stable"] >= 48
    initial = root / str(seed) / "initial"
    bootstrap = read_group(initial, 1)
    expected = {
        name: hashlib.sha256(
            torch.stack([values[key][0] for _, values in bootstrap])
            .contiguous()
            .numpy()
            .tobytes()
        ).hexdigest()
        for name, key in [("front", RGB[0]), ("wrist", RGB[1]), ("state", STATE)]
    }
    actual = read(root / "parity/initial_0.json")["digests"]
    assert actual == expected
    results = {}
    for arm in ["N", "D", "B", "F", "FD"]:
        directory = root / str(seed) / arm
        updates = read(directory / "done.json")["updates"]
        rows = [
            json.loads(line)
            for line in (directory / "updates.jsonl").read_text().splitlines()
        ]
        assert [row["step"] for row in rows] == list(range(1, updates + 1))
        assert all(len(row["ids"]) == len(row["frames"]) == 32 for row in rows)
        assert all(math.isfinite(row["loss"]) for row in rows)
        source_arm = "N" if arm == "F" else "D" if arm == "FD" else arm
        source = root / str(seed) / source_arm
        metadata = {
            row["episode_id"]: row
            for path in source.glob("group_*.json")
            for row in read(path)
        }
        for row in rows:
            assert sum(row["valid_actions"]) == sum(
                min(
                    metadata[episode]["supervision_horizon"],
                    metadata[episode]["end"] - frame,
                )
                for episode, frame in zip(row["ids"], row["frames"], strict=True)
            )
        assert sum(row["live_count"] for row in rows) == (
            updates * 8 if arm in ("N", "D") else 0
        )
        if arm in ("N", "D"):
            credits = [
                value
                for line in (directory / "releases.jsonl").read_text().splitlines()
                for value in json.loads(line)["committed_draws"]
            ]
            if len(schedule(read(root / "protocol.json"), arm)) > 2:
                assert credits
            assert not credits or min(credits) >= 192
        assert (
            read(root / f"jobs/train-{seed}-{arm}/worker_exit.json")["worker_exit_code"]
            == 0
        )
        results[arm] = {
            "updates": updates,
            "anchors": updates * 32,
            "actual_worker_exit": 0,
            "training_audit": audit_training(root, seed, arm, expected_updates=updates),
        }
    pure = mixed = different = 0
    for arm in ["D", "B"]:
        for generation, kind in enumerate(
            schedule(read(root / "protocol.json"), arm), 1
        ):
            for meta, data in read_group(root / str(seed) / arm, generation):
                if kind != "student_labels":
                    continue
                assert meta["supervision_horizon"] == 1
                assert torch.equal(data["actions"], data["queried_actions"])
                different += int(
                    (
                        (data["actions"] - data["executed_actions"]).abs().amax(1)
                        > 1e-5
                    ).sum()
                )
                if (
                    meta["policy_snapshot_step"]
                    >= read(root / "protocol.json")["beta_end_update"]
                ):
                    assert not data["expert_control"].any()
                    pure += len(data["phase"])
                else:
                    mixed += int(data["expert_control"].sum())
    assert pure and mixed and different
    return {
        "passed": True,
        "initial_RGB_state_bytes_exact": True,
        "arms": results,
        "pure_student_label_frames": pure,
        "early_expert_executed_frames": mixed,
        "expert_labels_differ_from_executed_actions": different,
    }


def _reuse_admission(root: Path, smoke: Path, uuid: str) -> dict[str, Any]:
    """Reuse only unchanged expert/bootstrap admission, with explicit provenance."""
    current = read(root / "source_receipt.json")
    prefix = "examples/learning/act/stack_cube/"
    allowed = {prefix + "_study_train.py", prefix + "_study_preflight.py"}

    def function(path: Path, name: str) -> str:
        tree = ast.parse(path.read_text())
        return ast.dump(
            next(
                node
                for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == name
            ),
            include_attributes=False,
        )

    for previous in sorted(
        (root / "preflight").glob("attempt_*"),
        key=lambda path: int(path.name.split("_")[-1]),
        reverse=True,
    ):
        if previous == smoke:
            continue
        old = read(previous / "source_receipt.json")
        differences = {
            name
            for name in set(current) | set(old)
            if current.get(name) != old.get(name)
        }
        if differences - allowed:
            continue
        source = previous / "614200"
        if (
            not (source / "qualification/score.json").exists()
            or not (source / "initial/bootstrap.json").exists()
        ):
            continue
        receipts = [
            previous / f"jobs/{label}/worker_exit.json"
            for label in ["expert-qualification", "bootstrap-614200"]
        ]
        if not all(
            path.exists()
            and read(path)["worker_exit_code"] == 0
            and read(path)["uuid"] == uuid
            for path in receipts
        ):
            continue
        if function(
            previous / "src" / (prefix + "_study_preflight.py"), "qualify"
        ) != function(root / "src" / (prefix + "_study_preflight.py"), "qualify"):
            continue
        if function(
            previous / "src" / (prefix + "_study_train.py"), "bootstrap"
        ) != function(root / "src" / (prefix + "_study_train.py"), "bootstrap"):
            continue
        if any(
            digest(previous / "manifests" / name) != digest(smoke / "manifests" / name)
            for name in ["calibration.json", "614200_nominal.json"]
        ):
            continue
        qualification = read(source / "qualification/score.json")
        if qualification["scenes"] != 50 or qualification["stable"] < 48:
            continue
        asset = Path(read(root / "protocol.json")["panda_urdf"])
        if any(
            path.stat().st_mtime > min(read(p)["start"] for p in receipts)
            for path in asset.parent.rglob("*")
            if path.is_file()
        ):
            continue
        (smoke / "614200").mkdir(exist_ok=True)
        shutil.copytree(source / "qualification", smoke / "614200/qualification")
        shutil.copytree(source / "initial", smoke / "614200/initial")
        copied = smoke / "614200/initial/archive_receipt_1.json"
        copied_receipt = read(copied)
        copied_receipt["path"] = str(smoke / "614200/initial/archive/group_0001.pt.zst")
        write(copied, copied_receipt)
        result = {
            "expert": True,
            "bootstrap": True,
            "previous_attempt": str(previous),
            "same_gpu": uuid,
            "unchanged_function_AST": ["qualify", "bootstrap"],
            "source_differences": sorted(differences),
            "original_receipt_sha256": {str(path): digest(path) for path in receipts},
            "scope": "No training continuation; only complete, unchanged shared initial data and expert qualification reused. Every learner starts anew.",
        }
        write(smoke / "reused_admission.json", result)
        return result
    return {}


def run(root: Path) -> None:
    """Freeze a disposable native smoke attempt before admitting formal training."""
    from .compare import freeze_source, manifests
    from ._study_gpu import job, reserve

    protocol = read(root / "protocol.json")
    existing = (
        sorted((root / "preflight").glob("attempt_*"))
        if (root / "preflight").exists()
        else []
    )
    smoke = root / "preflight" / f"attempt_{len(existing) + 1}"
    smoke.mkdir(parents=True)
    shutil.copytree(
        root / "src",
        smoke / "src",
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
    )
    (smoke / "manifests").mkdir()
    for name in ["train", "calibration", "development"]:
        shutil.copy2(root / f"manifests/{name}.json", smoke / f"manifests/{name}.json")
    manifests(smoke, read(root / "manifests/train.json")["requests"], [614200])
    small = {
        **protocol,
        "seeds": [614200],
        "nominal_episodes": 20,
        "corrective_episodes": 20,
        "updates": 1800,
        "collection_cutoff_update": 1600,
        "snapshot_every": 200,
        "beta_end_update": 1000,
        "scope": "disposable native preflight, never formal weights",
    }
    small["manifests"] = {
        path.name: digest(path) for path in sorted((smoke / "manifests").glob("*.json"))
    }
    write(smoke / "protocol.json", small)
    freeze_source(smoke)
    write(
        root / "preflight_status.json",
        {
            "phase": "waiting_for_allowed_gpu",
            "status": "running",
            "attempt": str(smoke),
        },
    )
    try:
        with reserve(root, "native-preflight") as uuid:
            write(
                root / "preflight_status.json",
                {
                    "phase": "native",
                    "status": "running",
                    "attempt": str(smoke),
                    "uuid": uuid,
                },
            )
            reused = _reuse_admission(root, smoke, uuid)
            if not reused.get("expert"):
                job(
                    smoke,
                    "expert-qualification",
                    [
                        "-m",
                        MODULE + "._study_preflight",
                        "qualify",
                        "--root",
                        str(smoke),
                    ],
                    uuid,
                )
            if not reused.get("bootstrap"):
                job(
                    smoke,
                    "bootstrap-614200",
                    [
                        "-m",
                        MODULE + "._study_train",
                        "bootstrap",
                        "--protocol",
                        str(smoke / "protocol.json"),
                        "--seed",
                        "614200",
                    ],
                    uuid,
                )
            for arm in ["D", "B", "N", "F", "FD"]:
                args = [
                    "-m",
                    MODULE + "._study_train",
                    "train",
                    "--protocol",
                    str(smoke / "protocol.json"),
                    "--seed",
                    "614200",
                    "--arm",
                    arm,
                ]
                if arm in ("F", "FD"):
                    args += ["--updates", "32"]
                job(smoke, f"train-614200-{arm}", args, uuid)
            initial = smoke / "614200/initial"
            ids = [meta["request_id"] for meta, _ in read_group(initial, 1)]
            index = {
                row["request_id"]: row
                for row in read(smoke / "manifests/614200_nominal.json")["requests"]
            }
            write(
                smoke / "parity_requests.json",
                {"requests": [index[request] for request in ids]},
            )
            job(
                smoke,
                "bootstrap-pixel-parity",
                [
                    "-m",
                    MODULE + "._study_evaluate",
                    "--protocol",
                    str(smoke / "protocol.json"),
                    "--checkpoint",
                    str(initial / "ck0/weights.pt"),
                    "--stats",
                    str(initial / "norm_stats.json"),
                    "--manifest",
                    str(smoke / "parity_requests.json"),
                    "--panda-urdf",
                    protocol["panda_urdf"],
                    "--num-envs",
                    "10",
                    "--query-period",
                    "1",
                    "--output",
                    str(smoke / "parity"),
                ],
                uuid,
            )
        result = _native_audit(smoke, 614200)
        write(smoke / "native_audit.json", result)
        assert digest(root / "source_receipt.json") == digest(
            smoke / "source_receipt.json"
        )
        write(
            root / "preflight_passed.json",
            {
                "passed": True,
                "attempt": str(smoke),
                "native_audit_sha256": digest(smoke / "native_audit.json"),
                "source_receipt_sha256": digest(root / "source_receipt.json"),
            },
        )
        write(
            root / "preflight_status.json",
            {"phase": "complete", "status": "passed", "attempt": str(smoke)},
        )
    except BaseException:
        import traceback

        write(smoke / "failed.json", {"traceback": traceback.format_exc()})
        write(
            root / "preflight_status.json",
            {"phase": "failed", "status": "failed", "attempt": str(smoke)},
        )
        raise


def benchmark_archives(root: Path, source: Path) -> None:
    """Measure actual RGB archive roundtrips, including hashing and warm disk I/O."""
    import gc
    import platform
    import psutil
    import zstandard

    from ._study_report import _table

    torch.set_num_threads(2)
    original = torch.load(source, map_location="cpu", weights_only=False, mmap=True)
    costs, metrics, ranking, summaries = [], [], [], []
    for count in [1, 10]:
        directory = root / "archive_benchmark" / f"episodes_{count}"
        directory.mkdir(parents=True, exist_ok=True)
        episodes = []
        for lane in range(count):
            valid = original["valid"][lane].nonzero().flatten()
            length = int(valid[-1]) + 1
            values = {
                key: original[key][lane, :length].clone()
                for key in (*RGB, STATE, "actions")
            }
            values.update(
                {
                    "queried_actions": values["actions"].clone(),
                    "executed_actions": values["actions"].clone(),
                    "phase": torch.zeros(length, dtype=torch.int8),
                    "label_valid": torch.ones(length, dtype=torch.bool),
                    "ods_frame_index": torch.arange(length),
                }
            )
            episodes.append(
                (
                    {
                        "episode_id": lane,
                        "source": "nominal",
                        "begin": 0,
                        "end": length,
                        "supervision_horizon": 20,
                    },
                    values,
                )
            )
        raw_bytes = sum(
            value.numel() * value.element_size()
            for _, values in episodes
            for value in values.values()
        )
        times = []
        ratios = []
        for repeat in range(4):
            start = time.perf_counter()
            receipt = write_group(directory, repeat, episodes)
            restored = read_group(directory, repeat)
            elapsed = time.perf_counter() - start
            assert all(
                torch.equal(values[key], returned[key])
                for (_, values), (_, returned) in zip(episodes, restored, strict=True)
                for key in values
            )
            del restored
            gc.collect()
            if repeat:
                times.append(elapsed * 1000)
                ratios.append(receipt["compressed_bytes"] / raw_bytes)
        before = psutil.Process().memory_info().rss
        restored = read_group(directory, 3)
        retained = (psutil.Process().memory_info().rss - before) / 2**20
        del restored
        median = statistics.median(times)
        costs.append(
            [
                count,
                "zstd-level1",
                f"{median:.2f}",
                f"{retained:.2f}",
                "n/a CPU",
                "n/a CPU",
                f"{raw_bytes/2**20:.2f}",
            ]
        )
        metrics.append(
            [count, "100% exact tensor bytes", f"{statistics.median(ratios):.4f}", 3]
        )
        ranking.append([f"zstd-level1, episodes={count}", "100%", f"{median:.2f}"])
        summaries.append(
            {
                "episodes": count,
                "roundtrip_samples_ms": times,
                "median_roundtrip_ms": median,
                "tensor_bytes": raw_bytes,
                "compressed_fraction": statistics.median(ratios),
                "retained_RSS_delta_MiB": retained,
            }
        )
    write(
        root / "archive_benchmark.json",
        {
            "cases": summaries,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "zstandard": zstandard.__version__,
            "CPU_threads": 2,
            "warmup": 1,
            "repeats": 3,
            "scope": "CPU end-to-end write/hash/compress/read/decompress/validate; warm filesystem cache; phase fields are synthetic codec fixtures, never training data; RSS retained delta is not transient peak",
        },
    )
    text = [
        "# Lossless StackCube archive calibration",
        "",
        "## Time & Memory",
        "",
        _table(
            [
                "Episodes",
                "Codec",
                "cost_time_ms",
                "cpu_delta_mb retained",
                "gpu_delta_mb",
                "peak_gpu_mb",
                "Tensor MiB",
            ],
            costs,
        ),
        "",
        "## Success & Other Metrics",
        "",
        _table(
            ["Episodes", "Roundtrip accuracy", "Compressed/raw", "Measured repeats"],
            metrics,
        ),
        "",
        "## Leaderboard",
        "",
        _table(["Case", "Success", "Median roundtrip ms"], ranking),
        "",
        "One warmup and three measured CPU roundtrips. Costs include durable-format writing, hashing and verification with warm OS caches, not a device kernel benchmark. RSS is retained-output delta rather than peak. Original RGB/state/actions are recorded native data; phases are synthetic codec metadata only.",
    ]
    (root / "archive_benchmark.md").write_text("\n".join(text) + "\n")
    print(json.dumps(summaries), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fixtures", "qualify", "run", "benchmark"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.action == "fixtures":
        fixtures(args.root.resolve())
    elif args.action == "qualify":
        qualify(args.root.resolve(), 614200)
    elif args.action == "benchmark":
        benchmark_archives(args.root.resolve(), args.source.resolve())
    else:
        run(args.root.resolve())


if __name__ == "__main__":
    main()
