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
"""Matched cold-start learners for offline, batch DAgger and ODS data supply."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterator

import torch
from tensordict import TensorDict
from lerobot.utils.constants import OBS_IMAGES

from ._policy import KEY, Transform, init, new_policy
from ._producer import RGB, STATE
from ._study_collect import configure, make_engine
from ._study_data import ResidentReplay, TRAINING_FIELDS, read_group, training_digest
from ._study_gpu import validate_visible_device
from ._study_protocol import (
    ARMS,
    HORIZON,
    WEIGHTS,
    WIDTH,
    allowance,
    digest,
    journal,
    read,
    schedule,
    write,
)
from .train import checkpoint, set_rate

__all__ = ["bootstrap", "train", "update"]


def verify_source(root: Path) -> None:
    """Refuse execution when a frozen source file has changed."""
    for relative, expected in read(root / "source_receipt.json").items():
        if digest(root / "src" / relative) != expected:
            raise ValueError(f"Frozen source differs: {relative}")


def update(
    policy: Any,
    optimizer: Any,
    transform: Transform,
    sample: TensorDict,
    grad_limit: float,
) -> tuple[float, list[int]]:
    """Normalize per anchor and phase so H1 corrective labels retain their weight."""
    batch = transform.inputs(
        [sample[key] for key in RGB], sample[STATE], sample["ods_frame_index"]
    )
    target = (sample["actions"].cuda() - transform.mean["actions"]) / transform.std[
        "actions"
    ]
    valid = (~sample["action_is_pad"].cuda()) & (
        torch.arange(HORIZON, device="cuda")[None]
        < sample["supervision_horizon"].cuda()[:, None]
    )
    phases = sample["future_phase"].cuda()
    counts = [int(((phases == stage) & valid).sum()) for stage in range(3)]
    batch.update({OBS_IMAGES: [batch[KEY]], "action": target, "action_is_pad": ~valid})
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction, _ = policy.model(batch)
        error = (prediction - target).abs()
        parts, weights = [], []
        for stage, weight in enumerate(WEIGHTS):
            mask = valid & (phases == stage)
            number = mask.sum(1)
            usable = number > 0
            if usable.any():
                each = (error * mask[..., None]).sum((1, 2)) / (7 * number.clamp_min(1))
                parts.append(each[usable].mean() * weight)
                weights.append(weight)
        loss = sum(parts) / sum(weights)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite optimizer update")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        policy.parameters(), grad_limit, error_if_nonfinite=True
    )
    optimizer.step()
    torch.cuda.synchronize()
    return float(loss.detach()), counts


class OnlineReplay(ResidentReplay):
    """Copy published groups once and credit only successful live draws."""

    def __init__(
        self,
        directory: Path,
        seed: int,
        engine: Any,
        protocol: dict[str, Any],
        arm: str,
    ) -> None:
        super().__init__(directory, seed)
        self.engine, self.protocol, self.arm = engine, protocol, arm
        self.generator = torch.Generator().manual_seed(seed + 123456)
        self.requested = 1

    def refresh(self) -> None:
        """Validate that all archived training bytes equal public owned snapshots."""
        completed = self.engine.get_flow_status()["completed_generation"]
        for generation in range(self.generations + 1, completed + 1):
            snapshot = self.engine.snapshot_group(
                generation,
                [*RGB, STATE, "actions", "valid", "ods_frame_index", "ods_episode_id"],
            )
            records = read(self.directory / f"group_{generation}.json")
            phases = torch.load(
                self.directory / f"phases_{generation}.pt", weights_only=True
            )
            episodes = []
            for lane, meta in enumerate(records):
                begin, end = meta["begin"], meta["end"]
                assert bool(snapshot["valid"][lane, begin:end].all())
                assert bool(
                    (
                        snapshot["ods_episode_id"][lane, begin:end]
                        == meta["episode_id"]
                    ).all()
                )
                data = {
                    key: snapshot[key][lane, begin:end].clone()
                    for key in (*RGB, STATE, "actions", "ods_frame_index")
                }
                data["phase"] = phases[lane, begin:end].clone()
                actual = training_digest(data)
                if actual != meta["training_digest"]:
                    expected = read_group(self.directory, generation)[lane][1]
                    fields = {}
                    for key in TRAINING_FIELDS:
                        left = expected[key].contiguous().view(torch.uint8).reshape(-1)
                        right = data[key].contiguous().view(torch.uint8).reshape(-1)
                        changed = (left != right).nonzero().flatten()
                        fields[repr(key)] = {
                            "expected_dtype": str(expected[key].dtype),
                            "actual_dtype": str(data[key].dtype),
                            "shape": list(data[key].shape),
                            "different_bytes": len(changed),
                            "first_byte_offsets": changed[:16].tolist(),
                            "expected_bytes": left[changed[:16]].tolist(),
                            "actual_bytes": right[changed[:16]].tolist(),
                        }
                    prefix = self.directory / f"archive_mismatch_{generation}_{lane}"
                    torch.save(data, prefix.with_suffix(".pt"))
                    write(
                        prefix.with_suffix(".json"),
                        {
                            "generation": generation,
                            "lane": lane,
                            "metadata": meta,
                            "actual_digest": actual,
                            "fields": fields,
                        },
                    )
                    raise ValueError(f"Archive/live bytes differ; see {prefix}.json")
                episodes.append((meta, data))
            self.ingest(episodes)
            self.generations = generation

    def refill(self) -> None:
        """Overlap collection while enforcing fixed data coverage before 22k."""
        start = time.monotonic()
        while True:
            self.refresh()
            if self.requested < len(schedule(self.protocol, self.arm)):
                generation = self.engine.try_refill_group()
                if generation is not None and generation != self.requested:
                    receipt = self.engine.get_group_release()
                    if receipt["committed_draws"]:
                        assert min(receipt["committed_draws"]) >= 192
                    journal(
                        self.directory / "releases.jsonl",
                        {"step": self.updates, **receipt},
                    )
                    self.requested = generation
            if self.updates < allowance(self.protocol, self.arm, len(self.ids)):
                self.wait_seconds += time.monotonic() - start
                return
            self.engine.check_health()
            if time.monotonic() - start > 900:
                raise TimeoutError("Fixed data coverage did not grow within 900s")
            time.sleep(0.1)

    @contextmanager
    def draw(self) -> Iterator[TensorDict]:
        """Preserve the original committed context around exactly eight live draws."""
        self.refresh()
        with self.engine.group_batch(
            8,
            HORIZON,
            anchor_fields=(*RGB, STATE, "ods_frame_index"),
            generator=self.generator,
            balance="episodes",
        ) as live:
            # Publication can occur after refresh and before the owned live copy.
            self.refresh()
            self.annotate(live)
            history = [self.rng.choice(self.ids) for _ in range(24)]
            batch = torch.cat([live, *[self.anchor(episode) for episode in history]])
            yield batch
        self.steps.append((live["ods_episode_id"].tolist(), history))
        self.updates += 1
        self.recent_draws += 8
        self.history_draws += 24


class BatchReplay(ResidentReplay):
    """Acquire to disk in a separate persistent process while the learner waits."""

    def __init__(
        self,
        root: Path,
        directory: Path,
        seed: int,
        path: Path,
        protocol: dict[str, Any],
    ) -> None:
        super().__init__(directory, seed)
        self.protocol = protocol
        self.log = (directory / "batch_producer.log").open("ab")
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-Bu",
                "-m",
                "examples.learning.act.stack_cube._study_collect",
                "--config",
                str(path),
                "--owner-pid",
                str(os.getpid()),
            ],
            cwd=root / "src",
            stdin=subprocess.DEVNULL,
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )

    def refill(self) -> None:
        """Pause optimization until the next round is durably available."""
        if self.updates < allowance(self.protocol, "B", len(self.ids)):
            return
        generation = self.generations + 1
        if generation > len(schedule(self.protocol, "B")):
            raise RuntimeError("Batch acquisition exceeded its fixed budget")
        write(self.directory / "producer_request.json", {"generation": generation})
        start = time.monotonic()
        while True:
            ready = self.directory / "producer_ready.json"
            if ready.exists() and read(ready)["generation"] >= generation:
                break
            if self.process.poll() is not None:
                raise RuntimeError(
                    "Synchronous data producer exited before its group was ready"
                )
            if time.monotonic() - start > 900:
                raise TimeoutError("Synchronous acquisition did not finish within 900s")
            time.sleep(0.1)
        self.load_generation(generation)
        self.wait_seconds += time.monotonic() - start

    def close(self) -> None:
        """Close the owned producer and reject an abnormal producer exit."""
        write(self.directory / "producer_stop.json", {"stop": True})
        try:
            code = self.process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
            raise RuntimeError("The owned batch producer did not stop normally")
        finally:
            self.log.close()
        write(self.directory / "producer_worker_exit.json", {"worker_exit_code": code})
        if code:
            raise RuntimeError("The batch producer exited abnormally")


def bootstrap(root: Path, seed: int) -> None:
    """Collect one new shared first-ten corpus and a fresh ImageNet-only ACT."""
    initial = root / str(seed) / "initial"
    if initial.exists():
        raise FileExistsError("Bootstrap must use a fresh attempt")
    init(seed)
    policy = new_policy().train()
    (initial / "ck0").mkdir(parents=True)
    torch.save(policy.state_dict(), initial / "ck0/weights.pt")
    torch.save(
        {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()},
        initial / "learner_rng.pt",
    )
    engine = make_engine(configure(root, seed, "initial"))
    try:
        engine.start()
        data = engine.snapshot_group(1, [STATE, "valid"])
        state = data[STATE][data["valid"]].double()
        assert state.isfinite().all()
        stats = {
            "state": {
                "mean": state.mean(0).tolist(),
                "std": state.std(0, correction=0).tolist(),
            },
            "actions": {"mean": [0.0] * 7, "std": [0.048] * 3 + [0.24] * 3 + [1.0]},
        }
        write(initial / "norm_stats.json", {"norm_stats": stats})
        write(
            initial / "bootstrap.json",
            {
                "seed": seed,
                "frames": int(data["valid"].sum()),
                "weights_sha256": digest(initial / "ck0/weights.pt"),
                "norm_sha256": digest(initial / "norm_stats.json"),
                "pretrained": "ImageNet ResNet18 V1 only",
            },
        )
    finally:
        engine.stop()


def _offline(root: Path, directory: Path, seed: int, arm: str) -> ResidentReplay:
    source = root / str(seed) / ("N" if arm == "F" else "D")
    assert (
        read(source / "done.json")["updates"] == read(root / "protocol.json")["updates"]
    )
    used = {
        episode
        for line in (source / "updates.jsonl").read_text().splitlines()
        for episode in json.loads(line)["ids"]
    }
    replay = ResidentReplay(directory, seed, offline=True)
    for generation in range(
        1, len(schedule(read(root / "protocol.json"), "N" if arm == "F" else "D")) + 1
    ):
        replay.load_generation(generation, source)
    assert set(replay.ids) == used
    write(
        directory / "corpus.json",
        {
            "source": str(source),
            "used_episode_ids": replay.ids,
            "all_available_before_update1": True,
            "archive_receipts": [
                read(source / f"archive_receipt_{g}.json")
                for g in range(1, replay.generations + 1)
            ],
        },
    )
    return replay


def train(root: Path, seed: int, arm: str, *, updates: int | None = None) -> None:
    """Run a cold learner; only complete, successful optimizer updates are counted."""
    protocol = read(root / "protocol.json")
    initial = root / str(seed) / "initial"
    directory = root / str(seed) / arm
    if directory.exists():
        raise FileExistsError("A learner attempt cannot be silently resumed")
    directory.mkdir(parents=True)
    init(seed)
    policy = new_policy().train()
    weights, stats = initial / "ck0/weights.pt", initial / "norm_stats.json"
    policy.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    optimizer_cfg = policy.config.get_optimizer_preset()
    optimizer = optimizer_cfg.build(policy.get_optim_params())
    rates = [group["lr"] for group in optimizer.param_groups]
    transform = Transform(stats)
    checkpoint(directory, 0, seed, policy, stats, 0.0)
    engine = None
    if arm in ("F", "FD"):
        replay = _offline(root, directory, seed, arm)
    elif arm == "B":
        replay = BatchReplay(
            root, directory, seed, configure(root, seed, arm), protocol
        )
    else:
        engine = make_engine(configure(root, seed, arm))
        replay = OnlineReplay(directory, seed, engine, protocol, arm)
    total = updates or protocol["updates"]
    write(
        directory / "start.json",
        {
            "seed": seed,
            "arm": arm,
            "initial_sha256": digest(weights),
            "norm_sha256": digest(stats),
            "updates": total,
            "unix": time.time(),
        },
    )
    try:
        if engine is not None:
            engine.start()
        rng = torch.load(
            initial / "learner_rng.pt", map_location="cpu", weights_only=False
        )
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"])
        for step in range(1, total + 1):
            if arm not in ("F", "FD"):
                replay.refill()
            set_rate(optimizer, rates, step, protocol["updates"])
            with replay.draw() as sample:
                loss, counts = update(
                    policy, optimizer, transform, sample, optimizer_cfg.grad_clip_norm
                )
            journal(
                directory / "updates.jsonl",
                {
                    "step": step,
                    "loss": loss,
                    "ids": sample["ods_episode_id"].tolist(),
                    "frames": sample["ods_frame_index"].tolist(),
                    "live_count": 8 if engine is not None else 0,
                    "recent_count": len(replay.steps[-1][0]),
                    "valid_actions": counts,
                    "missing_phases": [
                        i for i, count in enumerate(counts) if not count
                    ],
                },
            )
            if step % 100 == 0:
                write(
                    directory / "progress.json",
                    {
                        "step": step,
                        "loss": loss,
                        "unix": time.time(),
                        "cuda_peak_bytes": torch.cuda.max_memory_allocated(),
                    },
                )
                replay.save_progress()
            if step % protocol["snapshot_every"] == 0 or step == total:
                checkpoint(directory, step, seed, policy, stats, loss)
        replay.save_progress()
        expected = (
            len(schedule(protocol, arm)) * WIDTH
            if arm in ("N", "D", "B")
            else len(replay.ids)
        )
        assert len(replay.ids) == expected
    finally:
        if engine is not None:
            engine.stop()
        if isinstance(replay, BatchReplay):
            replay.close()
    write(
        directory / "done.json",
        {
            "updates": total,
            "anchors": total * 32,
            "weights_sha256": digest(directory / f"ck{total}/weights.pt"),
            "owned_episodes": len(replay.ids),
            "unix": time.time(),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("bootstrap", "train"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--updates", type=int)
    args = parser.parse_args()
    root = args.protocol.resolve().parent
    validate_visible_device(read(args.protocol))
    verify_source(root)
    if args.action == "bootstrap":
        bootstrap(root, args.seed)
    else:
        train(root, args.seed, args.arm, updates=args.updates)


if __name__ == "__main__":
    main()
