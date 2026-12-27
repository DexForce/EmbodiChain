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

"""Schedule complete clips without pickling poses or sharing CUDA state."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ._bvh import decode_bvh
from embodichain.compute.motion import FittedClip, RetargetRig

if TYPE_CHECKING:
    from embodichain.lab.sim.motion.solvers.retargeting import RetargetSolver

__all__: list[str] = []


class Job(NamedTuple):
    """A BVH path or a row range of the staged, memory-mapped pose array."""

    name: str
    path: Path
    start: int
    frames: int
    digest: str
    result: Path
    audit: Path | None
    checks: dict[str, float] | None

    def cost(self) -> int:
        """Prioritize long clips and source contacts likely to need extra sweeps."""
        if not self.frames:
            return self.path.stat().st_size
        stats = self.checks or {}
        return (
            self.frames
            + 4 * stats.get("source_floor_frames_1cm", 0)
            + stats.get("source_self_frames_1cm", 0)
        )


def jobs(
    clips: Iterator[tuple[str, np.ndarray | Path]],
    work: Path,
    identity: str,
    source: str,
    cache: Path | None,
) -> Iterator[Job]:
    """Separate target-independent source geometry checks from final results."""
    offset = 0
    for name, item in clips:
        human = isinstance(item, Path)
        frames = 0 if human else len(item)
        digest = hashlib.sha256(
            item.read_bytes() if human else np.ascontiguousarray(item, dtype="<f4")
        ).hexdigest()
        key = hashlib.sha256((identity + digest).encode()).hexdigest()
        result = (cache or work) / (key + ".npz")
        audit = checks = None
        if cache and not human and not result.exists():
            fingerprint = hashlib.sha256(
                f"geometry-v1:{source}:{digest}".encode()
            ).hexdigest()
            audit = cache / "source" / (fingerprint + ".json")
            if audit.is_file():
                checks = json.loads(audit.read_text())
        yield Job(
            name,
            item if human else work / "qpos",
            offset,
            frames,
            digest,
            result,
            audit,
            checks,
        )
        offset += frames


def load(path: Path) -> FittedClip:
    """Read one completed clip from the cache or parallel staging area."""
    with np.load(path, allow_pickle=False) as data:
        return FittedClip(
            data["qpos"],
            data["qvel"],
            json.loads(str(data["quality"])),
            data["corrections"],
        )


def create_solver(
    source: RetargetRig | bytes, target: RetargetRig, device: str, batch: int
) -> RetargetSolver:
    """Defer simulation and Newton imports until the first cache miss."""
    from embodichain.lab.sim.motion.solvers.retargeting import RetargetSolver

    return RetargetSolver(
        source if isinstance(source, RetargetRig) else None, target, device, batch
    )


def convert(
    job: Job, solver: RetargetSolver, mapping: bytes | None, *, save: bool
) -> FittedClip:
    """Publish complete entries by rename. Never send a CUDA object over IPC."""
    item = job.path
    if job.frames:
        item = np.load(item, mmap_mode="r", allow_pickle=False)[
            job.start : job.start + job.frames
        ].astype(np.float32, copy=False)
    try:
        if isinstance(item, Path):
            if mapping is None:
                raise ValueError("BVH requires a landmark mapping")
            payload = item.read_bytes()
            if hashlib.sha256(payload).hexdigest() != job.digest:
                raise ValueError("BVH file changed after scheduling")
            item = decode_bvh(payload, mapping, solver.device)
        result = solver.clip(item, source_quality=job.checks)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"Failed retargeting {job.name}: {exc}") from exc
    if save:
        with TemporaryDirectory(dir=job.result.parent) as tmp:
            stage = Path(tmp) / "clip.npz"
            np.savez(
                stage,
                qpos=result.poses,
                qvel=result.velocities,
                quality=json.dumps(result.quality, allow_nan=False),
                corrections=result.corrections,
            )
            if job.audit and job.checks is None:
                checks = {
                    k: v for k, v in result.quality.items() if k.startswith("source_")
                }
                data = Path(tmp) / "source.json"
                data.write_text(json.dumps(checks, allow_nan=False))
                data.replace(job.audit)
            stage.replace(job.result)
    return result


_worker: RetargetSolver
_mapping: bytes | None


def initialize(
    source: RetargetRig | bytes, target: RetargetRig, device: str, batch: int
) -> None:
    """Create a private solver once per spawned child, across splits."""
    global _worker, _mapping
    _worker = create_solver(source, target, device, batch)
    _mapping = source if isinstance(source, bytes) else None


def _run(job: Job) -> None:
    convert(job, _worker, _mapping, save=True)


def schedule(
    pool: ProcessPoolExecutor, pending: list[Job], workers: int
) -> Iterator[Job]:
    """Bound submitted tasks and let the next free process take the largest job."""
    queue = iter(sorted(pending, key=Job.cost, reverse=True))
    active = {}
    while True:
        while len(active) < 2 * workers and (job := next(queue, None)) is not None:
            active[pool.submit(_run, job)] = job
        if not active:
            return
        done, _ = wait(active, return_when=FIRST_COMPLETED)
        for future in done:
            future.result()
            yield active.pop(future)
