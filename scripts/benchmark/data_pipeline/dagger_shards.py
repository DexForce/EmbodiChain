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

"""Measure owned DAgger batch reads and byte-bounded caches against resident tensors.

Run: python -m scripts.benchmark.data_pipeline.dagger_shards --output /tmp/dagger-shards.md
Timing covers CPU sampling/copying including cache misses; setup and file creation
are separate. RSS deltas are retained deltas, not transient process peaks.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import statistics
import tempfile
import time
from typing import Any
import psutil
import torch

from embodichain.data_pipeline.datasets.tensor_shards import _map
from embodichain.learning.il import DaggerDataset


def records(count: int, side: int, rgb: torch.Tensor | None = None) -> dict[str, Any]:
    """Build deterministic RGB records with an independent row identity oracle."""
    rng = torch.Generator().manual_seed(73)
    if rgb is None:
        rgb = torch.randint(
            256, (count, 2, side, side, 3), dtype=torch.uint8, generator=rng
        )
    elif (
        rgb.dtype != torch.uint8
        or rgb.device.type != "cpu"
        or rgb.shape != (count, 2, side, side, 3)
    ):
        raise ValueError("RGB source must be CPU uint8 [rows,2,side,side,3]")
    return dict(
        obs={"rgb": rgb},
        targets=torch.ones(count, 1, 2),
        label_valid=torch.ones(count, 1, dtype=torch.bool),
        executed=torch.ones(count, 2),
        control_source=torch.zeros(count, dtype=torch.bool),
        terminated=torch.zeros(count, dtype=torch.bool),
        truncated=torch.zeros(count, dtype=torch.bool),
        episode_id=torch.arange(count),
        frame_index=torch.zeros(count, dtype=torch.long),
        round_index=torch.zeros(count, dtype=torch.long),
        policy_version=torch.zeros(count, dtype=torch.long),
        target_kind=torch.zeros(count, dtype=torch.long),
        stage_id=torch.zeros(count, dtype=torch.long),
        source_kind=torch.zeros(count, dtype=torch.long),
        segment_id=torch.zeros(count, dtype=torch.long),
        collection_index=torch.arange(count),
    )


def measure(operation: Any, repeats: int) -> tuple[float, float]:
    """Measure warmed completed CPU calls and separate retained RSS delta."""
    for _ in range(5):
        result = operation()
        del result
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = operation()
        samples.append(1000 * (time.perf_counter() - started))
        del result
    process = psutil.Process()
    before = process.memory_info().rss
    result = operation()
    delta = (process.memory_info().rss - before) / 1024**2
    del result
    return statistics.median(samples), delta


def run_all_benchmarks(args: argparse.Namespace) -> None:
    """Compare equivalent copies, validate records and write one Markdown report."""
    torch.set_num_threads(2)
    rows = []
    setup = []
    source_rgb = (
        None
        if args.rgb_source is None
        else torch.load(args.rgb_source, map_location="cpu", weights_only=True)["rgb"]
    )
    codec = args.codec
    with tempfile.TemporaryDirectory(prefix="dagger-shards-") as directory:
        for count in args.rows:
            data = records(
                count, args.side, None if source_rgb is None else source_rgb[:count]
            )
            dataset = DaggerDataset(
                Path(directory) / str(count),
                schema={"action": "constant", "camera_side": args.side},
                cache_bytes=args.cache_mib << 20,
                shard_bytes=args.shard_mib << 20,
                codec=codec,
            )
            started = time.perf_counter()
            dataset.append(data)
            dataset.commit()
            view = dataset.view()
            setup.append((count, time.perf_counter() - started))
            for batch in args.batch_sizes:
                indices = torch.randint(
                    count, (batch,), generator=torch.Generator().manual_seed(19)
                )
                expected = _map(data, lambda t: t[indices])
                operations = {
                    "resident": lambda: _map(data, lambda t: t[indices]),
                    f"sharded-{codec}": lambda: view.read(indices),
                }
                for name, operation in operations.items():
                    actual = operation()
                    torch.testing.assert_close(
                        actual["obs"]["rgb"], expected["obs"]["rgb"], rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        actual["episode_id"], expected["episode_id"]
                    )
                    ms, rss = measure(operation, args.repeats)
                    assert dataset.store.resident_bytes <= dataset.store.cache_bytes
                    rows.append(
                        dict(
                            count=count,
                            batch=batch,
                            impl=name,
                            ms=ms,
                            rss=rss,
                            cache=(
                                dataset.store.resident_bytes / 1024**2
                                if name.startswith("sharded")
                                else 0
                            ),
                            success=1.0,
                        )
                    )
    lines = [
        "# DAgger tensor shard read benchmark",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Host: {platform.platform()}; CPU: {platform.processor() or platform.machine()}",
        f"Python {platform.python_version()}; Torch {torch.__version__}; CPU threads: 2",
        f"uint8 dual RGB {args.side}×{args.side}; warmup: 5; repeats: {args.repeats}; seed: 73",
        f"Cache limit: {args.cache_mib} MiB; shard limit: {args.shard_mib} MiB; codec: {codec}; setup seconds: {setup}",
        f"RGB source: {args.rgb_source or 'seeded random synthetic pixels'}",
        "",
        "Time includes CPU tensor gathering, copying and any shard reads/hash checks. "
        "Reference inputs stay resident for both measurements. Reported cache bytes exclude "
        "the growing full-history index, input tensors and outputs. RSS is a retained delta, "
        "not transient peak. No GPU or learning-performance claim is made.",
        "",
        "## Time & Memory",
        "",
        "| rows / batch | impl | cost_time_ms | cpu_delta_mb | gpu_delta_mb | peak_gpu_mb | cache_mb |",
        "|---|---|---:|---:|---|---|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['count']} / {row['batch']} | {row['impl']} | {row['ms']:.3f} | {row['rss']:.3f} | N/A | N/A | {row['cache']:.3f} |"
        )
    lines += [
        "",
        "## Success & Other Metrics",
        "",
        "| rows / batch | impl | success_rate | record check |",
        "|---|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['count']} / {row['batch']} | {row['impl']} | {row['success']:.1f} | exact RGB and frame identity |"
        )
    ranked = sorted(
        {r["impl"] for r in rows},
        key=lambda name: statistics.mean(r["ms"] for r in rows if r["impl"] == name),
    )
    lines += [
        "",
        "## Leaderboard",
        "",
        "| rank | algorithm | overall_success_rate | mean_ms |",
        "|---:|---|---:|---:|",
    ]
    for i, name in enumerate(ranked, 1):
        average = statistics.mean(r["ms"] for r in rows if r["impl"] == name)
        lines.append(f"| {i} | {name} | 1.0 | {average:.3f} |")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    print(f"Markdown report saved: {args.output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[128, 512])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32])
    parser.add_argument("--side", type=int, default=64)
    parser.add_argument("--cache-mib", type=int, default=8)
    parser.add_argument("--shard-mib", type=int, default=1)
    parser.add_argument("--codec", choices=("plain", "gzip"), default="plain")
    parser.add_argument(
        "--rgb-source",
        type=Path,
        help="Trusted Torch archive containing CPU uint8 rgb[N,2,H,W,3]",
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/benchmarks/dagger-shards.md")
    )
    arguments = parser.parse_args()
    if (
        min(
            *arguments.rows,
            *arguments.batch_sizes,
            arguments.side,
            arguments.repeats,
            arguments.shard_mib,
        )
        < 1
        or arguments.cache_mib < 0
    ):
        parser.error("Sizes and repeats must be positive, and cache budget nonnegative")
    run_all_benchmarks(arguments)
