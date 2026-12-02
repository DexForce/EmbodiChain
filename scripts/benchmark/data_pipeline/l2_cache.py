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

"""Compare owned dictionary retention with shared L2 storage on CPU image tensors.

Run: python -m scripts.benchmark.data_pipeline.l2_cache --output REPORT.md
Measures snapshot admission and indexed reads, not simulation or learning gains.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import platform
import statistics
import time

import torch

from embodichain.data_pipeline.datasets import TensorCache, TensorCacheCfg
from embodichain.data_pipeline.datasets._tensor_tree import _bytes, _leaves, _map

__all__ = ["main"]


def _case(side: int, batch: int, repeats: int) -> list[dict]:
    source = {
        "obs": {
            "rgb": torch.randint(256, (32, 2, 3, side, side), dtype=torch.uint8),
            "state": torch.rand(32, 12),
        },
        "actions": torch.rand(32, 32, 12),
        "action_is_pad": torch.zeros(32, 32, dtype=torch.bool),
    }
    indices = torch.arange(batch, dtype=torch.long) % 32
    expected = _map(source, lambda t: t[indices])
    payload_bytes = _bytes(source)
    results = []
    for name in ("owned_fifo_baseline", "tensor_cache_fifo"):
        baseline = OrderedDict()
        cache = TensorCache(TensorCacheCfg(max_bytes=4 * payload_bytes, max_entries=4))

        def put(key):
            if name == "tensor_cache_fifo":
                assert cache.put(key, source)
            else:
                owned = _map(
                    source, lambda t: t.clone(memory_format=torch.contiguous_format)
                )
                if len(baseline) == 4:
                    baseline.popitem(last=False)
                baseline[key] = owned

        def read(key):
            if name == "tensor_cache_fifo":
                return cache.read(key, indices)
            return _map(baseline[key], lambda t: t[indices])

        # Warm payload copies and allocator before steady-state measurements.
        for n in range(5):
            put(f"warm:{n}")
            read(f"warm:{n}")
        puts, reads, correct = [], [], 0
        for n in range(repeats):
            key = str(n)
            begin = time.perf_counter_ns()
            put(key)
            puts.append((time.perf_counter_ns() - begin) / 1e6)
            begin = time.perf_counter_ns()
            output = read(key)
            reads.append((time.perf_counter_ns() - begin) / 1e6)
            correct += int(
                all(
                    torch.equal(a, b)
                    for a, b in zip(_leaves(output), _leaves(expected))
                )
            )
            _map(output, lambda t: t.zero_())
            assert all(
                torch.equal(a, b) for a, b in zip(_leaves(read(key)), _leaves(expected))
            )
        resident = (
            cache.resident_bytes
            if name == "tensor_cache_fifo"
            else sum(_bytes(v) for v in baseline.values())
        )
        results.append(
            dict(
                algorithm=name,
                image_side=side,
                batch=batch,
                repeats=repeats,
                put_ms=statistics.median(puts),
                read_ms=statistics.median(reads),
                resident_mib=resident / 2**20,
                staging_mib=payload_bytes / 2**20,
                correct=correct,
                exact_rate=correct / repeats,
            )
        )
    return results


def _table(rows: list[dict], columns: tuple[str, ...]) -> list[str]:
    def value(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    return [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *("| " + " | ".join(value(row[c]) for c in columns) + " |" for row in rows),
    ]


def main() -> None:
    """Run fixed CPU workloads and write one three-table report and raw JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rows = [
        row
        for side in (56, 224)
        for batch in (1, 16)
        for row in _case(side, batch, args.repeats)
    ]
    cpu_info = Path("/proc/cpuinfo")
    cpu_model = (
        next(
            (
                line.split(":", 1)[1].strip()
                for line in cpu_info.read_text().splitlines()
                if line.startswith("model name")
            ),
            platform.processor(),
        )
        if cpu_info.exists()
        else platform.processor()
    )
    info = dict(
        platform=platform.platform(),
        processor=cpu_model,
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        seed=42,
        warmup=5,
        device="cpu",
        shape="32 anchors, 2 RGB cameras, 32 x 12 action windows",
        scope="owned snapshot admission and indexed CPU reads; no simulator/GPU/disk",
    )
    leaders = sorted(
        (
            dict(
                algorithm=name,
                exact_rate=sum(r["correct"] for r in rows if r["algorithm"] == name)
                / sum(r["repeats"] for r in rows if r["algorithm"] == name),
            )
            for name in {r["algorithm"] for r in rows}
        ),
        key=lambda r: (-r["exact_rate"], r["algorithm"]),
    )
    lines = [
        "# L2 CPU retention measurements",
        "",
        json.dumps(info, sort_keys=True),
        "",
        "Times are medians. Tensor residency excludes caller input, returned batches, metadata",
        "and the additional staged entry. ODS transfers its already-owned capture into this",
        "cache without the public insertion copy measured here. No learning gain is measured.",
        "",
        "## Time & Memory",
        "",
    ]
    lines += _table(
        rows,
        (
            "algorithm",
            "image_side",
            "batch",
            "put_ms",
            "read_ms",
            "resident_mib",
            "staging_mib",
        ),
    )
    lines += ["", "## Success & Other Metrics", ""] + _table(
        rows, ("algorithm", "image_side", "batch", "correct", "repeats", "exact_rate")
    )
    lines += ["", "## Leaderboard", ""] + _table(leaders, ("algorithm", "exact_rate"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    args.output.with_suffix(".json").write_text(
        json.dumps(dict(environment=info, rows=rows), indent=2) + "\n"
    )
    print(args.output)


if __name__ == "__main__":
    main()
