# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CUDA graph invocation and process-local execution status."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from typing import Any

import torch

__all__: list[str] = []


def stage_path(
    enabled: bool, device: torch.device, observed: str, *, fallback: str = "eager"
) -> str:
    """Explain the backend used by a stage that ran in this invocation."""
    if not enabled:
        return f"{fallback} (graph disabled)"
    if device.type != "cuda":
        return f"{fallback} (requires CUDA)"
    return observed


def compile_path(mode: str | None) -> str:
    """Describe the requested compiler without claiming a kernel was generated."""
    if mode is None:
        return "eager"
    if torch._dynamo.config.disable:
        return "eager (torch.compile disabled)"
    return "torch.compile requested"


class FitPipeline:
    """Overlap a frozen replay prefix with one new physical vector step.

    Only the fitter runs off the simulation thread. Keep the new transition in
    its measured buffers until the worker has finished reading the ring. Both
    actor versions and the replay snapshot match serial staged execution.
    """

    def __init__(self, device: torch.device) -> None:
        self.stream = torch.cuda.Stream(device=device)
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="motion-fit")
        self.steps = 0

    def run(
        self, collect: Callable[..., int], fit: Callable[[], list[dict]]
    ) -> tuple[int, list[dict]]:
        """Join the learner before replay publication, also on failed physics."""
        owner = torch.cuda.current_stream(self.stream.device)
        self.stream.wait_stream(owner)

        def learn() -> list[dict]:
            with torch.cuda.device(self.stream.device), torch.cuda.stream(self.stream):
                return fit()

        pending = self.worker.submit(learn)

        def join() -> None:
            try:
                pending.result()
            finally:
                owner.wait_stream(self.stream)

        try:
            count = collect(before_publish=join)
        except BaseException:
            join()
            raise
        self.steps += 1
        return count, pending.result()

    def close(self) -> None:
        self.worker.shutdown()


class CyclePipeline:
    """Read one immutable policy while the learner owns the live policy and ring.

    The simulation thread owns the pending rows and publishes them in order
    *after* learning. A serial run uses the very same snapshot and publication
    points, allowing an isolated timing and random-stream comparison.
    """

    def __init__(
        self, actor: torch.nn.Module, device: torch.device, overlap: bool
    ) -> None:
        self.actor = deepcopy(actor).eval().requires_grad_(False)
        self.actor.cfg.amp_bfloat16 = False
        self.pending: deque[tuple[torch.Tensor, dict, Any]] = deque()
        self.overlapped = 0
        self.deferred = 0
        self.stream = (
            torch.cuda.Stream(device=device)
            if overlap and device.type == "cuda"
            else None
        )
        self.worker = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="motion-cycle")
            if self.stream
            else None
        )

    @torch.no_grad()
    def snapshot(self, actor: torch.nn.Module) -> None:
        """Include the exact normalization statistics with each parameter snapshot."""
        if self.pending or self.deferred:
            raise RuntimeError("Unpublished transitions before the next snapshot")
        torch._foreach_copy_(list(self.actor.parameters()), list(actor.parameters()))
        for dst, src in zip(self.actor.buffers(), actor.buffers(), strict=True):
            dst.copy_(src)

    def run(self, learn: Callable[[], dict], collect: Callable[[], None]) -> dict:
        """Join even on a failed launch. Never publish a partially written cycle."""
        stream = self.stream
        try:
            if stream is None or self.worker is None:
                stats = learn()
                collect()
                return stats

            owner = torch.cuda.current_stream(stream.device)
            stream.wait_stream(owner)

            def train() -> dict:
                with torch.cuda.device(stream.device), torch.cuda.stream(stream):
                    return learn()

            future = self.worker.submit(train)
            try:
                try:
                    collect()
                finally:
                    stats = future.result()
            finally:
                owner.wait_stream(stream)
            self.overlapped += len(self.pending)
            return stats
        except BaseException:
            # A failed cycle cannot publish a prefix of speculative physics.
            self.pending.clear()
            self.deferred = 0
            raise

    def close(self) -> None:
        if self.worker is not None:
            self.worker.shutdown()
