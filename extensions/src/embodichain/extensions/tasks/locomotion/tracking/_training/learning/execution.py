# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""CUDA graph invocation and process-local execution status."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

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
