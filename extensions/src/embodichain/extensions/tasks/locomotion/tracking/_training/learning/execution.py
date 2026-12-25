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

"""CUDA graph invocation and process-local execution status."""

from __future__ import annotations

from typing import Any
import torch
from embodichain.utils.cuda_graph import CUDAGraphCallable

__all__: list[str] = []


def run_graph(graph: CUDAGraphCallable, device: torch.device, *inputs: Any) -> Any:
    """Run a captured stage with the correct cuBLAS workspace lifetime."""
    # Inductor can clear cuBLAS workspaces between recordings. Use fresh
    # workspaces owned by the captured pool, never the warmup allocation.
    if not graph.is_captured and graph.call_count == graph.warmup_steps:
        torch.cuda.synchronize(device)
        torch._C._cuda_clearCublasWorkspaces()
        try:
            return graph(*inputs)
        finally:
            torch._C._cuda_clearCublasWorkspaces()
    return graph(*inputs)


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
