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

"""Common ownership, signature and stream boundaries for exported tensor graphs."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
import hashlib
import io
from pathlib import Path
from threading import RLock
from typing import Literal

import numpy as np
import torch

from .types import GraphCapabilities, TensorSignature, _validate_values

__all__ = ["TensorGraphExecutor"]


class TensorGraphExecutor:
    """Execute a previously verified ONNX or torch.export artifact.

    Inputs must already have the declared dtype and execution device. Strided
    inputs are accepted: ONNX makes a contiguous copy only when necessary,
    while PT2 retains native Torch strides. Every returned tensor owns stable
    storage, including identity/alias outputs.

    CUDA execution uses one stream selected at construction. Inputs must be
    ready on the caller's current stream; this class establishes the dependency
    to its execution stream and returns results ready on that caller stream.
    Callers own any earlier producer-stream dependencies. ONNX is inference
    only and rejects differentiable inputs while gradient tracking is enabled.
    ONNX IOBinding retains ORT's normal run-end synchronization and buffer
    cleanup; avoiding host tensor copies does not imply asynchronous return.

    .. warning::
        Loading ``.pt2`` archives uses :func:`torch.export.load`, which can
        invoke Python ``pickle`` deserialization. Only load ``.pt2`` artifacts
        from trusted sources, and supply ``expected_sha256`` to verify artifact
        bytes in memory without a check-then-load race window.

    Args:
        artifact: Already validated graph path; no model manifest is interpreted.
        signature: Named tensor contract. Omit for ONNX to use the graph's own
            names, dtypes and dimensions. Validate any policy-specific constraints
            against ``executor.signature`` before use. PT2 requires a signature.
        format: Explicit artifact format, or infer it from .onnx/.pt2.
        device: Exact input/output device, CPU or CUDA.
        stream: Fixed CUDA execution stream; defaults to the current stream.
            ONNX replaces the null default stream with an owned non-default
            stream because ORT interprets a zero handle as no user stream.
            Caller input/output ordering is preserved through stream waits.
        intra_op_threads: ONNX CPU worker count, bounded to avoid oversubscription.
        expected_sha256: Optional 64-character hex SHA256 digest verified
            against in-memory artifact bytes before deserializing the graph.
    """

    def __init__(
        self,
        artifact: str | Path,
        signature: TensorSignature | None = None,
        *,
        format: Literal["onnx", "pt2"] | None = None,
        device: str | torch.device = "cpu",
        stream: torch.cuda.Stream | None = None,
        intra_op_threads: int = 1,
        expected_sha256: str | None = None,
        compile: bool = False,
    ) -> None:
        path = Path(artifact)
        if not path.is_file():
            raise FileNotFoundError(path)
        backend = format or path.suffix.removeprefix(".")
        if backend not in {"onnx", "pt2"}:
            raise ValueError("Expected an ONNX or PT2 graph artifact")
        if signature is None and backend != "onnx":
            raise TypeError("PT2 requires an explicit TensorSignature")
        if signature is not None and not isinstance(signature, TensorSignature):
            raise TypeError("signature must be a TensorSignature")
        if type(intra_op_threads) is not int or intra_op_threads < 1:
            raise ValueError("intra_op_threads must be positive")
        if type(compile) is not bool:
            raise TypeError("compile must be a bool")
        if compile and backend == "onnx":
            raise ValueError("torch.compile requires format='pt2', not 'onnx'")
        target = torch.device(device)
        if target.type not in {"cpu", "cuda"}:
            raise ValueError("Tensor graph execution supports CPU and CUDA")
        if target.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA graph execution requires CUDA")
            target = torch.device(
                "cuda",
                (
                    target.index
                    if target.index is not None
                    else torch.cuda.current_device()
                ),
            )
            stream = stream or torch.cuda.current_stream(target)
            if stream.device != target:
                raise ValueError("Execution stream belongs to another CUDA device")
            if backend == "onnx" and stream.cuda_stream == 0:
                # ORT treats a null CUDA stream pointer as "no user stream"
                # and silently creates its own stream. That would bypass the
                # waits below. Own a real stream even when the caller explicitly
                # requests the default stream; public ordering is unchanged.
                stream = torch.cuda.Stream(device=target)
        elif stream is not None:
            raise ValueError("A CUDA stream cannot be supplied for CPU execution")
        else:
            target = torch.device("cpu")
        self._device = target
        self._stream = stream
        self._lock = RLock()
        self._closed = False
        raw_bytes: bytes | None = None
        if expected_sha256 is not None:
            if not isinstance(expected_sha256, str):
                raise TypeError("expected_sha256 must be a hex SHA256 string")
            normalized_sha = expected_sha256.strip().lower()
            if len(normalized_sha) != 64 or any(
                ch not in "0123456789abcdef" for ch in normalized_sha
            ):
                raise ValueError(
                    "expected_sha256 must be a 64-character hex SHA256 digest"
                )
            raw_bytes = path.read_bytes()
            if hashlib.sha256(raw_bytes).hexdigest() != normalized_sha:
                raise ValueError(
                    "Artifact SHA256 digest does not match expected_sha256"
                )
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            if backend == "onnx":
                from ._onnx import _OnnxGraph

                self._graph = _OnnxGraph(
                    raw_bytes if raw_bytes is not None else path,
                    signature,
                    target,
                    stream,
                    intra_op_threads=intra_op_threads,
                )
                signature = self._graph.signature
            else:
                from ._torch_export import _TorchExportGraph

                assert signature is not None

                self._graph = _TorchExportGraph(
                    io.BytesIO(raw_bytes) if raw_bytes is not None else path,
                    signature,
                    target,
                    compile=compile,
                )
        self.signature = signature
        leading = [spec.shape[0] for spec in signature.inputs.values() if spec.shape]
        fixed_batch = (
            leading[0]
            if leading
            and type(leading[0]) is int
            and all(value == leading[0] for value in leading)
            else None
        )
        if fixed_batch is not None and self._graph.batch_size_range is not None:
            low, high = self._graph.batch_size_range
            if fixed_batch < low or (high is not None and fixed_batch > high):
                raise ValueError(
                    f"Signature fixed batch size {fixed_batch} violates artifact "
                    f"batch_size_range {self._graph.batch_size_range}"
                )
        self.capabilities = GraphCapabilities(
            backend=backend,
            device=target,
            supports_autograd=backend == "pt2",
            fixed_batch_size=fixed_batch,
            input_names=tuple(signature.inputs),
            output_names=tuple(signature.outputs),
            batch_size_range=(
                (fixed_batch, fixed_batch)
                if fixed_batch is not None
                else self._graph.batch_size_range
            ),
        )

    def __call__(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Execute one call and return stable, named output tensors.

        Args:
            inputs: Tensor mapping matching the declared signature.

        Returns:
            Outputs on the execution device; PT2 preserves input gradients.
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Tensor graph executor is closed")
            symbols: dict[str, int] = {}
            _validate_values(
                inputs, self.signature.inputs, self._device, symbols, label="Input"
            )
            if (
                not self.capabilities.supports_autograd
                and torch.is_grad_enabled()
                and any(value.requires_grad for value in inputs.values())
            ):
                raise ValueError(
                    "ONNX execution does not support autograd; use no_grad"
                )
            if self._stream is None:
                result = self._graph(inputs, symbols)
            else:
                caller = torch.cuda.current_stream(self._device)
                self._stream.wait_stream(caller)
                try:
                    with torch.cuda.stream(self._stream):
                        for value in inputs.values():
                            value.record_stream(self._stream)
                        result = self._graph(inputs, symbols)
                        for value in result.values():
                            value.record_stream(self._stream)
                            value.record_stream(caller)
                finally:
                    caller.wait_stream(self._stream)
            _validate_values(
                result, self.signature.outputs, self._device, symbols, label="Output"
            )
            return {name: result[name] for name in self.signature.outputs}

    @torch.no_grad()
    def run_numpy(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run CPU inference on named arrays with the same validation as tensor calls.

        Writable arrays with compatible strides share storage on input. Results
        retain their storage across calls and after ``close()``. Use the tensor
        interface for CUDA or input gradients.
        """
        if self._device.type != "cpu":
            raise ValueError("run_numpy requires a CPU executor")
        if not isinstance(inputs, Mapping):
            raise TypeError("Expected a mapping of named NumPy arrays")
        tensors = {}
        for name, value in inputs.items():
            if not isinstance(value, np.ndarray):
                raise TypeError(f"Input {name!r} must be a NumPy array")
            if not value.flags.writeable or any(stride < 0 for stride in value.strides):
                value = value.copy()
            tensors[name] = torch.from_numpy(value)
        return {name: value.numpy() for name, value in self(tensors).items()}

    def close(self) -> None:
        """Finish queued CUDA work and release graph-owned resources."""
        with self._lock:
            if not self._closed:
                if self._stream is not None:
                    self._stream.synchronize()
                self._graph.close()
                self._closed = True

    def __enter__(self) -> TensorGraphExecutor:
        if self._closed:
            raise RuntimeError("Tensor graph executor is closed")
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
