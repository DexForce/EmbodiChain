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

"""Optional ONNX Runtime backend with device-local CUDA I/O binding."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from .types import TensorSignature, TensorSpec, _validate_artifact_specs

_DTYPES = {
    "tensor(float16)": torch.float16,
    "tensor(float)": torch.float32,
    "tensor(double)": torch.float64,
    "tensor(bool)": torch.bool,
    "tensor(int32)": torch.int32,
    "tensor(int64)": torch.int64,
}
_NUMPY_DTYPES = {
    torch.float16: np.float16,
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.bool: np.bool_,
    torch.int32: np.int32,
    torch.int64: np.int64,
}


class _OnnxGraph:
    def __init__(
        self,
        source: Path | bytes,
        signature: TensorSignature | None,
        device: torch.device,
        stream: torch.cuda.Stream | None,
        *,
        intra_op_threads: int,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise ImportError("ONNX execution requires onnxruntime") from error

        options = ort.SessionOptions()
        options.intra_op_num_threads = intra_op_threads
        options.inter_op_num_threads = 1
        providers: list = ["CPUExecutionProvider"]
        if device.type == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("ONNX Runtime has no CUDA execution provider")
            assert stream is not None
            providers.insert(
                0,
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": device.index,
                        "user_compute_stream": str(stream.cuda_stream),
                        "do_copy_in_default_stream": True,
                        "use_tf32": False,
                    },
                ),
            )
        model_arg = source if isinstance(source, bytes) else str(source)
        self._session = ort.InferenceSession(
            model_arg, sess_options=options, providers=providers
        )
        if (
            device.type == "cuda"
            and "CUDAExecutionProvider" not in self._session.get_providers()
        ):
            raise RuntimeError("ONNX Runtime failed to initialize the CUDA provider")
        self._session.disable_fallback()
        if device.type == "cuda":
            assert stream is not None
            provider_options = self._session.get_provider_options()[
                "CUDAExecutionProvider"
            ]
            if provider_options.get(
                "has_user_compute_stream"
            ) != "1" or provider_options.get("user_compute_stream") != str(
                stream.cuda_stream
            ):
                raise RuntimeError(
                    "ONNX Runtime did not bind the requested CUDA execution stream"
                )
        # Inspect the session we will run. In particular a recurrent actor can
        # advertise additional inputs whose widths vary across exports.
        symbols: dict[str, int | str] = {}

        def inspect_values(
            values: list[ort.NodeArg], label: str
        ) -> dict[str, TensorSpec]:
            specs = {}
            for value in values:
                if value.type not in _DTYPES:
                    raise ValueError(
                        "ONNX signature contains an unsupported tensor dtype"
                    )
                if value.shape is None:
                    raise ValueError(
                        f"ONNX {label} {value.name!r} has no declared rank"
                    )
                shape = tuple(None if axis == "" else axis for axis in value.shape)
                specs[value.name] = TensorSpec(_DTYPES[value.type], shape)
            return specs

        stored = TensorSignature(
            inputs=inspect_values(self._session.get_inputs(), "inputs"),
            outputs=inspect_values(self._session.get_outputs(), "outputs"),
        )
        if signature is not None:
            for label, declared, actual in (
                ("inputs", signature.inputs, stored.inputs),
                ("outputs", signature.outputs, stored.outputs),
            ):
                _validate_artifact_specs(
                    declared,
                    {
                        name: (value.dtype, value.shape)
                        for name, value in actual.items()
                    },
                    label=label,
                    symbols=symbols,
                )
        self._ort = ort
        self.signature = signature or stored
        self._device = device
        self._stream = stream
        self.batch_size_range = None

    def __call__(
        self, inputs: Mapping[str, torch.Tensor], symbols: dict[str, int]
    ) -> dict[str, torch.Tensor]:
        contiguous = {
            name: tensor.detach().contiguous() for name, tensor in inputs.items()
        }
        binding = self._session.io_binding()
        device_type = self._device.type
        device_index = self._device.index or 0
        ort_inputs: list[object] = []
        for name, tensor in contiguous.items():
            # ORT's pointer-binding API rejects null pointers, including Torch
            # empty tensors; bind an ORT-allocated zero-sized OrtValue instead.
            if tensor.numel() == 0:
                ort_value = self._ort.OrtValue.ortvalue_from_shape_and_type(
                    list(tensor.shape),
                    _NUMPY_DTYPES[tensor.dtype],
                    device_type,
                    device_index,
                )
                ort_inputs.append(ort_value)
                binding.bind_ortvalue_input(name, ort_value)
                continue
            if self._stream is not None:
                tensor.record_stream(self._stream)
            binding.bind_input(
                name,
                device_type,
                device_index,
                _NUMPY_DTYPES[tensor.dtype],
                tuple(tensor.shape),
                tensor.data_ptr(),
            )
        outputs: dict[str, torch.Tensor] = {}
        unresolved = False
        for name, spec in self.signature.outputs.items():
            shape = tuple(
                symbols.get(axis) if isinstance(axis, str) else axis
                for axis in spec.shape
            )
            # ORT's pointer-binding API rejects null pointers, including Torch
            # empty tensors; let ORT allocate those empty outputs as well.
            if any(axis is None or axis == 0 for axis in shape):
                unresolved = True
                binding.bind_output(name, device_type, device_index)
            else:
                value = torch.empty(shape, dtype=spec.dtype, device=self._device)
                outputs[name] = value
                binding.bind_output(
                    name,
                    device_type,
                    device_index,
                    _NUMPY_DTYPES[spec.dtype],
                    shape,
                    value.data_ptr(),
                )
        if not unresolved:
            # Keep ORT's normal run-end cleanup. Disabling synchronization also
            # defers pinned CPU buffer reclamation until session destruction;
            # its CUDA callback can then destroy the allocator on the wrong
            # thread. IOBinding avoids host tensor copies, not synchronization.
            self._session.run_with_iobinding(binding)
            return outputs

        # Data-dependent output dimensions require ORT-owned allocation. Copy
        # them to owned Torch storage before releasing the OrtValues; this slow
        # path additionally copies the dynamically allocated outputs.
        self._session.run_with_iobinding(binding)
        ort_values = binding.get_outputs()
        for (name, spec), value in zip(
            self.signature.outputs.items(), ort_values, strict=True
        ):
            if name not in outputs:
                if device_type == "cpu":
                    outputs[name] = torch.from_numpy(value.numpy().copy())
                elif hasattr(value, "__dlpack__"):
                    tensor = torch.from_dlpack(value)
                    outputs[name] = (
                        tensor.to(torch.bool)
                        if spec.dtype is torch.bool and tensor.dtype is torch.uint8
                        else tensor.clone()
                    )
                else:
                    raise RuntimeError(
                        "Data-dependent CUDA outputs require ONNX Runtime DLPack support"
                    )
        if self._stream is not None:
            self._stream.synchronize()
        return outputs

    def close(self) -> None:
        self._session = None
