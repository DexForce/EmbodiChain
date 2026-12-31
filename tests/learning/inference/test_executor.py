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

"""Named graph, gradient, storage ownership and CUDA stream contracts."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from embodichain.learning.inference import (
    TensorGraphExecutor,
    TensorSignature,
    TensorSpec,
)

pytestmark = pytest.mark.no_sim


class _MixedGraph(torch.nn.Module):
    def forward(self, x, y, *, valid, indices):
        return {
            "result": torch.where(valid, 2 * x + y + indices[:, None], y - x),
            "inverted": ~valid,
            "shifted": indices + 3,
            "identity": x,
        }


def _signature() -> TensorSignature:
    vector = TensorSpec(torch.float32, ("batch", 3))
    mask = TensorSpec(torch.bool, ("batch", 3))
    index = TensorSpec(torch.int64, ("batch",))
    # Deliberately different from both graph and supplied-tensor order.
    return TensorSignature(
        inputs={"indices": index, "valid": mask, "y": vector, "x": vector},
        outputs={
            "identity": vector,
            "shifted": index,
            "result": vector,
            "inverted": mask,
        },
    )


def _inputs(batch: int = 4, device: str = "cpu") -> dict[str, torch.Tensor]:
    # All inputs include noncontiguous views to exercise binding preparation.
    values = torch.arange(batch * 6, dtype=torch.float32, device=device).reshape(
        batch, 6
    )
    return {
        "x": values[:, ::2],
        "y": (values + 7)[:, ::2],
        "valid": (values.to(torch.int64) % 4 == 0)[:, ::2],
        "indices": torch.arange(batch * 2, dtype=torch.int64, device=device)[::2],
    }


def _export_pt2(path: Path) -> None:
    values = {name: tensor.contiguous() for name, tensor in _inputs(3).items()}
    batch = torch.export.Dim("batch", min=1, max=16)
    # Export keyword order also differs from the original forward signature.
    program = torch.export.export(
        _MixedGraph(),
        (values["x"],),
        {name: values[name] for name in ("indices", "valid", "y")},
        dynamic_shapes={name: {0: batch} for name in ("x", "y", "valid", "indices")},
    )
    torch.export.save(program, path)


def _export_onnx(path: Path) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    helper = onnx.helper
    dtype = {
        torch.float32: onnx.TensorProto.FLOAT,
        torch.bool: onnx.TensorProto.BOOL,
        torch.int64: onnx.TensorProto.INT64,
    }
    signature = _signature()
    initializers = [
        helper.make_tensor("two", onnx.TensorProto.FLOAT, [], [2]),
        helper.make_tensor("three", onnx.TensorProto.INT64, [], [3]),
        helper.make_tensor("axes", onnx.TensorProto.INT64, [1], [1]),
    ]
    graph = helper.make_graph(
        [
            helper.make_node("Mul", ["x", "two"], ["twice"]),
            helper.make_node("Add", ["twice", "y"], ["sum"]),
            helper.make_node(
                "Cast", ["indices"], ["float_indices"], to=onnx.TensorProto.FLOAT
            ),
            helper.make_node("Unsqueeze", ["float_indices", "axes"], ["column"]),
            helper.make_node("Add", ["sum", "column"], ["positive"]),
            helper.make_node("Sub", ["y", "x"], ["negative"]),
            helper.make_node("Where", ["valid", "positive", "negative"], ["result"]),
            helper.make_node("Not", ["valid"], ["inverted"]),
            helper.make_node("Add", ["indices", "three"], ["shifted"]),
            helper.make_node("Identity", ["x"], ["identity"]),
        ],
        "mixed_named_tensors",
        [
            helper.make_tensor_value_info(
                name,
                dtype[signature.inputs[name].dtype],
                list(signature.inputs[name].shape),
            )
            for name in ("x", "y", "valid", "indices")
        ],
        [
            helper.make_tensor_value_info(
                name,
                dtype[signature.outputs[name].dtype],
                list(signature.outputs[name].shape),
            )
            for name in ("result", "inverted", "shifted", "identity")
        ],
        initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
    )
    onnx.checker.check_model(model)
    onnx.save(model, path)


@pytest.fixture(params=["onnx", "pt2"], scope="module")
def artifact(request, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("tensor_graphs") / f"mixed.{request.param}"
    (_export_onnx if request.param == "onnx" else _export_pt2)(path)
    return path


def test_named_mixed_inputs_outputs_and_stable_storage(artifact):
    with TensorGraphExecutor(artifact, _signature()) as execute:
        assert execute.capabilities.outputs_are_owned
        assert execute.capabilities.fixed_batch_size is None
        assert execute.capabilities.device == torch.device("cpu")
        for batch in ((0, 1, 4) if artifact.suffix == ".onnx" else (1, 4)):
            values = _inputs(batch)
            output = execute(values)
            assert tuple(output) == tuple(_signature().outputs)
            expected = _MixedGraph()(**values)
            for name, value in output.items():
                torch.testing.assert_close(value, expected[name])
            snapshot = {name: value.clone() for name, value in output.items()}
            values["x"].add_(100)
            execute(values)
            for name, value in output.items():
                torch.testing.assert_close(value, snapshot[name])
    with pytest.raises(RuntimeError, match="closed"):
        execute(_inputs())


def test_numpy_calls_preserve_the_named_tensor_contract(artifact: Path) -> None:
    """CPU adapters may supply slices and read-only arrays without implicit casts."""
    options = {}
    if artifact.suffix == ".pt2":
        with pytest.raises(TypeError, match="TensorSignature"):
            TensorGraphExecutor(artifact)
        options["signature"] = _signature()
    values = _inputs()
    expected = {k: v.clone() for k, v in _MixedGraph()(**values).items()}
    arrays = {name: value.numpy()[::-1] for name, value in values.items()}
    arrays["valid"].setflags(write=False)
    with TensorGraphExecutor(artifact, **options) as execute:
        assert execute.signature == _signature()
        result = execute.run_numpy(arrays)
        with pytest.raises(ValueError, match="requires"):
            execute.run_numpy({**arrays, "x": arrays["x"].astype(np.float64)})
        with pytest.raises(ValueError, match="shared dimension"):
            execute.run_numpy({**arrays, "indices": arrays["indices"][:1]})
        arrays["x"].fill(99)
        execute.run_numpy(arrays)
    for name, value in result.items():
        np.testing.assert_array_equal(value, expected[name].numpy()[::-1])


@pytest.mark.parametrize("fault", ["name", "dtype", "rank", "shared_batch"])
def test_input_contract_rejected_before_execution(artifact, fault):
    values = _inputs()
    if fault == "name":
        values["typo"] = values.pop("x")
    elif fault == "dtype":
        values["indices"] = values["indices"].to(torch.int32)
    elif fault == "rank":
        values["x"] = values["x"].flatten()
    else:
        values["x"] = values["x"][:2]
    with TensorGraphExecutor(artifact, _signature()) as execute:
        with pytest.raises(ValueError):
            execute(values)


@pytest.mark.parametrize("fault", ["name", "dtype", "fixed_axis"])
def test_artifact_signature_mismatch_rejected(artifact, fault):
    inputs = dict(_signature().inputs)
    if fault == "name":
        inputs["typo"] = inputs.pop("x")
    elif fault == "dtype":
        inputs["x"] = TensorSpec(torch.float64, ("batch", 3))
    else:
        inputs["x"] = TensorSpec(torch.float32, ("batch", 7))
    with pytest.raises(ValueError):
        TensorGraphExecutor(artifact, TensorSignature(inputs, _signature().outputs))


def test_pt2_gradient_uses_artifact_names_and_retains_prior_graph(artifact):
    if artifact.suffix != ".pt2":
        pytest.skip("PT2 gradient contract")
    values = _inputs()
    values["x"].requires_grad_()
    values["y"].requires_grad_()
    with TensorGraphExecutor(artifact, _signature()) as execute:
        assert execute.capabilities.supports_autograd
        assert execute.capabilities.batch_size_range == (1, 16)
        first = execute(values)
        execute(_inputs(2))
        first["result"].sum().backward()
    # d result/dx is 2 on valid entries and -1 elsewhere; dy is always 1.
    torch.testing.assert_close(
        values["x"].grad, torch.where(values["valid"], 2.0, -1.0)
    )
    torch.testing.assert_close(values["y"].grad, torch.ones_like(values["y"]))


def test_onnx_rejects_autograd_unless_explicitly_disabled(artifact):
    if artifact.suffix != ".onnx":
        pytest.skip("ONNX gradient contract")
    values = _inputs()
    values["x"].requires_grad_()
    with TensorGraphExecutor(artifact, _signature()) as execute:
        assert not execute.capabilities.supports_autograd
        with pytest.raises(ValueError, match="autograd"):
            execute(values)
        with torch.no_grad():
            assert not execute(values)["result"].requires_grad


def test_pt2_load_and_execute_does_not_import_optional_backends(artifact):
    if artifact.suffix != ".pt2":
        pytest.skip("PT2 import boundary")
    script = """
import sys
for name in ('onnx', 'onnxruntime', 'warp', 'newton', 'embodichain.lab'):
    sys.modules[name] = None
import embodichain.learning as learning
assert 'torch' not in sys.modules
inference = learning.inference
import torch
TensorGraphExecutor = inference.TensorGraphExecutor
TensorSignature = inference.TensorSignature
TensorSpec = inference.TensorSpec
v = TensorSpec(torch.float32, ('batch', 3))
b = TensorSpec(torch.bool, ('batch', 3))
i = TensorSpec(torch.int64, ('batch',))
signature = TensorSignature({'x': v, 'y': v, 'valid': b, 'indices': i}, {'result': v, 'inverted': b, 'shifted': i, 'identity': v})
with TensorGraphExecutor(sys.argv[1], signature) as execute:
    out = execute({'x': torch.ones(2, 3), 'y': torch.ones(2, 3), 'valid': torch.ones(2, 3, dtype=torch.bool), 'indices': torch.zeros(2, dtype=torch.int64)})
torch.testing.assert_close(out['result'], torch.full((2, 3), 3.0))
"""
    subprocess.run(
        [sys.executable, "-c", script, str(artifact)], check=True, timeout=30
    )


@pytest.mark.parametrize("output_kind", ["tensor", "tuple"])
def test_pt2_flat_unnamed_outputs_follow_signature_order(tmp_path, output_kind):
    class Flat(torch.nn.Module):
        def forward(self, x):
            return x.square() if output_kind == "tensor" else (x.square(), x + 1)

    path = tmp_path / "flat.pt2"
    torch.export.save(torch.export.export(Flat(), (torch.ones(2, 3),)), path)
    spec = TensorSpec(torch.float32, (2, 3))
    outputs = {"squared": spec}
    if output_kind == "tuple":
        outputs["incremented"] = spec
    with TensorGraphExecutor(path, TensorSignature({"x": spec}, outputs)) as execute:
        assert execute.capabilities.fixed_batch_size == 2
        assert execute.capabilities.batch_size_range == (2, 2)
        value = torch.full((2, 3), 4.0)
        result = execute({"x": value})
    torch.testing.assert_close(result["squared"], torch.full((2, 3), 16.0))
    if output_kind == "tuple":
        torch.testing.assert_close(result["incremented"], torch.full((2, 3), 5.0))


def test_pt2_rejects_input_mutation_even_in_unfunctionalized_artifact(tmp_path):
    class Mutating(torch.nn.Module):
        def forward(self, x):
            return x.add_(1)

    path = tmp_path / "mutation.pt2"
    torch.export.save(torch.export.export(Mutating(), (torch.ones(2),)), path)
    spec = TensorSpec(torch.float32, (2,))
    with pytest.raises(ValueError, match="mutation"):
        TensorGraphExecutor(path, TensorSignature({"x": spec}, {"result": spec}))


def test_pt2_rejects_inconsistent_input_output_dynamic_axes(tmp_path):
    class Concatenate(torch.nn.Module):
        def forward(self, x):
            return torch.cat((x, x), dim=0)

    path = tmp_path / "concat.pt2"
    program = torch.export.export(
        Concatenate(),
        (torch.ones(3, 2),),
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=8)}},
    )
    torch.export.save(program, path)
    spec = TensorSpec(torch.float32, ("batch", 2))
    with pytest.raises(ValueError, match="shared dimension"):
        TensorGraphExecutor(path, TensorSignature({"x": spec}, {"result": spec}))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_onnx_data_dependent_output_owns_storage(tmp_path, device):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    if device == "cuda" and (
        not torch.cuda.is_available()
        or "CUDAExecutionProvider" not in ort.get_available_providers()
    ):
        pytest.skip("ONNX Runtime CUDA provider unavailable")
    helper = onnx.helper
    path = tmp_path / "nonzero.onnx"
    graph = helper.make_graph(
        [helper.make_node("NonZero", ["mask"], ["coordinates"])],
        "nonzero",
        [helper.make_tensor_value_info("mask", onnx.TensorProto.BOOL, ["batch", 3])],
        [
            helper.make_tensor_value_info(
                "coordinates", onnx.TensorProto.INT64, [2, "count"]
            )
        ],
    )
    onnx.save(
        helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
        ),
        path,
    )
    signature = TensorSignature(
        {"mask": TensorSpec(torch.bool, ("batch", 3))},
        {"coordinates": TensorSpec(torch.int64, (2, "count"))},
    )
    mask = torch.tensor([[True, False, True], [False, True, False]], device=device)
    with TensorGraphExecutor(path, signature, device=device) as execute:
        first = execute({"mask": mask})["coordinates"]
        second = execute({"mask": torch.zeros_like(mask)})["coordinates"]
    torch.testing.assert_close(
        first, torch.tensor([[0, 0, 1], [0, 2, 1]], device=device)
    )
    assert second.shape == (2, 0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "stream_kind", ["implicit_default", "explicit_default", "custom"]
)
def test_cuda_bound_stream_and_output_lifetime(artifact, monkeypatch, stream_kind):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if artifact.suffix == ".onnx":
        ort = pytest.importorskip("onnxruntime")
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            pytest.skip("ONNX Runtime CUDA provider unavailable")

        # Exercise actual IOBinding and reject a fallback through host arrays.
        def forbidden(*args, **kwargs):
            raise AssertionError("CUDA graph execution must use IOBinding")

        monkeypatch.setattr(ort.InferenceSession, "run", forbidden)
    execution = {
        "implicit_default": None,
        "explicit_default": torch.cuda.default_stream(),
        "custom": torch.cuda.Stream(),
    }[stream_kind]
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    expected = _MixedGraph()(**_inputs())
    with (
        torch.cuda.stream(torch.cuda.default_stream()),
        TensorGraphExecutor(
            artifact, _signature(), device="cuda", stream=execution
        ) as execute,
    ):
        if artifact.suffix == ".onnx":
            # A null pointer is accepted by ORT as "no user stream", making
            # asynchronous output readiness unverifiable by Torch stream waits.
            # Verify the real backend setting, not only our requested option.
            options = execute._graph._session.get_provider_options()[
                "CUDAExecutionProvider"
            ]
            assert options["has_user_compute_stream"] == "1"
            assert int(options["user_compute_stream"]) != 0
        with torch.cuda.stream(producer):
            torch.cuda._sleep(2_000_000)
            values = _inputs(device="cuda")
            output = execute(values)
            # A different stream can consume results after its own producer wait.
            consumer.wait_stream(producer)
        with torch.cuda.stream(consumer):
            copied = {name: value.clone() for name, value in output.items()}
            for value in output.values():
                value.record_stream(consumer)
            execute(_inputs(2, device="cuda"))
        del values, output
        consumer.synchronize()
        for name, value in copied.items():
            torch.testing.assert_close(value.cpu(), expected[name])
        # Vary data and batch sizes while old outputs and temporary input storage
        # are recycled. Each queued copy must observe this call's completed data.
        if artifact.suffix == ".onnx":
            empty_actual = execute(_inputs(0, device="cuda"))
            empty_expected = _MixedGraph()(**_inputs(0, device="cuda"))
            for name in empty_actual:
                assert empty_actual[name].dtype == empty_expected[name].dtype
                torch.testing.assert_close(empty_actual[name], empty_expected[name])
        for index in range(12):
            values = _inputs(1 + index % 3, device="cuda")
            values["x"].add_(index)
            actual = execute(values)
            expected = _MixedGraph()(**values)
            for name in actual:
                torch.testing.assert_close(actual[name], expected[name])


@pytest.mark.gpu
def test_onnx_cuda_internal_staging_buffers_close_cleanly(tmp_path):
    """Unequal Concat inputs require ORT's internal pinned staging buffers.

    Run in a child because a backend allocator destructor failure aborts the
    process, rather than raising a catchable Python exception.
    """
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    if (
        not torch.cuda.is_available()
        or "CUDAExecutionProvider" not in ort.get_available_providers()
    ):
        pytest.skip("ONNX Runtime CUDA provider unavailable")
    helper = onnx.helper
    path = tmp_path / "staging.onnx"
    graph = helper.make_graph(
        [helper.make_node("Concat", ["x", "y"], ["joined"], axis=1)],
        "unequal_concat",
        [
            helper.make_tensor_value_info(
                name, onnx.TensorProto.FLOAT, ["batch", width]
            )
            for name, width in (("x", 3), ("y", 2))
        ],
        [helper.make_tensor_value_info("joined", onnx.TensorProto.FLOAT, ["batch", 5])],
    )
    onnx.save(
        helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
        ),
        path,
    )
    script = """
import sys
import torch
from embodichain.learning.inference import TensorGraphExecutor, TensorSignature, TensorSpec
signature = TensorSignature(
    {name: TensorSpec(torch.float32, ('batch', width)) for name, width in (('x', 3), ('y', 2))},
    {'joined': TensorSpec(torch.float32, ('batch', 5))},
)
for session_index in range(2):
    retained = []
    with TensorGraphExecutor(sys.argv[1], signature, device='cuda') as execute:
        for index in range(24):
            batch = index % 3 + 1
            output = execute({'x': torch.full((batch, 3), float(index), device='cuda'), 'y': torch.full((batch, 2), -float(index), device='cuda')})['joined']
            retained.append((output, index, batch))
    for output, index, batch in retained:
        expected = torch.tensor([index, index, index, -index, -index], dtype=torch.float32).expand(batch, -1)
        torch.testing.assert_close(output.cpu(), expected)
"""
    subprocess.run([sys.executable, "-c", script, str(path)], check=True, timeout=60)


def test_pt2_symbolic_stride_export_and_parameter_grad_isolation(
    tmp_path: Path,
) -> None:
    """Symbolic-stride PT2 artifacts load on PyTorch 2.7 and freeze internal parameters."""
    import hashlib

    # 1. Non-contiguous export (symbolic input strides) loads without run_decompositions crash.
    stride_path = tmp_path / "symbolic_stride.pt2"
    noncontig = _inputs(3)
    batch = torch.export.Dim("batch", min=2, max=8)
    program = torch.export.export(
        _MixedGraph(),
        (noncontig["x"],),
        {name: noncontig[name] for name in ("indices", "valid", "y")},
        dynamic_shapes={name: {0: batch} for name in ("x", "y", "valid", "indices")},
    )
    torch.export.save(program, stride_path)
    digest = hashlib.sha256(stride_path.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="SHA256"):
        TensorGraphExecutor(stride_path, _signature(), expected_sha256="0" * 64)

    with TensorGraphExecutor(
        stride_path, _signature(), expected_sha256=digest
    ) as execute:
        assert execute.capabilities.batch_size_range == (2, 8)
        sample = _inputs(4)
        out = execute(sample)
        torch.testing.assert_close(out["result"], _MixedGraph()(**sample)["result"])

    # Out-of-range fixed-axis signature must fail at construction.
    out_of_range_sig = TensorSignature(
        inputs={
            "indices": TensorSpec(torch.int64, (1,)),
            "valid": TensorSpec(torch.bool, (1, 3)),
            "y": TensorSpec(torch.float32, (1, 3)),
            "x": TensorSpec(torch.float32, (1, 3)),
        },
        outputs={
            "identity": TensorSpec(torch.float32, (1, 3)),
            "shifted": TensorSpec(torch.int64, (1,)),
            "result": TensorSpec(torch.float32, (1, 3)),
            "inverted": TensorSpec(torch.bool, (1, 3)),
        },
    )
    with pytest.raises(ValueError, match="violates artifact range"):
        TensorGraphExecutor(stride_path, out_of_range_sig)

    # 2. Parameterized nn.Linear PT2 freezes weights: no grad leak on inference or input backward.
    class _LinearModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(3, 2)

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            return {"y": self.linear(x)}

    linear_mod = _LinearModule().eval()
    lin_path = tmp_path / "linear.pt2"
    lin_prog = torch.export.export(
        linear_mod,
        (torch.randn(3, 3),),
        dynamic_shapes={"x": {0: torch.export.Dim("batch", min=1, max=8)}},
    )
    torch.export.save(lin_prog, lin_path)
    lin_sig = TensorSignature(
        inputs={"x": TensorSpec(torch.float32, ("batch", 3))},
        outputs={"y": TensorSpec(torch.float32, ("batch", 2))},
    )
    with TensorGraphExecutor(lin_path, lin_sig) as execute:
        x_infer = torch.ones(2, 3, requires_grad=False)
        y_infer = execute({"x": x_infer})["y"]
        assert y_infer.requires_grad is False

        x_grad = torch.ones(2, 3, requires_grad=True)
        y_grad = execute({"x": x_grad})["y"]
        assert y_grad.requires_grad is True
        y_grad.sum().backward()
        assert x_grad.grad is not None
        assert all(p.grad is None for p in execute._graph._module.parameters())


def test_onnx_empty_batch_avoids_null_input_pointer_binding(artifact, monkeypatch):
    """Empty ONNX inputs bind via OrtValue rather than passing null data_ptr() to bind_input."""
    if artifact.suffix != ".onnx":
        pytest.skip("ONNX IOBinding contract")
    ort = pytest.importorskip("onnxruntime")
    orig_bind_input = ort.IOBinding.bind_input

    def reject_null_ptr(
        self, name, device_type, device_id, element_type, shape, buffer_ptr
    ):
        if buffer_ptr == 0:
            raise RuntimeError("bind_input received a null data_ptr")
        return orig_bind_input(
            self, name, device_type, device_id, element_type, shape, buffer_ptr
        )

    monkeypatch.setattr(ort.IOBinding, "bind_input", reject_null_ptr)
    with TensorGraphExecutor(artifact, _signature()) as execute:
        output = execute(_inputs(0))
        expected = _MixedGraph()(**_inputs(0))
        for name, value in output.items():
            assert value.dtype == expected[name].dtype
            torch.testing.assert_close(value, expected[name])
