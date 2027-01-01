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

"""Unit and GPU tests for :mod:`embodichain.utils.cuda_graph`."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from embodichain.utils.cuda_graph import (
    CUDAGraphCallable,
    GraphSafeIndexMode,
    WarpGraphRunner,
    _LocalCaptureCoordinator,
    acquire_capture_lock,
    capture_error_mode_guard,
    capture_stream_context,
    clone_tensor_tree,
    collect_cuda_generators,
    constant_tensor_cache_guard,
    coordinated_cuda_graph,
    copy_tensor_tree_,
    iter_tensor_tree,
    resolve_capture_stream,
    warp_scratch_reuse_guard,
)


def test_capture_error_mode_guard_sets_restores_and_validates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    sentinel = object()

    def _fake_graph(*args: object, **kwargs: object) -> object:
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(torch.cuda, "graph", _fake_graph)

    with capture_error_mode_guard("thread_local"):
        assert torch.cuda.graph("g", capture_error_mode="global") is sentinel
        # Nested re-entry should not deadlock and must restore inner mode.
        with capture_error_mode_guard("relaxed"):
            assert torch.cuda.graph("g2") is sentinel
        assert torch.cuda.graph("g3") is sentinel

    assert torch.cuda.graph is _fake_graph
    assert calls == [
        (("g",), {"capture_error_mode": "thread_local"}),
        (("g2",), {"capture_error_mode": "relaxed"}),
        (("g3",), {"capture_error_mode": "thread_local"}),
    ]

    with pytest.raises(ValueError, match="capture_error_mode"):
        with capture_error_mode_guard("invalid_mode"):
            pass
    assert torch.cuda.graph is _fake_graph


def test_acquire_capture_lock_coordinates_timeouts_and_releases_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = Mock()
    coordinator.acquire_for_capture.return_value = True
    monkeypatch.setattr(
        "embodichain.utils.cuda_graph.get_capture_coordinator",
        lambda: coordinator,
    )

    with pytest.raises(RuntimeError, match="boom"):
        with acquire_capture_lock("cuda:0", timeout=1.5):
            coordinator.acquire_for_capture.assert_called_once()
            coordinator.release_for_capture.assert_not_called()
            raise RuntimeError("boom")
    coordinator.release_for_capture.assert_called_once()

    coordinator.reset_mock()
    coordinator.acquire_for_capture.return_value = False
    with pytest.raises(RuntimeError, match="Timed out"):
        with acquire_capture_lock("cuda:0", timeout=0.01):
            pass
    coordinator.release_for_capture.assert_not_called()

    # Fallback local coordinator serializes concurrent threads per device.
    local = _LocalCaptureCoordinator()
    owner_a = object()
    owner_b = object()
    assert local.acquire_for_capture("cuda:0", owner_a, timeout=0.1) is True
    acquired_in_thread: list[bool] = []

    def _contend() -> None:
        acquired_in_thread.append(
            local.acquire_for_capture("cuda:0", owner_b, timeout=0.02)
        )

    t = threading.Thread(target=_contend)
    t.start()
    t.join()
    assert acquired_in_thread == [False]
    local.release_for_capture("cuda:0", owner_a)
    assert local.acquire_for_capture("cuda:0", owner_b, timeout=0.1) is True
    local.release_for_capture("cuda:0", owner_b)


def test_tensor_tree_clone_iter_and_copy_with_nested_containers_and_tensordict() -> (
    None
):
    from tensordict import TensorDict

    td = TensorDict(
        {
            "obs": torch.tensor([[1.0, 2.0]]),
            "nested": TensorDict(
                {"a": torch.tensor([3.0]), "rng": torch.tensor([99.0])},
                batch_size=[1],
            ),
        },
        batch_size=[1],
    )
    tree = {
        "td": td,
        "seq": [torch.tensor([4.0]), (torch.tensor([5.0, 6.0]), "label")],
        "rng": object(),
    }

    cloned, leaves = clone_tensor_tree(tree)
    assert cloned["rng"] is None
    assert "rng" not in cloned["td"]["nested"].keys()
    assert len(leaves) == 4
    # TensorDict keys are traversed in sorted order ("nested" before "obs").
    assert [t.shape for t in leaves] == [(1,), (1, 2), (1,), (2,)]
    assert [t.shape for t in iter_tensor_tree(tree)] == [(1,), (1, 2), (1,), (2,)]

    # Update source and copy in-place into cloned leaves.
    src_td = TensorDict(
        {
            "obs": torch.tensor([[10.0, 20.0]]),
            "nested": TensorDict(
                {"a": torch.tensor([30.0]), "rng": torch.tensor([0.0])},
                batch_size=[1],
            ),
        },
        batch_size=[1],
    )
    src_tree = {
        "td": src_td,
        "seq": [torch.tensor([40.0]), (torch.tensor([50.0, 60.0]), "label")],
        "rng": object(),
    }
    copy_tensor_tree_(leaves, src_tree)
    assert torch.equal(cloned["td"]["obs"], torch.tensor([[10.0, 20.0]]))
    assert torch.equal(cloned["td"]["nested"]["a"], torch.tensor([30.0]))
    assert torch.equal(cloned["seq"][0], torch.tensor([40.0]))
    assert torch.equal(cloned["seq"][1][0], torch.tensor([50.0, 60.0]))

    with pytest.raises(ValueError, match="leaf count mismatch"):
        copy_tensor_tree_(leaves, {"only_one": torch.tensor([1.0])})
    with pytest.raises(ValueError, match="mismatch"):
        copy_tensor_tree_(
            leaves,
            [
                torch.zeros(2, 2),
                torch.zeros(1),
                torch.zeros(1),
                torch.zeros(2),
            ],
        )


def test_cuda_graph_callable_validation_and_cpu_guards() -> None:
    with pytest.raises(TypeError, match="callable"):
        CUDAGraphCallable("not_callable")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="warmup_steps"):
        CUDAGraphCallable(lambda x: x, warmup_steps=0)
    with pytest.raises(ValueError, match="capture_error_mode"):
        CUDAGraphCallable(lambda x: x, capture_error_mode="bogus")
    with pytest.raises(ValueError, match="CUDA device"):
        CUDAGraphCallable(lambda x: x, device="cpu")
    with pytest.raises(ValueError, match="CUDA device"):
        resolve_capture_stream(None, "cpu")
    assert collect_cuda_generators(None, "cpu") == []

    wrapped = CUDAGraphCallable(lambda x: x + 1)
    with pytest.raises(ValueError, match="infer a CUDA device"):
        wrapped(torch.zeros(2))

    # WarpGraphRunner runs eagerly on CPU without requiring CUDA or Warp.
    cpu_calls: list[str] = []
    cpu_runner = WarpGraphRunner(
        lambda: cpu_calls.append("run"),
        device="cpu",
        enabled=True,
    )
    res = cpu_runner.run(
        prepare=lambda: cpu_calls.append("prep"),
        post=lambda: "done",
    )
    assert res == "done"
    assert cpu_calls == ["prep", "run"]
    assert not cpu_runner.is_captured


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
def test_coordinated_cuda_graph_shared_pool_and_warp_runner_gpu() -> None:
    import warp as wp

    wp.init()
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)

    # 1. Two-segment coordinated_cuda_graph sharing graph1.pool().
    x_buf = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    mid_buf = torch.empty_like(x_buf)
    y_buf = torch.empty_like(x_buf)

    # Warmup allocations on capture stream.
    with torch.cuda.stream(stream):
        mid_buf.copy_(x_buf * 2.0)
        y_buf.copy_(mid_buf + 5.0)
    stream.synchronize()

    g1 = torch.cuda.CUDAGraph()
    with coordinated_cuda_graph(g1, stream=stream, device=device):
        mid_buf.copy_(x_buf * 2.0)

    g2 = torch.cuda.CUDAGraph()
    with coordinated_cuda_graph(g2, stream=stream, device=device, pool=g1.pool()):
        y_buf.copy_(mid_buf + 5.0)

    with torch.cuda.stream(stream):
        x_buf.copy_(torch.tensor([10.0, 20.0, 30.0, 40.0], device=device))
        g1.replay()
        mid_buf.add_(1.0)  # non-graph intervening op between segment 1 and 2
        g2.replay()
    stream.synchronize()
    assert torch.allclose(y_buf, torch.tensor([26.0, 46.0, 66.0, 86.0], device=device))

    # 2. WarpGraphRunner with mixed PyTorch/Warp stream sync, capture, replay & reset.
    src_torch = torch.empty(4, dtype=torch.float32, device=device)
    dst_torch = torch.empty(4, dtype=torch.float32, device=device)
    src_wp = wp.from_torch(src_torch)
    dst_wp = wp.from_torch(dst_torch)
    body_calls = 0

    @wp.kernel
    def _scale_add_kernel(src: wp.array(dtype=float), dst: wp.array(dtype=float)):
        tid = wp.tid()
        dst[tid] = src[tid] * 3.0 + 1.0

    def _launch_wp() -> None:
        nonlocal body_calls
        body_calls += 1
        wp.launch(
            _scale_add_kernel,
            dim=4,
            inputs=[src_wp, dst_wp],
            device=str(device),
        )

    runner = WarpGraphRunner(
        _launch_wp,
        device=device,
        enabled=True,
        sync_torch_stream=True,
        launch_on_capture=False,
    )
    inp1 = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    runner.run(prepare=lambda: src_torch.copy_(inp1))
    assert runner.is_captured
    assert body_calls == 2  # 1 warmup + 1 capture recording
    assert torch.allclose(dst_torch, inp1 * 3.0 + 1.0)

    inp2 = torch.tensor([5.0, 6.0, 7.0, 8.0], device=device)
    runner.run(prepare=lambda: src_torch.copy_(inp2))
    assert body_calls == 2  # pure Warp capture_launch replay
    assert torch.allclose(dst_torch, inp2 * 3.0 + 1.0)

    runner.reset()
    assert not runner.is_captured


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
def test_cuda_graph_callable_warmup_capture_replay_guards_and_reset_gpu() -> None:
    device = torch.device("cuda:0")
    exec_counter = 0

    def _step(
        payload: dict[str, torch.Tensor], scale: float
    ) -> dict[str, torch.Tensor]:
        nonlocal exec_counter
        exec_counter += 1
        x = payload["x"]
        # Exercises constant_tensor_cache_guard (H2D-free constant creation)
        # and GraphSafeIndexMode (0-D CUDA integer indexing).
        bias = torch.tensor([1.0, -2.0, 0.5, 3.0], device=x.device)
        buf = torch.zeros_like(x)
        row_idx = torch.zeros((), dtype=torch.int64, device=x.device)
        buf[row_idx] = x[0] * scale + bias
        return {"y": x * scale + bias + buf}

    wrapped = CUDAGraphCallable(
        _step,
        device=device,
        warmup_steps=2,
        clone_outputs=True,
    )

    inputs = [{"x": torch.randn(4, 4, device=device) + float(i)} for i in range(5)]
    # Warmup calls (1, 2): eager execution.
    for i in range(2):
        out = wrapped(inputs[i], 2.0)
        assert not wrapped.is_captured
        expected = _step(inputs[i], 2.0)
        assert torch.allclose(out["y"], expected["y"], atol=1e-6)
    assert exec_counter == 4  # 2 wrapped warmups + 2 reference calls

    # Call 3: captures once and replays once (Python body runs once for capture).
    out_cap = wrapped(inputs[2], 2.0)
    assert wrapped.is_captured
    assert wrapped.call_count == 3
    assert torch.allclose(out_cap["y"], _step(inputs[2], 2.0)["y"], atol=1e-6)

    # Calls 4 & 5: pure CUDA Graph replay (Python body does NOT run again).
    python_calls_before_replay = exec_counter
    out_r1 = wrapped(inputs[3], 2.0)
    out_r2 = wrapped(inputs[4], 2.0)
    assert exec_counter == python_calls_before_replay
    assert torch.allclose(out_r1["y"], _step(inputs[3], 2.0)["y"], atol=1e-6)
    assert torch.allclose(out_r2["y"], _step(inputs[4], 2.0)["y"], atol=1e-6)
    # clone_outputs=True guarantees earlier returned tensor was not clobbered.
    assert not torch.equal(out_r1["y"], out_r2["y"])

    # Shape or scalar argument change must fail fast until reset().
    with pytest.raises(ValueError, match="changed after capture"):
        wrapped({"x": torch.randn(2, 4, device=device)}, 2.0)
    with pytest.raises(ValueError, match="changed after capture"):
        wrapped(inputs[0], 3.0)

    wrapped.reset()
    assert not wrapped.is_captured
    assert wrapped.call_count == 0
    out_new = wrapped({"x": torch.randn(2, 4, device=device)}, 3.0)
    assert out_new["y"].shape == (2, 4)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
def test_cuda_graph_callable_rng_progression_and_stream_resolution_gpu() -> None:
    device = torch.device("cuda:0")
    gen = torch.Generator(device=device).manual_seed(123)

    def _noisy(x: torch.Tensor) -> torch.Tensor:
        return x + torch.randn(x.shape, device=x.device, generator=gen)

    wrapped = CUDAGraphCallable(
        _noisy,
        device=device,
        warmup_steps=1,
        generators=(gen,),
        clone_outputs=True,
    )
    x = torch.zeros(8, device=device)
    _ = wrapped(x)  # warmup
    y1 = wrapped(x)  # capture + replay
    y2 = wrapped(x)  # replay 2
    assert wrapped.is_captured
    assert not torch.allclose(y1, y2)

    # Stream resolution respects direct, adjoint, and managed executor streams.
    s_direct = torch.cuda.Stream(device=device)
    s_adj = torch.cuda.Stream(device=device)
    s_exec = torch.cuda.Stream(device=device)

    resolved_d, wp_d = resolve_capture_stream(
        SimpleNamespace(capture_stream=s_direct), device
    )
    assert resolved_d is s_direct
    with capture_stream_context(resolved_d, wp_d):
        assert torch.cuda.current_stream(device) == s_direct

    resolved_a, _ = resolve_capture_stream(
        SimpleNamespace(adjoint=SimpleNamespace(capture_stream=s_adj)), device
    )
    assert resolved_a is s_adj

    resolved_e, _ = resolve_capture_stream(
        SimpleNamespace(
            _executor=SimpleNamespace(service=SimpleNamespace(capture_stream=s_exec))
        ),
        device,
    )
    assert resolved_e is s_exec

    # collect_cuda_generators finds managed component generators and attributes.
    managed_gen = torch.Generator(device=device).manual_seed(7)
    fake_env = SimpleNamespace(
        _managed=True,
        get_generator=lambda name: managed_gen if name == "differentiation" else None,
        extra_gen=gen,
    )
    collected = collect_cuda_generators(fake_env, device)
    assert managed_gen in collected
    assert gen in collected


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable.")
def test_warp_scratch_reuse_guard_reuses_buffers_across_capture_substeps_gpu() -> None:
    wp = pytest.importorskip("warp")
    wp.init()
    device = torch.device("cuda:0")
    stream = torch.cuda.Stream(device=device)
    wp_stream = wp.stream_from_torch(stream)

    orig_empty = wp.empty
    orig_zeros = wp.zeros
    orig_full = wp.full
    pool: dict[tuple, list] = {}

    def _substep_allocs() -> tuple[int, int, int, int]:
        a = wp.empty(16, dtype=wp.float32, device="cuda:0")
        b = wp.empty(16, dtype=wp.float32, device="cuda:0")
        z = wp.zeros(16, dtype=wp.int32, device="cuda:0")
        f = wp.full(16, 7, dtype=wp.int32, device="cuda:0")
        # Distinct lines must never alias; z/f values must be initialized.
        assert a.ptr != b.ptr
        return int(a.ptr), int(b.ptr), int(z.ptr), int(f.ptr)

    with warp_scratch_reuse_guard(pool, caller_substrings=("test_cuda_graph",)):
        # Warmup populates the per-site pool and reuses buffers on subsequent steps.
        p_w1 = _substep_allocs()
        p_w2 = _substep_allocs()
        assert p_w1 == p_w2

        # During capture, multiple ScopedCapture substeps reuse the exact same pointers.
        graph = torch.cuda.CUDAGraph()
        with coordinated_cuda_graph(
            graph,
            stream=stream,
            device=device,
            warp_stream=wp_stream,
            coordinate_capture=False,
        ):
            with wp.ScopedCapture(
                stream=wp_stream,
                force_module_load=False,
                external=True,
                capture_mode=wp.CaptureMode.THREAD_LOCAL,
            ):
                p_c1 = _substep_allocs()
            with wp.ScopedCapture(
                stream=wp_stream,
                force_module_load=False,
                external=True,
                capture_mode=wp.CaptureMode.THREAD_LOCAL,
            ):
                p_c2 = _substep_allocs()

        assert p_c1 == p_w1
        assert p_c2 == p_w1
        assert sum(len(v) for v in pool.values()) == 4

    # All Warp hooks are restored cleanly on context exit.
    assert wp.empty is orig_empty
    assert wp.zeros is orig_zeros
    assert wp.full is orig_full
