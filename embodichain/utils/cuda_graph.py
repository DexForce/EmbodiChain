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

"""Reusable CUDA Graph capture, coordination, and replay utilities.

Provides domain-agnostic CUDA Graph infrastructure shared across simulation,
motion planning, feasibility queries, and reinforcement learning:

* **Stream & concurrency coordination**: :func:`resolve_capture_stream`,
  :func:`capture_stream_context` (paired PyTorch + Warp stream scoping),
  :func:`get_capture_coordinator`, :func:`acquire_capture_lock`, and
  :func:`capture_error_mode_guard`.
* **Capture-safety & RNG utilities**: :func:`collect_cuda_generators`,
  :func:`constant_tensor_cache_guard`, and :class:`GraphSafeIndexMode`.
* **Static tensor-tree buffer helpers**: :func:`clone_tensor_tree`,
  :func:`iter_tensor_tree`, and :func:`copy_tensor_tree_`.
* **Generic stateless & Warp graph runners**: :class:`CUDAGraphCallable` for
  warmup, capture, static-buffer replay, and reset of PyTorch GPU callables;
  :func:`coordinated_cuda_graph` for custom or multi-segment shared-pool
  captures; and :class:`WarpGraphRunner` for Warp ``wp.ScopedCapture`` /
  ``wp.capture_launch`` workloads.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
import importlib
import sys
import threading
from typing import Any

import torch
from torch.overrides import TorchFunctionMode

from embodichain.utils import logger

__all__ = [
    "CUDAGraphCallable",
    "GraphSafeIndexMode",
    "WarpGraphRunner",
    "acquire_capture_lock",
    "capture_error_mode_guard",
    "capture_stream_context",
    "clone_tensor_tree",
    "collect_cuda_generators",
    "constant_tensor_cache_guard",
    "coordinated_cuda_graph",
    "copy_tensor_tree_",
    "get_capture_coordinator",
    "iter_tensor_tree",
    "resolve_capture_stream",
    "warp_scratch_reuse_guard",
]

_VALID_CAPTURE_ERROR_MODES: tuple[str, ...] = ("global", "thread_local", "relaxed")
_TORCH_CUDA_GRAPH_PATCH_LOCK = threading.RLock()
_CAPTURE_MODE_STACK: list[str] = []
_ORIGINAL_TORCH_CUDA_GRAPH: Any | None = None
_INT_INDEX_DTYPES: tuple[torch.dtype, ...] = (
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
)
_DEFAULT_SKIP_TREE_KEYS: frozenset[str] = frozenset({"rng"})


def _get_loaded_warp_module() -> Any | None:
    """Return ``warp`` if already imported in this process."""
    return sys.modules.get("warp")


def _warp_stream_from_torch(torch_stream: torch.cuda.Stream) -> Any | None:
    """Return a Warp stream wrapping ``torch_stream`` when Warp is initialized."""
    wp = _get_loaded_warp_module()
    if wp is None:
        return None
    try:
        return wp.stream_from_torch(torch_stream)
    except Exception:
        return None


def _is_tensordict(obj: Any) -> bool:
    """Return True if ``obj`` is a ``tensordict.TensorDictBase`` instance."""
    td_mod = sys.modules.get("tensordict")
    if td_mod is None:
        return False
    td_base = getattr(td_mod, "TensorDictBase", None)
    return td_base is not None and isinstance(obj, td_base)


# --------------------------------------------------------------------------- #
# Device-level capture coordination & capture_error_mode guard
# --------------------------------------------------------------------------- #
class _LocalCaptureCoordinator:
    """Fallback per-device capture lock when DexSim's coordinator is unavailable."""

    _instance: _LocalCaptureCoordinator | None = None
    _instance_lock = threading.Lock()

    def __init__(self) -> None:
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    @classmethod
    def get(cls) -> _LocalCaptureCoordinator:
        """Return the process-wide fallback coordinator."""
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def acquire_for_capture(
        self,
        device: str,
        owner: object,  # noqa: ARG002 - API-compatible with DexSim coordinator
        timeout: float | None = None,
        wait_log_interval: float | None = None,  # noqa: ARG002
    ) -> bool:
        """Acquire the per-device capture lock within ``timeout`` seconds."""
        with self._locks_guard:
            lock = self._locks.setdefault(str(device), threading.Lock())
        if timeout is None:
            lock.acquire()
            return True
        return lock.acquire(timeout=max(0.0, float(timeout)))

    def release_for_capture(
        self,
        device: str,
        owner: object,  # noqa: ARG002 - API-compatible with DexSim coordinator
    ) -> None:
        """Release the per-device capture lock when held."""
        with self._locks_guard:
            lock = self._locks.get(str(device))
        if lock is not None and lock.locked():
            lock.release()


class _CaptureOwner:
    """Weak-referenceable identity token for a single capture acquisition."""


def get_capture_coordinator() -> Any:
    """Return DexSim's shared per-device capture coordinator when available.

    Falls back to a process-local per-device lock coordinator when DexSim's
    Newton capture coordinator cannot be imported.
    """
    try:
        coordinator_mod = importlib.import_module(
            "dexsim.engine.newton_physics.capture_coordinator"
        )
        return coordinator_mod.CaptureCoordinator.get()
    except (ImportError, AttributeError):
        logger.log_warning(
            "DexSim CaptureCoordinator is unavailable; CUDA graph capture "
            "will use a process-local per-device lock."
        )
        return _LocalCaptureCoordinator.get()


@contextmanager
def acquire_capture_lock(
    device: torch.device | str,
    *,
    owner: object | None = None,
    timeout: float | None = 10.0,
    wait_log_interval: float | None = None,
) -> Iterator[None]:
    """Serialize CUDA Graph capture attempts on ``device``.

    Args:
        device: Target device string or :class:`torch.device`.
        owner: Optional weak-referenceable identity object for coordinator
            diagnostics; a fresh token is created when omitted.
        timeout: Maximum wait time in seconds (``None`` waits indefinitely).
        wait_log_interval: Optional logging interval forwarded to DexSim's
            coordinator.

    Raises:
        RuntimeError: If the lock cannot be acquired before ``timeout``.
    """
    coordinator = get_capture_coordinator()
    token = _CaptureOwner() if owner is None else owner
    dev_key = str(torch.device(device))
    acquired = coordinator.acquire_for_capture(
        dev_key,
        token,
        timeout=timeout,
        wait_log_interval=wait_log_interval,
    )
    if not acquired:
        raise RuntimeError(
            f"Timed out waiting for coordinated CUDA graph capture on {dev_key}."
        )
    try:
        yield
    finally:
        coordinator.release_for_capture(dev_key, token)


@contextmanager
def capture_error_mode_guard(mode: str = "thread_local") -> Iterator[None]:
    """Temporarily enforce ``capture_error_mode`` on ``torch.cuda.graph``.

    Useful when wrapping third-party executors (such as cuRobo or nested
    libraries) that call ``torch.cuda.graph`` without forwarding
    ``capture_error_mode``. The patch is process-synchronized and always
    restored on exit.

    Args:
        mode: One of ``"global"``, ``"thread_local"``, or ``"relaxed"``.

    Raises:
        ValueError: If ``mode`` is not a supported CUDA capture error mode.
    """
    if mode not in _VALID_CAPTURE_ERROR_MODES:
        raise ValueError(
            "capture_error_mode must be one of "
            f"{_VALID_CAPTURE_ERROR_MODES}, got {mode!r}."
        )

    global _ORIGINAL_TORCH_CUDA_GRAPH
    with _TORCH_CUDA_GRAPH_PATCH_LOCK:
        if not _CAPTURE_MODE_STACK:
            _ORIGINAL_TORCH_CUDA_GRAPH = torch.cuda.graph

            def _graph_with_capture_mode(*args: Any, **kwargs: Any) -> Any:
                kwargs["capture_error_mode"] = _CAPTURE_MODE_STACK[-1]
                assert _ORIGINAL_TORCH_CUDA_GRAPH is not None
                return _ORIGINAL_TORCH_CUDA_GRAPH(*args, **kwargs)

            torch.cuda.graph = _graph_with_capture_mode  # type: ignore[assignment]
        _CAPTURE_MODE_STACK.append(mode)
        try:
            yield
        finally:
            _CAPTURE_MODE_STACK.pop()
            if not _CAPTURE_MODE_STACK and _ORIGINAL_TORCH_CUDA_GRAPH is not None:
                torch.cuda.graph = _ORIGINAL_TORCH_CUDA_GRAPH
                _ORIGINAL_TORCH_CUDA_GRAPH = None


# --------------------------------------------------------------------------- #
# Shared PyTorch + Warp stream resolution & scoping
# --------------------------------------------------------------------------- #
def resolve_capture_stream(
    target: Any,
    device: torch.device | str,
    *,
    fallback_stream: torch.cuda.Stream | None = None,
) -> tuple[torch.cuda.Stream, Any]:
    """Resolve a shared PyTorch/Warp CUDA stream for capturing ``target``.

    Checks ``target.capture_stream``, ``target.adjoint.capture_stream``, and
    ``target._executor.service.capture_stream`` (for managed
    :class:`~embodichain.lab.gym.envs.DifferentiableEnv` tasks) in order so
    simulation kernels and PyTorch operations share one capture stream. When
    none is exposed, uses ``fallback_stream`` or allocates a new stream on
    ``device``.

    Args:
        target: Environment, solver, or arbitrary object to inspect.
        device: Target CUDA device.
        fallback_stream: Optional caller-owned stream reused when ``target``
            does not expose a capture stream.

    Returns:
        A ``(torch_stream, warp_stream)`` tuple where ``warp_stream`` is
        ``None`` if Warp is unavailable.
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"resolve_capture_stream requires a CUDA device, got {dev}.")

    def _pair(
        stream: torch.cuda.Stream, existing_warp_stream: Any = None
    ) -> tuple[torch.cuda.Stream, Any]:
        w_stream = (
            existing_warp_stream
            if existing_warp_stream is not None
            else _warp_stream_from_torch(stream)
        )
        return stream, w_stream

    direct_stream = getattr(target, "capture_stream", None)
    if isinstance(direct_stream, torch.cuda.Stream):
        return _pair(direct_stream, getattr(target, "_warp_stream", None))

    adjoint = getattr(target, "adjoint", None)
    adjoint_stream = getattr(adjoint, "capture_stream", None)
    if isinstance(adjoint_stream, torch.cuda.Stream):
        return _pair(adjoint_stream, getattr(adjoint, "_warp_stream", None))

    executor = getattr(target, "_executor", None)
    service = getattr(executor, "service", None)
    service_stream = getattr(service, "capture_stream", None)
    if isinstance(service_stream, torch.cuda.Stream):
        inner_adjoint = getattr(service, "_adjoint", None)
        return _pair(service_stream, getattr(inner_adjoint, "_warp_stream", None))

    stream = (
        fallback_stream
        if fallback_stream is not None
        else torch.cuda.Stream(device=dev)
    )
    return _pair(stream, None)


@contextmanager
def capture_stream_context(
    torch_stream: torch.cuda.Stream,
    warp_stream: Any = None,
) -> Iterator[None]:
    """Enter synchronized PyTorch and Warp CUDA stream scopes for graph capture.

    Pairing ``torch.cuda.stream`` with ``wp.ScopedStream(..., sync_enter=False,
    sync_exit=False)`` keeps Warp/DexSim kernels and PyTorch ops on the exact
    same capture stream without implicit cross-stream synchronizations.
    """
    wp = _get_loaded_warp_module()
    warp_ctx = (
        wp.ScopedStream(warp_stream, sync_enter=False, sync_exit=False)
        if (wp is not None and warp_stream is not None)
        else nullcontext()
    )
    with torch.cuda.stream(torch_stream), warp_ctx:
        yield


# --------------------------------------------------------------------------- #
# Static tensor-tree helpers
# --------------------------------------------------------------------------- #
def clone_tensor_tree(
    tree: Any,
    *,
    skip_keys: frozenset[str] = _DEFAULT_SKIP_TREE_KEYS,
) -> tuple[Any, tuple[torch.Tensor, ...]]:
    """Deep-clone nested tensors/containers and return ``(cloned_tree, leaves)``.

    Supports :class:`torch.Tensor`, ``TensorDict``, ``dict``, ``list``, and
    ``tuple``. Dict entries whose key is in ``skip_keys`` are replaced with
    ``None`` in the cloned tree so non-tensor runtime objects (such as RNG
    handles) are excluded from static graph state.
    """
    tensors: list[torch.Tensor] = []

    def _collect_td(td: Any) -> None:
        for key in sorted(td.keys()):
            if key in skip_keys:
                del td[key]
                continue
            val = td[key]
            if isinstance(val, torch.Tensor):
                tensors.append(val)
            elif _is_tensordict(val):
                _collect_td(val)

    def _walk(node: Any) -> Any:
        if isinstance(node, torch.Tensor):
            cloned = node.detach().clone()
            tensors.append(cloned)
            return cloned
        if _is_tensordict(node):
            cloned_td = node.detach().clone()
            _collect_td(cloned_td)
            return cloned_td
        if isinstance(node, dict):
            out: dict[Any, Any] = {}
            for k, v in node.items():
                out[k] = None if k in skip_keys else _walk(v)
            return out
        if isinstance(node, list):
            return [_walk(x) for x in node]
        if isinstance(node, tuple):
            return tuple(_walk(x) for x in node)
        return node

    return _walk(tree), tuple(tensors)


def iter_tensor_tree(
    tree: Any,
    *,
    skip_keys: frozenset[str] = _DEFAULT_SKIP_TREE_KEYS,
) -> list[torch.Tensor]:
    """Collect all tensor leaves from ``tree`` in deterministic traversal order."""
    tensors: list[torch.Tensor] = []

    def _walk(node: Any) -> None:
        if isinstance(node, torch.Tensor):
            tensors.append(node)
            return
        if _is_tensordict(node):
            for key in sorted(node.keys()):
                if key not in skip_keys:
                    _walk(node[key])
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if k not in skip_keys:
                    _walk(v)
            return
        if isinstance(node, (list, tuple)):
            for x in node:
                _walk(x)

    _walk(tree)
    return tensors


@torch.no_grad()
def copy_tensor_tree_(
    dst_leaves: Sequence[torch.Tensor],
    src_tree: Any,
    *,
    skip_keys: frozenset[str] = _DEFAULT_SKIP_TREE_KEYS,
) -> None:
    """Copy detached tensor leaves from ``src_tree`` in-place into ``dst_leaves``.

    Skips redundant self-copies when ``dst.data_ptr() == src.data_ptr()``.

    Raises:
        ValueError: If leaf counts, shapes, or dtypes do not match.
    """
    src_leaves = iter_tensor_tree(src_tree, skip_keys=skip_keys)
    if len(src_leaves) != len(dst_leaves):
        raise ValueError(
            f"Tensor tree leaf count mismatch: expected {len(dst_leaves)}, "
            f"got {len(src_leaves)}."
        )
    for idx, (dst, src) in enumerate(zip(dst_leaves, src_leaves, strict=True)):
        if dst.shape != src.shape or dst.dtype != src.dtype:
            raise ValueError(
                f"Tensor tree leaf {idx} mismatch: expected "
                f"(shape={tuple(dst.shape)}, dtype={dst.dtype}), got "
                f"(shape={tuple(src.shape)}, dtype={src.dtype})."
            )
        if dst.data_ptr() != src.data_ptr():
            dst.copy_(src.detach())


# --------------------------------------------------------------------------- #
# Capture-safety & RNG generator helpers
# --------------------------------------------------------------------------- #
def _to_hashable_const(data: Any, *, max_elems: int = 64) -> Any | None:
    """Convert small Python numeric literals/sequences into a hashable key."""
    if isinstance(data, (bool, int, float)):
        return (type(data).__name__, data)
    if isinstance(data, (list, tuple)) and len(data) <= max_elems:
        items = []
        for elem in data:
            converted = _to_hashable_const(elem, max_elems=max_elems)
            if converted is None:
                return None
            items.append(converted)
        return tuple(items)
    return None


def _build_const_on_device(
    data: Any,
    *,
    dtype: torch.dtype | None,
    device: torch.device,
) -> torch.Tensor:
    """Construct a small constant tensor on GPU using fill/stack (no H2D copy)."""
    if isinstance(data, (bool, int, float)):
        target_dtype = dtype
        if target_dtype is None:
            if isinstance(data, bool):
                target_dtype = torch.bool
            elif isinstance(data, int):
                target_dtype = torch.int64
            else:
                target_dtype = torch.float32
        return torch.full((), data, dtype=target_dtype, device=device)
    assert isinstance(data, (list, tuple))
    return torch.stack(
        [_build_const_on_device(elem, dtype=dtype, device=device) for elem in data],
        dim=0,
    )


@contextmanager
def constant_tensor_cache_guard(
    cache: dict[tuple[Any, ...], torch.Tensor],
) -> Iterator[None]:
    """Hoist small constant CUDA ``torch.tensor(...)`` literals to GPU buffers.

    During CUDA Graph capture, host-to-device copies from ephemeral Python
    literals (such as ``torch.tensor([0.0, 0.0, 1.0], device="cuda")``) fail.
    During warmup this guard populates ``cache`` with GPU copies; during
    capture it clones from ``cache`` or synthesizes constants on-device via
    ``torch.full`` / ``torch.stack``.
    """
    orig_tensor = torch.tensor

    def _safe_tensor(
        data: Any,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | int | None = None,
        requires_grad: bool = False,
        pin_memory: bool = False,
    ) -> torch.Tensor:
        if (
            not requires_grad
            and not pin_memory
            and device is not None
            and not isinstance(data, torch.Tensor)
        ):
            dev = torch.device(device)
            if dev.type == "cuda":
                hashable = _to_hashable_const(data)
                if hashable is not None:
                    dev_idx = (
                        dev.index
                        if dev.index is not None
                        else torch.cuda.current_device()
                    )
                    key = (hashable, dtype, dev_idx)
                    cached = cache.get(key)
                    if cached is not None:
                        return cached.clone()
                    with torch.cuda.device(dev_idx):
                        capturing = torch.cuda.is_current_stream_capturing()
                    if not capturing:
                        created = orig_tensor(data, dtype=dtype, device=dev)
                        cache[key] = created
                        return created.clone()
                    return _build_const_on_device(data, dtype=dtype, device=dev)
        return orig_tensor(
            data,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
            pin_memory=pin_memory,
        )

    torch.tensor = _safe_tensor  # type: ignore[assignment]
    try:
        yield
    finally:
        torch.tensor = orig_tensor  # type: ignore[assignment]


@contextmanager
def warp_scratch_reuse_guard(
    pool: dict[tuple[Any, ...], list[Any]],
    *,
    caller_substrings: tuple[str, ...] = ("mujoco_warp",),
    stop_substrings: tuple[str, ...] = (
        "_pure_mujoco_forest_gpu",
        "_truncated_bptt_cuda_graph",
    ),
) -> Iterator[None]:
    """Reuse temporary Warp scratch arrays across sequentially captured substeps.

    During CUDA Graph capture, ``mujoco_warp`` allocates per-substep scratch
    buffers (such as convex EPA / MultiCCD and implicit solver temporaries) via
    ``wp.empty`` / ``wp.zeros``. Because Warp retains every array allocated
    inside ``wp.ScopedCapture`` for the lifetime of the captured graph, an
    unrolled multi-step rollout otherwise pins one separate copy per substep
    (tens of GiB on convex-mesh scenes).

    During non-capturing warmup, this guard discovers the exact per-call-site
    working set using reference counts and stores those pre-allocated Warp
    buffers in ``pool`` (which the caller must keep alive while captured graphs
    are in use). During subsequent CUDA Graph capture, each ``wp.ScopedCapture``
    substep resets a per-site slot cursor and reuses the pre-allocated buffers
    on the same sequential stream without recording new graph allocation nodes.
    """
    wp = _get_loaded_warp_module()
    if wp is None:
        yield
        return

    orig_empty = wp.empty
    orig_empty_like = wp.empty_like
    orig_zeros = wp.zeros
    orig_zeros_like = wp.zeros_like
    orig_full = wp.full
    orig_sc_enter = wp.ScopedCapture.__enter__
    cursor: dict[tuple[Any, ...], int] = {}

    def _find_caller_site() -> tuple[str, int] | None:
        frame = sys._getframe(2)
        while frame is not None:
            filename = frame.f_code.co_filename
            if any(token in filename for token in caller_substrings):
                return (filename, frame.f_lineno)
            if any(token in filename for token in stop_substrings):
                return None
            frame = frame.f_back
        return None

    def _norm_shape(shape: Any) -> tuple[int, ...] | None:
        if isinstance(shape, int):
            return (int(shape),)
        if isinstance(shape, (tuple, list)):
            try:
                return tuple(int(dim) for dim in shape)
            except (TypeError, ValueError):
                return None
        return None

    def _acquire(
        site: tuple[str, int],
        shape: tuple[int, ...],
        dtype: Any,
        device: Any,
    ) -> Any:
        dev = wp.get_device(device)
        key = (site, shape, dtype, str(dev))
        bucket = pool.setdefault(key, [])
        if torch.cuda.is_current_stream_capturing():
            slot = cursor.get(key, 0)
            cursor[key] = slot + 1
            if slot < len(bucket):
                return bucket[slot]
            arr = orig_empty(shape=shape, dtype=dtype, device=dev)
            bucket.append(arr)
            return arr
        # Non-capturing warmup: bucket[i] has refcount == 2 (bucket + arg) iff unused.
        for idx in range(len(bucket)):
            if sys.getrefcount(bucket[idx]) == 2:
                return bucket[idx]
        arr = orig_empty(shape=shape, dtype=dtype, device=dev)
        bucket.append(arr)
        return arr

    def _safe_empty(
        shape: Any = None,
        dtype: Any = float,
        device: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not kwargs and shape is not None:
            norm_shape = _norm_shape(shape)
            if norm_shape is not None:
                site = _find_caller_site()
                if site is not None:
                    return _acquire(site, norm_shape, dtype, device)
        return orig_empty(shape=shape, dtype=dtype, device=device, **kwargs)

    def _safe_empty_like(
        src: Any,
        device: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not kwargs and hasattr(src, "shape") and hasattr(src, "dtype"):
            norm_shape = _norm_shape(src.shape)
            if norm_shape is not None:
                site = _find_caller_site()
                if site is not None:
                    dev = src.device if device is None else device
                    return _acquire(site, norm_shape, src.dtype, dev)
        return orig_empty_like(src, device=device, **kwargs)

    def _safe_zeros(
        shape: Any = None,
        dtype: Any = float,
        device: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not kwargs and shape is not None:
            norm_shape = _norm_shape(shape)
            if norm_shape is not None:
                site = _find_caller_site()
                if site is not None:
                    arr = _acquire(site, norm_shape, dtype, device)
                    arr.zero_()
                    return arr
        return orig_zeros(shape=shape, dtype=dtype, device=device, **kwargs)

    def _safe_zeros_like(
        src: Any,
        device: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not kwargs and hasattr(src, "shape") and hasattr(src, "dtype"):
            norm_shape = _norm_shape(src.shape)
            if norm_shape is not None:
                site = _find_caller_site()
                if site is not None:
                    dev = src.device if device is None else device
                    arr = _acquire(site, norm_shape, src.dtype, dev)
                    arr.zero_()
                    return arr
        return orig_zeros_like(src, device=device, **kwargs)

    def _safe_full(
        shape: Any = None,
        value: Any = 0,
        dtype: Any = None,
        device: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not kwargs and shape is not None and dtype is not None:
            norm_shape = _norm_shape(shape)
            if norm_shape is not None:
                site = _find_caller_site()
                if site is not None:
                    arr = _acquire(site, norm_shape, dtype, device)
                    arr.fill_(value)
                    return arr
        return orig_full(shape=shape, value=value, dtype=dtype, device=device, **kwargs)

    def _safe_sc_enter(sc_self: Any) -> Any:
        cursor.clear()
        return orig_sc_enter(sc_self)

    wp.empty = _safe_empty
    wp.empty_like = _safe_empty_like
    wp.zeros = _safe_zeros
    wp.zeros_like = _safe_zeros_like
    wp.full = _safe_full
    wp.ScopedCapture.__enter__ = _safe_sc_enter
    try:
        yield
    finally:
        wp.empty = orig_empty
        wp.empty_like = orig_empty_like
        wp.zeros = orig_zeros
        wp.zeros_like = orig_zeros_like
        wp.full = orig_full
        wp.ScopedCapture.__enter__ = orig_sc_enter


def _is_cuda_0d_int(obj: Any) -> bool:
    return (
        isinstance(obj, torch.Tensor)
        and obj.ndim == 0
        and obj.is_cuda
        and obj.dtype in _INT_INDEX_DTYPES
    )


class GraphSafeIndexMode(TorchFunctionMode):
    """Avoid D2H syncs on 0-D CUDA integer tensor ``__setitem__`` during capture."""

    def __torch_function__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        if func is torch.Tensor.__setitem__ and len(args) == 3:
            self_t, idx, val = args
            if _is_cuda_0d_int(idx):
                new_idx = idx.unsqueeze(0)
                if isinstance(val, torch.Tensor) and val.ndim == self_t.ndim - 1:
                    val = val.unsqueeze(0)
                return func(self_t, new_idx, val)
            if isinstance(idx, tuple) and any(_is_cuda_0d_int(i) for i in idx):
                first_0d = next(k for k, i in enumerate(idx) if _is_cuda_0d_int(i))
                new_idx = tuple(
                    i.unsqueeze(0) if _is_cuda_0d_int(i) else i for i in idx
                )
                if isinstance(val, torch.Tensor) and val.ndim < self_t.ndim:
                    axis = sum(
                        1 for prev in idx[:first_0d] if not isinstance(prev, int)
                    )
                    if axis <= val.ndim:
                        val = val.unsqueeze(axis)
                return func(self_t, new_idx, val)
        return func(*args, **kwargs)


def collect_cuda_generators(
    target: Any,
    device: torch.device | str,
) -> list[torch.Generator]:
    """Collect the default CUDA generator and any CUDA ``torch.Generator`` on ``target``.

    Also materializes the ``"differentiation"`` component generator on managed
    environments exposing ``get_generator(...)`` so RNG states are registered on
    the :class:`torch.cuda.CUDAGraph` before capture begins.
    """
    dev = torch.device(device)
    if dev.type != "cuda":
        return []
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    generators: list[torch.Generator] = []
    seen: set[int] = set()

    def _maybe_add(obj: Any) -> None:
        if (
            isinstance(obj, torch.Generator)
            and obj.device.type == "cuda"
            and (obj.device.index is None or obj.device.index == dev_idx)
            and id(obj) not in seen
        ):
            seen.add(id(obj))
            generators.append(obj)

    if dev_idx < len(torch.cuda.default_generators):
        _maybe_add(torch.cuda.default_generators[dev_idx])
    if target is None:
        return generators
    if getattr(target, "_managed", False) and callable(
        getattr(target, "get_generator", None)
    ):
        _maybe_add(target.get_generator("differentiation"))
    comp_gens = getattr(target, "_component_generators", None)
    if isinstance(comp_gens, Mapping):
        for val in comp_gens.values():
            _maybe_add(val)
    obj_dict = getattr(target, "__dict__", None)
    if isinstance(obj_dict, dict):
        for val in obj_dict.values():
            _maybe_add(val)
    return generators


# --------------------------------------------------------------------------- #
# Coordinated low-level capture context & Warp graph runner
# --------------------------------------------------------------------------- #
@contextmanager
def coordinated_cuda_graph(
    graph: torch.cuda.CUDAGraph,
    *,
    stream: torch.cuda.Stream,
    device: torch.device | str | None = None,
    warp_stream: Any = None,
    pool: Any | None = None,
    capture_error_mode: str = "thread_local",
    coordinate_capture: bool = True,
    capture_timeout: float | None = 10.0,
    generators: Sequence[torch.Generator] = (),
    use_capture_guards: bool = False,
    const_cache: dict[tuple[Any, ...], torch.Tensor] | None = None,
) -> Iterator[torch.cuda.CUDAGraph]:
    """Enter a coordinated ``torch.cuda.graph`` capture scope.

    Useful for stateful, multi-segment (shared ``pool``), or backward-pass
    captures that cannot be wrapped as a single stateless
    :class:`CUDAGraphCallable`. Combines per-device capture locking,
    synchronized PyTorch/Warp stream scoping, optional capture-safety guards,
    CUDA RNG generator registration, and ``capture_error_mode`` enforcement.

    Args:
        graph: Pre-constructed :class:`torch.cuda.CUDAGraph` instance to record.
        stream: Target :class:`torch.cuda.Stream` for graph recording.
        device: Target CUDA device (defaults to ``stream.device``).
        warp_stream: Optional paired Warp stream entered via
            :func:`capture_stream_context`.
        pool: Optional CUDA graph memory pool handle (e.g. ``graph1.pool()``)
            for multi-segment graphs sharing memory.
        capture_error_mode: CUDA capture error mode (``"global"``,
            ``"thread_local"``, or ``"relaxed"``).
        coordinate_capture: Whether to serialize capture on ``device`` via
            :func:`acquire_capture_lock`.
        capture_timeout: Timeout in seconds for :func:`acquire_capture_lock`.
        generators: CUDA :class:`torch.Generator` instances registered via
            ``graph.register_generator_state`` prior to capture.
        use_capture_guards: Whether to enter
            :func:`constant_tensor_cache_guard` and :class:`GraphSafeIndexMode`.
        const_cache: Optional cache dictionary used when
            ``use_capture_guards=True``.

    Yields:
        The ``graph`` instance inside the active capture scope.
    """
    if capture_error_mode not in _VALID_CAPTURE_ERROR_MODES:
        raise ValueError(
            "capture_error_mode must be one of "
            f"{_VALID_CAPTURE_ERROR_MODES}, got {capture_error_mode!r}."
        )
    dev = torch.device(stream.device if device is None else device)
    if dev.type != "cuda":
        raise ValueError(f"coordinated_cuda_graph requires a CUDA device, got {dev}.")

    if hasattr(graph, "register_generator_state"):
        for gen in generators:
            graph.register_generator_state(gen)

    cache = {} if const_cache is None else const_cache
    graph_kwargs: dict[str, Any] = {
        "stream": stream,
        "capture_error_mode": capture_error_mode,
    }
    if pool is not None:
        graph_kwargs["pool"] = pool

    with ExitStack() as stack:
        if coordinate_capture:
            stack.enter_context(acquire_capture_lock(dev, timeout=capture_timeout))
        stack.enter_context(capture_stream_context(stream, warp_stream))
        if use_capture_guards:
            stack.enter_context(constant_tensor_cache_guard(cache))
            stack.enter_context(GraphSafeIndexMode())
        stack.enter_context(torch.cuda.graph(graph, **graph_kwargs))
        yield graph


class WarpGraphRunner:
    """Capture and replay a Warp kernel sequence via ``wp.ScopedCapture``.

    Supports both pure-Warp workloads (such as collision feasibility queries)
    and mixed PyTorch/Warp workloads (such as terrain ray scanners), handling
    per-device capture serialization via :func:`acquire_capture_lock` and
    optional bidirectional PyTorch stream synchronization.

    Args:
        fn: Zero-argument callable launching Warp kernels over static buffers.
        device: Target device string or :class:`torch.device`. On CPU, runs
            eagerly without CUDA Graph capture.
        warp_stream: Optional dedicated ``wp.Stream``. When ``None`` on CUDA,
            captures against Warp's device default stream unless
            ``sync_torch_stream=True`` (in which case a dedicated ``wp.Stream``
            is created lazily).
        enabled: Whether CUDA Graph capture is enabled on CUDA devices.
        coordinate_capture: Whether to serialize graph capture per device via
            :func:`acquire_capture_lock`.
        capture_timeout: Timeout in seconds for :func:`acquire_capture_lock`.
        sync_torch_stream: Whether to synchronize the caller's current PyTorch
            CUDA stream before and after executing on ``warp_stream`` (needed
            when ``prepare`` or downstream consumers read/write PyTorch tensors
            backed by shared GPU memory).
        launch_on_capture: Whether to launch the newly captured graph
            immediately after recording (useful when ``prepare`` writes fresh
            buffers or callers expect capture to produce an extra launch).
            Defaults to ``False`` because the warm-up invocation on the first
            call already computes the output.
    """

    def __init__(
        self,
        fn: Callable[[], Any],
        *,
        device: torch.device | str,
        warp_stream: Any = None,
        enabled: bool = True,
        coordinate_capture: bool = True,
        capture_timeout: float | None = 10.0,
        sync_torch_stream: bool = False,
        launch_on_capture: bool = False,
    ) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable.")
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a bool.")
        self._fn = fn
        self.device = torch.device(device)
        self._device_str = str(device)
        self.enabled = enabled
        self.coordinate_capture = bool(coordinate_capture)
        self.capture_timeout = capture_timeout
        self.sync_torch_stream = bool(sync_torch_stream)
        self.launch_on_capture = bool(launch_on_capture)

        self._warp_stream: Any = warp_stream
        self._torch_stream: torch.cuda.Stream | None = None
        self._graph: Any | None = None
        if self.device.type == "cuda" and self._warp_stream is not None:
            wp = _get_loaded_warp_module()
            if wp is not None and self.sync_torch_stream:
                self._torch_stream = wp.stream_to_torch(self._warp_stream)

    @property
    def graph(self) -> Any | None:
        """Return the captured Warp graph handle, or ``None`` if not captured."""
        return self._graph

    @property
    def is_captured(self) -> bool:
        """Return whether the Warp graph has been captured."""
        return self._graph is not None

    @property
    def warp_stream(self) -> Any | None:
        """Return the bound Warp stream, if any."""
        return self._warp_stream

    @property
    def torch_stream(self) -> torch.cuda.Stream | None:
        """Return the PyTorch stream paired with :attr:`warp_stream`, if any."""
        return self._torch_stream

    def reset(self) -> None:
        """Release any captured Warp graph handle."""
        self._graph = None

    def _ensure_streams(self, wp: Any) -> tuple[Any | None, torch.cuda.Stream | None]:
        if self.sync_torch_stream and self._warp_stream is None:
            self._warp_stream = wp.Stream(self._device_str)
        if (
            self.sync_torch_stream
            and self._warp_stream is not None
            and self._torch_stream is None
        ):
            self._torch_stream = wp.stream_to_torch(self._warp_stream)
        return self._warp_stream, self._torch_stream

    def run(
        self,
        *,
        prepare: Callable[[], None] | None = None,
        post: Callable[[], Any] | None = None,
    ) -> Any:
        """Execute ``prepare``, run/capture/replay ``fn``, and return ``post()``."""
        if self.device.type != "cuda":
            if prepare is not None:
                prepare()
            self._fn()
            return post() if post is not None else None

        wp = _get_loaded_warp_module()
        if wp is None:
            wp = importlib.import_module("warp")

        w_stream, t_stream = self._ensure_streams(wp)
        caller_stream = (
            torch.cuda.current_stream(self.device) if t_stream is not None else None
        )
        if caller_stream is not None and t_stream is not None:
            t_stream.wait_stream(caller_stream)

        try:
            with ExitStack() as stack:
                if w_stream is not None:
                    stack.enter_context(wp.ScopedStream(w_stream, sync_enter=False))
                if t_stream is not None:
                    stack.enter_context(torch.cuda.stream(t_stream))

                if prepare is not None:
                    prepare()

                if self._graph is None:
                    self._fn()
                    if self.enabled:
                        if w_stream is not None:
                            wp.synchronize_stream(w_stream)
                        else:
                            wp.synchronize_device(self._device_str)
                        lock_ctx = (
                            acquire_capture_lock(
                                self.device, timeout=self.capture_timeout
                            )
                            if self.coordinate_capture
                            else nullcontext()
                        )
                        capture_kwargs = (
                            {"stream": w_stream}
                            if w_stream is not None
                            else {"device": self._device_str}
                        )
                        with lock_ctx, wp.ScopedCapture(**capture_kwargs) as capture:
                            self._fn()
                        self._graph = capture.graph
                        if self.launch_on_capture:
                            if w_stream is not None:
                                wp.capture_launch(self._graph, stream=w_stream)
                            else:
                                wp.capture_launch(self._graph)
                else:
                    if w_stream is not None:
                        wp.capture_launch(self._graph, stream=w_stream)
                    else:
                        wp.capture_launch(self._graph)

                return post() if post is not None else None
        finally:
            if caller_stream is not None and t_stream is not None:
                caller_stream.wait_stream(t_stream)


# --------------------------------------------------------------------------- #
# Generic stateless / static-I/O CUDA Graph callable wrapper
# --------------------------------------------------------------------------- #
def _tree_signature(
    node: Any, *, skip_keys: frozenset[str] = _DEFAULT_SKIP_TREE_KEYS
) -> Any:
    """Compute a structural/shape/dtype/device signature for input validation."""
    if isinstance(node, torch.Tensor):
        return ("T", tuple(node.shape), node.dtype, node.device)
    if _is_tensordict(node):
        return (
            "TD",
            tuple(node.batch_size),
            node.device,
            tuple(
                (k, _tree_signature(node[k], skip_keys=skip_keys))
                for k in sorted(node.keys())
                if k not in skip_keys
            ),
        )
    if isinstance(node, dict):
        return (
            "D",
            tuple(
                (k, _tree_signature(v, skip_keys=skip_keys))
                for k, v in sorted(node.items(), key=lambda kv: str(kv[0]))
                if k not in skip_keys
            ),
        )
    if isinstance(node, list):
        return ("L", tuple(_tree_signature(x, skip_keys=skip_keys) for x in node))
    if isinstance(node, tuple):
        return ("U", tuple(_tree_signature(x, skip_keys=skip_keys) for x in node))
    if isinstance(node, (bool, int, float, str, bytes, type(None))):
        return ("V", type(node).__name__, node)
    return ("O", type(node), id(node))


class CUDAGraphCallable:
    """Wrap a GPU callable for automatic warmup, CUDA Graph capture, and replay.

    Executes ``fn`` eagerly on the capture stream for the first ``warmup_steps``
    invocations (each call runs ``fn`` exactly once and returns its result),
    captures ``fn`` over static input buffers on invocation ``warmup_steps + 1``
    and immediately replays it once, and replays the captured graph on all
    subsequent invocations by copying incoming tensor leaves into the static
    input buffers.

    Callers using ``CUDAGraphCallable`` must ensure that ``fn`` obeys standard
    CUDA Graph invariants: fixed shapes and dtypes across calls, no dynamic
    data-dependent control flow or host-device synchronization, and GPU-resident
    state (for example ``capturable=True`` on PyTorch optimizers).

    Args:
        fn: Callable accepting tensor or nested container arguments on CUDA.
        device: Target CUDA device. When ``None``, inferred from the first CUDA
            tensor argument on the first call.
        warmup_steps: Number of eager warmup invocations before capture (must be
            at least ``1``).
        stream: Optional caller-managed :class:`torch.cuda.Stream` to capture on.
        warp_stream: Optional paired Warp stream entered via
            :func:`capture_stream_context` during warmup and capture.
        generators: Additional CUDA :class:`torch.Generator` instances to
            register on the captured graph (in addition to the device's default
            CUDA generator).
        capture_error_mode: CUDA capture error mode passed to
            ``torch.cuda.graph`` (``"global"``, ``"thread_local"``, or
            ``"relaxed"``).
        coordinate_capture: Whether to serialize graph capture per device via
            :func:`acquire_capture_lock`.
        capture_timeout: Timeout in seconds for :func:`acquire_capture_lock`.
        use_capture_guards: Whether to enable
            :func:`constant_tensor_cache_guard` and :class:`GraphSafeIndexMode`
            during warmup and capture.
        clone_outputs: If ``True``, return deep-cloned output tensors on replay
            so caller mutations cannot overwrite static graph output buffers.
            Defaults to ``False`` for zero-copy replay.
        isolated_workspace: Capture with fresh cuBLAS workspaces when other
            graphs or Inductor can clear the shared workspace cache.
        pool: Optional CUDA graph memory pool handle forwarded to
            ``torch.cuda.graph``.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        device: torch.device | str | None = None,
        warmup_steps: int = 2,
        stream: torch.cuda.Stream | None = None,
        warp_stream: Any = None,
        generators: Sequence[torch.Generator] = (),
        capture_error_mode: str = "thread_local",
        coordinate_capture: bool = True,
        capture_timeout: float | None = 10.0,
        use_capture_guards: bool = True,
        clone_outputs: bool = False,
        isolated_workspace: bool = False,
        pool: Any | None = None,
    ) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable.")
        if isinstance(warmup_steps, bool) or int(warmup_steps) < 1:
            raise ValueError("warmup_steps must be an integer >= 1.")
        if capture_error_mode not in _VALID_CAPTURE_ERROR_MODES:
            raise ValueError(
                "capture_error_mode must be one of "
                f"{_VALID_CAPTURE_ERROR_MODES}, got {capture_error_mode!r}."
            )
        if device is not None:
            dev = torch.device(device)
            if dev.type != "cuda":
                raise ValueError(
                    f"CUDAGraphCallable requires a CUDA device, got {dev}."
                )
            self._device: torch.device | None = dev
        else:
            self._device = None

        self._fn = fn
        self.warmup_steps = int(warmup_steps)
        self._explicit_stream = stream
        self._stream: torch.cuda.Stream | None = stream
        self._explicit_warp_stream = warp_stream
        self._warp_stream: Any = warp_stream
        self._extra_generators: list[torch.Generator] = list(generators)
        self.capture_error_mode = capture_error_mode
        self.coordinate_capture = bool(coordinate_capture)
        self.capture_timeout = capture_timeout
        self.use_capture_guards = bool(use_capture_guards)
        self.clone_outputs = bool(clone_outputs)
        self.isolated_workspace = isolated_workspace
        self.pool = pool

        self._graph: torch.cuda.CUDAGraph | None = None
        self._call_count: int = 0
        self._signature: Any = None
        self._static_args: tuple[Any, ...] = ()
        self._static_kwargs: dict[str, Any] = {}
        self._static_in_leaves: tuple[torch.Tensor, ...] = ()
        self._static_output: Any = None
        self._const_cache: dict[tuple[Any, ...], torch.Tensor] = {}

    @property
    def is_captured(self) -> bool:
        """Return whether the underlying CUDA Graph has been captured."""
        return self._graph is not None

    @property
    def call_count(self) -> int:
        """Return total invocations executed since initialization or :meth:`reset`."""
        return self._call_count

    def register_generators(self, *generators: torch.Generator) -> None:
        """Register additional CUDA RNG generators prior to capture."""
        self._extra_generators.extend(generators)

    def reset(self) -> None:
        """Release captured graph resources and static buffers."""
        self._graph = None
        self._call_count = 0
        self._signature = None
        self._static_args = ()
        self._static_kwargs = {}
        self._static_in_leaves = ()
        self._static_output = None
        self._const_cache.clear()
        self._stream = self._explicit_stream
        self._warp_stream = self._explicit_warp_stream

    def _infer_device(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> torch.device:
        if self._device is not None:
            return self._device
        for tensor in iter_tensor_tree((args, kwargs)):
            if tensor.is_cuda:
                self._device = tensor.device
                return self._device
        raise ValueError(
            "CUDAGraphCallable could not infer a CUDA device from inputs; "
            "pass device='cuda:...' explicitly or supply CUDA tensor inputs."
        )

    def _ensure_stream(self, device: torch.device) -> tuple[torch.cuda.Stream, Any]:
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=device)
        if self._warp_stream is None:
            self._warp_stream = _warp_stream_from_torch(self._stream)
        return self._stream, self._warp_stream

    def _collect_generators(self, device: torch.device) -> list[torch.Generator]:
        generators = collect_cuda_generators(None, device)
        seen = {id(g) for g in generators}
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        for gen in self._extra_generators:
            if (
                isinstance(gen, torch.Generator)
                and gen.device.type == "cuda"
                and (gen.device.index is None or gen.device.index == dev_idx)
                and id(gen) not in seen
            ):
                seen.add(id(gen))
                generators.append(gen)
        return generators

    def _format_output(self, out: Any) -> Any:
        if not self.clone_outputs:
            return out
        cloned, _ = clone_tensor_tree(out)
        return cloned

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        device = self._infer_device(args, kwargs)
        for tensor in iter_tensor_tree((args, kwargs)):
            if not tensor.is_cuda:
                raise ValueError(
                    "CUDAGraphCallable requires all tensor inputs to reside on CUDA, "
                    f"got tensor on {tensor.device}."
                )

        sig = _tree_signature((args, kwargs))
        if self._signature is not None and sig != self._signature:
            raise ValueError(
                "CUDAGraphCallable input structure, shape, dtype, device, or "
                "scalar argument changed after capture. Call reset() to recapture."
            )

        stream, warp_stream = self._ensure_stream(device)
        caller_stream = torch.cuda.current_stream(device)
        if caller_stream != stream:
            stream.wait_stream(caller_stream)

        try:
            # 1. Eager warmup calls (each executes fn once and returns real output).
            if self._graph is None and self._call_count < self.warmup_steps:
                with ExitStack() as stack:
                    stack.enter_context(capture_stream_context(stream, warp_stream))
                    if self.use_capture_guards:
                        stack.enter_context(
                            constant_tensor_cache_guard(self._const_cache)
                        )
                        stack.enter_context(GraphSafeIndexMode())
                    out = self._fn(*args, **kwargs)
                self._call_count += 1
                return out

            # 2. Capture call: clone static inputs, capture graph, replay once.
            if self._graph is None:
                (static_args, static_kwargs), static_leaves = clone_tensor_tree(
                    (args, kwargs)
                )
                generators = self._collect_generators(device)
                stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                if self.isolated_workspace:
                    # Allocate inside the graph pool. A later recording may
                    # clear the workspace cache, invalidating eager allocations.
                    torch.cuda.synchronize(device)
                    torch._C._cuda_clearCublasWorkspaces()
                try:
                    with coordinated_cuda_graph(
                        graph,
                        stream=stream,
                        device=device,
                        warp_stream=warp_stream,
                        pool=self.pool,
                        capture_error_mode=self.capture_error_mode,
                        coordinate_capture=self.coordinate_capture,
                        capture_timeout=self.capture_timeout,
                        generators=generators,
                        use_capture_guards=self.use_capture_guards,
                        const_cache=self._const_cache,
                    ):
                        static_out = self._fn(*static_args, **static_kwargs)

                    # Replay once on stream so this invocation executes fn once.
                    with torch.cuda.stream(stream):
                        graph.replay()
                        result = self._format_output(static_out)
                except BaseException:
                    self._graph = None
                    raise
                finally:
                    if self.isolated_workspace:
                        torch._C._cuda_clearCublasWorkspaces()

                self._graph = graph
                self._signature = sig
                self._static_args = static_args
                self._static_kwargs = static_kwargs
                self._static_in_leaves = static_leaves
                self._static_output = static_out
                self._call_count += 1
                return result

            # 3. Steady-state replay: copy inputs into static buffers and launch.
            with torch.cuda.stream(stream):
                copy_tensor_tree_(self._static_in_leaves, (args, kwargs))
                self._graph.replay()
                result = self._format_output(self._static_output)
            self._call_count += 1
            return result
        finally:
            if caller_stream != stream:
                caller_stream.wait_stream(stream)
