# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Learning component state and process-wide checkpoint utilities."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import os
from pathlib import Path
import random
import tempfile
from typing import Any, BinaryIO, Protocol

import numpy as np
import torch

__all__ = [
    "TrainingState",
    "atomic_write",
    "capture_rng",
    "validate_rng",
    "restore_rng",
]


class TrainingState(Protocol):
    """A participant in a coordinated save and restore at an update boundary."""

    def state_dict(self) -> Mapping[str, Any]:
        """Return state to serialize before the next update."""
        ...

    def validate_state_dict(self, state: Mapping[str, Any]) -> None:
        """Check a candidate without mutating the participant.

        Args:
            state: Candidate component state.
        """
        ...

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Apply a compatible state after all participants pass validation.

        Args:
            state: Saved component state.
        """
        ...


def atomic_write(path: str | Path, write: Callable[[BinaryIO], Any]) -> None:
    """Replace a local file after writing and syncing all of its contents.

    Args:
        path: Destination for the new contents.
        write: Callback receiving an open binary stream.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


def capture_rng(device: torch.device | None = None) -> dict[str, Any]:
    """Capture Python, NumPy, CPU Torch and selected CUDA random streams.

    Args:
        device: One training device, or None for all initialized CUDA devices.

    Returns:
        A snapshot that can be loaded with PyTorch's weights-only loader.
    """
    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch": torch.get_rng_state(),
    }
    if device is None:
        state["cuda"] = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else []
        )
    elif device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _numpy_state(state: Mapping[str, Any]) -> tuple:
    saved = state["numpy"]
    return (saved[0], np.asarray(saved[1], dtype=np.uint32), *saved[2:])


def validate_rng(state: Mapping[str, Any], device: torch.device | None = None) -> None:
    """Decode a saved RNG snapshot on temporary generators without advancing live ones.

    Args:
        state: Candidate process RNG snapshot.
        device: Device scope used by :func:`capture_rng`.
    """
    if not {"python", "numpy", "torch"} <= state.keys():
        raise ValueError("Checkpoint RNG state is incomplete.")
    random.Random().setstate(state["python"])
    np.random.RandomState().set_state(_numpy_state(state))
    torch.Generator().set_state(state["torch"].cpu())
    if device is None:
        cuda = state["cuda"]
        if cuda and len(cuda) != torch.cuda.device_count():
            raise ValueError("CUDA RNG layout differs from the checkpoint")
        for index, value in enumerate(cuda):
            torch.Generator(device=f"cuda:{index}").set_state(value.cpu())
    elif device.type == "cuda":
        if state.get("cuda") is None:
            raise ValueError("Checkpoint has no CUDA RNG for this rank.")
        torch.Generator(device=device).set_state(state["cuda"].cpu())


def restore_rng(state: Mapping[str, Any], device: torch.device | None = None) -> None:
    """Restore an already validated snapshot after loading component state.

    Args:
        state: Snapshot from :func:`capture_rng`.
        device: Device scope used at capture.
    """
    random.setstate(state["python"])
    np.random.set_state(_numpy_state(state))
    torch.set_rng_state(state["torch"].cpu())
    if device is None:
        if state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])
    elif device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)
