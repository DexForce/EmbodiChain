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

"""MicroDuck actor execution shared by replay and robot controllers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray
import torch

from embodichain.learning.inference import (
    TensorGraphExecutor,
    TensorSignature,
    TensorSpec,
)

__all__ = ["MicroDuckActor"]


def _initial_state(signature: TensorSignature) -> dict[str, NDArray[np.float32]]:
    inputs, outputs = dict(signature.inputs), dict(signature.outputs)
    if inputs.pop("obs", None) != TensorSpec(torch.float32, (1, 61)) or outputs.pop(
        "actions", None
    ) != TensorSpec(torch.float32, (1, 14)):
        raise ValueError("MicroDuck requires float32 obs [1,61] and actions [1,14]")
    if not inputs and not outputs:
        return {}
    if set(inputs) != {"h_in", "c_in"} or set(outputs) != {"h_out", "c_out"}:
        raise ValueError("Unrecognized recurrent MicroDuck signature")
    state = {}
    for name, spec in inputs.items():
        shape = spec.shape
        if (
            spec.dtype != torch.float32
            or len(shape) != 3
            or shape[:2] != (1, 1)
            or not isinstance(shape[2], int)
            or shape[2] < 1
            or outputs[name.replace("_in", "_out")] != spec
        ):
            raise ValueError(f"Invalid recurrent state for {name}: {spec}")
        state[name] = np.zeros((1, 1, shape[2]), dtype=np.float32)
    return state


class MicroDuckActor:
    """Execute one exported actor with optional LSTM memory and a standby policy.

    The controller builds the observation and converts raw actions into joint
    commands. Use one actor per independent stream and reset between episodes.

    Args:
        checkpoint: Main MicroDuck ONNX file.
        fallback: Optional feed-forward ONNX actor for a temporary handoff.
    """

    def __init__(
        self, checkpoint: str | Path, fallback: str | Path | None = None
    ) -> None:
        self._actor = TensorGraphExecutor(checkpoint, format="onnx")
        self._fallback: TensorGraphExecutor | None = None
        try:
            self._state = _initial_state(self._actor.signature)
            if fallback is not None:
                self._fallback = TensorGraphExecutor(fallback, format="onnx")
                if _initial_state(self._fallback.signature):
                    raise ValueError("MicroDuck fallback actor must be feed-forward")
        except Exception:
            self.close()
            raise

    def reset(self) -> None:
        """Clear the main actor's recurrent state."""
        for value in self._state.values():
            value.fill(0)

    def step(
        self, observation: ArrayLike, *, use_fallback: bool = False
    ) -> NDArray[np.float32]:
        """Map 61 observation values to 14 raw actions.

        A standby step leaves the main actor's memory unchanged. When no
        standby actor is configured, the main actor handles every step.
        """
        obs = np.asarray(observation, dtype=np.float32).reshape(1, 61)
        if not np.isfinite(obs).all():
            raise ValueError("Non-finite MicroDuck observation")
        standby = self._fallback if use_fallback else None
        if standby is not None:
            result = standby.run_numpy({"obs": obs})
        else:
            result = self._actor.run_numpy({"obs": obs, **self._state})
        action = result["actions"][0]
        if not np.isfinite(action).all():
            raise ValueError("Non-finite MicroDuck action")
        if standby is None and self._state:
            self._state = {"h_in": result["h_out"], "c_in": result["c_out"]}
        return action

    def close(self) -> None:
        """Release both graphs."""
        self._actor.close()
        if self._fallback is not None:
            self._fallback.close()
