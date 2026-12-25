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

"""Shared action types for the Gym environment boundary."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import torch
from tensordict import TensorDict

from embodichain.lab.sim.types import EnvAction

from ._json import json_safe_copy as _json_safe_copy

if TYPE_CHECKING:
    from embodichain.lab.calibration.session import CalibrationSession

__all__ = ["ControllerAction"]


@dataclass(frozen=True, slots=True, eq=False)
class ControllerAction:
    """Owned controller-ready action that must still pass through ``env.step``.

    The action is already controller-ready. An
    :class:`~embodichain.lab.gym.envs.embodied_env.EmbodiedEnv` therefore keeps
    the envelope through preprocessing, validates the command, and applies it
    directly by default. With expert_trajectory.use_action_manager enabled,
    the manager converts the targets back into policy actions for recording.

    Args:
        value: Controller-ready tensor or ``TensorDict``.
        metadata: JSON-compatible producer provenance. The environment does not
            interpret this mapping.
        calibration_ids: Optional per-row sample IDs for physical plans
            converted to encoder commands. Active rows must still match.
    """

    value: EnvAction
    metadata: Mapping[str, Any] = field(default_factory=dict)
    calibration_ids: tuple[str, ...] | None = None

    @classmethod
    def from_calibrated_trajectory(
        cls,
        session: CalibrationSession,
        positions: Mapping[str, torch.Tensor],
        *,
        layout: Literal["robot", "arm"],
    ) -> list[ControllerAction]:
        """Bind physical plans on the control clock to the current calibration.

        Use full positions keyed by robot UID with layout "robot" or compact
        positions keyed by arm ID with layout "arm". Every tensor has shape
        [env, time, joint]. Pass each returned action directly to env.step.
        Raw absolute encoder actions need no conversion.
        """
        encoded = session.encoder_trajectory(positions, layout=layout)
        ids = tuple(session.sample_id(i) for i in range(encoded.shape[0]))
        return [cls(value, calibration_ids=ids) for value in encoded.unbind(1)]

    def __post_init__(self) -> None:
        if self.calibration_ids is not None and (
            not isinstance(self.calibration_ids, tuple)
            or not all(isinstance(item, str) for item in self.calibration_ids)
        ):
            raise TypeError("calibration_ids must be a tuple of sample IDs.")
        if not isinstance(self.value, (torch.Tensor, TensorDict)):
            raise TypeError("value must be a torch.Tensor or TensorDict.")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping.")
        owned_value = self.value.clone()
        owned_metadata = _json_safe_copy(self.metadata, field_name="metadata")
        object.__setattr__(self, "value", owned_value)
        object.__setattr__(self, "metadata", MappingProxyType(owned_metadata))

    def snapshot(self) -> ControllerAction:
        """Return an independently owned controller-action envelope."""
        return ControllerAction(
            value=self.value,
            metadata=self.metadata,
            calibration_ids=self.calibration_ids,
        )
