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

"""Physical tensor contracts for optional neural trajectory providers.

These contracts contain no simulator, policy features, or task-state machine.
All poses are metres and xyzw rotations; controlled joints are radians.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol
import torch

__all__ = [
    "NeuralModelSpec",
    "NeuralSceneBinding",
    "NeuralTrajectoryOptions",
    "NeuralPlanRequest",
    "NeuralPlanOutput",
    "NeuralPlanningProvider",
]


@dataclass(frozen=True)
class NeuralModelSpec:
    """Scene-independent capabilities and optional timing defaults in model joint order."""

    identity: str
    joint_names: tuple[str, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    reference_link: str
    reference_offset: tuple[float, ...]
    tcp_link: str
    tcp_offset: tuple[float, ...]
    modalities: tuple[str, ...]
    window_capacity: int
    goal_capacity: int
    batch_size_range: tuple[int, int | None] | None = None
    velocity_limit_rad_s: tuple[float, ...] | None = None
    acceleration_limit_rad_s2: tuple[float, ...] | None = None
    supports_policy_limits: bool = False
    """Whether the provider accepts joint limits during the rollout."""

    def __post_init__(self) -> None:
        import math

        for name in ("velocity_limit_rad_s", "acceleration_limit_rad_s2"):
            values = getattr(self, name)
            if values is not None and (
                len(values) != len(self.joint_names)
                or not all(math.isfinite(value) and value > 0 for value in values)
            ):
                raise ValueError(
                    f"{name} must have one positive finite value per model joint"
                )
        if self.batch_size_range is not None:
            if (
                not isinstance(self.batch_size_range, tuple)
                or len(self.batch_size_range) != 2
            ):
                raise ValueError("batch_size_range must be a (min, max | None) 2-tuple")
            low, high = self.batch_size_range
            if type(low) is not int or low < 1:
                raise ValueError("batch_size_range lower bound must be a positive int")
            if high is not None and (type(high) is not int or high < low):
                raise ValueError(
                    "batch_size_range upper bound must be None or an int >= lower"
                )

    @property
    def fixed_batch_size(self) -> int | None:
        bounds = self.batch_size_range
        return (
            bounds[0]
            if bounds is not None and bounds[1] is not None and bounds[0] == bounds[1]
            else None
        )


@dataclass(frozen=True)
class NeuralSceneBinding:
    """Map one control part to the model's joint order and reference frame.

    Omitted names use the model names. The optional fixed reference offset
    follows the scene link pose and precedes the model's reference offset.
    """

    joint_names: tuple[str, ...] | None = None
    reference_link: str | None = None
    tcp_link: str | None = None
    reference_offset: tuple[float, ...] | None = None
    """Local translation in metres and unit quaternion (xyz, xyzw). None means identity."""

    def __post_init__(self) -> None:
        if self.joint_names is not None:
            names = tuple(self.joint_names)
            if (
                not names
                or len(set(names)) != len(names)
                or any(not isinstance(name, str) or not name for name in names)
            ):
                raise ValueError("binding joint_names must be unique nonempty names")
            object.__setattr__(self, "joint_names", names)
        for field_name in ("reference_link", "tcp_link"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"binding {field_name} must be a nonempty name")
        if self.reference_offset is not None:
            import math
            from numbers import Real

            offset = self.reference_offset
            if (
                not isinstance(offset, (tuple, list))
                or len(offset) != 7
                or not all(
                    isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)
                    for v in offset
                )
                or not math.isclose(math.hypot(*offset[3:]), 1.0, abs_tol=1e-5)
            ):
                raise ValueError(
                    "binding reference_offset must contain finite xyz and a unit xyzw quaternion"
                )
            object.__setattr__(self, "reference_offset", tuple(map(float, offset)))


@dataclass(frozen=True)
class NeuralTrajectoryOptions:
    """Generic output timing settings; constraints opt into arrival-preserving retiming."""

    dt: float = 0.01
    constraints: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        import math

        if (
            isinstance(self.dt, bool)
            or not isinstance(self.dt, (int, float))
            or not math.isfinite(self.dt)
            or self.dt <= 0
        ):
            raise ValueError("trajectory dt must be finite and positive")
        if self.constraints is not None and (
            not isinstance(self.constraints, Mapping)
            or set(self.constraints) - {"velocity", "acceleration"}
        ):
            raise ValueError("trajectory constraints support velocity and acceleration")


@dataclass(frozen=True)
class NeuralPlanRequest:
    """Packed physical goals and injected policy-frame FK.

    Row map lists ``(control_part, physical_scene_row)`` in tensor row order.
    Groups partition packed rows for synchronized goal boundaries. The FK
    callable returns [B,4,4] TCP transforms in each row's policy reference frame.
    Goal masks have [B,K,3] columns position, orientation, controlled joints.
    Optional policy limits are positive magnitudes in model joint order,
    shaped [B,J] in rad/s and rad/s², with the same row map as initial_q.
    """

    initial_q: torch.Tensor
    goal_joint_position: torch.Tensor
    goal_position: torch.Tensor
    goal_quaternion: torch.Tensor
    goal_mask: torch.Tensor
    goal_count: torch.Tensor
    row_map: tuple[tuple[str, int], ...]
    groups: tuple[tuple[int, ...], ...]
    forward_kinematics: Callable[[torch.Tensor], torch.Tensor]
    velocity_limit: torch.Tensor | None = None
    acceleration_limit: torch.Tensor | None = None


@dataclass(frozen=True)
class NeuralPlanOutput:
    """Owned paths including initial point and -1 for unreached goal boundaries."""

    positions: torch.Tensor
    lengths: torch.Tensor
    arrival_indices: torch.Tensor
    completion_indices: torch.Tensor
    success: torch.Tensor
    steps: torch.Tensor
    forward_calls: int


class NeuralPlanningProvider(Protocol):
    model_spec: NeuralModelSpec
    scene_bindings: Mapping[str, NeuralSceneBinding]
    trajectory_options: NeuralTrajectoryOptions

    def plan(self, request: NeuralPlanRequest) -> NeuralPlanOutput: ...
    def close(self) -> None: ...
