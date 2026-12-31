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

"""Fixed inter-object constraints and their arena-local endpoints."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import MISSING
from typing import Literal

import numpy as np

from embodichain.utils import configclass

__all__ = ["BodyRefCfg", "RigidConstraintCfg"]


def _validate_newton_solref(
    value: Sequence[float] | np.ndarray | None,
) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise ValueError("newton_solref requires two finite positive values.")
    try:
        if not isinstance(value, np.ndarray) and any(
            isinstance(item, (bool, np.bool_)) for item in value
        ):
            raise ValueError("newton_solref requires two finite positive values.")
        arr = np.asarray(value)
        if arr.dtype == np.bool_:
            raise ValueError("newton_solref requires two finite positive values.")
        values = arr.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("newton_solref requires two finite positive values.") from exc
    if values.shape != (2,) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("newton_solref requires two finite positive values.")
    return (float(values[0]), float(values[1]))


def _validate_newton_solimp(
    value: Sequence[float] | np.ndarray | None,
) -> tuple[float, float, float, float, float] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise ValueError("newton_solimp requires a valid five-value impedance curve.")
    try:
        if not isinstance(value, np.ndarray) and any(
            isinstance(item, (bool, np.bool_)) for item in value
        ):
            raise ValueError(
                "newton_solimp requires a valid five-value impedance curve."
            )
        arr = np.asarray(value)
        if arr.dtype == np.bool_:
            raise ValueError(
                "newton_solimp requires a valid five-value impedance curve."
            )
        values = arr.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "newton_solimp requires a valid five-value impedance curve."
        ) from exc
    if (
        values.shape != (5,)
        or not np.isfinite(values).all()
        or not (0 <= values[0] <= values[1] <= 1)
        or values[2] <= 0
        or not (0 <= values[3] <= 1)
        or values[4] < 1
    ):
        raise ValueError("newton_solimp requires a valid five-value impedance curve.")
    return (
        float(values[0]),
        float(values[1]),
        float(values[2]),
        float(values[3]),
        float(values[4]),
    )


@configclass
class BodyRefCfg:
    """A rigid object, or an exact link of an articulation or robot in the same arena."""

    uid: str = MISSING
    """Owner's simulation UID."""

    link_name: str | None = None
    """Asset-defined link name. Omit for a standalone rigid object."""


def _endpoint(
    ref: BodyRefCfg | Mapping[str, str] | None, uid: str, link: str | None
) -> tuple[str, str | None]:
    if ref is None:
        return uid, link
    if uid is not MISSING or link is not None:
        raise ValueError("Specify each constraint endpoint only once.")
    if isinstance(ref, Mapping):
        ref = BodyRefCfg(**ref)
    if not isinstance(ref, BodyRefCfg):
        raise TypeError("Expected a BodyRefCfg or an endpoint mapping.")
    ref.validate()
    return ref.uid, ref.link_name


@configclass
class RigidConstraintCfg:
    """Declare a fixed connection replicated across the simulation's arenas.

    Use ``uid``, ``body_a`` and ``body_b`` for new declarations. The original
    flat fields remain the storage and serialization format. Both local
    frames accept a shared (4, 4) transform or (num_envs, 4, 4) transforms.
    If B is omitted its frame at binding is inv(T_B) @ T_A @ local_frame_a.
    """

    name: str = MISSING
    rigid_object_a_uid: str = MISSING
    rigid_object_b_uid: str = MISSING
    local_frame_a: np.ndarray | None = None
    local_frame_b: np.ndarray | None = None
    constraint_type: Literal["fixed"] = "fixed"
    link_name_a: str | None = None
    link_name_b: str | None = None
    enabled: bool = False
    """Activation at preparation and after every selected reset."""
    newton_solref: tuple[float, float] | None = None
    """Optional MuJoCo equality ``(timeconst, dampratio)`` on composed DexUni.

    ``None`` retains MuJoCo's native default ``(0.02, 1.0)``. Explicit values
    use MuJoCo's positive, mass-scaled convention; timestep safety remains
    enforced by the native solver. Ignored on the Default backend.
    """
    newton_solimp: tuple[float, float, float, float, float] | None = None
    """Optional MuJoCo equality impedance ``(dmin, dmax, width, midpoint, power)`` on composed DexUni.

    ``None`` retains MuJoCo's native default impedance. Ignored on the Default
    backend.
    """

    def __init__(
        self,
        name: str = MISSING,
        rigid_object_a_uid: str = MISSING,
        rigid_object_b_uid: str = MISSING,
        local_frame_a: np.ndarray | None = None,
        local_frame_b: np.ndarray | None = None,
        constraint_type: Literal["fixed"] = "fixed",
        link_name_a: str | None = None,
        link_name_b: str | None = None,
        enabled: bool = False,
        *,
        uid: str = MISSING,
        body_a: BodyRefCfg | Mapping[str, str] | None = None,
        body_b: BodyRefCfg | Mapping[str, str] | None = None,
        newton_solref: Sequence[float] | np.ndarray | None = None,
        newton_solimp: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        """Normalize typed and legacy spellings to a single pair of endpoints.

        Args:
            name: Legacy spelling of uid.
            rigid_object_a_uid: Legacy owner UID for endpoint A.
            rigid_object_b_uid: Legacy owner UID for endpoint B.
            local_frame_a: A's local joint transform. Defaults to identity.
            local_frame_b: B's local joint transform. Omit to preserve the offset.
            constraint_type: Only fixed joints are supported.
            link_name_a: Link name with the legacy A owner field.
            link_name_b: Link name with the legacy B owner field.
            enabled: Initial and reset activation of a declared constraint.
            uid: Unique name within the constraint registry.
            body_a: First owner and optional link.
            body_b: Second owner and optional link.
            newton_solref: Optional MuJoCo equality ``(timeconst, dampratio)`` on
                composed DexUni. Ignored on the Default backend.
            newton_solimp: Optional MuJoCo equality impedance curve
                ``(dmin, dmax, width, midpoint, power)`` on composed DexUni.
                Ignored on the Default backend.
        """
        if name is not MISSING and uid is not MISSING:
            raise ValueError("Use either name or uid for a rigid constraint.")
        self.name = name if uid is MISSING else uid
        self.rigid_object_a_uid, self.link_name_a = _endpoint(
            body_a, rigid_object_a_uid, link_name_a
        )
        self.rigid_object_b_uid, self.link_name_b = _endpoint(
            body_b, rigid_object_b_uid, link_name_b
        )
        self.local_frame_a = local_frame_a
        self.local_frame_b = local_frame_b
        self.constraint_type = constraint_type
        if type(enabled) is not bool:
            raise TypeError("Constraint enabled must be a bool.")
        self.enabled = enabled
        self.newton_solref = newton_solref
        self.newton_solimp = newton_solimp
        self.__post_init__()

    def __post_init__(self) -> None:
        """Validate and normalize optional Newton equality parameters."""
        self.newton_solref = _validate_newton_solref(self.newton_solref)
        self.newton_solimp = _validate_newton_solimp(self.newton_solimp)

    def _validate_for_scene(self, count: int) -> None:
        """Validate the entire definition before changing any backend resources."""
        self.validate()
        self.newton_solref = _validate_newton_solref(self.newton_solref)
        self.newton_solimp = _validate_newton_solimp(self.newton_solimp)
        if self.constraint_type != "fixed":
            raise NotImplementedError("Only fixed rigid constraints are supported.")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("A constraint requires a non-empty name.")
        if self.rigid_object_a_uid == self.rigid_object_b_uid:
            raise ValueError("A fixed constraint requires distinct owners.")
        for value in (self.local_frame_a, self.local_frame_b):
            if value is None:
                continue
            matrix = np.asarray(value, dtype=np.float32)
            if matrix.shape not in ((4, 4), (count, 4, 4)):
                raise ValueError(
                    f"Expected (4, 4) or ({count}, 4, 4) constraint frames, got {matrix.shape}."
                )
            rotation = matrix[..., :3, :3]
            if not (
                np.isfinite(matrix).all()
                and np.allclose(matrix[..., 3, :], [0, 0, 0, 1], atol=1e-5)
                and np.allclose(
                    rotation @ rotation.swapaxes(-1, -2), np.eye(3), atol=1e-4
                )
                and np.allclose(np.linalg.det(rotation), 1, atol=1e-4)
            ):
                raise ValueError("Constraint frames must be finite rigid transforms.")

    @property
    def uid(self) -> str:
        """Return the constraint name."""
        return self.name

    @property
    def body_a(self) -> BodyRefCfg:
        """Return the first endpoint."""
        return BodyRefCfg(self.rigid_object_a_uid, self.link_name_a)

    @property
    def body_b(self) -> BodyRefCfg:
        """Return the second endpoint."""
        return BodyRefCfg(self.rigid_object_b_uid, self.link_name_b)
