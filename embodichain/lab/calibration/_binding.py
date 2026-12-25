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

"""Scene routes for portable multi-arm calibration data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .profile import CalibrationProfile


def _id(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty {field}")
    return value


@dataclass(frozen=True, slots=True, init=False, eq=False)
class CalibrationBinding:
    """An immutable routing table in physical profile order, independent of layout."""

    routes: Mapping[str, tuple[str, str]]
    cameras: Mapping[str, str]
    end_effectors: Mapping[str, str]
    robot_uids: frozenset[str]

    def __init__(self, profile: CalibrationProfile, mapping: Mapping[str, Any]) -> None:
        if not isinstance(mapping, Mapping) or set(mapping) != set(profile.arms):
            raise ValueError("Calibration binding must cover exactly the logical arms")
        routes: dict[str, tuple[str, str]] = {}
        cameras: dict[str, str] = {}
        hands: dict[str, str] = {}
        for key, arm in profile.arms.items():
            row = mapping[key]
            if not isinstance(row, Mapping) or set(row) - {
                "robot_uid",
                "part",
                "camera_uid",
                "eef",
            }:
                raise ValueError(f"{key}: invalid calibration binding")
            uid = _id(row.get("robot_uid"), "robot UID")
            part = _id(row.get("part"), "control part")
            routes[key] = uid, part
            if arm.camera_link is not None:
                camera = _id(row.get("camera_uid"), "camera UID")
                if camera in cameras.values():
                    raise ValueError(f"Duplicate camera {camera}")
                cameras[key] = camera
            elif "camera_uid" in row:
                raise ValueError(f"{key}: camera binding without a calibrated camera")
            if "eef" in row:
                spec = row["eef"]
                if not isinstance(spec, Mapping) or set(spec) != {"id", "part"}:
                    raise ValueError(
                        f"{key}: eef requires a logical id and a native part"
                    )
                name = _id(spec["id"], "eef ID")
                hand = _id(spec["part"], "eef part")
                if name in profile.arms or name in routes or hand == part:
                    raise ValueError(
                        f"{key}: duplicate logical ID or overlapping eef part"
                    )
                routes[name] = uid, hand
                hands[name] = key
        object.__setattr__(self, "routes", MappingProxyType(routes))
        object.__setattr__(self, "cameras", MappingProxyType(cameras))
        object.__setattr__(self, "end_effectors", MappingProxyType(hands))
        object.__setattr__(
            self, "robot_uids", frozenset(uid for uid, _ in routes.values())
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> CalibrationBinding:
        return self

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Return an independent mapping suitable for the Gym binding parameter."""
        result = {
            key: dict(robot_uid=uid, part=part)
            for key, (uid, part) in self.routes.items()
            if key not in self.end_effectors
        }
        for key, uid in self.cameras.items():
            result[key]["camera_uid"] = uid
        for name, key in self.end_effectors.items():
            result[key]["eef"] = {"id": name, "part": self.routes[name][1]}
        return result
