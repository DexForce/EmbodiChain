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

"""H1 50 Hz tracking calibration, in actuator order for the floating torso model."""

from __future__ import annotations

from typing import NamedTuple

__all__: list[str] = []


class _Drive(NamedTuple):
    stiffness: float
    damping: float
    armature: float
    scale: float
    rest: float = 0.0


# SI units. Shoulder roll is mirrored, whereas elbow flexion has equal signs.
_SMALL = _Drive(16.747, 1.066, 0.00424198, 0.313)
_MEDIUM = _Drive(54.224, 3.452, 0.0137351, 0.207)
_LARGE = _Drive(176.421, 11.231, 0.044688, 0.213)
_DRIVES = {"head_z": _SMALL, "head_y": _SMALL}
for _side in ("l", "r"):
    _DRIVES.update(
        {
            f"{_side}_shoulder_y": _MEDIUM._replace(rest=0.2),
            f"{_side}_shoulder_x": _MEDIUM._replace(rest=0.2 if _side == "l" else -0.2),
            f"{_side}_shoulder_z": _SMALL,
            f"{_side}_elbow_y": _MEDIUM._replace(rest=0.6),
            f"{_side}_wrist_x": _SMALL,
            f"{_side}_wrist_y": _SMALL,
            f"{_side}_wrist_z": _SMALL,
        }
    )
_DRIVES.update(
    waist_y=_Drive(108.448, 6.904, 0.0274702, 0.207),
    waist_x=_Drive(162.672, 10.356, 0.0412054, 0.154),
    waist_z=_LARGE,
)
for _side in ("l", "r"):
    _DRIVES.update(
        {
            f"{_side}_hip_y": _LARGE._replace(rest=-0.3),
            f"{_side}_hip_x": _LARGE,
            f"{_side}_hip_z": _MEDIUM,
            f"{_side}_knee_y": _LARGE._replace(rest=0.6),
            f"{_side}_ankle_y": _Drive(33.493, 2.132, 0.00848397, 0.299, -0.3),
            f"{_side}_ankle_x": _Drive(21.771, 1.386, 0.00551458, 0.172),
        }
    )
JOINTS = tuple(name + "_joint" for name in _DRIVES)
REST = tuple(d.rest for d in _DRIVES.values())
SCALES = tuple(d.scale for d in _DRIVES.values())
TRACKED_LINKS = (
    "torso_link",
    "waist_z_link",
    "head_y_link",
    *(
        f"{side}_{part}_link"
        for group in (
            ("hip_x", "hip_z", "knee_y", "ankle_y", "ankle_x"),
            ("shoulder_x", "shoulder_z", "elbow_y", "wrist_y", "wrist_z"),
        )
        for side in ("l", "r")
        for part in group
    ),
)


def drives() -> dict[str, dict[str, float]]:
    """Return independent name-based PD and rotor-inertia maps."""
    return {
        field: {name + "_joint": getattr(d, field) for name, d in _DRIVES.items()}
        for field in ("stiffness", "damping", "armature")
    }
