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

from collections import Counter
from typing import Any, NamedTuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco as mj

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
# The archived poses and the functional training state use the same free joint.
FPS = 50
DT = 1 / FPS
STEPS_PER_CONTROL = 4
PHYSICS_DT = DT / STEPS_PER_CONTROL
ROOT_Q = 7
ROOT_V = 6
DOF = len(JOINTS)
NQ = ROOT_Q + DOF
NV = ROOT_V + DOF
JOINT_Q = slice(ROOT_Q, NQ)
LINEAR_V = slice(NQ, NQ + 3)
ANGULAR_V = slice(NQ + 3, NQ + ROOT_V)
JOINT_V = slice(NQ + ROOT_V, NQ + NV)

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


def prepare_robot(robot: Any, properties: dict[str, dict[str, float]]) -> Any:
    """Apply the calibrated virtual foot pads before building the packed model."""
    from .motion import h1_motion_robot_cfg

    return h1_motion_robot_cfg(
        fpath=robot.fpath, foot_collision="spheres", joint_drive_props=properties
    )


def validate_model(model: mj.MjModel) -> None:
    """Check the compiled floating H1 layout used for conversion and training."""
    import mujoco as mj

    names = tuple(
        model.joint(i).name.removeprefix("arena_0_") for i in range(1, model.njnt)
    )
    if (model.nq, model.nv) != (NQ, NV) or names != JOINTS:
        raise ValueError("Unexpected floating H1 state layout or joint order")
    shapes = Counter(mj.mjtGeom(int(kind)) for kind in model.geom_type)
    expected = {
        mj.mjtGeom.mjGEOM_PLANE: 1,
        mj.mjtGeom.mjGEOM_CAPSULE: 17,
        mj.mjtGeom.mjGEOM_SPHERE: 20,
    }
    if shapes != expected:
        raise ValueError("Expected a plane, 17 H1 capsules and 20 foot pads")
    foot_pads(model)


def foot_pads(model: mj.MjModel) -> tuple[list[int], np.ndarray]:
    """Resolve ankle bodies and verify their common local contact geometry."""
    import mujoco as mj

    feet = [model.body(f"arena_0_{s}_ankle_x_link").id for s in "lr"]
    pads = [model.geom_bodyid == foot for foot in feet]
    if any(
        mask.sum() != 10
        or not (model.geom_type[mask] == mj.mjtGeom.mjGEOM_SPHERE).all()
        or not np.allclose(model.geom_size[mask, 0], 0.005)
        for mask in pads
    ):
        raise ValueError("Expected ten 5 mm spherical pads on each H1 foot")
    left, right = (model.geom_pos[mask] for mask in pads)
    if not np.allclose(left, right):
        raise ValueError("Expected matching H1 foot pad layouts")
    return feet, left
