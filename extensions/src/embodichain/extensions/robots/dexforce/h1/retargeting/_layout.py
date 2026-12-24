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

"""Free-joint archive dimensions and geometry checks for H1 retargeting."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from ...._motion import load_tracking_profile

if TYPE_CHECKING:
    import mujoco as mj

__all__: list[str] = []


_PROFILE = load_tracking_profile("dexforce/h1")
JOINTS = _PROFILE.joint_names
PAD_RADIUS = _PROFILE.foot_pad_radius
FPS = 50
DT = 1 / FPS
STEPS_PER_CONTROL = 4
PHYSICS_DT = DT / STEPS_PER_CONTROL
ROOT_Q = 7
ROOT_V = 6
DOF = len(JOINTS)
NQ = ROOT_Q + DOF
NV = ROOT_V + DOF
JOINT_V = slice(NQ + ROOT_V, NQ + NV)


def validate_model(model: mj.MjModel) -> None:
    """Check the compiled floating H1 layout used by the archive converter."""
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
        mj.mjtGeom.mjGEOM_SPHERE: len(_PROFILE.feet) * len(_PROFILE.foot_pad_centers),
    }
    if shapes != expected:
        raise ValueError("Unexpected H1 retargeting geometry")
    foot_pads(model)


def foot_pads(model: mj.MjModel) -> tuple[list[int], np.ndarray]:
    """Resolve ankle bodies and verify their common local contact geometry."""
    import mujoco as mj

    feet = [model.body(f"arena_0_{name}").id for name in _PROFILE.feet]
    centers = np.asarray(_PROFILE.foot_pad_centers)
    for foot in feet:
        mask = model.geom_bodyid == foot
        if (
            mask.sum() != len(centers)
            or not (model.geom_type[mask] == mj.mjtGeom.mjGEOM_SPHERE).all()
            or not np.allclose(model.geom_size[mask, 0], _PROFILE.foot_pad_radius)
            or not np.allclose(model.geom_pos[mask], centers)
        ):
            raise ValueError("Foot geometry differs from the tracking profile")
    return feet, centers
