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

"""MuJoCo contact queries and fixed-root joint projection for the H1."""

from __future__ import annotations

from typing import NamedTuple

import mujoco as mj
import numpy as np

from ._model import DOF, HEAD, NQ, NV, ROOT_Q, ROOT_V, SIDES, WAIST

__all__: list[str] = []


class _Geometry(NamedTuple):
    depth: np.ndarray
    pair: np.ndarray
    floor: np.ndarray
    ankles: np.ndarray


class Projector:
    """Reuse MuJoCo scratch data for one clip, without advancing simulation time."""

    def __init__(self, model: mj.MjModel) -> None:
        self.model = model
        self.data = mj.MjData(model)
        self.bounds = model.jnt_range[1:] + [0.003, -0.003]
        self.projection_bounds = model.jnt_range[1:] + [0.001, -0.001]
        self.feet = [model.body(f"arena_0_{s}_ankle_x_link").id for s in "lr"]
        pads = [model.geom_bodyid == foot for foot in self.feet]
        if (model.nq, model.nv) != (NQ, NV) or any(
            mask.sum() != 10
            or not (model.geom_type[mask] == mj.mjtGeom.mjGEOM_SPHERE).all()
            or not np.allclose(model.geom_size[mask, 0], 0.005)
            for mask in pads
        ):
            raise ValueError("Expected ten 5 mm spherical pads on each H1 foot")
        self.pads = model.geom_pos[pads[0]]
        if not np.allclose(self.pads, model.geom_pos[pads[1]]):
            raise ValueError("Expected matching H1 foot pad layouts")
        # Joint indices in the verified H1 layout. The torso has no scalar joint.
        self.joint = model.body_jntadr - 1
        # Prefer moving arms over disturbing the stance or the waist.
        self.inverse_weights = np.ones(DOF)
        self.inverse_weights[HEAD] = 0.12
        self.inverse_weights[WAIST] = 0.03
        for side in SIDES:
            self.inverse_weights[side.leg] = 0.075
        self.delta = np.empty(DOF)
        self.j0 = np.empty((3, model.nv))
        self.j1 = np.empty_like(self.j0)
        self.robot = np.flatnonzero(model.geom_bodyid)
        self.radius = model.geom_size[self.robot, 0]
        self.half_length = np.where(
            model.geom_type[self.robot] == mj.mjtGeom.mjGEOM_CAPSULE,
            model.geom_size[self.robot, 1],
            0.0,
        )

    def _separate(self, pose: np.ndarray, iterations: int) -> tuple[float, int, int]:
        """Project contacts along relative point Jacobians, keeping the root fixed."""
        model, data = self.model, self.data
        delta = self.delta
        for step in range(iterations + 1):
            data.qpos[:] = pose
            mj.mj_fwdPosition(model, data)
            delta.fill(0)
            worst = (0.0, -1, -1)
            for c in data.contact:
                b0, b1 = model.geom_bodyid[c.geom]
                if b0 == 0 or b1 == 0:
                    continue
                if -c.dist > worst[0]:
                    worst = (-c.dist, self.joint[b0], self.joint[b1])
                if step == iterations or c.dist >= 0.0006:
                    continue
                mj.mj_jac(model, data, self.j0, None, c.pos, b0)
                mj.mj_jac(model, data, self.j1, None, c.pos, b1)
                row = (self.j1[:, ROOT_V:] - self.j0[:, ROOT_V:]).T @ c.frame[:3]
                direction = self.inverse_weights * row
                residual = 0.0006 - c.dist - row @ delta
                if residual > 0:
                    delta += direction * (residual / (row @ direction + 1e-5))
            if step == iterations or worst[0] < 1.0e-5 or delta @ delta < 1.0e-13:
                return worst
            scale = 0.92 * min(1.0, 0.13 / abs(delta).max())
            pose[ROOT_Q:] = np.clip(
                pose[ROOT_Q:] + scale * delta,
                *self.projection_bounds.T,
            )
        raise RuntimeError("Invalid projection count")

    def project(self, x: np.ndarray, iterations: int) -> None:
        """Correct only the joints. Skip the floor and ankle buffers in these passes."""
        for pose in x:
            self._separate(pose, iterations)

    def evaluate(self, x: np.ndarray) -> _Geometry:
        """Measure self-contact, lowest collider height and ankle positions."""
        depth = np.empty(len(x))
        pair = np.empty((len(x), 2), dtype=int)
        height = np.empty((len(x), len(self.robot)))
        tilt = np.empty_like(height)
        ankles = np.empty((len(x), 2, 3))
        for i, pose in enumerate(x):
            depth[i], pair[i, 0], pair[i, 1] = self._separate(pose, 0)
            height[i] = self.data.geom_xpos[self.robot, 2]
            tilt[i] = self.data.geom_xmat[self.robot, 8]
            ankles[i] = self.data.xpos[self.feet]
        floor = (height - self.radius - self.half_length * abs(tilt)).min(axis=1)
        return _Geometry(depth, pair, floor, ankles)
