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

"""Finite object-space detours with simultaneous projection of all carriers."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np

from embodichain.lab.sim.motion._budget import _planning_call

if TYPE_CHECKING:
    from ._avoidance_world import _World

__all__: list[str] = []


def _smooth(count: int) -> np.ndarray:
    u = np.linspace(0.0, 1.0, count)
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


def _offsets(direction: np.ndarray) -> np.ndarray:
    """Try level transport first, followed by overhead and sideways detours."""
    up = np.array([0.0, 0.0, 1.0])
    side = np.cross(direction, up)
    length = np.linalg.norm(side)
    if length < 1e-8:
        side = np.array([1.0, 0.0, 0.0])
        up = np.array([0.0, 1.0, 0.0])
    else:
        side /= length
    axes = np.stack((up, side, -side, up + side, up - side, -up))
    heights = np.array([0.06, 0.12, 0.18, 0.24, 0.32, 0.42])
    return np.vstack((np.zeros(3), (heights[:, None, None] * axes).reshape(-1, 3)))


class _SharedPath:
    """Solve a closed chain in the physical coordinates of one selected arena.

    Each grasp contributes a six-dimensional residual. A single least-squares
    update moves just the requested joints, even with several robot roots.
    FK and collision checks still include every link in the arena.
    """

    def __init__(
        self,
        world: _World,
        body: str,
        cols: np.ndarray,
        step_limit: np.ndarray,
        dt: float,
        resolution: float,
        budget: int,
        acceleration_limit: float | None,
    ) -> None:
        self.world = world
        self.body = body
        self.cols = cols
        self.step_limit = step_limit
        self.dt = dt
        self.resolution = resolution
        self.budget = budget
        self.acceleration_step = (
            np.inf if acceleration_limit is None else acceleration_limit * dt**2
        )
        owners = {world._bindings[s][0] for s in world.attachments[body]}
        self.chains = [world.chains[owner] for owner in sorted(owners)]
        self.links = []
        for spec, relative in world.attachments[body].items():
            owner, frame = world._bindings[spec]
            chain = world.chains[owner]
            # An arbitrary subset of the combined columns can belong to a
            # given native chain. Never match names across native robots.
            _, local, dest = np.intersect1d(chain.columns, cols, return_indices=True)
            self.links.append(
                (
                    chain,
                    frame,
                    local,
                    dest,
                    world.roots[owner].inverse(),
                    relative.inverse(),
                )
            )
        self.jacobian = np.zeros((len(self.links) * 6, len(cols)))
        self.errors = np.empty((len(self.links), 6))
        self.damping = np.eye(len(cols)) * 1.0e-6

    @_planning_call("check")
    def _project(self, q: np.ndarray, target: Any) -> bool:
        import pinocchio as pin

        for _ in range(12):
            for chain in self.chains:
                pin.computeJointJacobians(chain.model, chain.data, q[chain.columns])
            for i, (chain, frame, local, dest, base, grasp) in enumerate(self.links):
                jac = pin.getFrameJacobian(chain.model, chain.data, frame, pin.LOCAL)
                pin.updateFramePlacement(chain.model, chain.data, frame)
                current = chain.data.oMf[frame]
                self.errors[i] = pin.log6(
                    current.inverse() * base * target * grasp
                ).vector
                self.jacobian[6 * i : 6 * i + 6, dest] = jac[:, local]
            if np.max(np.abs(self.errors)) < 1.0e-5:
                return True
            j = self.jacobian
            delta = np.linalg.solve(j.T @ j + self.damping, j.T @ self.errors.ravel())
            q[self.cols] += delta / max(1.0, np.abs(delta).max() / 0.15)
            self.world.expand(q)
        return False

    def joint_route(
        self, current: np.ndarray, endpoints: np.ndarray, count: int
    ) -> np.ndarray | None:
        """Reach an exact group joint target without breaking an existing grasp."""
        poses = []
        configs = []
        for endpoint in endpoints:
            q = current.copy()
            q[self.cols] = endpoint
            self.world.expand(q)
            self.world._place_robots(q)
            pose = self.world.load_pose(self.body)
            if pose is None:
                return None
            poses.append(pose.homogeneous.copy())
            configs.append(q)
        path = self.route(
            configs[0],
            poses[0],
            poses[1],
            lift=0,
            move=count,
            height=0.0,
            offset=0,
            joint_goal=configs[1],
        )
        return None if path is None else path[:, self.cols]

    def route(
        self,
        start: np.ndarray,
        initial: np.ndarray,
        goal: np.ndarray,
        *,
        lift: int,
        move: int,
        height: float,
        offset: int,
        joint_goal: np.ndarray | None = None,
        force_check: Callable[[np.ndarray], bool] | None = None,
    ) -> np.ndarray | None:
        """Project each sample on the same rigid path, including delayed motion."""
        import pinocchio as pin

        world = self.world
        if move < 2 or lift == 1:
            return None
        path = np.empty((lift + move, len(start)))
        poses = None if force_check is None else np.empty((lift + move, 4, 4))
        orientation = initial[:3, :3]
        rotation = pin.log3(orientation.T @ goal[:3, :3])
        origin = initial[:3, 3]
        raised = origin + np.array([0.0, 0.0, height if lift else 0.0])
        travel = goal[:3, 3] - raised
        last = start
        for i, t in enumerate(_smooth(lift)):
            pose = pin.SE3(orientation, origin + (raised - origin) * t)
            if not self._sample(path, i, last, pose, offset):
                return None
            last = path[i]
            if poses is not None:
                poses[i] = pose.homogeneous
        # Keep the established segment lengths and common control clock.
        # Delays consume part of the motion window and must still pass caps.
        attempts = 0
        for wait in ([0, move // 6, move // 3] if world.moving and move >= 6 else [0]):
            u = np.concatenate((np.zeros(wait), _smooth(move - wait)))
            for detour in _offsets(travel):
                if attempts >= self.budget:
                    return None
                attempts += 1
                prior = last
                for i, t in enumerate(u, start=lift):
                    xyz = raised + t * travel + detour * (1 - (2 * t - 1) ** 4)
                    pose = pin.SE3(orientation @ pin.exp3(t * rotation), xyz)
                    seed = None
                    if joint_goal is not None:
                        # Preserve redundant joints and endpoints exactly. Correct
                        # only the interior samples back onto the grasp manifold.
                        seed = start + t * (joint_goal - start)
                        if i == len(path) - 1:
                            seed = joint_goal
                    if not self._sample(path, i, prior, pose, offset, seed):
                        break
                    prior = path[i]
                    if poses is not None:
                        poses[i] = pose.homogeneous
                else:
                    if force_check is None or force_check(poses):
                        return path
        return None

    def _sample(
        self,
        path: np.ndarray,
        i: int,
        prior: np.ndarray,
        pose: Any,
        offset: int,
        seed: np.ndarray | None = None,
    ) -> bool:
        q = path[i]
        q[:] = prior if seed is None else seed
        exact = seed is not None and i in {0, len(path) - 1}
        if not exact and not self._project(q, pose):
            return False
        step = q[self.cols] - prior[self.cols]
        previous = prior[self.cols] - path[i - 2, self.cols] if i >= 2 else 0.0
        if (
            np.any(np.abs(step) > self.step_limit + 1.0e-6)
            or np.any(np.abs(step - previous) > self.acceleration_step + 1.0e-6)
            or (
                i == len(path) - 1
                and np.any(np.abs(step) > self.acceleration_step + 1.0e-6)
            )
        ):
            return False
        return self.world.edge(
            prior, q, self.resolution, (offset + i) * self.dt, self.dt
        )
