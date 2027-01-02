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

"""Differentiable Allegro hand cube reorientation, following the Isaac Lab task."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import numpy as np
import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_hand import (
    HandChain,
    quat_angle,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks._smooth_reward import (
    soft_gate,
)
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.objects import Robot
from embodichain.utils.math import quat_apply, quat_conjugate, quat_mul

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffAllegroReorientEnv"]

_ALLEGRO_URDF = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "free_object_manipulation"
    / "diff_allegro_reorient"
    / "allegro_hand.urdf"
)


def _tilt(
    shape: tuple[int, ...], device: torch.device, rng: torch.Generator | None
) -> torch.Tensor:
    """Sample the orientations of the source task as ``(x, y, z, w)`` quaternions.

    Each is a turn about the y axis followed by a turn about the x axis, both by
    angles uniform in [-pi, pi].
    """
    half = math.pi * (
        torch.rand((*shape, 2), dtype=torch.float32, device=device, generator=rng) - 0.5
    )
    (sx, sy), (cx, cy) = half.sin().unbind(-1), half.cos().unbind(-1)
    return torch.stack((sx * cy, cx * sy, sx * sy, cx * cy), dim=-1)


@register_env(
    "DiffAllegroReorient-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffAllegroReorientEnv(DifferentiableEnv):
    """Turn a cube held in a palm-up Allegro hand to a sequence of target orientations.

    The hand and cube follow the Isaac Lab Allegro cube task with convex collision
    hulls: sixteen position-controlled joints, a 7.2 cm cube and a new target
    orientation each time the cube comes within 0.2 rad of the current one. Start
    and target orientations are turns about the x and y axes, as in that task.
    The episode ends when the cube leaves the hand. An episode counts as a success
    when at least three targets are reached and the cube is never dropped.

    The default reward differs from the source reward in three places: the
    bonus for a reached target is paid as credit for getting close to it, a
    constant is added for each control step the cube stays in the hand, and the
    sum is scaled by the control step. ``env.extensions.isaaclab_reward``
    selects the reward of the Isaac Lab direct task.
    """

    _supports_replay = True

    _FINGERS: tuple[str, ...] = ("index", "middle", "ring", "thumb")
    #: Cube position the reward holds the cube at, in the hand base frame.
    _ANCHOR: tuple[float, float, float] = (0.0, -0.17, 0.52)
    #: Cube position at reset, in the hand base frame.
    _CUBE_START: tuple[float, float, float] = (0.0, -0.17, 0.56)
    #: Joint position the reset perturbs, for joints that do not start at zero.
    _HOME: dict[str, float] = {"thumb_joint_0": 0.28}
    #: Sign of each fingertip quaternion in the observation. The body frames of
    #: the source model compose to the negated quaternion of the same rotation
    #: for three fingers, and the observation keeps that convention.
    _TIP_QUAT_SIGNS: tuple[float, ...] = (-1.0, -1.0, -1.0, 1.0)
    #: Orientation error below which a target counts as reached, in radians.
    _REACHED: float = 0.2
    #: Distance from the anchor at which the cube counts as dropped, in metres.
    _DROPPED: float = 0.24
    #: Reward for each control step the cube stays in the hand, in the units of
    #: the source reward. A cube at rest lies 3 to 9 cm from the anchor, where the
    #: distance term outweighs the orientation term, so that without this term
    #: an episode scores higher by dropping the cube at once than by holding it.
    _HELD: float = 1.0
    #: Targets reached in one episode for the episode to count as a success.
    _SUCCESS_TARGETS: int = 3
    #: Targets drawn per episode; the sequence repeats after the last one.
    _TARGETS_PER_EPISODE: int = 64

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                "DiffAllegroReorient-v1 requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError("DiffAllegroReorient-v1 owns its Allegro hand URDF.")
        robot_cfg.fpath = str(_ALLEGRO_URDF)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(16,), dtype=np.float32
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(124,), dtype=np.float32
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        joints = tuple(f"{f}_joint_{i}" for f in self._FINGERS for i in range(4))
        if view.controlled_joints != joints:
            raise ValueError(
                "DiffAllegroReorient-v1 drives the sixteen hand joints in finger order."
            )
        self._nq = view.nq
        self._hand_q = view.joint_qpos_indices(joints)
        self._hand_v = view.joint_dof_indices(joints)
        low, high = view.joint_limits(joints)
        self._low, self._high = low, high
        self._mid = 0.5 * (low + high)
        self._span = 0.5 * (high - low)
        self._cube_q, self._cube_v, _ = view.free_joint_addresses()
        self._origins = view.world_origins(0)
        self._chain = HandChain(
            _ALLEGRO_URDF,
            tuple(f"{f}_link_3" for f in self._FINGERS),
            joints,
            self.device,
        )

        def new(values: Any) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float32, device=self.device)

        self._anchor = new(self._ANCHOR).expand(self.num_envs, 3)
        self._cube_start = new(self._CUBE_START)
        self._home = new([self._HOME.get(j, 0.0) for j in joints])
        self._tip_signs = new(self._TIP_QUAT_SIGNS).view(1, -1, 1)
        self._isaaclab_reward = bool(
            (self.cfg.extensions or {}).get("isaaclab_reward", False)
        )

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base

        def random(width: int) -> torch.Tensor:
            return torch.rand(
                (self.num_envs, width),
                dtype=torch.float32,
                device=self.device,
                generator=rng,
            )

        st = self.dynamics_view.empty_mujoco_state()
        target = self._low + random(16) * (self._high - self._low)
        st[:, self._hand_q] = self._home + 0.2 * (target - self._home)
        cq = self._cube_q
        st[:, cq : cq + 3] = self._origins + self._cube_start + 0.02 * random(3) - 0.01
        # The free joint stores (w, x, y, z).
        st[:, cq + 3 : cq + 7] = _tilt((self.num_envs,), self.device, rng).roll(
            1, dims=-1
        )
        return self._functional_state_from_mujoco(st)

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        count = int(ids.numel())

        def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return torch.zeros((count, *shape), dtype=dtype, device=self.device)

        return {
            "targets": _tilt((count, self._TARGETS_PER_EPISODE), self.device, rng),
            "target_index": zeros(dtype=torch.long),
            "reached": zeros(dtype=torch.long),
            "steps": zeros(dtype=torch.long),
            "prev_action": zeros(16),
        }

    def _map_action(
        self, state: FunctionalSolverState, action: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        del state
        return {"target": self._mid + self._span * action.clamp(-1.0, 1.0)}

    def _target(self, task: dict[str, torch.Tensor]) -> torch.Tensor:
        index = task["target_index"] % self._TARGETS_PER_EPISODE
        return task["targets"].gather(1, index.view(-1, 1, 1).expand(-1, 1, 4))[:, 0]

    def _cube(
        self, state: FunctionalSolverState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cube position in the hand base frame, orientation and full state."""
        x = self.dynamics_view.mujoco_state(state)
        cq = self._cube_q
        position = x[:, cq : cq + 3] - self._origins
        # The free joint stores (w, x, y, z).
        return position, x[:, cq + 3 : cq + 7].roll(-1, dims=-1), x

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        position, quat, x = self._cube(state)
        q, v = x[:, : self._nq], x[:, self._nq :]
        hand_q, hand_v = q[:, self._hand_q], v[:, self._hand_v]
        cv = self._cube_v
        target = self._target(task)
        tip_pos, tip_quat, tip_linear, tip_angular = self._chain.tips(hand_q, hand_v)
        # Terms in the order of the source task's full observation.
        return torch.cat(
            (
                (hand_q - self._mid) / self._span,
                0.2 * hand_v,
                position,
                quat,
                v[:, cv : cv + 3],
                # The free joint stores the angular velocity in the cube frame.
                0.2 * quat_apply(quat, v[:, cv + 3 : cv + 6]),
                self._anchor,
                target,
                quat_mul(quat, quat_conjugate(target)),
                tip_pos.flatten(1),
                (tip_quat * self._tip_signs).flatten(1),
                torch.cat((tip_linear, tip_angular), dim=-1).flatten(1),
                task["prev_action"],
            ),
            dim=1,
        )

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: dict[str, torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, Any],
    ]:
        # Both angles refer to the target at the start of this control step.
        target = self._target(task)
        before = quat_angle(self._cube(previous)[1], target)
        position, quat, _ = self._cube(successor)
        angle = quat_angle(quat, target)
        distance = (position - self._anchor).norm(dim=1)

        steps = task["steps"] + 1
        terminated = (distance > self._DROPPED).detach()
        truncated = steps >= self.max_episode_steps
        done = terminated | truncated
        near = (angle < self._REACHED).detach()
        hit = near & ~done
        if self._isaaclab_reward:
            # Reward of the Isaac Lab direct task. The bonus is also paid on the
            # step that ends an episode, and the sum is not scaled by the control
            # step.
            reward = (
                (angle + 0.1).reciprocal()
                + 250.0 * (angle <= self._REACHED).float()
                - 10.0 * distance
                - 0.0002 * action.square().sum(dim=1)
            )
        else:
            # Credit for getting close to the target, completed when it is reached.
            closeness = torch.where(
                hit, torch.ones_like(angle), soft_gate(angle, 0.4, self._REACHED)
            )
            reward = (
                (angle + 0.1).reciprocal()
                + 250.0 * (closeness - soft_gate(before, 0.4, self._REACHED))
                - 10.0 * distance
                - 0.0002 * action.square().sum(dim=1)
                + self._HELD * (~terminated).float()
            ) / 30.0

        reached = task["reached"] + hit.long()
        next_task = {
            "targets": task["targets"],
            # A finished episode keeps its target for the terminal observation.
            "target_index": task["target_index"] + hit.long(),
            "reached": reached,
            "steps": steps,
            "prev_action": action,
        }
        info: dict[str, Any] = {
            "angle": angle.detach(),
            "distance": distance.detach(),
            "reached": reached.float(),
            "success": (reached >= self._SUCCESS_TARGETS) & ~terminated,
        }
        return reward, terminated, truncated, next_task, info
