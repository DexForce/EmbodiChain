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

"""Scene, control and observation shared by the differentiable Shadow hand tasks.

Quaternions are ``(x, y, z, w)`` as in :mod:`embodichain.utils.math`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import gymnasium as gym
import numpy as np
import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_hand import (
    HandChain,
)
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.sim.cfg import RobotCfg
from embodichain.lab.sim.objects import Robot
from embodichain.utils.math import quat_apply, quat_conjugate, quat_mul

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["SHADOW_HAND_URDF", "SHADOW_JOINTS", "DiffShadowEnv", "tilt_quat"]

_CONFIGS = (
    Path(__file__).resolve().parent.parent / "configs" / "free_object_manipulation"
)
#: One right Shadow hand with box and capsule collision shapes.
SHADOW_HAND_URDF = _CONFIGS / "diff_shadow_reorient" / "shadow_hand.urdf"

#: Joints of one hand in model order, without the ``rh_`` prefix.
SHADOW_JOINTS: tuple[str, ...] = (
    "WRJ2",
    "WRJ1",
    *(f"{finger}J{i}" for finger in ("FF", "MF", "RF") for i in (4, 3, 2, 1)),
    *(f"LFJ{i}" for i in (5, 4, 3, 2, 1)),
    *(f"THJ{i}" for i in (5, 4, 3, 2, 1)),
)
_TIPS: tuple[str, ...] = tuple(
    f"{finger}_link_3" for finger in ("index", "middle", "ring", "little", "thumb")
)
#: Middle joint of each finger whose middle and distal joints share one motor.
_COUPLED: tuple[int, ...] = (4, 8, 12, 17)
#: Motors of one hand: sixteen single joints and four coupled joint pairs.
_MOTORS = 20


def tilt_quat(
    count: int, device: torch.device, rng: torch.Generator | None
) -> torch.Tensor:
    """Sample orientations turned about the y axis and then about the x axis.

    Both angles are uniform over a full turn, as in the Isaac Lab Shadow hand
    tasks. The result is not uniform over all orientations.

    Args:
        count: Number of orientations.
        device: Device of the result.
        rng: Generator of the sample, or None for the global generator.

    Returns:
        Quaternions shaped ``(count, 4)``.
    """
    half = math.pi * (
        torch.rand((count, 2), dtype=torch.float32, device=device, generator=rng) - 0.5
    )
    (sx, sy), (cx, cy) = half.sin().unbind(1), half.cos().unbind(1)
    return torch.stack((sx * cy, cx * sy, sx * sy, cx * cy), dim=1)


class DiffShadowEnv(DifferentiableEnv):
    """Fixed-base Shadow hands holding one free object.

    Each hand has 24 position-controlled joints driven by 20 motors. The middle
    and distal joint of the four fingers share a motor: both joints receive the
    motor command minus the angle of the other joint, so the motor sets the sum
    of the two angles the way the tendon of the real hand does. That feedback
    is evaluated at every physics interval.

    Subclasses name the hands, the URDF and the object start, and implement the
    task memory, the observation and the transition outcome.
    """

    _supports_replay = True
    _interval_control = True

    #: Registered environment id, for error messages.
    _ENV_ID: ClassVar[str] = ""
    #: URDF holding every hand of the scene under one static base link.
    _URDF: ClassVar[Path] = SHADOW_HAND_URDF
    #: Joint and link name prefix of each hand.
    _SIDES: ClassVar[tuple[str, ...]] = ("",)
    #: Object position at reset, in the base frame.
    _OBJECT_START: ClassVar[tuple[float, float, float]] = (0.0, -0.39, 0.6)
    #: Length of the observation vector.
    _OBSERVATION_SIZE: ClassVar[int] = 0
    #: Velocity feedback of the coupled joints, in seconds.
    _COUPLING_RATE: ClassVar[float] = 0.1
    #: Upper command of a coupled motor, the sum of both joint angles, in radians.
    _COUPLED_RANGE: ClassVar[float] = 3.1415

    def _declare_robot(self, **kwargs: Any) -> Robot:
        if not self._managed or self.cfg.differentiation.mode != "dynamics":
            raise ValueError(
                f"{self._ENV_ID} requires managed dynamics differentiation."
            )
        robot_cfg = self.cfg.robot
        assert isinstance(robot_cfg, RobotCfg)
        if (
            robot_cfg.source is not None
            or robot_cfg.urdf_cfg is not None
            or robot_cfg.fpath
        ):
            raise ValueError(f"{self._ENV_ID} owns its Shadow hand URDF.")
        robot_cfg.fpath = str(self._URDF)
        return super()._declare_robot(**kwargs)

    def _setup_robot(self, **kwargs: Any) -> Robot:
        del kwargs
        self.active_joint_ids = list(range(self.robot.dof))
        self.single_action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(_MOTORS * len(self._SIDES),),
            dtype=np.float32,
        )
        self.single_observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self._OBSERVATION_SIZE,),
            dtype=np.float32,
        )
        return self.robot

    def _setup_differentiation(self) -> None:
        view = self.dynamics_view
        hands = len(self._SIDES)
        joints = tuple(f"{side}rh_{j}" for side in self._SIDES for j in SHADOW_JOINTS)
        if view.controlled_joints != joints:
            raise ValueError(
                f"{self._ENV_ID} drives the joints of each hand in model order."
            )
        self._joints = joints
        self._nq = view.nq
        self._hand_q = view.joint_qpos_indices(joints)
        self._hand_v = view.joint_dof_indices(joints)
        self._low, self._high = view.joint_limits(joints)
        self._mid = 0.5 * (self._low + self._high)
        self._span = 0.5 * (self._high - self._low)
        self._object_q, self._object_v, _ = view.free_joint_addresses()
        self._origins = view.world_origins(0)
        self._chain = HandChain(
            self._URDF,
            tuple(side + tip for side in self._SIDES for tip in _TIPS),
            joints,
            self.device,
        )
        self._object_start = torch.tensor(
            self._OBJECT_START, dtype=torch.float32, device=self.device
        )

        # Motor of each joint, the other joint of its coupled pair, and the
        # joint that gives each motor its command range.
        count = len(SHADOW_JOINTS)
        paired = {k for c in _COUPLED for k in (c, c + 1)}
        single = [k for k in range(count) if k not in paired]
        motor, other, coupled, leader = [], [], [], []
        for hand in range(hands):
            first, base = _MOTORS * hand, count * hand
            hand_motor, hand_other = [0] * count, [0] * count
            hand_coupled = [0.0] * count
            for j, k in enumerate(single):
                hand_motor[k] = first + j
            for j, k in enumerate(_COUPLED):
                hand_motor[k] = hand_motor[k + 1] = first + len(single) + j
                hand_other[k], hand_other[k + 1] = base + k + 1, base + k
                hand_coupled[k] = hand_coupled[k + 1] = 1.0
            motor += hand_motor
            other += hand_other
            coupled += hand_coupled
            leader += [base + k for k in (*single, *_COUPLED)]
        index = torch.tensor(leader, dtype=torch.long, device=self.device)
        low, high = self._low[index], self._high[index].clone()
        high.view(hands, _MOTORS)[:, len(single) :] = self._COUPLED_RANGE
        self._command_mid = 0.5 * (low + high)
        self._command_span = 0.5 * (high - low)
        self._motor = torch.tensor(motor, dtype=torch.long, device=self.device)
        self._other = torch.tensor(other, dtype=torch.long, device=self.device)
        self._coupled = torch.tensor(coupled, dtype=torch.float32, device=self.device)

    def _random(
        self, count: int, width: int, rng: torch.Generator | None
    ) -> torch.Tensor:
        return torch.rand(
            (count, width), dtype=torch.float32, device=self.device, generator=rng
        )

    def _initial_physical_state(
        self,
        ids: torch.Tensor,
        rng: torch.Generator | None,
        base: FunctionalSolverState,
    ) -> FunctionalSolverState | None:
        del ids, base
        n = self.num_envs
        st = self.dynamics_view.empty_mujoco_state()
        target = self._low + self._random(n, len(self._joints), rng) * (
            self._high - self._low
        )
        st[:, self._hand_q] = 0.2 * target
        oq = self._object_q
        st[:, oq : oq + 3] = (
            self._origins + self._object_start + 0.02 * self._random(n, 3, rng) - 0.01
        )
        # The free joint stores (w, x, y, z).
        st[:, oq + 3 : oq + 7] = tilt_quat(n, self.device, rng).roll(1, dims=-1)
        return self._functional_state_from_mujoco(st)

    def _map_interval_action(
        self,
        state: FunctionalSolverState,
        action: torch.Tensor,
        task: dict[str, torch.Tensor],
        interval: int,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        del interval
        x = self.dynamics_view.mujoco_state(state)
        q = x[:, self._hand_q]
        v = x[:, self._nq :][:, self._hand_v]
        command = self._command_mid + self._command_span * action.clamp(-1.0, 1.0)
        feedback = q.index_select(1, self._other) + self._COUPLING_RATE * (
            v.index_select(1, self._other)
        )
        target = command.index_select(1, self._motor) - self._coupled * feedback
        return {"target": target}, task

    def _object(
        self, state: FunctionalSolverState
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Object position in the base frame, orientation and full state."""
        x = self.dynamics_view.mujoco_state(state)
        oq = self._object_q
        position = x[:, oq : oq + 3] - self._origins
        # The free joint stores (w, x, y, z).
        return position, x[:, oq + 3 : oq + 7].roll(-1, dims=-1), x

    def _hand_features(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Scaled joint positions and velocities, and fingertip poses and twists.

        Args:
            x: Full state from :meth:`_object`.

        Returns:
            Joint positions ``(B, J)`` scaled to the joint range, joint
            velocities ``(B, J)``, fingertip positions ``(B, T, 3)``, fingertip
            orientations ``(B, T, 4)`` and fingertip linear and angular
            velocities ``(B, T, 6)``, with the joints and fingertips of each
            hand in turn.
        """
        hand_q = x[:, self._hand_q]
        hand_v = x[:, self._nq :][:, self._hand_v]
        tip_pos, tip_quat, tip_linear, tip_angular = self._chain.tips(hand_q, hand_v)
        return (
            (hand_q - self._mid) / self._span,
            0.2 * hand_v,
            tip_pos,
            tip_quat,
            torch.cat((tip_linear, tip_angular), dim=-1),
        )

    def _object_features(
        self,
        x: torch.Tensor,
        position: torch.Tensor,
        quat: torch.Tensor,
        target_position: torch.Tensor,
        target_quat: torch.Tensor,
    ) -> torch.Tensor:
        """Object state, target pose and orientation error, shaped ``(B, 24)``."""
        ov = self._nq + self._object_v
        return torch.cat(
            (
                position,
                quat,
                x[:, ov : ov + 3],
                # The free joint stores the angular velocity in the object frame.
                0.2 * quat_apply(quat, x[:, ov + 3 : ov + 6]),
                target_position,
                target_quat,
                quat_mul(quat, quat_conjugate(target_quat)),
            ),
            dim=1,
        )
