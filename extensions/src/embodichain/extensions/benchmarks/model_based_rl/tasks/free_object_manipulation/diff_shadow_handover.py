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

"""Differentiable two-hand Shadow ball handover, following the Isaac Lab task."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_shadow import (
    SHADOW_HAND_URDF,
    DiffShadowEnv,
    tilt_quat,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks._smooth_reward import (
    soft_bound,
    soft_gate,
)
from embodichain.lab.gym.utils.registration import register_env

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffShadowHandoverEnv"]


@register_env(
    "DiffShadowHandover-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffShadowHandoverEnv(DiffShadowEnv):
    """Pass a ball back and forth between two Shadow hands that face each other.

    The scene follows the Isaac Lab Shadow hand-over task: two right hands, each
    with 24 joints driven by 20 motors, one policy for both, and a 6.7 cm ball
    that starts in the first hand. The ball is to be held near a point above
    the other hand; after twenty control steps there the point moves to the
    hand the ball came from, and so on. The episode ends when the ball falls.
    An episode counts as a success when the point has moved at least once,
    that is when the ball has been passed and held by the other hand.

    The default reward matches the Isaac Lab single-term exponential reward
    summed over both hands. Setting ``env.extensions.dense_handover`` to true
    enables opt-in smooth differentiable handover shaping (zero-baseline
    potential progress toward the target, receiving-hand fingertip engagement,
    a soft drop barrier, and inside-target hold damping) while keeping the
    evaluation success metric (``passes >= 1``) unchanged.
    """

    _ENV_ID: ClassVar[str] = "DiffShadowHandover-v1"
    _URDF: ClassVar[Path] = (
        SHADOW_HAND_URDF.parents[1] / "diff_shadow_handover" / "shadow_hands.urdf"
    )
    # The hand the ball starts in comes first.
    _SIDES: ClassVar[tuple[str, ...]] = ("right_", "left_")
    _OBJECT_START: ClassVar[tuple[float, float, float]] = (0.0, -0.39, 0.54)
    _OBSERVATION_SIZE: ClassVar[int] = 290

    #: Point the ball is first to be held at, above the second hand, in the base frame.
    _FIRST_TARGET: ClassVar[tuple[float, float, float]] = (0.0, -0.64, 0.54)
    #: Point the ball is to be returned to, above the hand it starts in.
    _SECOND_TARGET: ClassVar[tuple[float, float, float]] = (0.0, -0.36, 0.54)
    #: Distance from the point within which the ball counts as held there, in metres.
    _NEAR: ClassVar[float] = 0.1
    #: Control steps the ball is held at a point before the point moves.
    _HOLD_STEPS: ClassVar[int] = 20
    #: Ball height at which it counts as dropped, in metres.
    _DROPPED_HEIGHT: ClassVar[float] = 0.24

    def _setup_differentiation(self) -> None:
        super()._setup_differentiation()

        def new(values: Any) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float32, device=self.device)

        self._first_target = new(self._FIRST_TARGET)
        self._second_target = new(self._SECOND_TARGET)
        extensions = self.cfg.extensions or {}
        self._isaaclab_reward = bool(extensions.get("isaaclab_reward", False))
        self._dense_handover = bool(extensions.get("dense_handover", False))

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        count = int(ids.numel())
        return {
            # Orientation shown to the policy; the task rewards position only.
            "goal": tilt_quat(count, self.device, rng),
            # Steps held at the current point, counted over both points in turn.
            "progress": torch.zeros(count, dtype=torch.float32, device=self.device),
            "passes": torch.zeros(count, dtype=torch.long, device=self.device),
            "prev_action": torch.zeros(
                (count, self.single_action_space.shape[0]),
                dtype=torch.float32,
                device=self.device,
            ),
        }

    def _target_position(self, progress: torch.Tensor) -> torch.Tensor:
        return torch.where(
            (progress < self._HOLD_STEPS).unsqueeze(1),
            self._first_target,
            self._second_target,
        )

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        position, quat, x = self._object(state)
        joint, velocity, tip_pos, tip_quat, tip_twist = self._hand_features(x)
        blocks = (
            joint,
            velocity,
            tip_pos,
            tip_quat,
            tip_twist,
            task["prev_action"],
        )
        hands = len(self._SIDES)
        per_hand = torch.cat(
            [block.reshape(self.num_envs, hands, -1) for block in blocks], dim=2
        )
        return torch.cat(
            (
                per_hand.flatten(1),
                self._object_features(
                    x,
                    position,
                    quat,
                    self._target_position(task["progress"]),
                    task["goal"],
                ),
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
        prev_pos = self._object(previous)[0]
        position, _, x_succ = self._object(successor)
        progress = task["progress"]
        target = self._target_position(progress)
        d_before = ((prev_pos - target).square().sum(dim=1) + 1e-12).sqrt()
        to_target = target - position
        distance = (to_target.square().sum(dim=1) + 1e-12).sqrt()
        near = (distance < self._NEAR).detach()
        advanced = (progress + near.float()).remainder(2 * self._HOLD_STEPS)
        moved = (progress < self._HOLD_STEPS) != (advanced < self._HOLD_STEPS)
        terminated = (position[:, 2] <= self._DROPPED_HEIGHT).detach()

        if not self._dense_handover or self._isaaclab_reward:
            # Twice the single-hand term, one share for each hand of the policy.
            reward = 4.0 * torch.exp(-20.0 * distance)
        else:
            # Original sharp goal reward (negligible while sitting in the
            # starting hand) + zero-baseline potential progress so holding
            # motionless in the starting hand earns ~0 while moving the ball
            # toward the receiving hand yields strong dense FO gradients.
            r_goal = 4.0 * torch.exp(-20.0 * distance)
            r_prog = 25.0 * (d_before - distance)
            ov = self._nq + self._object_v
            obj_vel = x_succ[:, ov : ov + 3]
            # Guide the receiving hand's fingertips toward the approaching ball
            # before contact (strictly non-positive so no static reward hacking;
            # ball position detached so only the receiving hand is pulled).
            tip_pos = self._hand_features(x_succ)[2]
            receiving_left = (progress < self._HOLD_STEPS).view(-1, 1, 1)
            recv_tips = torch.where(
                receiving_left, tip_pos[:, 5:, :], tip_pos[:, :5, :]
            )
            catch_point = target + 0.5 * (position.detach() - target).clamp(-0.10, 0.10)
            tip_dist = (
                ((recv_tips - catch_point.unsqueeze(1)).square().sum(dim=-1) + 1e-8)
                .sqrt()
                .mean(dim=1)
            )
            r_catch = -1.5 * (tip_dist - 0.04).clamp_min(0.0)
            # Soft drop barrier and strict inside-target hold bonus (no credit
            # outside 0.08 m so the hands pull the ball all the way into _NEAR).
            r_drop = -2.0 * soft_bound(position[:, 2], 0.42, self._DROPPED_HEIGHT)
            in_goal = soft_gate(distance, 0.09, 0.04)
            deep_hold = soft_gate(distance, 0.06, 0.02)
            r_hold = 1.5 * in_goal + 2.5 * deep_hold * torch.exp(
                -2.0 * obj_vel.square().sum(dim=1)
            )
            r_act = -0.002 * action.square().sum(dim=1)
            reward = r_goal + r_prog + r_catch + r_drop + r_hold + r_act

        passes = task["passes"] + moved.long()
        next_task = {
            "goal": task["goal"],
            "progress": advanced,
            "passes": passes,
            "prev_action": action,
        }
        info: dict[str, Any] = {
            "distance": distance.detach(),
            "passes": passes.float(),
            "success": passes >= 1,
        }
        # The episode length limit of the base environment truncates.
        return reward, terminated, torch.zeros_like(terminated), next_task, info
