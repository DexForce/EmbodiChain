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

"""Differentiable Shadow hand cube reorientation, following the Isaac Lab task."""

from __future__ import annotations

import math

from typing import TYPE_CHECKING, Any, ClassVar

import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_hand import (
    quat_angle,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_shadow import (
    DiffShadowEnv,
    tilt_quat,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks._smooth_reward import (
    soft_bound,
    soft_gate,
)
from embodichain.lab.gym.utils.registration import register_env
from embodichain.utils.math import quat_apply, quat_conjugate, quat_mul

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffShadowReorientEnv"]


@register_env(
    "DiffShadowReorient-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffShadowReorientEnv(DiffShadowEnv):
    """Turn a cube held in a Shadow hand to a sequence of target orientations.

    The hand and cube follow the Isaac Lab Shadow hand cube task with the box
    and capsule collision shapes of the hand model: 24 joints driven by 20
    motors, a 6 cm cube and a new target orientation each time the cube comes
    within 0.1 rad of the current one. The episode ends when the cube leaves
    the hand. An episode counts as a success when at least three targets are
    reached and the cube is never dropped.

    The default reward pays the Isaac Lab bonus for a reached target gradually
    while the cube closes in on it, and takes it back when the cube turns away.
    ``env.extensions.isaaclab_reward`` selects the Isaac Lab reward, which pays
    the whole bonus on the step the target is reached. Setting
    ``env.extensions.dense_orient`` to true adds opt-in dense orientation
    shaping (angular-velocity alignment, linear angle progress, and a soft
    drop barrier) for hybrid/first-order training.
    """

    _ENV_ID: ClassVar[str] = "DiffShadowReorient-v1"
    _OBSERVATION_SIZE: ClassVar[int] = 157

    #: Cube position the reward holds the cube at, in the base frame.
    _ANCHOR: ClassVar[tuple[float, float, float]] = (0.0, -0.39, 0.56)
    #: Orientation error below which a target counts as reached, in radians.
    _REACHED: ClassVar[float] = 0.1
    #: Orientation error at which the reward starts crediting a target, in radians.
    _NEAR: ClassVar[float] = 0.2
    #: Distance from the anchor at which the cube counts as dropped, in metres.
    _DROPPED: ClassVar[float] = 0.24
    #: Targets reached in one episode for the episode to count as a success.
    _SUCCESS_TARGETS: ClassVar[int] = 3
    #: Targets drawn per episode; the sequence repeats after the last one.
    _TARGETS_PER_EPISODE: ClassVar[int] = 64

    def _setup_differentiation(self) -> None:
        super()._setup_differentiation()

        def new(values: Any) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float32, device=self.device)

        self._anchor = new(self._ANCHOR).expand(self.num_envs, 3)
        extensions = self.cfg.extensions or {}
        self._isaaclab_reward = bool(extensions.get("isaaclab_reward", False))
        self._dense_orient = bool(extensions.get("dense_orient", False))

    def _initial_task_state(
        self, ids: torch.Tensor, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        count = int(ids.numel())
        bank = self._TARGETS_PER_EPISODE
        return {
            "targets": tilt_quat(count * bank, self.device, rng).view(count, bank, 4),
            "target_index": torch.zeros(count, dtype=torch.long, device=self.device),
            "reached": torch.zeros(count, dtype=torch.long, device=self.device),
            "prev_action": torch.zeros(
                (count, self.single_action_space.shape[0]),
                dtype=torch.float32,
                device=self.device,
            ),
        }

    def _target(self, task: dict[str, torch.Tensor]) -> torch.Tensor:
        index = task["target_index"] % self._TARGETS_PER_EPISODE
        return task["targets"].gather(1, index.view(-1, 1, 1).expand(-1, 1, 4))[:, 0]

    def _features(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Blocks of the state observation.

        Returns:
            Joint positions and velocities ``(B, 48)``, the object block of
            :meth:`_object_features` ``(B, 24)``, fingertip positions,
            orientations and velocities ``(B, 65)`` and the previous action.
        """
        position, quat, x = self._object(state)
        joint, velocity, tip_pos, tip_quat, tip_twist = self._hand_features(x)
        return (
            torch.cat((joint, velocity), dim=1),
            self._object_features(x, position, quat, self._anchor, self._target(task)),
            torch.cat(
                (
                    tip_pos.flatten(1),
                    tip_quat.flatten(1),
                    tip_twist.flatten(1),
                ),
                dim=1,
            ),
            task["prev_action"],
        )

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        hand, cube, tips, action = self._features(state, task)
        return torch.cat((hand, cube, tips, action), dim=1)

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
        before = quat_angle(self._object(previous)[1], target)
        position, quat, x_succ = self._object(successor)
        angle = quat_angle(quat, target)
        distance = (position - self._anchor).norm(dim=1)

        terminated = (distance >= self._DROPPED).detach()
        hit = (angle <= self._REACHED).detach()
        if self._isaaclab_reward:
            # Isaac Lab pays the whole bonus on the step the target is reached.
            credit = hit.float()
        else:
            # Credit for getting close to the target, completed when it is reached.
            closeness = torch.where(
                hit, torch.ones_like(angle), soft_gate(angle, self._NEAR, self._REACHED)
            )
            credit = closeness - soft_gate(before, self._NEAR, self._REACHED)
            if self._dense_orient:
                credit = credit + 0.06 * (before - angle)
        if self._dense_orient and not self._isaaclab_reward:
            ov = self._nq + self._object_v
            omega_w = quat_apply(quat, x_succ[:, ov + 3 : ov + 6])
            q_err = quat_mul(target, quat_conjugate(quat))
            axis_sin = q_err[:, :3] * torch.where(q_err[:, 3:4] >= 0.0, 1.0, -1.0)
            spin_toward = (omega_w * axis_sin).sum(dim=1).clamp(-4.0, 4.0)
            dense_orient = (
                3.0 * (1.0 - angle / math.pi)
                + 2.0 * spin_toward
                - 5.0 * soft_bound(distance, 0.14, self._DROPPED)
            )
        else:
            dense_orient = 0.0
        reward = (
            (angle + 0.1).reciprocal()
            + dense_orient
            + 250.0 * credit
            - 10.0 * distance
            - 0.0002 * action.square().sum(dim=1)
        )

        reached = task["reached"] + hit.long()
        next_task = {
            "targets": task["targets"],
            # The terminal observation of a finished episode shows the next target.
            "target_index": task["target_index"] + hit.long(),
            "reached": reached,
            "prev_action": action,
        }
        info: dict[str, Any] = {
            "angle": angle.detach(),
            "distance": distance.detach(),
            "reached": reached.float(),
            "success": (reached >= self._SUCCESS_TARGETS) & ~terminated,
        }
        # The episode length limit of the base environment truncates.
        return reward, terminated, torch.zeros_like(terminated), next_task, info
