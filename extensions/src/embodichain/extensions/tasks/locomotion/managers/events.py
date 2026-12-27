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

"""Reset-time physical context for motion dynamics learning."""

from __future__ import annotations

from typing import TYPE_CHECKING
import torch

if TYPE_CHECKING:
    from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
        MotionTrackingEnv,
    )

__all__ = ["randomize_motion_context"]


def randomize_motion_context(env: MotionTrackingEnv, env_ids: torch.Tensor) -> None:
    """Set ground friction, joint encoder bias and optional torso COM for reset rows.

    The sampled context is retained by the task and stored with each measured
    replay transition. The physics scene applies pending property writes before
    the reset state is installed.
    """
    ids = env.episode_context._ids(env_ids)
    if not len(ids):
        return
    generator = env.get_generator("motion_context")
    draw = lambda width: torch.rand(
        (len(ids), width), device=env.device, generator=generator
    )
    env._friction[ids] = 0.3 + 0.9 * draw(1)
    env.position_action.position_bias[ids] = (2 * draw(env.task.dof) - 1) * 0.01
    env.sim.get_rigid_object("floor").set_friction(env._friction[ids, 0], env_ids=ids)
    if not env.motion_cfg.randomize_com_once:
        _randomize_torso_com(env, ids, generator)
    elif not env._torso_com_initialized:
        # The initial reset runs after scene preparation. Initialize every row
        # even if the first reset was requested for only a subset of them.
        _randomize_torso_com(
            env,
            torch.arange(env.num_envs, device=env.device),
            env.get_generator("motion_torso_com"),
        )
        env._torso_com_initialized = True
    env.sim.prepare()


def _randomize_torso_com(
    env: MotionTrackingEnv, ids: torch.Tensor, generator: torch.Generator
) -> None:
    """Publish the same torso offset to the solver and the replay context."""
    offsets = torch.rand((len(ids), 3), generator=generator, device=env.device)
    env._com_offset[ids] = (2 * offsets - 1) * offsets.new_tensor([0.025, 0.05, 0.05])
    if env.motion_cfg.randomize_com_once and env.curriculum is not None:
        # Exams acquire rows in index order, only at reset. Their physical world
        # stays nominal even when a row later switches from practice to exams.
        env._com_offset[: env.curriculum.nominal_rows].zero_()
    com = env._default_torso_com[ids].clone()
    com[:, :, :3] += env._com_offset[ids, None]
    env.robot.set_com_pose(com, link_names=[env.profile.torso], env_ids=ids)
    if env.profile.torso == env.profile.root:
        # The simulator reports COM velocity. Both root-origin transforms need this offset.
        env._root_com[ids] = com[:, 0, :3]
