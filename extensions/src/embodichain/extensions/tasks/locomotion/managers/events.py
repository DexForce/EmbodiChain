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
    cfg = env.motion_cfg
    generator = env.get_generator("motion_context")
    first = not env._context_initialized
    # An explicit partial first reset still initializes fixed properties for
    # every world. Later resets can change the encoders without a solver write.
    worlds = (
        torch.arange(env.num_envs, device=env.device)
        if first and (cfg.randomize_com_once or cfg.randomize_friction_once)
        else ids
    )
    if first or not cfg.randomize_friction_once:
        rows = worlds if cfg.randomize_friction_once else ids
        friction = 0.3 + 0.9 * torch.rand(
            len(rows), device=env.device, generator=generator
        )
        env._friction[rows, 0] = friction
        env.sim.get_rigid_object("floor").set_friction(friction, env_ids=rows)
    bias = torch.rand((len(ids), env.task.dof), device=env.device, generator=generator)
    env.position_action.position_bias[ids] = (2 * bias - 1) * 0.01
    if not cfg.randomize_com_once:
        _randomize_torso_com(env, ids, generator)
    elif first:
        _randomize_torso_com(env, worlds, env.get_generator("motion_torso_com"))
    if first or not (cfg.randomize_friction_once and cfg.randomize_com_once):
        env.sim.prepare()
    env._context_initialized = True


def _randomize_torso_com(
    env: MotionTrackingEnv, ids: torch.Tensor, generator: torch.Generator
) -> None:
    """Publish the same torso offset to the solver and the replay context."""
    offsets = torch.rand((len(ids), 3), generator=generator, device=env.device)
    env._com_offset[ids] = (2 * offsets - 1) * offsets.new_tensor([0.025, 0.05, 0.05])
    com = env._default_torso_com[ids].clone()
    com[:, :, :3] += env._com_offset[ids, None]
    env.robot.set_com_pose(com, link_names=[env.profile.torso], env_ids=ids)
    if env.profile.torso == env.profile.root:
        # The simulator reports COM velocity. Both root-origin transforms need this offset.
        env._root_com[ids] = com[:, 0, :3]
