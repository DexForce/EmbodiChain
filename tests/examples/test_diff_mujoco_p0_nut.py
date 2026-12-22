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

"""CPU checks for M16 free approach and the two distinct seating criteria."""

from __future__ import annotations

from math import pi
from types import SimpleNamespace

import pytest
import torch

from examples.learning.diff_mujoco_rl.tasks.p0_nut import P0Nut

pytestmark = pytest.mark.no_sim


def _nut(count: int) -> P0Nut:
    env = P0Nut.__new__(P0Nut)
    env.j, env.nq, env.arm_dof, env.num_envs = 10, 17, 7, count
    env.r9 = env.retention = env.rotary = env.revised_reward = True
    env.profiled = env.sensed = env.removal = False
    env.max_episode_steps = 450
    env.goal = torch.tensor([0.47, 0.0, 0.068])
    env.parts = SimpleNamespace(
        travel=torch.full((count,), 0.002),
        pitch=torch.full((count,), 0.002),
        offset=torch.tensor([0.0, 0.0, 0.068]),
        thread=torch.ones(count, dtype=torch.bool),
    )
    env.turn = torch.zeros(count)
    env.command = torch.zeros(count, 2)
    return env


def test_free_rotation_brakes_without_driving_the_nut_or_losing_force_pulses() -> None:
    env = _nut(5)
    env._phys_state = torch.zeros(5, 33)
    env._phys_state[:, 7] = torch.deg2rad(torch.tensor([0.0, 60, 60, 60, 60]))
    env._phys_state[:, 12] = env.goal[2] + torch.tensor(
        [0.003, 0.003, 0.001, 0.003, 0.003]
    )
    env.plan = torch.tensor([[2.0, 120, -1, 1, 0]]).expand(5, -1)
    env.strength = 2.0
    env._step_count = torch.full((5,), 119)
    env.refs = torch.zeros(83, 7)
    env.correction = torch.zeros(83, 3, 7)
    env.ctrl_range = torch.tensor([[-9.0, 9.0]]).expand(10, -1)
    env.command[:, 0] = 0.003
    env.command[:, 1] = env._phys_state[:, 7]
    start = env.command.clone()
    action = torch.zeros(5, 5)
    action[:, 3] = torch.tensor([1.0, 1, 1, -1, 0])
    ctrl = env._action_to_ctrl(action.requires_grad_())
    rotation = ctrl[:, 7] - start[:, 1]
    assert 0 < rotation[1] < 0.1 * rotation[0]
    torch.testing.assert_close(rotation[2], rotation[0])
    torch.testing.assert_close(rotation[3], -rotation[1])
    assert rotation[4] == 0
    torch.testing.assert_close(env.command[:, 0], start[:, 0])
    torch.testing.assert_close(env._pulse[:, 2], torch.full((5,), -3.0))
    assert (torch.autograd.grad(rotation.sum(), action)[0][:, 3] > 0).all()


def test_base_depth_and_signed_wrist_yaw_are_independent_of_retained_turns() -> None:
    n = 6
    env = _nut(n)
    env.mj_model = SimpleNamespace(jnt_bodyid=[0] * 7 + [1, 0, 0, 2])
    env.held = torch.full((n,), 7)
    env.turn.fill_(2 * pi)
    env.loads = env.pen = [torch.zeros(n)]
    env.peak = env._drive_z = env._drive_angle = torch.zeros(n)
    env.features = torch.zeros(n, 4)
    state = torch.zeros(n, 33)
    state[:, 10:13] = env.goal
    # The original target is 3 mm below the bolt tip, 1 mm lower than
    # the retained one-turn zero. Its tolerance is one-sided.
    state[:, 12] += torch.tensor([0.0, -0.00030, -0.00030, -0.001, -0.00030, -0.00030])
    state[4, 10] += 0.0026
    state[:, 13] = 1
    state[5, 13] = torch.cos(torch.tensor(0.02))
    state[5, 15] = torch.sin(torch.tensor(0.02))
    xpos = torch.zeros(n, 3, 3)
    xpos[:, 2] = state[:, 10:13]
    xmat = torch.eye(3).expand(n, 3, 3, 3).clone()
    yaw = torch.deg2rad(torch.tensor([-20.0, -160, 0, -20, -20, -20]))
    xmat[:, 1, 0, 0] = yaw.cos()
    xmat[:, 1, 1, 0] = yaw.sin()
    # A 40 mrad tilt shifts the physical base sideways by 2.72 mm.
    xmat[5, 2, 0, 2] = torch.sin(torch.tensor(0.04))
    xmat[5, 2, 2, 2] = torch.cos(torch.tensor(0.04))
    contacts = torch.zeros(n, 2, 17)
    contacts[:, :, 1:4] = state[:, None, 10:13]
    contacts[:, :, 2] += torch.tensor([-0.008, 0.008])
    contacts[:, :, 16] = 2
    action = torch.zeros(n, 5)
    reward, _, _, info = env._compute_reward_and_done(
        state, state, xpos, xmat, action, action, contacts, torch.full((n,), 450)
    )
    assert info["success"].tolist() == [True, True, True, False, False, True]
    assert info["isaac_success"].tolist() == [False, True, False, True, False, False]
    assert info["factory_reward"][3] == pytest.approx(3.0)
    torch.testing.assert_close(
        reward, info["isaac_reward"] + 0.03 * info["retention_reward"]
    )


@pytest.mark.parametrize("sensed", [False, True])
def test_refinement_rewards_the_overlap_without_changing_either_gate(
    sensed: bool,
) -> None:
    n = 5
    # All samples already made one turn. Check the upper and lower failure
    # modes separately, including the laterally displaced carrier.
    offsets = torch.tensor(
        [
            [0, 0, -0.22],
            [0, 0, -0.30],
            [0, 0, -0.60],
            [0.8, 0, -0.30],
            [-0.8, 0, -0.30],
        ],
        requires_grad=True,
    )
    x = torch.zeros(n, 33)
    x[:, 10:13] = torch.tensor([0.47, 0, 0.068]) + offsets * 0.001
    x[:, 13] = 1
    rotation = torch.eye(3).expand(n, 3, 3, 3).clone()
    rotation[:, 1, :2, :2] = torch.tensor([[0.8660254, 0.5], [-0.5, 0.8660254]])
    position = torch.zeros(n, 3, 3)
    position[:, 2] = x[:, 10:13]
    drive = torch.zeros(n, requires_grad=True)
    contacts = torch.zeros(n, 2, 17)
    contacts[:, :, 1:4] = x.detach()[:, None, 10:13]
    contacts[:, :, 2] += torch.tensor([-0.008, 0.008])
    contacts[:, :, 16] = 4.0
    actions = torch.zeros(n, 5)

    def evaluate(refine: bool) -> tuple[torch.Tensor, dict]:
        env = _nut(n)
        env.refinement = refine
        env.sensed = sensed
        env.mj_model = SimpleNamespace(jnt_bodyid=[0] * 7 + [1, 0, 0, 2])
        env.held = torch.full((n,), 7)
        env.turn.fill_(2 * pi)
        env.limit = torch.full((n,), 5.0)
        env.loads = env.pen = [torch.zeros(n)]
        env.peak = env._drive_angle = torch.zeros(n)
        env._drive_z = drive
        env.features = torch.zeros(n, 4)
        score, _, _, info = env._compute_reward_and_done(
            x, x, position, rotation, actions, actions, contacts, torch.full((n,), 450)
        )
        return score, info

    prior, before = evaluate(False)
    refined, info = evaluate(True)
    for k in before:
        assert torch.equal(info[k], before[k])
    assert info["success"].tolist() == [True, True, False, False, False]
    assert info["isaac_success"].tolist() == [False, True, True, True, True]
    assert info["seating_error_m"][1].abs() < 1e-8
    torch.testing.assert_close(refined, prior + info["refinement_reward"])
    assert refined.argmax() == 1
    grad, drive_grad = torch.autograd.grad(refined.sum(), (offsets, drive))
    assert drive_grad[0] < 0 < drive_grad[2]
    assert torch.isfinite(grad).all()
    assert grad[0, 2] < 0 < grad[2, 2]
    assert grad[3, 0] < 0 < grad[4, 0]
