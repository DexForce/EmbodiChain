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

"""CPU checks of the CAD wrench, terminal grasp gates and part-relative task goals."""

from __future__ import annotations

from math import pi, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from embodichain.extensions.benchmarks.model_based_rl.tasks.assembly._automate import (
    automate_pose_test,
    stroke,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.assembly._cad_assembly import (
    CADAssemblyEnv,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.assembly._cad_contact import (
    GearContact,
)


def test_plane_reaction_and_gradient_for_gear_samples(tmp_path: Path) -> None:
    # A plane with 80 coincident supports has the exact normal reaction of a
    # single spring and damper multiplied by sqrt(80), with zero net moment.
    np.savez(
        tmp_path / "gear.npz",
        sdf=np.broadcast_to(np.linspace(-0.1, 0.1, 5), (5, 5, 5)),
        lo=np.full(3, -0.1),
        spacing=np.full(3, 0.05),
        points=np.zeros((80, 3)),
        travel=0.04,
    )
    gear = GearContact(tmp_path, 2, torch.device("cpu"))
    pose = torch.tensor(
        [[0, 0, -0.0002, 1, 0, 0, 0], [0, 0, 0.001, 1, 0, 0, 0]],
        requires_grad=True,
    )
    velocity = torch.zeros(2, 6, requires_grad=True)
    wrench, depth = gear.contact(pose, velocity, torch.zeros(2, 3))
    expected = torch.zeros_like(wrench)
    expected[0, 2] = 9500 * 0.0002 * sqrt(80)
    torch.testing.assert_close(wrench, expected, atol=1.0e-3, rtol=0)
    torch.testing.assert_close(depth, torch.tensor([0.0002, 0.0]), atol=1.0e-8, rtol=0)
    dp, dv = torch.autograd.grad(wrench[:, 2].sum(), (pose, velocity))
    torch.testing.assert_close(dp[:, 2], torch.tensor([-9500 * sqrt(80), 0]))
    torch.testing.assert_close(dv[:, 2], torch.tensor([-9 * sqrt(80), 0]))


class _Transition(CADAssemblyEnv):
    """Supply the last solver contact manifold without constructing a simulator."""

    @property
    def dynamics_view(self) -> SimpleNamespace:
        return self.view


@pytest.mark.parametrize("task", ["gear", "disassemble"])
def test_terminal_grasp_is_independent_of_auxiliary_metrics(task: str) -> None:
    env = object.__new__(_Transition)
    env._task = task
    env._q = env._v = 0
    env._automate = env._removal = task == "disassemble"
    env.max_episode_steps = 150
    count = 7
    env._num_envs = count
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env._goal = torch.zeros(count, 3)
    env._parts = SimpleNamespace(
        travel=torch.full((count,), 0.02),
        offset=torch.tensor([0.0, 0.0, 0.068]),
        peak_depth=lambda pose, goal: pose.new_zeros(count),
    )
    # Baseline, adjacent tooth, early, too few frames, historic collision,
    # one finger exactly on the force threshold and a missed carry target.
    pose = torch.zeros(count, 7)
    pose[:, 3] = 1
    if env._removal:
        pose[:, 2] = 0.022
        pose[0, 0] = 0.00045
    contact = SimpleNamespace(
        pos=pose[:, None, :3] + torch.tensor([[0, 0.008, 0], [0, -0.008, 0]]),
        normal_force=torch.ones(count, 2),
    )
    contact.normal_force[5, 1] = 0.05
    env.view = SimpleNamespace(
        qpos=lambda x: x,
        qvel=lambda x: torch.zeros(count, 6),
        contacts=lambda x: contact,
        mujoco_state=lambda x: x,
    )
    env._reset_z = pose[:, 2]
    memory = env._initial_task_state(
        torch.arange(count), torch.Generator().manual_seed(11)
    )
    memory["held"] = torch.tensor([7, 7, 7, 6, 7, 7, 7])
    memory["turn"][1] = 2 * pi / 40
    memory["clock"] = torch.tensor([149, 149, 148, 149, 149, 149, 149])
    memory["peak"] = torch.zeros(count)
    memory["peak"][4] = 0.0008
    if env._removal:
        memory["carry"] = torch.tensor([0.00045, 0.0]).expand(count, -1)
        memory["carry_steps"] = memory["held"]
        memory["violation"] = torch.zeros(count)
    else:
        memory["phase_steps"] = memory["held"]
    _, terminated, truncated, _, info = env._evaluate_transition(
        pose, torch.zeros(count, 5), pose, memory
    )
    assert not terminated.any()
    assert truncated.tolist() == [True, True, False, True, True, True, True]
    assert info["success"].tolist() == [True, False, False, False, False, False, True]
    assert torch.equal(info["success"], info["terminal_task_success"])
    if env._removal:
        assert torch.equal(info["reference_final"], truncated)
        assert info["carry_success"].nonzero().flatten().tolist() == [0]
    else:
        assert info["gear_phase_success"].nonzero().flatten().tolist() == [0, 1, 6]


def test_automate_pose_depends_on_the_plug_origin_and_axis() -> None:
    # Carriers at the same relative position. Rotating one 90 degrees around
    # Y lifts its plug origin by 68 mm, well past this part's 20 mm stroke.
    rot = torch.tensor(
        [[[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]],
        dtype=torch.float32,
    )
    args = (
        torch.tensor([[0.0, 0, 0.005]]).expand(2, -1),
        rot,
        torch.tensor([0.0, 0, 0.068]),
        torch.tensor([0.02, 0.02]),
    )
    insert, height, _ = automate_pose_test(*args, removal=False)
    extract, _, _ = automate_pose_test(*args, removal=True)
    torch.testing.assert_close(height, torch.tensor([0.005, 0.073]))
    assert insert.tolist() == [True, False]
    assert extract.tolist() == [False, True]


def test_long_plug_feed_is_reversible_and_slow_at_the_rim() -> None:
    travel = torch.full((3,), 0.07)
    command = torch.tensor([[0.07, 0], [0.05, 0], [0.02, 0]])
    action = torch.zeros(3, 5)
    action[:2, 2] = 1
    forward, _ = stroke(command, action, travel, removal=False)
    reverse, _ = stroke(command, -action, travel, removal=False)
    dz = command[:, 0] - forward
    assert 0 < dz[0] < 0.00046 < dz[1]
    assert dz[2] == 0
    torch.testing.assert_close(reverse - command[:, 0], dz)
