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

"""CPU contracts for C0 control, load feedback and the free seating gate."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from embodichain.extensions.benchmarks.model_based_rl.tasks.assembly import (
    _contact_assets,
    diff_forge_gear,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg

Gear = diff_forge_gear.DiffForgeGearEnv


@pytest.fixture
def gear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Gear:
    """Use the packaged Panda servo with a synthetic CAD plane and public view."""
    count = 12
    path = (
        Path(diff_forge_gear.__file__).resolve().parents[1]
        / "configs/assembly/diff_forge_gear/env.yaml"
    )
    cfg = config_to_cfg(yaml.safe_load(path.read_text()), source_path=path)
    assert cfg.max_episode_steps == 350
    np.savez(
        tmp_path / "gear.npz",
        sdf=np.broadcast_to(np.linspace(-0.1, 0.1, 5), (5, 5, 5)),
        lo=np.full(3, -0.1),
        spacing=np.full(3, 0.05),
        points=np.zeros((80, 3)),
        travel=0.02,
    )
    view = SimpleNamespace(
        controlled_joints=cfg.differentiation.controlled_joints,
        joint_qpos_indices=lambda names: torch.arange(9),
        joint_dof_indices=lambda names: torch.arange(9),
        joint_limits=lambda names: (torch.full((9,), -3.0), torch.full((9,), 3.0)),
        free_joint_addresses=lambda name: (9, 9, 11),
        world_origins=lambda: torch.zeros(count, 3),
        body_wrench_slot=lambda name: 10,
        body_wrench_tensor=lambda slot, wrench: wrench,
        body_local_indices=lambda names: torch.arange(3),
        qpos=lambda state: state[:, :16],
        qvel=lambda state: state[:, 16:],
        mujoco_state=lambda state: state,
        empty_mujoco_state=lambda: torch.zeros(count, 31),
    )
    monkeypatch.setattr(_contact_assets, "contact_root", lambda name: tmp_path)
    monkeypatch.setattr(Gear, "dynamics_view", property(lambda self: view))
    monkeypatch.setattr(Gear, "_functional_state_from_mujoco", lambda self, x: x)
    env = object.__new__(Gear)
    env.cfg = cfg
    env.sim_cfg = cfg.sim_cfg
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env._num_envs = count
    env._automate = False
    env._setup_differentiation()
    return env


def test_reset_draws_and_soft_feedback(gear: Gear) -> None:
    ids = torch.arange(gear.num_envs)
    rng = torch.Generator().manual_seed(11)
    x = gear._initial_physical_state(ids, rng, None)
    training = gear._initial_task_state(ids, rng)
    with gear.evaluation_mode():
        rng.manual_seed(11)
        nominal = gear._initial_physical_state(ids, rng, None)
        memory = gear._initial_task_state(ids, rng)
    assert not gear._evaluation
    assert torch.equal(nominal, x) and torch.equal(memory["limit"], training["limit"])
    assert (memory["scales"] == 1).all()
    assert (training["scales"] != 1).any()
    assert (memory["origin"] == x[:, 9:11] - gear._goal[:, :2]).all()
    assert torch.equal(
        memory["limit"], 5 + 5 * torch.rand(12, 4, generator=rng.manual_seed(11))[:, 3]
    )
    memory["clock"] = torch.full_like(memory["clock"], 234)
    memory["load"] = torch.tensor([0.08, 0.40] * 6, requires_grad=True)
    obs = gear._observe(x, memory)
    assert obs.shape == (12, 55)
    torch.testing.assert_close(obs[:, 42], torch.full((12,), 234 / 150))
    torch.testing.assert_close(obs[:, 53], torch.tensor([0.002, 0.04] * 6))
    (gradient,) = torch.autograd.grad(obs[:, 53].sum(), memory["load"])
    torch.testing.assert_close(gradient, torch.tensor([0.025, 0.10] * 6))


def test_train_release_is_autonomous_and_differentiable(gear: Gear) -> None:
    ids = torch.arange(gear.num_envs)
    x = gear._initial_physical_state(ids, None, None)
    memory = gear._initial_task_state(ids, None)
    memory["clock"] = torch.full_like(memory["clock"], 250)
    memory["target"] = x[:, :9]
    x[:, 9:12] = gear._goal
    x[:, 11] -= 0.00001
    x.requires_grad_(True)
    gear.dynamics_view.contacts = lambda s: SimpleNamespace(
        pos=torch.zeros(12, 2, 3), normal_force=torch.zeros(12, 2)
    )
    a = torch.ones(12, 5, requires_grad=True)
    layout = [(k, v.shape, v.dtype) for k, v in memory.items()]
    for i in range(10):
        for j in range(10):
            ctrl, memory = gear._map_interval_action(x, a, memory, j)
            torch.testing.assert_close(ctrl["target"][:, :7], x[:, :7])
            t = (i + 1) / 10
            fingers = torch.lerp(
                x[:, 7:9], torch.full((12, 2), 0.016), t * t * (3 - 2 * t)
            )
            assert torch.equal(ctrl["target"][:, 7:], fingers)
        reward, terminated, truncated, memory, info = gear._evaluate_transition(
            x, a, x, memory
        )
        assert [(k, v.shape, v.dtype) for k, v in memory.items()] == layout
        assert not info["success"].any() and not terminated.any()
        assert (truncated == (i == 9)).all()
        if i < 9:
            assert not reward.any()
    assert (reward < 0).all()
    dx, da = torch.autograd.grad(reward.sum(), (x, a))
    assert torch.isfinite(dx).all() and (dx[:, 11] != 0).all()
    assert not da.any()


def test_free_seating_retains_hold_and_every_millisecond(gear: Gear) -> None:
    # One passing row and one violation per criterion, including transients
    # between two policy ticks and an unrelated contact away from the handle.
    with gear.evaluation_mode(), torch.no_grad():
        ids = torch.arange(gear.num_envs)
        x = gear._initial_physical_state(ids, None, None)
        memory = gear._initial_task_state(ids, None)
        memory["clock"] = torch.full_like(memory["clock"], 149)
        memory["held"] = torch.full_like(memory["held"], 7)
        memory["held"][1] = 6
        memory["max_load"][2] = memory["limit"][2] + 1
        x[:, 9:12] = gear._goal
        a = torch.zeros(12, 5)
        con = SimpleNamespace(
            pos=gear._goal[:, None, :]
            + torch.tensor([[0.0, 0.008, 0.0], [0.0, -0.008, 0.0]]),
            normal_force=torch.ones(12, 2),
        )
        gear.dynamics_view.contacts = lambda state: con
        pos = torch.ones(12, 3, 3)
        quat = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(12, 3, 4)
        gear.dynamics_view.body_poses = lambda state, ids: (pos, quat)
        # Replace CAD measurements only. Geometry, clocks, held counters and
        # the entire acceptance calculation run on the normal transition path.
        weight = 0.060 * 9.81
        load = torch.full((12,), weight)
        depth = torch.zeros_like(load)
        wrench = torch.zeros(12, 6)
        wrench[:, 2] = weight
        gear._parts.response = lambda *args: (wrench, load[:, None], depth)
        for step in range(150, 351):
            if step == 251:
                con.normal_force.zero_()
            for tick in range(10):
                # After step 250 these are pre-step states. Contacts from
                # tick i are returned along with the successor at tick i+1.
                load[9] = 11.0 if (step, tick) == (251, 2) else weight
                depth[10] = 0.0008 if (step, tick) == (251, 3) else 0.0
                tail = (step, tick) == (319, 0)
                if step > 250:
                    con.normal_force[3, 0] = 0.01 if (step, tick) == (319, 1) else 0.0
                    con.normal_force[11, :] = 1.0
                    con.pos[11, :, :] = 2.0
                pos[4, 0] = gear._goal[4] if tail else 1.0
                x[5, 9] = gear._goal[5, 0] + (
                    0.0007 if (step, tick) == (320, 2) else 0.0
                )
                wrench[6, 2] = 0.8 * weight
                x[7, 25] = 0.04 if tail else 0.0
                x[8, 9] = gear._goal[8, 0] + (0.00011 if tail else 0.0)
                _, memory = gear._map_interval_action(x, a, memory, tick)
            _, _, timeout, memory, info = gear._evaluate_transition(x, a, x, memory)
            if step < 350:
                assert not timeout.any() and not info["success"].any()
        assert timeout.all()
        assert info["success"].nonzero().flatten().tolist() == [0, 11]
        for key, expected in (
            ("safe150", [1, 2]),
            ("safe250", [1, 2]),
            ("clear", [3, 4]),
            ("aligned", [5]),
            ("supported", [6]),
            ("stable", [7, 8]),
            ("safe", [9, 10]),
        ):
            assert (~info[key]).nonzero().flatten().tolist() == expected
