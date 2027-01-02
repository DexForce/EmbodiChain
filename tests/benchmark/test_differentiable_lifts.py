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

"""CPU contracts for the free-object lift tasks and their replay state."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation import (
    diff_cube,
    diff_openarm,
    diff_sheet,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_lift import (
    JointLiftEnv,
)
from embodichain.lab.gym.utils.gym_utils import config_to_cfg


def _scene(cls: type[JointLiftEnv], monkeypatch: pytest.MonkeyPatch) -> JointLiftEnv:
    """Use the shipped task configuration with three CPU state rows."""
    path = (
        Path(diff_cube.__file__).resolve().parents[1]
        / "configs"
        / "free_object_manipulation"
        / Path(cls._model).parent
        / "env.yaml"
    )
    cfg = config_to_cfg(yaml.safe_load(path.read_text()), source_path=path)
    view = SimpleNamespace(
        world_origins=lambda: torch.zeros(3, 3),
        joint_qpos_indices=lambda names: torch.arange(9),
        joint_dof_indices=lambda names: torch.arange(9),
        free_joint_addresses=lambda: (9, 9, 11),
        position_actuator_limits=lambda names: (
            torch.full((9,), -3.0),
            torch.full((9,), 3.0),
        ),
        body_local_indices=lambda names: (9, 10),
        body_local_index=lambda name: 8,
        qpos=lambda x: x[:, :16],
        qvel=lambda x: x[:, 16:],
        mujoco_state=lambda x: x,
        empty_mujoco_state=lambda: torch.zeros(3, 31),
    )
    monkeypatch.setattr(cls, "dynamics_view", property(lambda self: view))
    monkeypatch.setattr(cls, "_functional_state_from_mujoco", lambda self, x: x)
    env = object.__new__(cls)
    env.cfg = cfg
    env.sim_cfg = cfg.sim_cfg
    env.sim = SimpleNamespace(device=torch.device("cpu"))
    env._num_envs = 3
    env.max_episode_steps = cfg.max_episode_steps
    env._started = False
    env._setup_differentiation()
    return env


@pytest.mark.parametrize(
    "cls,hold", [(diff_openarm.DiffOpenarmEnv, 25), (diff_sheet.DiffSheetEnv, 15)]
)
def test_opposed_hold_and_force_path(
    cls: type[JointLiftEnv], hold: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _scene(cls, monkeypatch)
    ids = torch.arange(3)
    with env.evaluation_mode():
        x = env._initial_physical_state(ids, torch.Generator().manual_seed(11), None)
        memory = env._initial_task_state(ids, None)
    # Evaluation keeps the high arm start while training also samples low poses.
    assert not env._evaluation
    torch.testing.assert_close(x[:, :7], torch.tensor(env._home).expand(3, 7))
    training = env._initial_physical_state(ids, torch.Generator().manual_seed(11), None)
    assert (training[:, :7] != x[:, :7]).any()
    torch.testing.assert_close(training[:, 9:12], x[:, 9:12])

    x[:, 9:12] = env._goal
    x[:, 7:9] = 0.020
    pads = x[:, None, 9:12] + torch.tensor([[0.0, 0.025, 0.0], [0.0, -0.025, 0.0]])
    env.dynamics_view.body_poses = lambda *args, **kwargs: (
        pads - env._offset,
        torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(3, 2, 4),
    )
    force = torch.full((3, 2), 2.0, requires_grad=True)
    normals = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]).repeat(3, 1, 1)
    # Last row has two loaded nearby points, one normal pointing vertically.
    normals[2, 1] = torch.tensor([0.0, 0.0, 1.0])
    env.dynamics_view.contacts = lambda state: SimpleNamespace(
        pos=pads, normal=normals, normal_force=force
    )
    memory["steps"].fill_(env.max_episode_steps - 1)
    memory["opposed_held"][:] = torch.tensor([hold - 1, hold - 2, hold - 1])
    memory["held"].fill_(hold - 1)
    action = torch.full((3, 8), 1.5)
    reward, _, timeout, after, info = env._evaluate_transition(x, action, x, memory)
    assert timeout.all() and info["proximity_success"].all()
    assert info["opposed_lift"].tolist() == [True, True, False]
    assert info["success"].tolist() == [True, False, False]
    assert after["opposed_held"].tolist() == [hold, hold - 1, 0]
    assert (after["prev_action"] == 1).all() and (action == 1.5).all()
    (grad,) = torch.autograd.grad(reward.sum(), force)
    assert (grad[:2] > 0).all() and (grad[2] == 0).all()


def test_cube_binary_drive_hit_memory_and_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _scene(diff_cube.DiffCubeEnv, monkeypatch)
    ids = torch.arange(3)
    x = env._initial_physical_state(ids, torch.Generator().manual_seed(11), None)
    memory = env._initial_task_state(ids, None)
    memory["training_ticks"].fill_(10_000)
    x[:, 9:12] = memory["goal"][:, :3]
    x[0, 12:16] = torch.tensor([0.8, 0.6, 0.0, 0.0])
    x[1, 11] = 0.04
    x[2, 11] = -0.051
    env.dynamics_view.body_poses = lambda state, *args, **kwargs: (
        state[:, 9:12] - env._ee_offset,
        torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(3, 4),
    )
    action = torch.zeros(3, 8)
    action[:, 7] = torch.tensor([0.0, -0.1, 0.1])
    action[:, 0] = 2.0
    action.requires_grad_()
    targets = env._map_action(x, action)["target"]
    assert targets.shape == (3, 8)
    torch.testing.assert_close(targets[:, 7], torch.tensor([0.04, 0.0, 0.04]))
    assert (targets[:, 0] == 1.0).all()
    (grad,) = torch.autograd.grad(targets.sum(), action)
    assert (grad[:, 7] == 0).all() and (grad[:, :7] == 0.5).all()

    reward, terminated, _, after, info = env._evaluate_transition(x, action, x, memory)
    torch.testing.assert_close(info["object_quaternion"], x[:, 12:16])
    assert info["hit"].tolist() == [True, False, False]
    assert terminated.tolist() == [False, False, True]
    # A reset raises the global cost only *after* scoring this transition.
    assert reward[0].item() == pytest.approx((37.0 - 0.0004) * 0.02)
    assert (after["penalty"] == -0.1).all()
    # CUDA-graph checkpoints copy these tensors positionally.
    assert [(v.shape, v.dtype) for v in after.values()] == [
        (v.shape, v.dtype) for v in memory.values()
    ]
    env._started, env._task_state = True, after
    monkeypatch.setattr(env, "_apply_process_seed", lambda seed: seed)
    with env.evaluation_mode():
        env._set_seed(11)
        evaluation = env._initial_task_state(ids, None)
        score, _, _, frozen, _ = env._evaluate_transition(x, action, x, evaluation)
        torch.testing.assert_close(score, reward)
        assert (frozen["training_ticks"] == 10_001).all()
        assert (frozen["penalty"] == -0.1).all()
    env._set_seed(11)
    fresh = env._initial_task_state(ids, None)
    assert not fresh["training_ticks"].any()
    assert (fresh["penalty"] == -1e-4).all()
    x[0, 11] = -0.06
    _, _, _, _, info = env._evaluate_transition(x, action, x, after)
    assert not info["hit"].any()
    assert info["success"].tolist() == [True, False, False]
