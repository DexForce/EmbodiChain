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

"""CPU contract checks for the Isaac Lab v3 joint-position cube example."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from examples.learning.diff_mujoco_rl.tasks import native_cube as native


def test_absolute_target_and_binary_finger_have_no_surrogate_gradient() -> None:
    task = native.NativeCubeTask()
    action = torch.zeros((3, 8))
    action[:, 0] = 2.5
    action[:, 7] = torch.tensor([-1e-7, 0.0, 1e-7])
    action.requires_grad_()
    targets = task.targets(action)
    assert torch.equal(
        targets[:, 7:], torch.tensor([[0.0, 0.0], [0.04, 0.04], [0.04, 0.04]])
    )
    assert torch.all(targets[:, 0] == 1.25)
    assert torch.allclose(
        targets[0, 1:7], torch.tensor([-0.569, 0.0, -2.810, 0.0, 3.037, 0.741])
    )
    (grad,) = torch.autograd.grad(targets.sum(), action)
    assert torch.all(grad[:, :7] == 0.5)
    assert not grad[:, 7].any()


def test_strict_lift_goal_and_drop_with_integrated_penalties() -> None:
    # The final row models a drop at the timeout. Both flags must survive.
    cube = torch.zeros((5, 3))
    cube[:, 2] = torch.tensor([0.3, 0.3, 0.04, -0.05, -0.051])
    goal = torch.zeros((5, 7))
    goal[:, 6] = 1.0
    goal[:, :3] = cube
    goal[1, 1] = 0.05
    qd = torch.zeros((5, 9))
    qd[:, 8] = 2.0
    act = torch.zeros((5, 8), requires_grad=True)
    prev = torch.zeros_like(act)
    prev[:, 7] = 1.0
    count = torch.tensor([249, 249, 249, 249, 250])
    result = native.NativeCubeTask.evaluate(
        qd, cube, cube, goal, act, prev, count, -0.1
    )
    assert result.hit.tolist() == [True, False, False, False, False]
    assert result.terminated.tolist() == [False] * 4 + [True]
    assert torch.equal(result.terminated, result.truncated)
    assert result.raw[0].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 4.0]
    # 37 * 0.02 less the squared rate and passive joint-speed penalties.
    assert result.reward[0].item() == pytest.approx(0.73)
    assert result.reward[2].item() == pytest.approx(0.01)
    (da,) = torch.autograd.grad(result.reward.sum(), act)
    torch.testing.assert_close(da[:, 7], torch.full((5,), 0.004))


class _StaticScene:
    """Supply a terminal state to the real manager without launching the GPU."""

    def __init__(self, path: Path, n: int, device: torch.device) -> None:
        self.home = torch.tensor(
            [
                0.0,
                -0.569,
                0.0,
                -2.81,
                0.0,
                3.037,
                0.741,
                0.04,
                0.04,
                0.5,
                0.0,
                0.055,
                1.0,
                0.0,
                0.0,
                0.0,
            ]
            + [0.0] * 15
        )
        self.model = self.solver = None
        self.adjoint = self
        self.robot_state_mask = None
        self.controls: list[torch.Tensor] = []

    def step(
        self, state: torch.Tensor, ctrl: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        self.controls.append(ctrl)
        return state, None

    def ee(self, state: torch.Tensor) -> torch.Tensor:
        return state[:, 9:12]


def test_episode_memory_and_partial_reset_at_curriculum_transition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(native, "_CubeDynamics", _StaticScene)
    env = native.NativeCubeEnv(
        2, model_path="stub", device="cpu", ablation="no_transfer"
    )
    obs, _ = env.reset(seed=11)
    assert obs.shape == (2, 36)
    assert not obs[:, :18].any()
    assert torch.all(obs[:, 20] == 0.055)
    assert torch.all(obs[:, 27] == 1.0)
    mask = env.adjoint.robot_state_mask
    assert mask[:9].all() and mask[16:25].all()
    assert mask.sum() == 18
    env.common_step = 9999
    env._step_count[0] = 247
    env.state[0, 9:12] = env.goal[0, :3]
    action = torch.ones((2, 8))
    _, _, _, trunc, info = env.step(action)
    first, second = env.adjoint.controls
    assert torch.equal(first, second) and torch.equal(first, info["control"][:, :8])
    assert info["hit"].tolist() == [1.0, 0.0] and not trunc.any()
    # A hit survives moving away. Exceeding 10,000 without a reset is insufficient.
    env.state[0, 11] = 0.02
    env.step(action)
    assert env.penalty_weight.item() == pytest.approx(-1.0e-4)
    checkpoint = env.capture_checkpoint_state()
    obs, rew, _, trunc, info = env.step(-action)
    assert trunc.tolist() == [True, False]
    assert info["success"].tolist() == [True, False] and not info["hit"].any()
    assert torch.all(info["terminal_observation"][:, -8:] == -1.0)
    assert not obs[0, -8:].any() and torch.all(obs[1, -8:] == -1.0)
    assert rew[0].item() == pytest.approx(0.019936)
    assert env.penalty_weight.item() == pytest.approx(-0.1)
    _, _, _, _, next_info = env.step(action)
    assert not next_info["success"].any()
    env.restore_checkpoint_state(*checkpoint)
    replay, again, _, _, _ = env.step(-action)
    assert torch.equal(replay, obs) and torch.equal(again, rew)


def test_speed_reaction_preserves_coupling_without_clipping_twice() -> None:
    """A two-axis analytic subproblem embedded in a nine-drive Panda tree."""
    import mujoco
    from examples.learning.diff_mujoco_rl.tasks.cube_drive import (
        CubeDrive,
        prepare_drive,
    )
    from examples.learning.diff_mujoco_rl.core.fk import BatchedMuJoCoFK

    # Keep USD files and the external engine out of the CPU regression test.
    inertia = '<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>'
    links = "".join(
        f'<body>{inertia}<joint name="arm{i}" armature=".1"/>' for i in range(7)
    )
    fingers = "".join(
        f'<body>{inertia}<joint name="panda_finger_joint{i}" type="slide" axis="0 1 0" armature=".1"/></body>'
        for i in (1, 2)
    )
    motors = "".join(
        f'<position joint="arm{i}" kp="300" kv="2" forcerange="-{e} {e}"/>'
        for i, e in enumerate([87] * 4 + [12] * 3)
    )
    xml = f"""<mujoco><option timestep=".01"/>
    <worldbody><body>{links}<body>{fingers}</body>{'</body>'*7}</body>
    <body>{inertia}<freejoint/></body></worldbody>
    <equality><joint joint1="panda_finger_joint1" joint2="panda_finger_joint2"/></equality>
    <actuator>{motors}<position joint="panda_finger_joint1" kp="350" kv="10" forcerange="-200 200"/></actuator>
    <keyframe><key ctrl="0 0 0 0 0 0 0 0"/></keyframe></mujoco>"""
    assert prepare_drive(xml, "authored") == (xml, None, None)
    current, _, _ = prepare_drive(xml, "v3_resolve")
    v3 = mujoco.MjModel.from_xml_string(current)
    assert (v3.nu, v3.neq) == (8, 1)
    text, ratio, limit = prepare_drive(xml, "legacy_resolve")
    m = mujoco.MjModel.from_xml_string(text)
    assert (m.nu, m.neq) == (9, 0)
    assert not m.actuator_forcelimited[:7].any() and m.actuator_forcelimited[7:].all()
    drive = CubeDrive(m, BatchedMuJoCoFK(m, "cpu"), ratio, limit)
    metric = torch.eye(9).expand(2, -1, -1).clone()
    metric[:, :2, :2] = torch.tensor([[2.0, 0.5], [0.5, 1.0]])
    # Inject a known positive-definite metric so the constrained minimizer
    # and its derivative follow directly from conservation of joint 2 momentum.
    state = torch.zeros(2, 31)
    target = torch.zeros(2, 9)
    target[0, 0] = 2.0
    control = drive.command(state, target)
    assert (control[0, 0] * 80).item() == pytest.approx(87.0)
    sample = torch.zeros_like(state)
    sample[:, 16] = torch.tensor([4.175, 1.0])
    sample.requires_grad_()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(drive, "metric", lambda q: metric)
        corrected, _, change = drive.correct(state, sample, control)
    torch.testing.assert_close(change[0, :2], torch.tensor([-2.0, 1.0]))
    # The -350 Nm reaction must not be limited to the motor's 87 Nm.
    assert (corrected[0, 0] * 80).item() == pytest.approx(87.0 - 350.0)
    torch.testing.assert_close(corrected[1], control[1])
    trial = sample.clone()
    trial[:, 16:25] = trial[:, 16:25] + change
    trial[:, :9] = state[:, :9] + 0.01 * trial[:, 16:25]
    projected = drive.integrate(state, trial, metric, change)
    torch.testing.assert_close(projected[:, :9], 0.01 * projected[:, 16:25])
    torch.testing.assert_close(
        projected[:, 16:18], torch.tensor([[2.175, 1.0], [1.0, 0.0]])
    )
    grad = torch.autograd.grad(projected[:, 16:18].sum(), sample)[0]
    torch.testing.assert_close(grad[:, 16], torch.tensor([0.5, 1.0]))
