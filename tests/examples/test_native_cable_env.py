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

"""Exercise rollout wiring with linear test doubles, independent of CUDA solvers."""

from __future__ import annotations

import pytest
import torch

from examples.learning.diff_mujoco_rl.tasks import native_cable_env as native


class _Arm:
    """A scalar response in joint one makes coupling and timing observable."""

    def __init__(self, n: int, device: torch.device, dt: float) -> None:
        self.calls = []

    def transforms(self, state: torch.Tensor) -> torch.Tensor:
        frame = state.new_zeros((len(state), 3, 7))
        frame[:, :, 0] = state[:, :1]
        frame[:, :, 6] = 1.0
        return frame

    def kinematics(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        twists = state.new_zeros((len(state), 3, 6))
        twists[:, :, 0] = state[:, 9:10]
        return self.transforms(state), twists

    def step(
        self,
        state: torch.Tensor,
        target: torch.Tensor,
        wrench: torch.Tensor,
        gravity: torch.Tensor,
    ) -> torch.Tensor:
        self.gravity = gravity
        self.calls.append((state, target, wrench))
        speed = target[:, 0] - state[:, 0] + 0.1 * wrench[:, 0, 0]
        out = state.clone()
        out[:, 0] = state[:, 0] + 0.1 * speed
        out[:, 9] = speed
        return out


class _Cable:
    def __init__(self) -> None:
        self.calls = []

    def step(
        self,
        poses: torch.Tensor,
        twists: torch.Tensor,
        frame: torch.Tensor,
        velocity: torch.Tensor,
        wrench: torch.Tensor,
        gravity: torch.Tensor,
        forces: torch.Tensor,
        proxy: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        self.gravity = gravity
        self.calls.append((frame, velocity, wrench, proxy))
        next_pose = poses.clone()
        next_pose[:, :, 0] = poses[:, :, 0] + 0.01 * (
            frame[:, :1, 0] + velocity[:, :1, 0] + proxy[:, :1, 0] + forces[:, :, 0]
        )
        reaction = 0.1 * wrench + 0.01 * poses[:, :1, :1]
        return next_pose, twists, reaction, proxy + 0.01 * frame


@pytest.fixture(autouse=True)
def _solvers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native, "NativeCableArm", _Arm)
    monkeypatch.setattr(native, "_cable_solver", lambda device: _Cable())


def test_target_timing_and_proxy_handoff() -> None:
    env = native.NativeCableEnv(2, device="cpu", training=False)
    action = torch.full((2, 8), 0.3)
    assert torch.equal(env.reset()[0], env.reset(seed=11)[0])
    assert (env.gravity[:, 2] == -9.81).all()
    assert torch.equal(env.proxy_pose, env.arm.transforms(env.arm_state))
    _, _, _, _, info = env.step(action)
    assert info["finger_forces"].shape == (2, 16, 2)
    assert env.arm.gravity is env.cable.gravity
    assert len(env.arm.calls) == len(env.cable.calls) == 16
    for i, ((arm, target, reaction), (frame, velocity, prev, proxy)) in enumerate(
        zip(env.arm.calls, env.cable.calls, strict=True)
    ):
        start = env.arm.calls[i // 4 * 4][0]
        assert torch.equal(target, env.task.targets(start, action))
        assert torch.equal(reaction, prev)
        assert torch.equal(frame, env.arm.transforms(arm))
        next_arm = env.arm.calls[i + 1][0] if i < 15 else env.arm_state
        assert torch.equal(velocity, env.arm.kinematics(next_arm)[1])
        next_proxy = env.cable.calls[i + 1][3] if i < 15 else env.proxy_pose
        assert torch.equal(next_proxy, proxy + 0.01 * frame)


def test_cut_is_bidirectional_preserves_forward_and_keeps_other_gradients() -> None:
    full = native.NativeCableEnv(2, device="cpu")
    cut = native.NativeCableEnv(2, device="cpu", ablation="no_coupling")
    action = torch.full((2, 8), 0.2, requires_grad=True)
    outputs = []
    for env in (full, cut):
        initial = env.poses.requires_grad_()
        forces = env.body_forces.requires_grad_()
        obs, reward, _, _, info = env.step(action)
        outputs.append((obs, reward, env._phys_state))
        forward, local, external = torch.autograd.grad(
            info["poses"].sum(),
            (action, initial, forces),
            retain_graph=True,
            allow_unused=True,
        )
        (feedback,) = torch.autograd.grad(
            info["arm_state"].sum(), initial, retain_graph=True, allow_unused=True
        )
        if env is full:
            assert forward.abs().sum() > 0 and feedback.abs().sum() > 0
        else:
            assert forward is feedback is None
        assert local.abs().sum() > 0 and external.abs().sum() > 0
        assert torch.equal(
            torch.autograd.grad(obs[:, -8:].sum(), action)[0], torch.ones_like(action)
        )
        assert torch.equal(env.detach_state(), obs)
        assert all(not t.requires_grad for t in env.capture_checkpoint_state()[0])
    for a, b in zip(*outputs, strict=True):
        assert torch.equal(a, b)


def test_row_reset_preserves_live_graph_success_and_exact_replay() -> None:
    env = native.NativeCableEnv(2, device="cpu")
    env.common_step = 15000
    env._step_count[0] = 149
    env.goal[:, :3] = env.poses[:, 6, :3]
    snapshot = env.capture_checkpoint_state()
    action = torch.full((2, 8), 0.2, requires_grad=True)
    obs, reward, term, trunc, info = env.step(action)
    assert not term.any() and trunc.tolist() == [True, False]
    assert info["success"].all()
    assert torch.equal(info["terminal_observation"][:, -8:], action)
    assert not obs[0, -8:].any()
    assert torch.equal(env.proxy_pose[0], env.arm.transforms(env.arm_state)[0])
    assert torch.equal(env.proxy_pose[1], info["proxy_pose"][1])
    assert not env.wrench[0].any() and env.wrench[1].any()
    assert env.interactions == 30002
    torch.testing.assert_close(env.gravity[:, 2], torch.tensor([-9.81, -0.0001]))
    assert env.action_rate_weight.item() == pytest.approx(-0.1)
    (gradient,) = torch.autograd.grad(obs.sum(), action)
    assert not gradient[0].any() and gradient[1].any()
    env.restore_checkpoint_state(*snapshot)
    replay = env.step(action)
    assert torch.equal(obs, replay[0]) and torch.equal(reward, replay[1])
    env.goal = env.goal.clone()
    env.goal[:, 2] = 0.5
    last = env.step(action)[-1]
    assert not last["hit"].any()
    assert last["success"].tolist() == [False, True]
    env.reset(seed=11)
    assert env.interactions == 0 and env.action_rate_weight.item() == pytest.approx(
        -0.001
    )


def test_capture_uses_measured_geometry_and_brakes_before_crossing() -> None:
    from examples.learning.diff_mujoco_rl.tasks.cable_training import capture_bonus

    arm = torch.eye(3)[None].repeat(5, 1, 1)
    ee = torch.tensor([[0.0, 0.0, 0.008]]).repeat(5, 1)
    before = ee.clone()
    before[3, 2] += 0.01
    # Horizontal segment centred at the pad height. Row 2 is a miss on
    # the outside of the finger. Row 4 carries the enclosed rod upwards.
    rod = torch.tensor([[[0.0, 0.0, 0.00825, 0.0, 2**-0.5, 0.0, 2**-0.5]]]).repeat(
        5, 1, 1
    )
    rod[2, 0, 1] = 0.015
    rod[4, 0, 2] += 0.06
    ee[4, 2] += 0.06
    gap = torch.full((5, 2), 0.00507)
    gap[1] = 0.032
    gap.requires_grad_()
    score = capture_bonus(ee, before, arm, gap, rod)
    assert score[4] > score[0] > score[1] > score[2]
    assert score[3] < score[0]
    # 11.5 mm passes around a 10 mm rod without supporting it.
    loose = torch.full_like(gap, 0.00577)
    assert capture_bonus(ee, before, arm, loose, rod)[0] < score[0]
    g = torch.autograd.grad(score.sum(), gap)[0]
    assert (g[1] < 0).all()
    # Independent directional check on the open configuration.
    h = 0.00001
    numeric = (
        capture_bonus(ee, before, arm, gap + h, rod)[1]
        - capture_bonus(ee, before, arm, gap - h, rod)[1]
    ) / (2 * h)
    torch.testing.assert_close(numeric, g[1].sum(), atol=0.01, rtol=0.002)


def test_cable_adjoint_cap_preserves_other_worlds_and_relative_signs() -> None:
    from examples.learning.diff_mujoco_rl.tasks.cable_training import (
        limit_cable_adjoint,
    )

    x = tuple(torch.randn(3, 1, k, requires_grad=True) for k in (7, 6, 6, 7))
    counts = torch.zeros(3, dtype=torch.long)
    y = limit_cable_adjoint(x, counts, bound=2.0)
    assert all(torch.equal(before, after) for before, after in zip(x, y, strict=True))
    parts = [torch.ones_like(v) for v in y]
    parts[0][1, 0, 0] = -8
    parts[3][2, 0, 1] = float("inf")
    grad = torch.autograd.grad(y, x, parts)
    assert counts.tolist() == [3, 1, 1]
    for dx, dy in zip(grad, parts, strict=True):
        assert torch.equal(dx[0], dy[0]) and torch.equal(dx[1], dy[1] / 4)
        assert not dx[2].any()


def test_capture_training_smooth_rate_and_original_scoring() -> None:
    from examples.learning.diff_mujoco_rl.tasks.cable_training import rate_weight

    assert rate_weight(4000) == -0.001
    assert rate_weight(8000) == pytest.approx(-0.0015)
    assert rate_weight(12000) == rate_weight(15001) == -0.002
    with pytest.raises(ValueError, match="training-only"):
        native.NativeCableEnv(2, device="cpu", training=False, capture_training=True)
    plain = native.NativeCableEnv(2, device="cpu")
    shaped = native.NativeCableEnv(
        2, device="cpu", capture_training=True, adjoint_cap=32.0
    )
    plain.common_step = shaped.common_step = 15000
    action = torch.zeros(2, 8)
    o, r, t, u, i = plain.step(action)
    ox, rx, tx, ux, ix = shaped.step(action)
    assert torch.equal(o, ox) and not torch.equal(r, rx)
    assert torch.equal(t, tx) and torch.equal(u, ux)
    assert torch.equal(i["hit"], ix["hit"]) and torch.equal(i["success"], ix["success"])
    assert shaped.action_rate_weight.item() == pytest.approx(-0.002)
