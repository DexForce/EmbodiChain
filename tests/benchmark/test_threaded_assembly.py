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

"""Independent CPU checks for the spindle arm, mixed part batches and deadlines."""

from __future__ import annotations

from math import pi, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from embodichain.extensions.benchmarks.model_based_rl.tasks.assembly._thread_contact import (
    InsertionContact,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.assembly._thread_control import (
    pulse,
    spindle_command,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.assembly._thread_objective import (
    seat_test,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.assembly._threaded_assembly import (
    ThreadedAssemblyEnv,
)


def test_nist_cyclic_batch_and_smooth_normal_load(tmp_path: Path) -> None:
    # At the middle grid knot every point is 0.2 mm below a horizontal plane.
    for kind in ("round", "rectangular", "nut"):
        for size in (4, 8, 12, 16):
            np.savez(
                tmp_path / f"{kind}{size}.npz",
                sdf=np.broadcast_to(np.linspace(-0.05, 0.05, 5) - 0.0002, (5, 5, 5)),
                lo=np.full(3, -0.05),
                spacing=np.full(3, 0.025),
                points=np.zeros((80, 3)),
                travel=0.002,
                pitch=0.002 if kind == "nut" else 0.0,
            )
    parts = InsertionContact(tmp_path, True, 256, torch.device("cpu"))
    assert torch.bincount(parts.index // 4).tolist() == [88, 84, 84]
    assert parts.thread.sum() == 84
    assert parts.names[8:] == ("nut4", "nut8", "nut12", "nut16")
    pose = torch.zeros(256, 7)
    pose[:, 3] = 1
    velocity = torch.zeros(256, 6)
    velocity[:, 2] = -0.1
    velocity.requires_grad_()
    wrench, load, depth = parts.contact(pose, velocity, torch.zeros(256, 3))
    expected = torch.zeros_like(wrench)
    expected[:, 2] = (9500 * 0.0002 + 9 * 0.1) * sqrt(80)
    torch.testing.assert_close(wrench, expected, atol=1e-4, rtol=0)
    torch.testing.assert_close(load, expected[:, 2], atol=1e-4, rtol=0)
    torch.testing.assert_close(depth, torch.full_like(depth, 0.0002))
    (dv,) = torch.autograd.grad(load.sum(), velocity)
    torch.testing.assert_close(dv[:, 2], torch.full_like(load, -9 * sqrt(80)))


def test_thread_turn_is_not_folded_and_thresholds_are_strict() -> None:
    # Double turns count as aligned for straight pegs but fail on the threads.
    turn = torch.tensor(
        [2 * pi, 4 * pi, 1.8 * pi, 2.2 * pi, 2 * pi, 4 * pi, 0.051, 0, 0, 0]
    )
    zero = torch.zeros_like(turn)
    height = zero.clone()
    height[4] = 0.00035
    height[5] = 0.0007
    height[7] = -0.0008
    forces = torch.ones(len(turn), 2)
    forces[8, 1] = 0.05
    peak = zero.clone()
    peak[9] = 0.0008
    _, _, seated, valid = seat_test(
        height, zero, zero, turn, torch.arange(len(turn)) < 5, forces, peak
    )
    assert seated.nonzero().flatten().tolist() == [0, 5, 8, 9]
    assert valid.nonzero().flatten().tolist() == [0, 5]


def test_forge_rates_and_eighty_ms_impulse() -> None:
    command = torch.zeros(2, 2)
    action = torch.tensor([[0.0, 0.0, 1.0, -1.0, 0.0], [0.0, 0.0, -1.0, 1.0, 0.0]])
    state = torch.zeros(2)
    updated, drive = spindle_command(
        action,
        command,
        state,
        state,
        state,
        state + 0.002,
        state + 0.002,
        nist=False,
        timed=True,
    )
    torch.testing.assert_close(
        updated, torch.tensor([[-16e-6, -0.024], [16e-6, 0.024]])
    )
    torch.testing.assert_close(drive, updated)
    plan = torch.tensor([[2, 120, -1, 1.0, 0], [3, 120, 1, 0.5, 0]])
    impulse = torch.zeros(2, 6)
    for completed in range(118, 122):
        wrench, remaining = pulse(plan, torch.full((2,), completed), timed=True)
        # One full sample and 13.4 extra physics intervals.
        impulse += wrench * remaining.clamp(0, 67)[:, None] / 1005
    expected = torch.zeros_like(impulse)
    expected[0, 2] = -3 * 0.08
    expected[1, 5] = 0.018 * 0.08
    torch.testing.assert_close(impulse, expected)


class _ForgeProbe(ThreadedAssemblyEnv):
    @property
    def dynamics_view(self) -> SimpleNamespace:
        return self.view


def test_forge_timeout_is_independent_of_hold_and_overload() -> None:
    # Four failure modes in addition to the fully successful first row.
    # Each row passes at step 600, even if it missed the deadline.
    n = 5
    env = object.__new__(_ForgeProbe)
    env._q = env._v = 10
    env._arm_q = torch.arange(10)
    env._hand = [0]
    env._nist = False
    env._forge = True
    env._intervals = 67
    env.max_episode_steps = 600
    zero = torch.zeros(n, dtype=torch.float64)
    env._goal = zero.new_zeros(n, 3)
    env._parts = SimpleNamespace(
        pitch=zero + 0.002,
        travel=zero + 0.002,
        offset=zero.new_tensor([0, 0, 0.068]),
        thread=torch.ones(n, dtype=torch.bool),
        index=torch.zeros(n, dtype=torch.long),
    )
    pose = zero.new_zeros(n, 17)
    pose[:, 7] = 2 * pi
    pose[:, 10] = 0.0001
    pose[:, 12] = -0.0003
    pose[:, 13] = 1
    force = SimpleNamespace(
        pos=pose[:, None, 10:13] + zero.new_tensor([[0, 0.008, 0], [0, -0.008, 0]]),
        normal_force=zero.new_ones(n, 2),
    )
    wrist = zero.new_zeros(n, 1, 4)
    wrist[:, :, 3] = 1
    env.view = SimpleNamespace(
        qpos=lambda x: x,
        qvel=lambda x: x,
        contacts=lambda x: force,
        mujoco_state=lambda x: x,
        body_poses=lambda x, b: (zero.new_zeros(n, 1, 3), wrist),
    )
    env._spawn_memory = {
        "plan": zero.new_zeros(n, 5),
        "motion": zero.new_zeros(n, 7),
        "command": torch.stack((zero, zero + 2 * pi), 1),
        "origin": zero.new_zeros(n, 2),
        "limit": zero + 5,
        "training_ticks": torch.zeros(n, dtype=torch.long),
    }
    memory = env._initial_task_state(torch.arange(n), None)
    memory["turn"] = zero + 2 * pi
    memory["held"] = torch.full((n,), 6)

    def transition(part: torch.Tensor) -> tuple:
        return env._evaluate_transition(pose, zero.new_zeros(n, 5), part, memory)

    for tick in (449, 450, 600):
        memory["clock"] = torch.full((n,), tick - 1)
        memory["request"] = zero + 2 * pi
        for i in range(67):
            memory[f"depth{i}"] = zero
            memory[f"load{i}"] = zero
        wrist[:, :, 2] = -0.01
        if tick == 449:
            wrist[1, 0, 2] = 0
        if tick == 450:
            wrist[2, 0, 2] = 0.01
            memory["load16"] = zero.clone()
            memory["load16"][3] = 5.1
        if tick == 600:
            # Supply the elapsed 149 samples, except a missed seat at 443.
            memory["held"] += 149
            memory["held"][4] -= 1

        if tick == 449:
            # Exposing lateral error as detached telemetry must not cut the
            # deadline potential's separate derivative with respect to x.
            x = pose.clone().requires_grad_()
            (grad,) = torch.autograd.grad(transition(x)[0].sum(), x)
            shift = torch.zeros_like(pose)
            shift[:, 10] = 1e-9
            diff = (transition(pose + shift)[0] - transition(pose - shift)[0]) / 2e-9
            torch.testing.assert_close(grad[:, 10], diff, rtol=1e-7, atol=1e-5)
        _, _, done, memory, info = transition(pose)
        if tick < 600:
            assert not done.any()
            assert not info["success"].any()
    assert info["success"].tolist() == [True, False, True, True, True]
    assert info["reference_nominal"].tolist() == [True, True, False, True, True]
    assert info["reference_final"].all() and info["terminal_task_success"].all()
    assert info["both_endpoints_safe"].tolist() == [True, False, False, False, False]
