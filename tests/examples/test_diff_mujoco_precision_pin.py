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
"""CPU checks for paired controller and physical fixture perturbations."""

from __future__ import annotations

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from examples.learning.diff_mujoco_rl.tasks import pin_model
from examples.learning.diff_mujoco_rl.tasks.gradient_study import StudyPin
from examples.learning.diff_mujoco_rl.tasks.precision_pin import (
    PrecisionPin,
    _socket_xml,
)

pytestmark = pytest.mark.no_sim


def test_pin_perturbation_moves_the_socket_and_only_scales_selected_surfaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Substitute the optional arm asset. Use the production free pin, chamfer
    # and all 32 collision boxes, and check the compiled contact materials.
    template = """<mujoco><option/><default><geom/></default><worldbody>
    <body name="cube"/><geom name="table" type="plane" size="2 2 .05"/>
    <geom name="left_finger_pad" size=".01" friction="1.5 .005 .0001"/>
    <geom name="right_finger_pad" size=".01" friction="1.5 .005 .0001"/>
    </worldbody></mujoco>"""
    monkeypatch.setattr(pin_model, "build", lambda robot: template)
    xml = pin_model.pin_scene()
    base = mujoco.MjModel.from_xml_string(xml)
    for condition in ("fixture", "pads"):
        shifted = mujoco.MjModel.from_xml_string(
            _socket_xml(xml, condition, (0.15, -0.10))
        )
        for i in range(base.ngeom):
            name = base.geom(i).name
            wall = name.startswith("wall")
            selected = (
                (wall or name == "pin")
                if condition == "fixture"
                else name.endswith("_pad")
            )
            np.testing.assert_allclose(
                shifted.geom_pos[i] - base.geom_pos[i],
                [0.00015, -0.0001, 0] if wall else [0, 0, 0],
                atol=1e-12,
            )
            np.testing.assert_allclose(
                shifted.geom_friction[i],
                base.geom_friction[i] * [0.8 if selected else 1.0, 1.0, 1.0],
            )


def _env(controller: str) -> PrecisionPin:
    env = PrecisionPin.__new__(PrecisionPin)
    env.controller = controller
    env.robust = True
    env.num_envs = 2
    env.nq = 16
    env._phys_state = torch.zeros(2, 31)
    env._phys_state[:, 9:12] = torch.tensor([0.47, 0.00012, 0.052])
    env._phys_state[:, 12] = 1
    env._phys_state[1, 11] = 0.028
    env._reset_rng = torch.Generator().manual_seed(11)
    env.offset_mm = torch.zeros(2)
    env.target = torch.tensor([0.47, 0.0, 0.025])
    env.scale = torch.tensor([1000.0, 1000.0, 40.0])
    env.feed = env.peak = torch.zeros(2)
    env.held = torch.zeros(2, dtype=torch.long)
    env.lateral = torch.eye(2, 7)
    env.knots = torch.zeros(267, 7)
    env.ranges = torch.tensor([[-1.0, 1.0]]).expand(9, -1)
    env.interactions = 0
    env._prev_action = torch.zeros(2, 4)
    env._step_count = torch.tensor([0, 149])
    env._last_con_out = torch.zeros(2, 3, 17)
    env.control_substeps = 1
    env.max_episode_steps = 150
    env.adjoint = SimpleNamespace(step=lambda x, ctrl: (x, env._last_con_out))
    env.fk = SimpleNamespace(forward=lambda q: (None, None))
    env._sample_initial_state = lambda n: env._phys_state.clone()
    env._reset_task_buffers(None)
    return env


def test_pin_fixed_rate_holds_offset_and_restores_partial_timeout_history() -> None:
    env, legacy = _env("c0"), _env("c1")
    act = torch.tensor([[0.75, -0.5, 1.0, 0.0]]).expand(2, -1)
    torch.testing.assert_close(env._cmd(act), torch.full((2,), 0.24))
    assert legacy._cmd(act)[0] < 0.24 < legacy._cmd(act)[1]
    torch.testing.assert_close(
        legacy._action_to_ctrl(act),
        StudyPin._action_to_ctrl(legacy, act),
        rtol=0,
        atol=0,
    )
    state = env.capture_checkpoint_state()
    obs, _, _, done, info = env.step(act)
    assert done.tolist() == [False, True]
    assert obs.shape == (2, 50)
    torch.testing.assert_close(obs[:, 46:48], torch.tensor([[0.075, 0.15], [0.0, 0.2]]))
    torch.testing.assert_close(info["terminal_observation"][:, 32:36], act)
    hold = env.step(torch.zeros_like(act))[0]
    torch.testing.assert_close(hold[:, 46:48], obs[:, 46:48])
    env.restore_checkpoint_state(*state)
    torch.testing.assert_close(env.step(act)[0], obs, rtol=0, atol=0)


def test_pin_precision_reward_is_shared_and_rotates_tip_towards_center() -> None:
    env = _env("c0")
    st = env._phys_state.clone().double()
    st[:, 9:12] = env.target.double()
    st[:, 9] += 50e-6
    st[:, 14] = torch.tensor([0.001, -0.001])
    st[:, 12] = (1 - st[:, 14].square()).sqrt()
    st.requires_grad_()
    c = env._last_con_out.double()
    c[:, :2, 2] = torch.tensor([0.004, -0.004])
    c[:, :2, 3] = 0.04
    c[:, :2, 16] = 2
    c.requires_grad_()
    env.feed = torch.full((2,), 26.5)
    a = torch.full((2, 4), 0.5, dtype=torch.double, requires_grad=True)

    def evaluate():
        r = env._control_reward(st.detach(), st, a, env._prev_action, c)
        return (r, *torch.autograd.grad(r.sum(), (st, a, c)))

    out = evaluate()
    assert out[0][0] > out[0][1]
    assert out[1][1, 14] > 0 and out[3][:, :2, 16].gt(0).all()
    env.controller = "c1"
    for actual, expected in zip(evaluate(), out, strict=True):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
