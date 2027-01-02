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
"""CPU checks for Factory PegInsert scoring and policy state boundaries."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from examples.learning.diff_mujoco_rl.tasks.p0_pin import P0Pin, _factory_score

pytestmark = pytest.mark.no_sim


def test_factory_uses_base_not_shaft_center_and_four_axial_keypoints() -> None:
    # A 0.12 rad inclination displaces the shaft center 3 mm from the base.
    # Swap which point is centered. Keep both bases at socket-bottom height.
    r = Rotation.from_rotvec([0.0, 0.12, 0.0])
    axis = r.apply([0.0, 0.0, 1.0])
    target = np.array([0.47, 0.0, 0.025])
    base_goal = target - [0.0, 0.0, 0.025]
    bases = np.tile(base_goal, (4, 1))
    bases[1, 0] -= 0.025 * axis[0]
    bases[2:, 2] += [0.00101, 0.02251]
    state = np.zeros((4, 31))
    state[:, 9:12] = bases + 0.025 * axis
    state[:, 12:16] = r.as_quat()[[3, 0, 1, 2]]
    valid, reward = _factory_score(torch.from_numpy(state), torch.from_numpy(target))
    assert valid.tolist() == [True, False, False, False]

    offsets = np.zeros((4, 3))
    offsets[:, 2] = np.linspace(-0.075, 0.075, 4)
    markers = bases[:, None] + r.apply(offsets)
    goal = base_goal + offsets
    d = np.linalg.norm(markers - goal, axis=2).mean(axis=1)
    dense = sum(1 / (2 * np.cosh(a * d) + b) for a, b in [(5, 4), (50, 2), (100, 0)])
    np.testing.assert_allclose(reward.numpy(), dense + [2, 0, 1, 0], atol=1e-12)


def _pin_probe() -> P0Pin:
    # Exercise the production action, scoring, timeout and checkpoint paths
    # without the optional Panda asset or CUDA contact backend.
    env = P0Pin.__new__(P0Pin)
    env.robust = env.align_tip = True
    env.device = torch.device("cpu")
    env.num_envs = 2
    env.nq = 16
    env._reset_rng = torch.Generator().manual_seed(11)
    env.target = torch.tensor([0.47, 0.0, 0.025])
    env.scale = torch.tensor([1000.0, 1000.0, 40.0])
    env._phys_state = torch.zeros(2, 31)
    env._phys_state[:, 9:12] = env.target
    env._phys_state[:, 12] = 1
    env.interactions = 0
    env._step_count = torch.tensor([148, 0])
    env._prev_action = torch.zeros(2, 4)
    env._last_con_out = torch.zeros(2, 1, 17)
    env.held = torch.zeros(2, dtype=torch.long)
    env.feed = env.peak = torch.zeros(2)
    env.lateral = torch.eye(2, 7)
    env.knots = torch.zeros(267, 7)
    env.ranges = torch.tensor([[-1.0, 1.0]]).expand(9, -1)
    env.filtered = torch.zeros_like(env._prev_action)
    env._reset_task_buffers(None)
    env.control_substeps = 1
    env.max_episode_steps = 150
    env.fk = SimpleNamespace(forward=lambda q: (None, None))
    env._seed = 11
    env.initial = env._phys_state[0].clone()
    env.initial[11] = 0.052
    env.action_dim = 4
    env.adjoint = SimpleNamespace(step=lambda st, ctrl: (st, env._last_con_out))

    return env


def test_pin_filter_checkpoint_and_independent_terminal_verdicts() -> None:
    env = _pin_probe()
    action = torch.tensor([[0.1, -0.5, 1.0, 0.2]]).repeat(2, 1).requires_grad_()
    first, *_ = env.step(action)
    saved, meta = env.capture_checkpoint_state()
    obs, _, _, done, info = env.step(action)
    assert done.tolist() == [True, False]
    # No finger contacts, so perfect geometric seating cannot pass strict.
    assert info["isaac_valid"].all() and not info["success"].any()
    assert info["isaac_success"].tolist() == [True, False]
    assert not env.filtered[0].any()
    torch.testing.assert_close(env.filtered[1], 0.36 * action[1])
    torch.testing.assert_close(env.feed, torch.tensor([0.0, 0.14]))
    torch.testing.assert_close(env.restore_checkpoint_state(saved, meta), first)
    torch.testing.assert_close(env.step(action)[0], obs)
    assert env.filtered.requires_grad
    assert not env.detach_state().requires_grad


@pytest.mark.parametrize(
    ("options", "limit"), [({}, 26.6), ({"refinement": True}, 26.9)]
)
def test_pin_stroke_is_signed_and_reaches_its_last_ik_interval(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, bool], limit: float
) -> None:
    from examples.learning.diff_mujoco_rl.tasks import p0_pin

    def initialize(env: P0Pin, count: int, **kwargs: object) -> None:
        env.initial = torch.zeros(31)
        env._prev_action = torch.zeros(count, 4)
        env.lateral = torch.zeros(2, 7)
        env.ranges = torch.tensor([[-100.0, 100.0]]).expand(9, -1)

    # A synthetic nonlinear arm joint distinguishes interpolation in the
    # final interval from extrapolation out of the original table.
    def reference(intervals: int = 266) -> np.ndarray:
        q = np.zeros((intervals + 1, 7))
        q[:, 0] = np.arange(intervals + 1) / 10
        q[-1, 1] = 1.0
        return q

    monkeypatch.setattr(p0_pin.StudyPin, "__init__", initialize)
    monkeypatch.setattr(p0_pin, "_upright_knots", reference)
    env = P0Pin(4, device="cpu", **options)
    env.feed = torch.tensor([limit - 0.025, limit, limit, limit - 0.1])
    actions = torch.zeros(4, 4)
    actions[:, 2] = torch.tensor([1.0, 0.0, -1.0, 1.0])
    actions.requires_grad_()
    ctrl = env._action_to_ctrl(actions)
    # From rest, the first filtered axial change is at most 0.05 mm.
    torch.testing.assert_close(
        ctrl[:, 0], torch.tensor([limit, limit, limit - 0.05, limit - 0.05])
    )
    torch.testing.assert_close(
        ctrl[:, 1], torch.tensor([1.0, 1.0, 0.5, 0.5]), atol=4e-5, rtol=0
    )
    dz = torch.autograd.grad(ctrl[:, 0].sum(), actions)[0][:, 2]
    torch.testing.assert_close(dz[[0, 2, 3]], torch.tensor([0.0, 0.05, 0.05]))


def test_pin_curriculum_uses_transition_clock_and_keeps_the_paired_reset() -> None:
    env = _pin_probe()
    env.clearance = True
    env.record_pin_geoms = True
    env.adjoint.last_contact_geoms = torch.full((2, 1, 2), -1.0)
    env.curriculum_steps = 4
    env.knots[:, 0] = torch.arange(267) / 1000
    obs, _ = env.reset(seed=11)
    assert torch.equal(obs, env.reset()[0])
    assert env.interactions == 0
    assert (env.feed == 2.04).all()
    assert ((env._phys_state[:, 9:11] - env.target[:2]).norm(dim=1) < 28e-6).all()
    torch.testing.assert_close(env._phys_state[:, 11], torch.full((2,), 0.04996))
    control = env._action_to_ctrl(torch.zeros(2, 4))
    torch.testing.assert_close(control[:, :7], env._phys_state[:, :7])
    assert not control[:, 7:].any()
    # A mixed timeout must not rewind the global schedule or the surviving row.
    env._step_count[:] = torch.tensor([149, 148])
    saved, meta = env.capture_checkpoint_state()
    next_obs, *_, info = env.step(torch.zeros(2, 4))
    assert env.interactions == 2 and env._step_count.tolist() == [0, 149]
    torch.testing.assert_close(env.feed, torch.tensor([1.02, 2.04]))
    assert not info["isaac_success"].any()
    assert torch.equal(
        next_obs, env.restore_checkpoint_state(*env.capture_checkpoint_state())
    )
    env.restore_checkpoint_state(saved, meta)
    assert env.interactions == 0
    assert torch.equal(next_obs, env.step(torch.zeros(2, 4))[0])
    env.step(torch.zeros(2, 4))
    assert env.interactions == 4
    torch.testing.assert_close(env.feed, torch.tensor([1.02, 0.0]))
    eval_env = _pin_probe()
    assert torch.equal(
        env._sample_initial_state(2, torch.Generator().manual_seed(11)),
        eval_env.reset()[0][:, :31],
    )


def test_pin_contact_ids_are_per_substep_and_independent_of_old_success() -> None:
    env = _pin_probe()
    env.clearance = env.record_pin_geoms = True
    env.control_substeps = 2
    env._step_count[:] = 149
    env.held[:] = 7
    # Both rows pass the historic position heuristic. The second has two
    # contacts with the same finger at the final substep, so it fails true grip.
    contacts = torch.zeros(2, 2, 3, 17)
    contacts[..., 3] = 0.03
    contacts[..., 0] = -2e-6
    contacts[..., 16] = 0.02
    contacts[:, :, 0, 2], contacts[:, :, 1, 2] = 0.004, -0.004
    ids = torch.tensor(
        [
            [[[32, 34], [36, 1], [-1, -1]], [[35, 36], [36, 34], [-1, -1]]],
            [[[36, 34], [35, 36], [-1, -1]], [[34, 36], [36, 34], [0, 35]]],
        ]
    )
    samples = iter(zip(contacts, ids))

    def substep(state: torch.Tensor, ctrl: torch.Tensor) -> tuple:
        con, env.adjoint.last_contact_geoms = next(samples)
        return state, con

    env.adjoint.step = substep
    _, _, _, tr, info = env.step(torch.zeros(2, 4))
    assert tr.all() and info["success"].all() and info["isaac_success"].all()
    assert info["pad_wall"].tolist() == [True, False]
    assert info["pad_wall_substeps"].tolist() == [[True, False], [False, False]]
    assert info["pad_grip"].tolist() == [True, False]
    torch.testing.assert_close(info["pin_wall_um"], torch.tensor([2.0, 0.0]))
    assert not env.held.any()


def test_pin_entry_bonus_tracks_actual_bottom_without_request_or_force_labels() -> None:
    env = _pin_probe()
    env.clearance = True
    state = env.initial.repeat(2, 1)
    state[1, 9] += 0.0002
    state.requires_grad_()
    a = torch.zeros(2, 4)
    con = env._last_con_out
    reward = env._control_reward(state, state, a, a, con)
    _, original = _factory_score(state, env.target)
    assert torch.equal(original, env._isaac_reward)
    bonus = reward - original
    assert bonus[0] > bonus[1] > 0
    jac = torch.autograd.grad(bonus.sum(), state)[0]
    assert (jac[:, 11] < 0).all() and jac[1, 9] < 0
    assert torch.equal(reward, env._control_reward(state, state, a + 1, a, con + 1))


@pytest.mark.parametrize("coordinated", [False, True])
def test_timed_pin_moving_grip_frame_clearance_and_reset(coordinated: bool) -> None:
    env = _pin_probe()
    env.coordinated = coordinated
    env.timed = env.record_pin_geoms = env.clearance = True
    env.adjoint.last_contact_geoms = torch.full((2, 1, 2), -1.0)
    # Two independent pad boxes with different tilts. Use the world positions
    # of all vertices as an independent reference for the rim clearance.
    pad = torch.tensor([[0.47, -0.008, 0.0401], [0.47, 0.008, 0.0401]])
    rotations = Rotation.from_euler("x", [[180.0], [178.0]], degrees=True).as_matrix()
    rot = torch.tensor(rotations, dtype=torch.float32)
    env._pad_half = torch.tensor([[0.011, 0.004, 0.015]]).expand(2, 3)

    def forward(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Joint 0 translates the entire grip. The pin stays a free body.
        offset = torch.stack((q[:, 0], q[:, 0] * 0, q[:, 0] * 0), 1)
        return pad + offset[:, None], rot.expand(len(q), -1, -1, -1)

    env.fk = SimpleNamespace(
        forward=forward,
        geom_bodyid=[0] * 35 + [1],
        geom_pos=torch.zeros(36, 3),
        geom_mat=torch.eye(3).expand(36, -1, -1),
    )
    env._reset_task_buffers(None)
    env._phys_state[:, 0] += 0.0002
    env._phys_state[:, 9] += 0.0002
    env._phys_state[:, 11] += 0.0003
    env._step_count[:] = torch.tensor([149, 0])
    initial = env.detach_state()
    assert initial.shape == (2, 57)
    torch.testing.assert_close(
        initial[:, -5:-2], torch.tensor([[0.0, 0.0, 0.3]]).expand(2, -1)
    )
    signs = np.asarray(np.unravel_index(np.arange(8), (2, 2, 2))).T * 2 - 1
    corners = signs * np.array([0.011, 0.004, 0.015])
    expected = 1000 * (
        0.0401 + (corners @ rotations.transpose(0, 2, 1))[:, :, 2].min(1) - 0.025
    )
    np.testing.assert_allclose(initial[0, -2:].numpy(), expected, atol=1e-5)

    saved = env.capture_checkpoint_state()
    a = torch.zeros(2, 4, requires_grad=True)
    live, _, _, done, info = env.step(a)
    assert done.tolist() == [True, False]
    assert not live[0, -5:-2].any()
    torch.testing.assert_close(live[1, -5:], initial[1, -5:])
    torch.testing.assert_close(info["grip_slip_mm"], initial[:, -5:-2])
    if coordinated:
        assert (info["coordination_cost"] > 0).all()
        assert (info["grip_cost"] >= info["coordination_cost"]).all()
    else:
        assert "coordination_cost" not in info
    assert not env.detach_state().requires_grad
    torch.testing.assert_close(env.restore_checkpoint_state(*saved), initial)


def test_timed_grip_cost_guides_recovery_before_contact() -> None:
    from examples.learning.diff_mujoco_rl.tasks.p0_pin import _grip_cost

    slip = torch.tensor([[0.0, 0.0, 0.3]] * 3, requires_grad=True)
    gap = torch.tensor([[0.10, 0.25]] * 3, requires_grad=True)
    cost = _grip_cost(
        slip,
        gap,
        torch.full((3,), 24.0),
        torch.zeros(3, 2),
        torch.tensor([False, True, True]),
        torch.tensor([0.0, 0.0, 4.0]),
    )
    assert cost[0] < cost[1] < cost[2]
    dz, dg = torch.autograd.grad(cost.sum(), (slip, gap))
    assert (dz[:, 2] > 0).all()
    assert (dg[:, 0] < 0).all() and not dg[:, 1].any()


def test_timed_peg_retains_chamfer_and_faces_both_pads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from examples.learning.diff_mujoco_rl.tasks import pin_model
    from examples.learning.diff_mujoco_rl.tasks.p0_pin import _factory_xml

    # Use the actual shaft and socket builders without the Panda asset.
    monkeypatch.setattr(
        pin_model,
        "build",
        lambda robot: (
            "<mujoco><option/><default><geom/></default>"
            '<worldbody><body name="cube"/></worldbody></mujoco>'
        ),
    )
    scene = pin_model.pin_scene()
    old = ET.fromstring(_factory_xml(scene))
    timed = ET.fromstring(_factory_xml(scene, timed=True))
    rod = timed.find("asset/mesh")
    assert old.find("asset/mesh").get("maxhullvert") is None
    assert rod.get("maxhullvert") == "288"
    assert 150 * 134 * float(timed.find("option").get("timestep")) == pytest.approx(10)
    assert [g.attrib for g in timed.findall("worldbody/geom")] == [
        g.attrib for g in old.findall("worldbody/geom")
    ]
    vertices = np.fromstring(rod.get("vertex"), sep=" ").reshape(3, 96, 3)
    original = np.fromstring(old.find("asset/mesh").get("vertex"), sep=" ").reshape(
        3, 96, 3
    )
    np.testing.assert_array_equal(vertices[..., 2], original[..., 2])
    np.testing.assert_allclose(
        np.linalg.norm(vertices[..., :2], axis=2),
        np.linalg.norm(original[..., :2], axis=2),
        rtol=1e-12,
    )
    # Each opposing pad at ±Y should rest on a whole shaft facet.
    for sign in (-1, 1):
        y = sign * vertices[-1, :, 1]
        face = vertices[-1, np.isclose(y, y.max(), atol=1e-14, rtol=0)]
        assert len(face) == 2
        assert abs(face[:, 0].sum()) < 1e-14


def test_coordinated_pin_reaches_both_reset_limits_without_auto_centering() -> None:
    from examples.learning.diff_mujoco_rl.tasks.p0_pin import _lateral_mm

    with pytest.raises(ValueError, match="timed"):
        P0Pin(2, coordinated=True)

    env = _pin_probe()
    env.timed = env.coordinated = True
    env._phys_state[:, 9:11] += torch.tensor([[0.0003, 0.0002], [-0.0003, -0.0002]])
    env.origin[:, 1] = env._phys_state[:, 10]
    # The shaft has a fixed X offset in the pads. A zero command must not
    # compensate for it. All lateral correction comes from the action.
    torch.testing.assert_close(
        env._action_to_ctrl(torch.zeros(2, 4))[:, :2], env.origin
    )
    corrected = torch.tensor([[-0.5, -1 / 3], [0.5, 1 / 3]])
    torch.testing.assert_close(_lateral_mm(corrected), 0.6 * corrected)
    full = torch.tensor([[-1.0, -1.0], [1.0, 1.0]], requires_grad=True)
    travel = _lateral_mm(full)
    torch.testing.assert_close(travel, full * torch.tensor([0.375, 0.280]))
    assert (torch.autograd.grad(travel.sum(), full)[0] > 0).all()

    env.feed = torch.tensor([0.0, 5.0])
    a = torch.ones(2, 4)
    ctrl = env._action_to_ctrl(a)
    torch.testing.assert_close(env.filtered[:, 2:], torch.full((2, 2), 0.2))
    expected_mm = torch.tensor([[0.120, 0.120], [0.024, 0.024]])
    torch.testing.assert_close(ctrl[:, :2], env.origin + 0.001 * expected_mm)


def test_coordinated_pin_keeps_slip_gradients_after_entry() -> None:
    from examples.learning.diff_mujoco_rl.tasks.p0_pin import _coordination_cost

    slip = torch.tensor([[0.5, 0.0, 0.9]] * 3, requires_grad=True)
    center = torch.tensor([[0.1, 0.0]] * 3, requires_grad=True)
    tip = torch.tensor([[-0.1, 0.0]] * 3, requires_grad=True)
    depth = torch.tensor([-1.9, 0.5, 21.0], requires_grad=True)
    cost = _coordination_cost(slip, center, tip, depth)
    assert cost[0] == 0 and 0 < cost[1] < cost[2]
    ds, dc, dt, dz = torch.autograd.grad(cost.sum(), (slip, center, tip, depth))
    assert not (ds[0].any() or dc[0].any() or dt[0].any() or dz[0])
    # Nonzero restoring slopes even past the old saturated error scales.
    assert ds[2, 0] > 0.5 and ds[2, 2] > 0.09
    assert dc[2, 0] > 0 and dt[2, 0] < 0
