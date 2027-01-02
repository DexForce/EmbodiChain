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

"""Exercise manipulation resets, success criteria and the registered GPU environments."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.learning.diff_mujoco_rl.core.runner import build_actor_only
from examples.learning.diff_mujoco_rl.run_manipulation import (
    _gear_phase_hold,
    _loaded_hold,
    _posture_targets,
)
from examples.learning.diff_mujoco_rl.tasks.table_lift import (
    TableLift,
    _lift_status,
    _pad_candidates,
    _pad_loads,
    _side_masks,
)
from examples.learning.diff_mujoco_rl.tasks.panda_pin import _pin_status
from examples.learning.diff_mujoco_rl.tasks.gradient_study import _fixture_load
from examples.learning.diff_mujoco_rl.tasks.material_lift import (
    _transport,
    internal_wrench,
    lattice,
    volume_force,
)
from examples.learning.diff_mujoco_rl.tasks.assembly_contact import (
    distance_normal,
    _smooth_load,
    _spline_coefficients,
    _spline_distance_normal,
)
from examples.learning.diff_mujoco_rl.tasks.cad_assembly import (
    CADAssembly,
    _insertion_rates,
    _bounded_command,
    _thread_score,
    _settling_score,
    _seating_rates,
    _retention_score,
)

pytestmark = pytest.mark.no_sim


def test_gear_phase_accepts_adjacent_tooth_but_preserves_hold_and_impact_limits() -> (
    None
):
    # A UR10e trajectory ended at -8.02 degrees, within one degree of
    # the adjacent tooth. Half a tooth is outside the angular tolerance.
    trace = torch.zeros(9, 6, 9)
    trace[1:, :, :2] = 1
    metrics = torch.zeros(9, 6, 2)
    metrics[:, :, 0] = torch.deg2rad(torch.tensor([-8.02, 9, 4.5, 0, 0, 0]))
    trace[0, 3, 7] = 810
    trace[1, 4, 0] = 0
    metrics[-1, 5, 1] = 0.81
    passed = _gear_phase_hold(trace.numpy(), metrics.numpy())
    assert passed.tolist() == [True, True, False, False, False, False]


def test_loaded_hold_counts_edge_grip_but_rejects_interrupted_support() -> None:
    # A thin plate may be pinched far from its center. Check synchronized
    # loads, clearance and goal occupancy over the complete terminal window.
    trace = torch.ones(16, 4, 9).numpy()
    grasp = torch.ones(16, 4, 8).numpy()
    grasp[:, :, 2] = 0
    grasp[0, 0, 0] = 0
    grasp[1, 1, 1] = 0
    trace[6, 2, 1] = 0
    trace[-1, 3, 2] = 0
    assert _loaded_hold(trace, grasp, 15).tolist() == [True, False, False, False]
    with pytest.raises(ValueError, match="full synchronized"):
        _loaded_hold(trace, grasp, 17)


def test_per_world_signed_distance_has_physical_gradient_and_no_edge_wall() -> None:
    # Different fields and anisotropic voxel spacing expose axis or world swaps.
    ijk = torch.stack(
        torch.meshgrid(*(torch.arange(3.0) for _ in range(3)), indexing="ij"), -1
    )
    spacing = torch.tensor([[0.002, 0.003, 0.004], [0.004, 0.003, 0.002]])
    normal = torch.tensor([[0.6, 0.0, 0.8], [0.0, -1.0, 0.0]])
    field = torch.einsum("xyza,ba->bxyz", ijk, spacing * normal) - 0.002
    xyz = torch.tensor(
        [
            [[0.001, 0.002, 0.003], [0.004, 0.001, 0.010]],
            [[0.002, 0.002, 0.001], [0.002, -0.001, 0.003]],
        ],
        requires_grad=True,
    )
    d, g = distance_normal(
        field,
        torch.arange(2),
        xyz,
        torch.zeros_like(spacing),
        spacing,
        torch.tensor([0, 1, 3, 4, 9, 10, 12, 13]),
    )
    torch.testing.assert_close(d[:, 0], torch.tensor([0.001, -0.004]))
    torch.testing.assert_close(g[:, 0], normal)
    torch.testing.assert_close(torch.autograd.grad(d.sum(), xyz)[0], g)
    assert (d[:, 1] > 0).all() and not g[:, 1].any()


def test_thread_field_interpolates_knots_and_preserves_normal_across_cells() -> None:
    coords = torch.arange(5, dtype=torch.float64)
    x, y, z = torch.meshgrid(coords, coords, coords, indexing="ij")
    field = (x.square() + y + z.square()).unsqueeze(0)
    coeff = _spline_coefficients(field)
    spacing = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    offsets = torch.tensor(
        [(i * 7 + j) * 7 + k for i in range(3) for j in range(3) for k in range(3)]
    )
    queries = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0],
                [4.0, 8.0, 12.0],
                [2.0, 4.0, 6.0],
                [1.5 - 1e-8, 4.0, 6.0],
                [1.5 + 1e-8, 4.0, 6.0],
                [-1.0, 0.0, 0.0],
            ]
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    d, g = _spline_distance_normal(
        coeff, torch.tensor([0]), queries, torch.zeros_like(spacing), spacing, offsets
    )
    torch.testing.assert_close(d[0, :3], queries.new_tensor([0.0, 36.0, 10.0]))
    torch.testing.assert_close(g[0, 3], g[0, 4], rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(torch.autograd.grad(d.sum(), queries)[0], g)
    assert d[0, -1] > 0 and not g[0, -1].any()


def test_contact_entry_does_not_jump_or_apply_force_in_free_space() -> None:
    depth = torch.tensor(
        [[0.0, 0.0001], [1e-10, 0.0001], [0.0001, 0.0001]],
        dtype=torch.float64,
        requires_grad=True,
    )
    loads = _smooth_load(depth, torch.full_like(depth, -0.2))
    assert loads[0, 0] == 0 and 0 < loads[1, 0] < 1e-8
    torch.testing.assert_close(loads[1, 1], loads[0, 1])
    torch.testing.assert_close(loads[-1, 0], loads[0, 1] / np.sqrt(2))
    grad = torch.autograd.grad(loads.sum(), depth)[0]
    assert torch.isfinite(grad).all() and grad[0, 0] == 0


def test_seating_reward_distinguishes_drift_and_stored_strain() -> None:
    gap = torch.tensor([0.0, 0.0017, -0.0017, 0.0, 0.0], requires_grad=True)
    zero = torch.zeros_like(gap)
    dz = zero.clone()
    dz[3] = 0.00002
    turn = zero.clone()
    turn[4] = 0.03
    r = _settling_score(zero, zero, dz, turn, gap, torch.ones_like(gap))
    assert r[0] > r[1:].max() and r[1] == r[2]
    grad = torch.autograd.grad(r.sum(), gap)[0]
    assert grad[1] < 0 < grad[2] and grad[0] == 0


def test_measured_seat_slows_both_drives_without_locking() -> None:
    z = torch.tensor([0.002, 0.0, -0.00035], requires_grad=True)
    angle = torch.tensor([4.5, 2 * np.pi, 2.2 * np.pi], requires_grad=True)
    dz, da = _seating_rates(z, angle, torch.full_like(z, 0.000016))
    assert dz[0] > dz[1] > dz[2] > 0
    assert da[0] > da[1] > da[2] > 0
    gz, ga = torch.autograd.grad((dz + da).sum(), (z, angle))
    assert gz[1] > 0 and ga[1] < 0


def test_retention_charges_outward_drive_even_before_measured_motion() -> None:
    sign = torch.tensor([-1.0, 1.0, -1.0, 1.0])
    z, angle = 0.00027 * sign, 0.52 * sign
    zero, late = torch.zeros_like(sign), torch.ones_like(sign)
    request = torch.tensor([-1.0, 1.0, 1.0, -1.0])
    axial = (request * 0.000001).requires_grad_()
    angular = (request * 0.001).requires_grad_()
    args = (z, angle, zero, zero, zero, axial, angular, late)
    early = _retention_score(*args, zero)
    final = _retention_score(*args, late)
    assert torch.all(final[2:] - final[:2] > early[2:] - early[:2])
    assert torch.all(early[2:] > early[:2])
    for grad in torch.autograd.grad(final.sum(), (axial, angular)):
        assert grad[0] > 0 > grad[1]
        assert not grad[2:].any()


def test_insertion_rates_brake_before_contact_and_distinguish_thread_pitch() -> None:
    gear_z = torch.tensor([0.021, 0.011, 0.0])
    gear, _ = _insertion_rates(
        gear_z, gear_z, gear_z * 0, gear_z * 0 + 0.020, gear_z * 0, True
    )
    assert 0 < gear[2] < gear[0] < gear[1]

    travel = torch.tensor([0.009, 0.009, 0.0007, 0.002])
    pitch = torch.tensor([0.0, 0.0, 0.0007, 0.002])
    z = torch.tensor([0.010, 0.004, 0.0005, 0.0015], requires_grad=True)
    feed, spin = _insertion_rates(z, z, torch.zeros_like(z), travel, pitch, False)
    assert 0 < feed[0] < feed[1]
    assert 0 < feed[2] < feed[3] < feed[0]
    assert 0 < spin[0] == spin[1] < spin[2] == spin[3]
    assert torch.isfinite(torch.autograd.grad(feed.sum(), z)[0]).all()


@pytest.mark.parametrize("task", ["forge_gear", "nist"])
def test_mixed_cad_reward_preserves_hold_and_detects_transient_load(task: str) -> None:
    """Use the real reward and gates with two pad contacts, without a simulator."""
    env = CADAssembly.__new__(CADAssembly)
    env.task = task
    env.rotary = task == "nist"
    env.sensed = task == "forge_gear"
    env.load_feedback = env.sensed
    env.j = 10 if env.rotary else 9
    env.nq = env.j + 7
    env.max_episode_steps = 350 if env.rotary else 150
    env.goal = torch.zeros(3)
    env.profiled = env.revised_reward = True
    env.r9 = env.removal = env.retention = False
    pitch = torch.tensor([0.0, 0.0, 0.0007, 0.002]) if env.rotary else torch.zeros(4)
    env.parts = SimpleNamespace(
        pitch=pitch,
        thread=pitch > 0,
        travel=torch.where(pitch > 0, pitch, 0.009 if env.rotary else 0.020),
    )
    env.turn = (pitch > 0).float() * (2 * np.pi)
    env.command = torch.zeros(4, 2)
    env._drive_z = env._drive_angle = torch.zeros(4)
    env.features = torch.zeros(4, 4)
    env.held = torch.tensor([7, 7, 7, 7])
    env.limit = torch.tensor([5.0, 10.0, 5.0, 10.0])
    env.peak = torch.tensor([0.0, 0.0, 0.0, 0.0008])
    env.pen = [torch.zeros(4)]
    impact = torch.full((4,), 8.0, requires_grad=True)
    env.loads = [impact, torch.zeros_like(impact)]
    # At 0.6 mm the pegs pass the axial gate but a threaded row cannot.
    state = torch.zeros(4, 2 * env.nq - 1)
    state[:, env.j + 2] = torch.tensor([0.0006, 0.0006, 0.0006, 0.0])
    state[:, env.j + 3] = 1
    state.requires_grad_()
    contacts = torch.zeros(4, 2, 17)
    contacts[:, :, 2] = torch.tensor([-0.008, 0.008])
    contacts[:, :, 16] = 1
    action = torch.zeros(4, 5)
    reward, _, _, info = env._compute_reward_and_done(
        state.detach(),
        state,
        None,
        None,
        action,
        action,
        contacts,
        torch.full((4,), env.max_episode_steps),
    )
    assert info["success"].tolist() == [True, True, env.sensed, False]
    assert torch.isfinite(reward).all()
    assert torch.isfinite(
        torch.autograd.grad(reward.sum(), state, retain_graph=True)[0]
    ).all()
    if env.sensed:
        # Equal pose, same peak, both ended unloaded. Only the tighter limit broke.
        assert reward[0] < reward[1]
        assert info["load_n"][0] == 8 and not info["load_n"].requires_grad
        # A mixed reset cuts the observed peak only in the reset rows.
        env.fresh = env.command.clone()
        env.fresh_limit = env.limit.clone()
        env._reset_task_buffers(torch.tensor([True, False, False, True]))
        obs = env._features(state, action, torch.ones(4))
        grad = torch.autograd.grad(obs[:, -2].sum(), impact, retain_graph=True)[0]
        torch.testing.assert_close(grad, torch.tensor([0.0, 0.1, 0.1, 0.0]))
        grad = torch.autograd.grad(reward.sum(), impact)[0]
        assert grad[0] < grad[1] < 0


def test_compressed_material_pushes_outward_with_no_net_force() -> None:
    x = torch.eye(3, dtype=torch.double)
    vertices = torch.cat((torch.zeros_like(x[:1]), x), 0)[None]
    elements = torch.eye(4, dtype=x.dtype).repeat(6, 1)
    rest = x.new_full((6,), 1 / 6)
    torch.testing.assert_close(
        volume_force(vertices, elements, rest), torch.zeros_like(vertices)
    )
    squeezed = vertices * 0.9
    f = volume_force(squeezed, elements, rest)
    assert (squeezed * f).sum() > 0
    torch.testing.assert_close(f.sum(1), torch.zeros_like(x[:1]))


def test_fixture_load_excludes_fingers_and_preserves_force_gradient() -> None:
    z = torch.tensor([[0.04, 0.015, 0.0, 0.035]])
    load = torch.tensor([[8.0, 2.0, 4.0, 8.0]], requires_grad=True)
    force = _fixture_load(z, load)
    torch.testing.assert_close(force, torch.tensor([6.0]))
    force.sum().backward()
    torch.testing.assert_close(load.grad, torch.tensor([[0.0, 1.0, 1.0, 0.0]]))


@pytest.mark.parametrize("kind", ["soft", "cloth", "cable"])
def test_material_bonds_conserve_momentum_and_resist_stretch(kind: str) -> None:
    xyz, d, k = (torch.as_tensor(a) for a in lattice(kind))
    ref = d @ xyz
    rest = ref.norm(dim=1, keepdim=True)
    q = torch.eye(3, dtype=xyz.dtype).expand(1, len(xyz), 3, 3)
    p = xyz[None].clone()
    zero = torch.zeros_like(p)

    def solve(x, v, w):
        return internal_wrench(x, v, w, d, rest, k[:, None], q, ref)

    spin = zero + zero.new_tensor([0.1, -0.2, 0.3])
    rigid = solve(p, torch.linalg.cross(spin, p), spin)
    torch.testing.assert_close(rigid, torch.zeros_like(rigid))
    p[0, 0, 1] -= 0.001
    p.requires_grad_()
    wrench = solve(p, zero, zero)
    f, t = wrench.split(3, -1)
    torch.testing.assert_close(f.sum(1), zero[:, 0])
    torch.testing.assert_close((t + torch.linalg.cross(p, f)).sum(1), zero[:, 0])
    assert f[0, 0, 1] > 0
    assert torch.autograd.grad(f[0, 0, 1], p)[0][0, 0, 1] < 0


def test_auto_stroke_has_no_autopilot_or_integrator_windup() -> None:
    travel = torch.tensor([0.018])
    neutral = torch.zeros(1, 5)
    cmd = torch.tensor([[0.012, 0.0]])
    z, _ = _bounded_command(cmd, neutral, travel, False, False)
    torch.testing.assert_close(z, cmd[:, 0])
    for _ in range(150):
        z, yaw = _bounded_command(cmd, torch.ones_like(neutral), travel, False, False)
        cmd = torch.stack((z, yaw), 1)
    assert -0.0008 < z < 0 and 0.05 < yaw < 0.14
    back, corrected = _bounded_command(
        cmd, -torch.ones_like(neutral), travel, False, False
    )
    assert back > z and corrected < yaw


def test_thread_progress_prefers_synchronous_engagement_and_resists_overtravel() -> (
    None
):
    pitch = torch.tensor([0.002])
    depth = torch.tensor([0.001, 0.002, 0.0, -0.0006], requires_grad=True)
    angle = torch.tensor([torch.pi, torch.pi, 2 * torch.pi, 2 * torch.pi])
    rewards = _thread_score(depth, angle, pitch, pitch)
    assert rewards[0] > rewards[1] and rewards[2] > rewards[3]
    assert torch.autograd.grad(rewards.sum(), depth)[0][-1] > 0


def test_lowest_particle_and_slip_control_transport_credit() -> None:
    heights = torch.tensor(
        [[0.01, 0.14], [0.12, 0.14], [0.12, 0.14], [0.12, 0.14]], requires_grad=True
    )
    loads = torch.ones(4, 2)
    loads[-1, 0] = 0
    slip = torch.zeros(4, 3)
    slip[2, 0] = 0.25
    r = _transport(heights, 0.01, slip, loads, torch.zeros(4), torch.zeros(4))
    assert r[1] > r[2] > r[0] and r[3] == 0
    grad = torch.autograd.grad(r.sum(), heights)[0]
    assert grad[0, 0] > grad[0, 1] and grad[3].abs().sum() == 0


@pytest.mark.gpu
@pytest.mark.parametrize(
    "task,variant",
    [
        ("cloth_camera", "original"),
        ("cloth_camera", "revised"),
        ("forge_pin", "original"),
        ("ur10e_85", "original"),
        ("nist", "original"),
        ("nist", "r13"),
        ("forge_gear", "r13"),
        ("forge_nut", "revised"),
        ("forge_nut", "r9"),
        ("cloth_camera", "r9"),
    ],
)
def test_extended_task_reset_and_timeout(task: str, variant: str) -> None:
    """Exercise dense particle contacts, force history and heterogeneous workpiece resets."""
    from examples.learning.diff_mujoco_rl.tasks.lift_models import ASSETS
    from examples.learning.diff_mujoco_rl.tasks.material_lift import MaterialLift
    from examples.learning.diff_mujoco_rl.tasks.gradient_study import ForcePin

    required = ["ur10e.xml", "contact/gear.npz"] if task == "ur10e_85" else []
    if task == "forge_gear":
        required.append("contact/gear.npz")
    if task == "forge_nut":
        required.append("contact/nut16.npz")
    if task == "nist":
        required.extend(
            f"contact/{shape}{d}.npz"
            for shape in ("nut", "rectangular", "round")
            for d in (4, 8, 12, 16)
        )
    if not torch.cuda.is_available() or any(
        not (ASSETS / x).exists() for x in ["panda.xml", *required]
    ):
        pytest.skip("Requires CUDA and the extended manipulation assets")
    pytest.importorskip("dexsim.engine.newton_physics._pure_mujoco_forest_gpu")
    if task == "cloth_camera":
        env = MaterialLift(task, 16, seed=11, variant=variant)
    elif task == "forge_pin":
        env = ForcePin(16, seed=11)
    else:
        env = CADAssembly(task, 16, seed=11, variant=variant)
    try:
        first, _ = env.reset(seed=11)
        assert first.shape == (16, env.obs_dim)
        action = torch.full(
            (16, env.action_dim), 0.12, device=env.device, requires_grad=True
        )
        if task == "cloth_camera" and variant in ("revised", "r9"):
            f = env.feature_count
            assert not first[:, 21 + f : -9].any()
            second = env.step(action)[0]
            torch.testing.assert_close(second[:, 21 + f : -9], first[:, 21 : 21 + f])
            torch.testing.assert_close(second, env.detach_state())
        env._step_count.fill_(env.max_episode_steps - 1)
        obs, r, _, timeout, info = env.step(action)
        assert timeout.all() and torch.isfinite(obs).all()
        assert not info["success"].any()
        assert not env._prev_action.any()
        assert not env.held.any()
        if task == "cloth_camera" and variant in ("revised", "r9"):
            assert not obs[:, 21 + env.feature_count : -9].any()
        if task.startswith("forge"):
            assert (obs[:, -2] == 0).all() and (obs[:, -1] >= 0.5).all()
        gradient = torch.autograd.grad(r.sum(), action)[0]
        assert torch.isfinite(gradient).all()
        again, _ = env.reset(seed=11)
        torch.testing.assert_close(again, first)
    finally:
        env.close()


def test_pregrasp_changes_only_arm_and_ends_on_table() -> None:
    # Exercise the real sampler with distinct knot values, independent of asset files.
    e = TableLift.__new__(TableLift)
    e.device = torch.device("cpu")
    e.init = torch.zeros(31)
    e.init[7:9] = 0.038
    e.init[11] = 0.025
    e.knots = torch.arange(17).float()[:, None].expand(-1, 14)
    e.spread = 0.012
    e.counts = torch.zeros((4, 2), dtype=torch.long)
    e.curriculum_steps = 1000
    e.interactions = 0
    start = e._sample_initial_state(64, torch.Generator().manual_seed(11))
    e.interactions = 600
    end = e._sample_initial_state(64, torch.Generator().manual_seed(11))
    assert (start[:, 0] >= 14).any() and (start[:, 0] == 0).any()
    assert (end[:, :7] == 0).all()
    torch.testing.assert_close(start[:, 7:], end[:, 7:])
    assert (start[:, 7:9] == 0.038).all() and (start[:, 11] == 0.025).all()
    assert e.counts[3].tolist() == [0, 64]


def test_lift_requires_continuous_two_sided_contact_at_goal() -> None:
    goal = torch.tensor([0.45, 0.0, 0.155])
    cube = goal.repeat(3, 1)
    cube[2, 0] += 0.06
    offset = torch.tensor([0.0, 0.025, 0.0])
    left, right = cube + offset, cube - offset
    contacts = torch.zeros(3, 2, 17)
    contacts[:, :, 1:4] = torch.stack([left, right], dim=1)
    contacts[:, :, 16] = 1
    contacts[1, 1, 16] = 0
    st = torch.zeros(3, 31)
    st[:, 7:9] = 0.025
    *_, held = _lift_status(
        left,
        right,
        cube,
        goal,
        st,
        contacts,
        torch.full((3,), 14),
        _pad_candidates(left, right, cube, contacts),
    )
    assert held.tolist() == [15, 0, 0]


def test_pad_load_gradients_are_bilateral_and_ignore_unrelated_contacts() -> None:
    cube = torch.tensor([[0.0, 0.0, 0.025]])
    offset = torch.tensor([[0.0, 0.029, 0.0]])
    a, b = cube + offset, cube - offset
    con = torch.zeros(1, 6, 17)
    # Two contacts on one side, one on the other, then the table, a
    # transverse contact, and a far contact. Slot order has no meaning.
    con[0, :, 1:4] = torch.tensor(
        [
            [0.0, 0.025, 0.020],
            [0.0, 0.025, 0.030],
            [0.0, -0.025, 0.025],
            [0.0, 0.025, 0.0],
            [0.0, -0.025, 0.025],
            [0.08, 0.025, 0.025],
        ]
    )
    con[0, :, 5] = torch.tensor([-1.0, -1.0, 1.0, 0.0, 0.0, -1.0])
    con[0, 3:5, 6] = 1.0
    con[0, :, 16] = torch.tensor([1.0, 1.0, 6.0, 30.0, 30.0, 30.0])
    con.requires_grad_()

    def loads(c: torch.Tensor) -> torch.Tensor:
        return _pad_loads(a, b, cube, c, _pad_candidates(a, b, cube, c))

    signal = loads(con)
    torch.testing.assert_close(signal, torch.tensor([[0.5, 0.75]]))
    torch.testing.assert_close(loads(con.flip(1)), signal)
    (grad,) = torch.autograd.grad(signal.prod(), con)
    torch.testing.assert_close(
        grad[0, :, 16], torch.tensor([0.09375, 0.09375, 0.015625, 0.0, 0.0, 0.0])
    )
    assert loads(con[:, :2]).prod() == 0
    # Both nearby pads can see the very same contact on top of the cube.
    pads = torch.tensor([[0.0, 0.009, 0.035]])
    other = pads * torch.tensor([1, -1, 1])
    top = con[:, :1].detach().clone()
    top[:, :, 1:4] = torch.tensor([0.0, 0.0, 0.040])
    top[:, :, 4:7] = torch.tensor([0.0, 0.0, 1.0])
    near = _pad_candidates(pads, other, cube, top)
    assert all(t.item() for t in near)
    assert not _side_masks(pads, other, cube, top, near).any()
    assert _side_masks(a, b, cube, con, _pad_candidates(a, b, cube, con))[0].sum(
        0
    ).tolist() == [2, 1]


def test_lift_reward_requires_load_to_credit_transport_and_stillness() -> None:
    env = TableLift.__new__(TableLift)
    env.lift_reward = "contact"
    env.goal = torch.tensor([0.45, 0.0, 0.155])
    x = torch.zeros(5, 31)
    x[:, 9:12] = env.goal
    x[1, 11] = 0.025
    x[4, 27] = 1.0
    c = x[:, 9:12]
    offset = torch.tensor([0.0, 0.029, 0.0])
    parts = (c + offset, c - offset, c)
    loads = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.8, 0.8], [0.8, 0.8]], requires_grad=True
    )
    act = torch.zeros(5, 8)
    reward = env._reward(x, x, parts, act, act, loads)
    torch.testing.assert_close(reward[:3], reward[0].expand(3))
    assert reward[3] > reward[4] > reward[2]
    (grad,) = torch.autograd.grad(reward.sum(), loads)
    assert (grad[3] > 0).all()


@pytest.mark.parametrize("mode", ["precision", "precision_geometry"])
def test_precision_scores_physical_state_without_action_targets(mode: str) -> None:
    env = TableLift.__new__(TableLift)
    env.lift_reward = mode
    env.curriculum_steps = 0
    env.goal = torch.tensor([0.45, 0.0, 0.155])
    x = torch.zeros(7, 31)
    x[:, 9:12] = env.goal
    x[0:2, 11] = 0.025
    x[4, 9] += 0.051
    x[5, 25] = 0.2
    c = x[:, 9:12]
    center = c.clone()
    center[:2, 2] += 0.11
    off = torch.tensor([0.0, 0.029, 0.0])
    u = torch.full((7, 8), 0.4)
    u[:, 7] = -0.42
    u[0, :7] = -0.4
    u[0, 7] = 0.89
    loads = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.8, 0.8],
            [0.98, 0.98],
            [1.0, 1.0],
            [1.0, 1.0],
            [0.6, 0.6],
        ],
        requires_grad=True,
    )
    r = env._reward(x, x, (center + off, center - off, c), u, u, loads)
    # Same physical state and zero action change. Absolute commands differ.
    torch.testing.assert_close(r[0], r[1])
    u.requires_grad_()
    fixed = env._reward(x, x, (center + off, center - off, c), u, u.detach(), loads)
    (direct,) = torch.autograd.grad(fixed.sum(), u)
    assert not direct.any()
    torch.testing.assert_close(r[2], r[3])
    assert r[2] > r[4] and r[2] > r[5]
    (grad,) = torch.autograd.grad(r.sum(), loads)
    assert (grad[6] > 0).all() and not grad[3].any()


def test_pad_geometry_only_rewards_supported_centered_grasps_after_warmup() -> None:
    env = TableLift.__new__(TableLift)
    env.goal = torch.tensor([0.45, 0.0, 0.155])
    x = torch.zeros(4, 31)
    x[:, 9:12] = env.goal
    c = x[:, 9:12]
    dz = torch.tensor([0.0, 0.035, 0.0, 0.0], requires_grad=True)
    center = c + dz[:, None] * torch.tensor([0.0, 0.0, 1.0])
    off = torch.tensor([0.0, 0.029, 0.0])
    act = torch.zeros(4, 8)
    loads = torch.tensor([[0.9, 0.9], [0.9, 0.9], [0.9, 0.0], [0.0, 0.0]])
    parts = (center + off, center - off, c)
    env.lift_reward = "precision"
    base = env._reward(x, x, parts, act, act, loads)
    torch.testing.assert_close(base[0], base[1])
    env.lift_reward = "precision_geometry"
    env.curriculum_steps = 0
    bonus = env._reward(x, x, parts, act, act, loads) - base
    assert bonus[0] > bonus[1] > 0 and not bonus[2:].any()
    (gradient,) = torch.autograd.grad(bonus.sum(), dz)
    assert gradient[1] < 0
    env.curriculum_steps = 800
    for step, weight in [(200, 0.0), (300, 0.5), (400, 1.0), (800, 1.0)]:
        env.interactions = step
        r = env._reward(x, x, parts, act, act, loads)
        torch.testing.assert_close(r, base + weight * bonus)


def test_posture_supervision_waits_for_alignment_and_independent_support() -> None:
    env = TableLift.__new__(TableLift)
    env.goal = torch.tensor([0.45, 0.0, 0.155])
    env.low, env.high = torch.full((7,), -0.4), torch.full((7,), 0.4)
    obs = torch.zeros(5, 49)
    obs[:, 7:9] = 0.025
    obs[:, 11] = 0.025
    obs[-1, 11] = 0.145
    obs[0, [33, 36]] = 0.11
    obs[1, [31, 34]] = 0.04
    loads = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.9, 0.0], [0.8, 0.85], [0.8, 0.85]])
    targets = _posture_targets(env, obs, loads)
    assert (targets[:2, 7] > 0).all() and (targets[2:, 7] < 0).all()
    torch.testing.assert_close(targets[:3, :7], env.low.expand(3, 7))
    assert ((env.low < targets[3, :7]) & (targets[3, :7] < env.high)).all()
    torch.testing.assert_close(targets[4, :7], env.high)


def test_pin_rejects_prior_penetration_tilt_or_shallow_insertion() -> None:
    target = torch.tensor([0.47, 0.0, 0.025])
    st = torch.zeros(5, 31)
    st[:, 9:12] = target
    st[2, 13] = 0.009
    st[3, 11] += 0.002
    contacts = torch.zeros(5, 2, 17)
    contacts[:, :, 2] = torch.tensor([-0.004, 0.004])
    contacts[:, :, 3] = 0.04
    contacts[:, :, 16] = 1
    contacts[4, 0, 16] = 0
    peak = torch.tensor([57.0, 58.0, 0.0, 0.0, 0.0])
    *_, held = _pin_status(st, contacts, target, peak, torch.full((5,), 7))
    assert held.tolist() == [8, 0, 0, 0, 0]


def test_pin_friction_strata_only_scale_sliding_and_leave_the_template_intact() -> None:
    from examples.learning.diff_mujoco_rl.tasks.gradient_study import _sliding_rows

    native = torch.tensor([[[1.5, 0.005, 0.0001], [0.3, 0.005, 0.0001]]])
    rows = _sliding_rows(native, 3, (0.8, 1.0))
    torch.testing.assert_close(rows[0, :, 0], torch.tensor([1.2, 0.24]))
    torch.testing.assert_close(rows[2], rows[0])
    torch.testing.assert_close(rows[1], native[0])
    torch.testing.assert_close(rows[:, :, 1:], native[:, :, 1:].expand(3, -1, -1))


def test_pin_entry_scores_the_actual_tip_and_preserves_signed_control() -> None:
    from examples.learning.diff_mujoco_rl.tasks.gradient_study import (
        StudyPin,
        _pin_tip_mm,
    )

    env = StudyPin.__new__(StudyPin)
    env.robust = True
    env.target = torch.tensor([0.47, 0.0, 0.025])
    st = torch.zeros(2, 31)
    st[:, 9] = 0.47025
    st[:, 11] = 0.05
    # Same center and tilt magnitude. Only a positive rotation about Y
    # brings the 25 mm lever arm back to the hole axis.
    half = 0.5 * np.arcsin(0.01)
    st[:, 12] = np.cos(half)
    st[:, 14] = torch.tensor([1.0, -1.0]) * np.sin(half)
    st.requires_grad_()
    torch.testing.assert_close(
        _pin_tip_mm(st, env.target)[:, 0], torch.tensor([0.0, 0.5]), atol=2e-5, rtol=0
    )
    env._phys_state = st
    env.feed = torch.full((2,), 2.0)
    a = torch.zeros(2, 4)
    contacts = torch.zeros(2, 1, 17)
    r = env._control_reward(st.detach(), st, a, a, contacts)
    assert r[0] > r[1]
    grad = torch.autograd.grad(r.sum(), st)[0]
    assert torch.isfinite(grad).all() and grad[1, 14] > 0
    torch.testing.assert_close(env._cmd(a), env.feed)
    a[:, 2] = torch.tensor([1.0, -1.0])
    entry = env._cmd(a) - env.feed
    env._phys_state = st.detach().clone()
    env._phys_state[:, 11] = 0.045
    inside = env._cmd(a) - env.feed
    assert inside[1] < entry[1] < 0 < entry[0] < inside[0]


def test_pin_applied_action_history_and_smoothing_agree_on_saturated_samples() -> None:
    from examples.learning.diff_mujoco_rl.tasks.gradient_study import StudyPin

    # Two identical states with equal physical controls. The PPO samples
    # remain distinct for log probabilities, even after a timeout.
    env = StudyPin.__new__(StudyPin)
    env.robust = True
    env.num_envs = 2
    env.interactions = 0
    env.max_episode_steps = 150
    env.control_substeps = 1
    env._step_count = torch.tensor([0, 149])
    env.held = torch.zeros(2, dtype=torch.long)
    env.peak = torch.zeros(2)
    env.feed = torch.zeros(2)
    env._phys_state = torch.zeros(2, 31)
    env._phys_state[:, 9:12] = torch.tensor([0.47, 0.0, 0.052])
    env._phys_state[:, 12] = 1
    env._prev_action = torch.zeros(2, 4)
    env.target = torch.tensor([0.47, 0.0, 0.025])
    env.scale = torch.ones(3)
    env._action_to_ctrl = lambda a: a
    env._sample_initial_state = lambda n: env._phys_state.clone()
    env.adjoint = SimpleNamespace(step=lambda x, ctrl: (x, torch.zeros(2, 1, 17)))
    raw = torch.tensor([[2.0, -2.0, 1.5, -1.5], [1.0, -1.0, 1.0, -1.0]])
    samples = raw.clone()
    obs, reward, _, _, info = env.step(raw)
    torch.testing.assert_close(raw, samples)
    torch.testing.assert_close(reward[0], reward[1])
    torch.testing.assert_close(
        info["terminal_observation"][:, 32:36], samples.clamp(-1, 1)
    )
    torch.testing.assert_close(obs[:, 32:36], env._prev_action)
    torch.testing.assert_close(env._prev_action[0], samples[1])
    assert not env._prev_action[1].any() and not env.feed[1]


def test_apg_actor_honors_initial_std() -> None:
    actor = build_actor_only(4, 2, torch.device("cpu"), hidden=(8,), initial_std=0.2)
    torch.testing.assert_close(actor.log_std.exp(), torch.full_like(actor.log_std, 0.2))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "name,asset",
    [
        ("DiffMuJoCoPandaLift-v1", "panda.xml"),
        ("DiffMuJoCoOpenArmLift-v1", "v1.urdf"),
        ("DiffMuJoCoPandaPin-v1", "panda.xml"),
    ],
)
def test_registered_manipulation_reset_matches_solver_dtype(
    name: str, asset: str
) -> None:
    """Exercise the generated IK initial state through the real batched FK path."""
    from embodichain.learning.rl.env import build_learning_env
    from examples.learning.diff_mujoco_rl import register_all_envs
    from examples.learning.diff_mujoco_rl.tasks.lift_models import ASSETS

    if not torch.cuda.is_available() or not (ASSETS / asset).is_file():
        pytest.skip("Requires CUDA and the robot description from MANIPULATION.md")
    pytest.importorskip("dexsim.engine.newton_physics._pure_mujoco_forest_gpu")
    register_all_envs()
    env = build_learning_env(name, num_envs=8, device="cuda:0")
    try:
        obs, _ = env.reset(seed=11)
        assert obs.dtype == torch.float32 and obs.is_cuda
        assert obs.shape == (8, env.obs_dim)
        assert torch.isfinite(obs).all()
        repeated, _ = env.reset(seed=11)
        torch.testing.assert_close(obs, repeated)
    finally:
        env.close()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "robot,asset", [("panda", "panda.xml"), ("openarm", "v1.urdf")]
)
@pytest.mark.parametrize("reward_mode", ["contact", "precision", "precision_geometry"])
def test_loaded_gripper_reward_matches_finite_difference(
    robot: str, asset: str, reward_mode: str
) -> None:
    """Check the end-to-end force path on a stable two-pad contact branch."""
    from examples.learning.diff_mujoco_rl.tasks.lift_models import ASSETS

    if not torch.cuda.is_available() or not (ASSETS / asset).is_file():
        pytest.skip("Requires CUDA and the robot description from MANIPULATION.md")
    pytest.importorskip("dexsim.engine.newton_physics._pure_mujoco_forest_gpu")
    env = TableLift(robot, 16, seed=11, lift_reward=reward_mode)
    try:
        with torch.no_grad():
            env.spread = 0.0
            env.reset(seed=11)
            for _ in range(round(2.3 * env.hz)):
                env.step(env.scripted())
            assert (env._phys_state[:, 11] > 0.105).all() and (env._loads > 0.5).all()
            checkpoint = env.capture_checkpoint_state()
            x = env.extract_wm_state(env._phys_state)
            previous = env._prev_action
            action = env.scripted()
            if reward_mode != "contact":
                # Relax the gripper to exercise unsaturated load gradients.
                action[:, 7] = 0.0
        action.requires_grad_()
        obs, reward, _, _, _ = env.step(action)
        (grad,) = torch.autograd.grad(reward.sum(), action)
        assert torch.isfinite(grad).all()
        with torch.no_grad():
            # The measured loads must round-trip through the supervised targets.
            y = env.extract_wm_state(env._phys_state)
            prediction = env.wm_integrate(x, env.wm_targets(x, y))
            predicted_obs, predicted_reward, _ = env.wm_obs_and_reward(
                x, action, previous, prediction
            )
            torch.testing.assert_close(predicted_obs, obs, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(predicted_reward, reward, atol=1e-5, rtol=1e-5)
            eps = 0.003
            samples = []
            for sign in (-1, 1):
                env.restore_checkpoint_state(*checkpoint)
                torch.testing.assert_close(env.extract_wm_state(env._phys_state), x)
                perturbed = action.clone()
                perturbed[:, 7] += sign * eps
                samples.append(env.step(perturbed)[1])
            fd = (samples[1] - samples[0]) / (2 * eps)
            assert (fd.abs() > 0.1).all()
            torch.testing.assert_close(grad[:, 7], fd, rtol=0.03, atol=0.02)
            env.reset(seed=11)
            assert not env._loads.any()
            if reward_mode != "contact":
                raw = torch.full_like(action, 2.0)
                o, *_ = env.step(raw)
                assert (raw == 2).all()
                assert (o[:, -9:-1] == 1).all() and (env._prev_action == 1).all()
    finally:
        env.close()


@pytest.mark.parametrize("task", ["pin", "panda", "openarm"])
def test_study_force_ablation_changes_only_the_load_derivative(task: str) -> None:
    """State gradients survive when only the explicit pressure path is disabled."""
    from examples.learning.diff_mujoco_rl.tasks.gradient_study import (
        StudyLift,
        StudyPin,
    )

    st = torch.zeros(1, 31)
    st[:, 9:12] = torch.tensor([0.0001, 0.0, 0.026])
    st[:, 12] = 1.0
    st.requires_grad_()
    x = st.detach().clone()
    target = torch.tensor([0.0, 0.0, 0.025])
    if task == "pin":
        env = StudyPin.__new__(StudyPin)
        env.target = target
        force = torch.zeros(1, 3, 17)
        force[:, :, 2] = torch.tensor([-0.004, 0.004, 0.0])
        force[:, :, 3] = torch.tensor([0.041, 0.041, 0.02])
        force[:, :, 16] = 2.0
        force.requires_grad_()
        act = torch.zeros(1, 4)

        def evaluate():
            return env._control_reward(x, st, act, act, force)

    else:
        env = StudyLift.__new__(StudyLift)
        env.goal = torch.tensor([0.0, 0.0, 0.155])
        env.robot = task
        a, b = [torch.tensor([[0.0, k, 0.025]]) for k in (-0.03, 0.03)]
        force = torch.full((1, 2), 0.6, requires_grad=True)
        act = torch.zeros(1, 8)

        def evaluate():
            return env._reward(x, st, (a, b, st[:, 9:12]), act, act, force)

    full = evaluate()
    dx, df = torch.autograd.grad(full.sum(), (st, force))
    assert torch.isfinite(dx).all() and dx.abs().max() > 0
    if task == "pin":
        assert (df[0, :2, 16] > 0).all() and df[0, 2, 16] < 0
    else:
        assert (df > 0).all()
    env.force_grad = False
    stopped = evaluate()
    torch.testing.assert_close(full, stopped, rtol=0, atol=0)
    sx, sf = torch.autograd.grad(stopped.sum(), (st, force), allow_unused=True)
    assert sf is None
    torch.testing.assert_close(sx, dx)


@pytest.mark.gpu
def test_physical_probe_preserves_collector_and_pin_state(tmp_path) -> None:
    """Executing a proposal must not advance the real episode, reset RNG or feed."""
    from examples.learning.diff_mujoco_rl.core.runner import build_actor_critic
    from examples.learning.diff_mujoco_rl.physical_update import PhysicalUpdate
    from examples.learning.diff_mujoco_rl.tasks.gradient_study import StudyPin
    from examples.learning.diff_mujoco_rl.tasks.lift_models import ASSETS

    if not torch.cuda.is_available() or not (ASSETS / "panda.xml").is_file():
        pytest.skip("Requires CUDA and Panda")
    pytest.importorskip("dexsim.engine.newton_physics._pure_mujoco_forest_gpu")
    env = StudyPin(16, seed=11)
    try:
        env.reset(seed=11)
        policy = build_actor_critic(env.obs_dim, 4, env.device, hidden=(32, 16))
        raw = torch.tensor([1.3, -1.2, 0.0, 0.0], device=env.device).expand(16, -1)
        obs, *_ = env.step(raw)
        torch.testing.assert_close(obs[:, 32:36], raw.clamp(-1, 1))
        torch.testing.assert_close(env._prev_action, raw.clamp(-1, 1))
        assert raw[0, 0] > 1
        update = PhysicalUpdate(env, tmp_path, force_grad=True)
        state, info = env.capture_checkpoint_state()
        before = [v.clone() for v in state]
        count = env.interactions
        for _ in range(4):
            update.update(policy, None)
        after, meta = env.capture_checkpoint_state()
        assert update.checked == 16 * 28 * 8 and update.extra >= 16 * 8
        assert env.interactions == count and policy.training
        for a, b in zip(before, after, strict=True):
            assert torch.equal(a, b)
        assert torch.equal(meta["step_count"], info["step_count"])
    finally:
        env.close()


def test_short_segments_share_one_normalization_window() -> None:
    """Splitting the graph must leave the policy inputs and statistics unchanged."""
    from examples.learning.diff_mujoco_rl.core.runner import _UpdateNormalizer
    from embodichain.learning.rl.normalization import RunningObservationNormalizer

    env = SimpleNamespace(
        obs_dim=3, device="cpu", observation_normalize_mask=[True, False, True]
    )
    split = _UpdateNormalizer(env)
    full = RunningObservationNormalizer(3, "cpu", env.observation_normalize_mask)
    observations = torch.arange(48, dtype=torch.float32).reshape(16, 3)
    for segment in observations.chunk(4):
        split.update(segment)
        assert torch.equal(split.normalize(segment), full.normalize(segment))
    full.update(observations)
    split.flush()
    split.flush()
    assert split.count == full.count
    assert torch.equal(split.mean, full.mean) and torch.equal(split.var, full.var)


def test_reference_reset_only_accepts_small_arm_roundoff() -> None:
    """Catch changes in particle or fixture state even at sub-micrometre scale."""
    from examples.learning.diff_mujoco_rl.study_states import _reset_difference

    target = np.zeros((2, 12), dtype=np.float32)
    actual = target.copy()
    actual[0, 1] = 1e-8
    assert _reset_difference(target, actual) == pytest.approx(1e-8)
    actual[1, 7] = 1e-9
    with pytest.raises(ValueError, match="scenes"):
        _reset_difference(target, actual)
    actual[1, 7] = 0
    actual[0, 1] = 2e-6
    with pytest.raises(ValueError, match="arm"):
        _reset_difference(target, actual)


def test_frozen_curriculum_checks_seed_and_pool_finiteness(tmp_path: Path) -> None:
    """Refuse a mismatched or corrupt bank before resetting a training world."""
    from examples.learning.diff_mujoco_rl.tasks.material_lift import MaterialLift

    seeds = []
    env = SimpleNamespace(kind="cable", num_envs=3, nq=2, nv=2, device="cpu")
    env.reset = lambda *, seed: seeds.append(seed)
    path = tmp_path / "cable_3_11.npz"
    pool = np.zeros((2, 4), dtype=np.float32)

    def save(seed: int) -> None:
        np.savez(
            path, kind="cable", count=3, seed=seed, pool0=pool, pool1=pool, pool2=pool
        )

    save(10)
    with pytest.raises(ValueError, match="Mismatched"):
        MaterialLift._load_curriculum(env, tmp_path, 11)
    pool[0, 0] = np.nan
    save(11)
    with pytest.raises(ValueError, match="Invalid"):
        MaterialLift._load_curriculum(env, tmp_path, 11)
    assert not hasattr(env, "bank")
    pool[0, 0] = 1
    save(11)
    MaterialLift._load_curriculum(env, tmp_path, 11)
    assert seeds == [11] and env.curriculum_info["stable"] == 2
    assert torch.equal(env.bank[0], torch.from_numpy(pool))


def test_cable_increment_redistributes_saturated_axis_and_keeps_gradient() -> None:
    """A blocked joint should not absorb a reachable upward command."""
    from examples.learning.diff_mujoco_rl.tasks.cable_control import _bounded_ik

    j = torch.zeros(1, 3, 7, dtype=torch.float64)
    j[0, 2, :2] = 1.0
    low = -torch.ones(1, 7, dtype=j.dtype)
    high = -low
    high[0, 0] = 0.0
    delta = torch.tensor([[0.0, 0.0, 0.003]], dtype=j.dtype, requires_grad=True)
    target = _bounded_ik(
        j,
        delta,
        torch.zeros_like(low),
        low,
        high,
        torch.eye(3, dtype=j.dtype) * 0.015**2,
    )
    assert target[0, 0] == 0 and target[0, 1].item() == pytest.approx(0.003, abs=1.0e-6)
    derivative = torch.autograd.grad(target.sum(), delta)[0]
    assert derivative[0, 2].item() == pytest.approx(1.0, abs=0.001)


def test_cable_reward_separates_support_from_contact_and_respects_ablation() -> None:
    """Only the held segment earns transport credit and pressing the table costs reward."""
    from examples.learning.diff_mujoco_rl.tasks.material_lift import MaterialLift

    env = MaterialLift.__new__(MaterialLift)
    env.nodes, env.nq, env.hz = 2, 23, 30
    env.radius, env.bottom, env.start_z = 0.009, 0.0165, 0.009
    env.goal = torch.tensor([0.0, 0.0, 0.155])
    env.fk = SimpleNamespace(forward=lambda _: (None, None))
    old = torch.zeros(1, 46)
    old[0, [11, 18]] = 0.009
    old[0, 16] = 0.04

    def parts(st, x, y):
        return st[:, :3], st[:, 3:6], env._positions(st).mean(1)

    env._parts = parts
    old[0, :6] = torch.tensor([0.0, 0.012, 0.0165, 0.0, -0.012, 0.0165])
    act = torch.zeros(1, 8)
    contacts = torch.zeros(1, 5, 17)
    contacts[0, :, 16] = torch.tensor([5.0, 6.0, 70.0, 0.7, 100.0])
    contacts.requires_grad_()
    env.adjoint = SimpleNamespace(
        last_contact_geoms=torch.tensor([[[2, 4], [4, 3], [0, 3], [5, 0], [4, 5]]])
    )
    loaded = env._cable_contacts(contacts)
    torch.testing.assert_close(loaded, torch.tensor([[5.0, 6.0, 70.0, 0.7]]))
    up = old.clone()
    up[0, [2, 5, 11]] += 0.003
    up.requires_grad_()

    def value(st, load):
        return env._cable_reward(old, st, parts(st, None, None), act, act, load)

    held = loaded * torch.tensor([1.0, 1.0, 0.0, 1.0])
    env.force_grad = True
    assert value(up, held) > value(old, held) > value(old, loaded)
    assert value(up, held) > value(up, held * 0.0)
    reward = value(up, loaded)
    gx, gc = torch.autograd.grad(reward.sum(), (up, contacts))
    assert gc[0, 2, 16] < 0 and gc[0, 4, 16] == 0
    env.force_grad = False
    stopped = value(up, loaded)
    sx, sc = torch.autograd.grad(stopped.sum(), (up, contacts), allow_unused=True)
    assert sc is None
    torch.testing.assert_close(stopped, reward, rtol=0, atol=0)
    torch.testing.assert_close(gx, sx)


def test_r13_load_plan_is_paired_independent_and_balanced() -> None:
    """A reset or action draw cannot leak into the exogenous disturbance plan."""
    from examples.learning.diff_mujoco_rl.tasks.perturbed_assembly import _schedule

    dev = torch.device("cpu")
    rng = torch.random.get_rng_state()
    plan = _schedule(256, 11, 0, dev, "mixed")
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert (plan[:, 0] == 0).sum() == 128
    assert set(plan[:, 0].tolist()) == {0, 1, 2, 3}
    assert torch.equal(plan, _schedule(256, 11, 0, dev, "mixed"))
    assert not torch.equal(plan, _schedule(256, 11, 1, dev, "mixed"))
    axial = _schedule(256, 910013, 0, dev, "axial")
    twist = _schedule(256, 910013, 0, dev, "twist")
    assert torch.equal(axial[:, 1:], twist[:, 1:])
    t = axial[:, 1]
    assert (((t >= 120) & (t <= 200)) | ((t >= 300) & (t <= 390))).all()


def test_transport_state_ignores_node_spin_but_tracks_translation() -> None:
    """Spinning symmetric nodes cannot move the measured cable toward the goal."""
    from examples.learning.diff_mujoco_rl.tasks.material_lift import MaterialLift

    env = MaterialLift.__new__(MaterialLift)
    env.nodes, env.nq, env.hz = 7, 58, 30
    env.transport_state = True
    env.max_episode_steps = 150
    env.goal = torch.tensor([0.0, 0.0, 0.155])
    state = torch.zeros(2, 109)
    state[:, 12:58:7] = 1.0

    def obs():
        c = env._positions(state).mean(1)
        return env._observe(state, (c, c, c), torch.zeros(2, 8), torch.zeros(2))

    first = obs()
    assert first.shape == (2, 60)
    state[0, 12:58:7] = -1.0
    state[0, 70::6] = 5.0
    assert torch.equal(first, obs())
    state[0, 9:58:7] += 0.01
    assert not torch.equal(first, obs())


def test_gear_load_ablation_preserves_forward_and_other_force_gradients() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_assembly import PrecisionGear

    env = PrecisionGear.__new__(PrecisionGear)
    env.limit = torch.tensor([5.0, 10.0])
    force = torch.tensor([0.5, 12.0], requires_grad=True)
    full = force - env._contact_cost(force)
    env.load_gradient = False
    cut = force - env._contact_cost(force)
    assert torch.equal(full, cut)
    gf = torch.autograd.grad(full.sum(), force)[0]
    gc = torch.autograd.grad(cut.sum(), force)[0]
    assert torch.equal(gc, torch.ones_like(force))
    assert (gf < gc).all()
    assert gf[0] < 0.9


def test_gear_exposure_counts_substeps_and_keeps_the_original_deadline() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_assembly import (
        PrecisionGear,
        _exposure_cost,
        _release_gap_cost,
    )

    # Same 0.1 N peak, but the second trial stays in contact for 10 ms.
    loads = torch.zeros(10, 2, dtype=torch.float64)
    loads[0, 0] = 0.1
    loads[:, 1] = 0.1
    loads.requires_grad_()
    cost = _exposure_cost(loads, 0.001)
    assert cost.tolist() == pytest.approx([0.007, 0.07])
    assert torch.allclose(cost, _exposure_cost(loads.repeat_interleave(2, 0), 0.0005))
    env = PrecisionGear.__new__(PrecisionGear)
    env.impulse = True
    env.dt = 0.001
    env.limit = torch.tensor([5.0, 5.0])
    env.loads = list(loads.unbind())
    peak = loads.amax(0)
    full = env._contact_cost(peak)
    env.load_gradient = False
    cut = env._contact_cost(peak)
    assert torch.equal(full, cut) and not cut.requires_grad
    assert torch.autograd.grad(full.sum(), loads)[0][1:, 1].min() > 0
    phase = env._observation_phase(torch.tensor([0, 75, 150, 200, 250]))
    assert phase.tolist() == [0, 0.5, 1, 1, 1]
    gap = _release_gap_cost(torch.tensor([-1e-4, 0.0, 1e-5, 1e-4]))
    assert gap[0] == gap[1] == 0 and 0 < gap[2] < gap[3]


def test_gear_credit_penalizes_pending_demand_and_preserves_release_margin() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_assembly import (
        _approach_cost,
        _clearance_cost,
        _release_gap_cost,
    )

    # In two steps, half demand requests another 0.2 mm of travel.
    command = torch.tensor([0.0002, 0.0002, 0.0002], dtype=torch.float64)
    drive = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float64, requires_grad=True)
    cost = _approach_cost(command, drive)
    assert cost[0] == cost[1] and cost[1] < cost[2]
    assert cost[2].item() == pytest.approx(0.5 * np.log(2.0))
    grad = torch.autograd.grad(cost.sum(), drive)[0]
    assert grad[0] == 0 and grad[2] > 0
    assert torch.autograd.gradcheck(_approach_cost, (command[2:], drive[2:]))
    h = torch.full((3,), 0.00006)
    gap = _clearance_cost(h, torch.tensor([151, 230, 250]))
    assert gap[0] == 0 < gap[1] < gap[2]
    assert gap[-1] == _release_gap_cost(h[-1])


def test_gear_secure_grip_stops_increasing_the_pose_reward() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_assembly import PrecisionGear

    env = PrecisionGear.__new__(PrecisionGear)
    f = torch.tensor(
        [[0.0, 7.0], [1.0, 2.0], [3.0, 4.0], [5.0, 7.0], [10.0, 9.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    original = env._grip_score(f)
    env.credit = True
    score = env._grip_score(f)
    assert torch.equal(score[:2], original[:2])
    assert score[2] < score[3] == score[4] == (7 / 8) ** 2
    assert original[4] > original[3]
    grad = torch.autograd.grad(score.sum(), f)[0]
    assert (grad[1:3] > 0).all() and not grad[4].any()
    torch.testing.assert_close(grad[3], torch.zeros_like(grad[3]), rtol=0, atol=1e-15)
    assert torch.autograd.gradcheck(env._grip_score, (f,))


def test_fixed_gear_controller_holds_eccentric_start_and_reverses() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_assembly import PrecisionGear

    env = PrecisionGear.__new__(PrecisionGear)
    env.controller = "c0"
    env.command = torch.tensor([[0.020, 0.0], [0.001, 0.0]])
    env.origin = torch.tensor([[2e-4, 0.0], [0.0, -2e-4]])
    env.profiled = True
    env.r9 = False
    env.rotary = False
    env._step_count = torch.tensor([10, 100])
    env._interpolate = lambda field, z: field.expand(len(z), *field.shape)
    env.refs = torch.zeros(3)
    env.correction = torch.eye(3)
    env.ctrl_range = torch.tensor([[-1.0, 1.0]] * 5)
    action = torch.zeros(2, 5)
    z0 = env.command.clone()
    zero = env._action_to_ctrl(action)
    torch.testing.assert_close(zero[:, :2], env.origin)
    assert torch.equal(env.command, z0)
    action[:, 2:4] = 1.0
    env._action_to_ctrl(action)
    torch.testing.assert_close(
        env.command - z0, torch.tensor([[-0.0002, 0.002]] * 2), atol=1e-9, rtol=1e-5
    )
    env._action_to_ctrl(-action)
    torch.testing.assert_close(env.command, z0)


def test_recovery_schedule_separates_entry_and_balances_both_directions() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_nut import recovery_plan

    device = torch.device("cpu")
    rng = torch.get_rng_state().clone()
    current = recovery_plan(256, 11, 0, device)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(current, recovery_plan(256, 11, 0, device))
    assert not torch.equal(current, recovery_plan(256, 11, 1, device))
    axis, sign, onset, duration, scale, _ = current.unbind(1)
    assert (axis == -1).sum() == 64
    assert (axis == 0).any()
    for kind in (1, 2, 3):
        assert set(sign[axis == kind].tolist()) == {-1.0, 1.0}
    assert (onset >= 24).all() and (onset + duration + 150 <= 450).all()
    assert (scale > 0).all()


def test_gear_brake_has_a_real_jacobian_and_allows_withdrawal() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_assembly import (
        _travel_increment,
        _braking_cost,
    )

    z = torch.tensor([-0.00098, -0.001, 0.07699], dtype=torch.float64)
    step = torch.tensor(
        [-0.00018, -0.00018, 0.00018], dtype=z.dtype, requires_grad=True
    )

    def motion(s):
        return _travel_increment(z, s, -0.001, 0.077, 0.002)

    applied = motion(step)
    assert (applied >= -0.001).all() and (applied <= 0.077).all()
    g = torch.autograd.grad(applied.sum(), step)[0]
    assert g[0] > 0 and g[1] == 0 and g[2] > 0
    torch.testing.assert_close(g, (motion(step + 1e-8) - motion(step - 1e-8)) / 2e-8)
    torch.testing.assert_close(motion(-step), z - step)
    assert torch.equal(motion(step * 0), z)
    request = torch.tensor([0.8, 0.8, -0.8], requires_grad=True)
    cost = _braking_cost(
        torch.tensor([0.001, 0.010, 0.001]),
        torch.tensor([0.00020] * 3),
        torch.tensor([0.0001, 0.009, -0.001]),
        request,
    )
    grad = torch.autograd.grad(cost.sum(), request)[0]
    assert grad[0] > 1 and grad[1] < 1e-5 and grad[2] == 0


def test_gear_seat_rejects_false_support_and_transient_overload() -> None:
    from examples.learning.diff_mujoco_rl.tasks.gear_release import seat_checks

    trace = {
        k: torch.zeros(400, 7)
        for k in ("other", "load", "depth", "tilt", "yaw", "gap", "fz")
    }
    trace["offset"] = torch.zeros(400, 7, 3)
    trace["velocity"] = torch.zeros(400, 7, 6)
    trace["gap"].fill_(0.007)
    trace["fz"].fill_(0.5886)
    trace["load"].fill_(0.5886)
    trace["fz"][:, 1] = 0.0
    trace["other"][-1, 2] = 0.5
    trace["gap"][-1, 3] = 0.0
    trace["load"][1, 4] = 6.0
    trace["velocity"][:, 5, 2] = 0.003
    trace["yaw"][-300, 6] = 0.06
    trace["other"][-321, 0] = 0.5
    masks = seat_checks(trace, torch.full((7,), 5.0), 0.5886)
    assert torch.stack(list(masks.values())).all(0).tolist() == [True] + [False] * 6
    # The same events at 0.25 ms must land inside and outside the same 320 ms window.
    refined = {k: v.repeat_interleave(4, 0) for k, v in trace.items()}
    fine = seat_checks(refined, torch.full((7,), 5.0), 0.5886, ticks_per_ms=4)
    assert all(torch.equal(fine[k], v) for k, v in masks.items())
    with pytest.raises(ValueError, match="320 ms"):
        seat_checks(trace, torch.full((7,), 5.0), 0.5886, ticks_per_ms=4)


def test_release_clock_and_axial_corrections() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_assembly import (
        PrecisionGear,
        _drift_cost,
    )

    env = PrecisionGear.__new__(PrecisionGear)
    env.impulse = env.release = True
    phase = env._observation_phase(torch.tensor([150, 200, 250]))
    assert phase.tolist() == pytest.approx([1, 4 / 3, 5 / 3])
    h = torch.tensor([0.0001, -0.0001])
    request = torch.tensor([-0.02, 0.02], requires_grad=True)
    drift = _drift_cost(h, h / 10, request)
    assert (drift > 0).all()
    assert (torch.autograd.grad(drift.sum(), request)[0] * request > 0).all()
    assert (_drift_cost(h, -h / 10, -request) == 0).all()


def test_release_samples_impact_and_preserves_motion_gradient() -> None:
    from examples.learning.diff_mujoco_rl.tasks.gear_release import (
        _impact_cost,
        _open_target,
    )

    ctrl = torch.zeros(2, 9, requires_grad=True)
    u = _open_target(ctrl, 9)
    assert torch.equal(u[:, :7], ctrl[:, :7])
    assert (u[:, 7:] == 0.016).all() and not ctrl.any()
    assert (torch.autograd.grad(u.sum(), ctrl)[0][:, :7] == 1).all()
    load = torch.zeros(100, 2)
    load[41, 1] = 6.0
    load[70:] = 0.5886
    load.requires_grad_()
    height = torch.full_like(load, 0.0001, requires_grad=True)
    vz = torch.full_like(load, -0.01, requires_grad=True)
    full = _impact_cost(load, load, height, vz, load_gradient=True)
    cut = _impact_cost(load, load, height, vz, load_gradient=False)
    assert torch.equal(full, cut) and full[1] > full[0]
    assert torch.autograd.grad(full.sum(), load)[0][41, 1] > 0
    force, dz, dv = torch.autograd.grad(
        cut.sum(), (load, height, vz), allow_unused=True
    )
    assert force is None and (dz[:31] > 0).all() and (dv[:31] < 0).all()
    unsupported = load.detach().clone()
    unsupported[80:90] = 0
    assert (
        _impact_cost(load, unsupported, height, vz, load_gradient=False) > cut
    ).all()


def test_handover_preserves_impulse_and_changes_low_load_incentive() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_assembly import PrecisionGear

    env = PrecisionGear.__new__(PrecisionGear)
    env.impulse = env.transfer = True
    env.dt = 0.001
    env.limit = torch.full((3,), 5.0)
    env._step_count = torch.tensor([200, 249, 249])
    force = torch.tensor([0.05, 0.05, 0.5], requires_grad=True)
    env.loads = [force] * 10
    cost = env._contact_cost(force)
    grad = torch.autograd.grad(cost.sum(), force)[0]
    assert grad[0] > 0 and grad[1] < 0 and grad[2] > 0
    env.load_gradient = False
    cut = env._contact_cost(force)
    assert torch.equal(cost, cut) and not cut.requires_grad


def test_gear_seat_bridge_scores_continuous_preload_and_free_gap() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_assembly import (
        _blend,
        _seat_distance,
        _seat_load,
    )

    steps = torch.tensor([130, 150, 151, 160])
    weights = _blend(steps, 130, 160)
    assert weights[0] == 0 and weights[-1] == 1
    assert 0 < weights[2] - weights[1] < 0.05

    # Two profiles with identical impulse. A late pulse cannot replace
    # steady support. The same load earlier should still be discouraged.
    force = torch.tensor([0.08, 0.08, 0.0, 0.08]).repeat(10, 1)
    force[:5, 1], force[5:, 1] = 0.0, 0.16
    force.requires_grad_()
    cost = _seat_load(force, torch.tensor([250, 250, 250, 200]), 0.001)
    assert cost[0] < cost[1] and cost[0] < cost[2]
    assert cost[3] > _seat_load(torch.zeros_like(force), torch.tensor(200), 0.001)[3]
    grad = torch.autograd.grad(cost.sum(), force)[0]
    assert (grad[:5, 1] < 0).all() and (grad[5:, 1] > 0).all()
    height = torch.tensor([0.00012, 0.00004, 0.00004], requires_grad=True)
    gap = _seat_distance(height, torch.tensor([150, 150, 238]))
    assert gap[0] > 0 and gap[1] == 0 and gap[2] > 0
    assert torch.autograd.grad(gap.sum(), height)[0][0] > 0


def test_release_transfer_uses_physical_time_and_retains_shocks() -> None:
    from examples.learning.diff_mujoco_rl.tasks.gear_release import _impact_cost

    # Same mean force before the shock. One trace has an additional 1 ms spike.
    force = torch.full((100, 2), 0.5886, dtype=torch.float64)
    force[:30] = 0.10
    force[38, 1] = 4.0
    force.requires_grad_()
    h = torch.full_like(force, 2e-6, requires_grad=True)
    v = torch.zeros_like(force)
    args = (force, force, h, v)
    full = _impact_cost(*args, load_gradient=True, transfer=True)
    fine = _impact_cost(
        *(x.repeat_interleave(4, 0) for x in args), load_gradient=True, transfer=True
    )
    torch.testing.assert_close(full, fine)
    mixed = tuple(
        torch.cat((x[:25], x[25:50].repeat_interleave(16, 0), x[50:])) for x in args
    )
    result = _impact_cost(*mixed, load_gradient=True, transfer=True, ticks=16)
    torch.testing.assert_close(result, full)
    # Concentrating a fixed area into one fine tick preserves its bin mean,
    # but increases the dose above 1.5 mg.
    spike = mixed[0].detach().clone()
    spike[25:41] = 0
    spike[25] = force[25].detach() * 16
    high = _impact_cost(spike, *mixed[1:], load_gradient=True, transfer=True, ticks=16)
    assert (high > result).all()
    torch.testing.assert_close(
        torch.autograd.grad(result.sum(), force, retain_graph=True)[0],
        torch.autograd.grad(full.sum(), force, retain_graph=True)[0],
    )
    assert full[1] > full[0]
    grad = torch.autograd.grad(full.sum(), force)[0]
    assert grad[0, 0] < 0 and grad[38, 1] > 0
    cut = _impact_cost(*args, load_gradient=False, transfer=True)
    assert torch.equal(full, cut)
    g, dz = torch.autograd.grad(cut.sum(), (force, h), allow_unused=True)
    assert g is None and (dz[:30] > 0).all()


def test_gear_feedback_preserves_raw_load_and_local_derivatives() -> None:
    from examples.learning.diff_mujoco_rl.tasks.precision_assembly import PrecisionGear

    env = PrecisionGear.__new__(PrecisionGear)
    env.seat = env.sensed = env.profiled = env.release = True
    env.r9 = False
    env.j = 9
    env.goal = torch.zeros(3)
    env.features = torch.zeros(6, 4)
    env.parts = SimpleNamespace(thread=torch.zeros(6, dtype=torch.bool))
    env.turn = env.held = torch.zeros(6)
    env.limit = torch.full((6,), 6.5)
    env.command = torch.zeros(6, 2)
    env.load = torch.tensor([0.08, 0.08, 0.08, 0.10, 0.30, 8.0], requires_grad=True)
    clock = torch.tensor([220, 227, 234, 250, 250, 250])
    states, previous = torch.zeros(6, 31), torch.zeros(6, 5)
    baseline = env._features(states, previous, clock)
    env.soft_feedback = True
    obs = env._features(states, previous, clock)
    assert torch.equal(obs[:, :-2], baseline[:, :-2])
    assert torch.equal(obs[:, -1], baseline[:, -1])
    torch.testing.assert_close(
        obs[:, -2], torch.tensor([0.008, 0.005, 0.002, 0.0025, 0.03, 0.8])
    )
    torch.testing.assert_close(env.load * 0.1, baseline[:, -2])
    (g,) = torch.autograd.grad(obs[:, -2].sum(), env.load)
    torch.testing.assert_close(g, torch.tensor([0.1, 0.0625, 0.025, 0.025, 0.1, 0.1]))


@pytest.mark.no_sim
@pytest.mark.parametrize("variant", ["paired_assembly", "refined_assembly"])
def test_rigid_assembly_training_methods(variant: str, tmp_path: Path) -> None:
    """Reject obsolete training jobs during parsing, before creating CUDA environments."""
    from examples.learning.diff_mujoco_rl.run_gradient_study import _parse_args

    for task in ("nut", "forge_nut", "pin", "automate", "disassemble"):
        argv = [
            "--variant",
            variant,
            "--task",
            task,
            "--out",
            str(tmp_path),
            "--method",
        ]
        for method in ("apg", "ppo"):
            assert _parse_args([*argv, method]).method == method
        with pytest.raises(SystemExit) as error:
            _parse_args([*argv, "no_transfer"])
        assert error.value.code == 2


@pytest.mark.no_sim
def test_guarded_assembly_preserves_endpoint_and_excludes_late_failures() -> None:
    from examples.learning.diff_mujoco_rl.run_manipulation import _guarded_metrics

    trace = np.zeros((600, 5, 9))
    reference = np.ones((600, 5), bool)
    reference[449, 0] = False
    reference[-1, 1] = False
    valid = np.ones_like(reference)
    valid[441, 1] = False
    valid[442, 2] = False
    valid[450, 3] = False
    load = np.zeros((600, 5, 2))
    load[..., 1] = 5.0
    load[-1, 4, 0] = 5.01
    result = _guarded_metrics(
        trace, reference, dict(seat_valid=valid, load_limit_n=load)
    )
    assert result == dict(reference_450=4, safe_450=4, uninterrupted=2, joint_hits=1)
    trace = trace[:150]
    trace[-1, :, 3] = 1
    reference = reference[:150]
    reference[-1, 0] = False
    wall = np.zeros_like(reference)
    wall[0, 2] = True
    grip = np.ones_like(reference)
    grip[-8, 3] = False
    grip[-9, 4] = False
    result = _guarded_metrics(trace, reference, dict(pad_wall=wall, pad_grip=grip))
    assert result == dict(
        pad_wall_scenes=1, true_grip_hits=4, clear_hits=3, joint_hits=2
    )


@pytest.mark.no_sim
def test_guarded_pin_exploration_and_batch_boundaries() -> None:
    from examples.learning.diff_mujoco_rl.run_gradient_study import (
        _parse_args,
        _pin_exploration,
        _study_horizon,
    )

    flags = [
        "--task",
        "pin",
        "--variant",
        "guarded_assembly",
        "--out",
        "out",
        "--method",
    ]
    assert _study_horizon(_parse_args([*flags, "ppo"])) == 64
    assert _study_horizon(_parse_args([*flags, "apg"])) == 16
    with pytest.raises(SystemExit):
        _parse_args([*flags, "ppo", "--steps", str(512 * 16 * 8)])
    for fraction, expected in ((0.0, 0.34), (1.0, 0.16)):
        floor = _pin_exploration(torch.zeros(4), fraction)
        assert floor[2].item() == pytest.approx(expected)
        assert 0 < floor[0] < floor[2]


@pytest.mark.no_sim
def test_published_nut_score_excludes_nominal_and_keeps_timeout_separate() -> None:
    """Nominal successes and late corrections cannot inflate the three stress blocks."""
    from examples.learning.diff_mujoco_rl.reproduce import _score

    reference = np.zeros((600, 1024), bool)
    reference[:, :256] = True
    reference[448, [256, 512, 768]] = True
    reference[449, [256, 512, 769]] = True
    held = np.ones_like(reference)
    held[599, 512] = False
    safe = np.ones_like(reference)
    rows = dict(reference=reference, held=held, safe=safe)
    assert _score("forge_nut", rows) == dict(hits=3, total=768, joint=1)
    assert _score("nut", rows) == dict(hits=767, total=768)
    safe[0, 256] = False
    assert _score("forge_nut", rows) == dict(hits=3, total=768, joint=0)


@pytest.mark.no_sim
def test_timed_endpoints_and_ppo_recovery() -> None:
    """A last-frame correction must not become a native timeout success."""
    from examples.learning.diff_mujoco_rl.run_gradient_study import (
        _ppo_decay,
        _regressed,
        _timed_metrics,
        _validation_rank,
    )

    reference = np.ones((600, 4), bool)
    reference[448, 0] = False
    reference[449, 1] = False
    valid = np.ones_like(reference)
    valid[590, 2] = False
    report = _timed_metrics(
        dict(
            isaac_valid=reference, seat_valid=valid, load_limit_n=np.ones((600, 4, 2))
        ),
        False,
    )
    assert report == dict(isaac_timeout=3, endpoint_changes=2, both_endpoints_safe=1)
    pin = reference[:150].copy()
    pin[148, 1] = False
    pad = np.zeros_like(pin)
    pad[12, 2] = True
    report = _timed_metrics(
        dict(
            isaac_valid=pin,
            trace=np.ones((150, 4, 9)),
            pad_wall=pad,
            pad_grip=np.ones_like(pin),
        ),
        True,
    )
    assert report == dict(isaac_timeout=3, endpoint_changes=1, both_endpoints_safe=2)
    best = dict(
        isaac_timeout=248, joint_hits=248, both_endpoints_safe=248, pad_wall_scenes=0
    )
    regressed = dict(
        best,
        isaac_timeout=202,
        joint_hits=179,
        both_endpoints_safe=179,
        pad_wall_scenes=23,
    )
    assert _regressed(regressed, best, 256) and _validation_rank(
        regressed
    ) < _validation_rank(best)
    assert _regressed(dict(best, pad_wall_scenes=1), best, 256)
    assert not _regressed(dict(best, isaac_timeout=245), best, 256)
    assert [_ppo_decay(v) for v in (0, 0.5, 0.75, 1)] == pytest.approx(
        [1, 1, 0.55, 0.1]
    )


def test_pin_lateral_projection_bounds_actor_drift_on_raw_observations() -> None:
    """Keep XY drift in bounds without changing the critic, exploration or observations."""
    from examples.learning.diff_mujoco_rl.run_gradient_study import _LateralTrust
    from examples.learning.diff_mujoco_rl.core.runner import build_actor_critic

    policy = build_actor_critic(57, 4, torch.device("cpu"), hidden=(128, 64))
    x = torch.linspace(-1.0, 1.0, 512 * 57).reshape(512, 57)
    policy.actor_obs_normalizer.update(x)
    trust = _LateralTrust(policy, 4)
    raw = x.clone()
    result = trust.project(policy, x)
    assert result["lateral_factor"] == 1 and result["max_after"] == 0
    with torch.no_grad():
        policy.actor[-2].bias[0] += 0.4
        policy.log_std.fill_(-1)
        policy.actor_obs_normalizer.update(x + 10)
    critic = {name: w.clone() for name, w in policy.critic.state_dict().items()}
    result = trust.project(policy, x)
    assert 0 < result["lateral_factor"] < 1
    assert result["x_drift"] > 0.12
    actual = policy.actor(policy.actor_obs_normalizer(x))
    base = trust.actor(trust.norm(x))
    diff = (actual - base).abs()[:, :2]
    assert diff.max() <= 0.12 and torch.quantile(diff, 0.95, dim=0).max() <= 0.05
    assert torch.equal(raw, x) and (policy.log_std == -1).all()
    assert all(torch.equal(w, critic[n]) for n, w in policy.critic.state_dict().items())


def test_lateral_recovery_allows_a_clean_best_below_the_initial_trigger() -> None:
    from examples.learning.diff_mujoco_rl.run_gradient_study import _restored_trust
    from examples.learning.diff_mujoco_rl.core.runner import build_actor_critic

    policy = build_actor_critic(57, 4, torch.device("cpu"), hidden=(128, 64))
    for count, wall in ((0, 0), (229, 1), (229, 0)):
        row = dict(both_endpoints_safe=count, pad_wall_scenes=wall)
        anchor = _restored_trust(policy, 5, row)
        if count and not wall:
            assert anchor is not None and anchor.index == 5
        else:
            assert anchor is None


@pytest.mark.no_sim
def test_control_study_preserves_method_and_window_pairing() -> None:
    """A controller switch must not mix in a second brake or partial graph."""
    from examples.learning.diff_mujoco_rl.run_gradient_study import _parse_args

    flags = ["--task", "forge_nut", "--variant", "coordinated_assembly", "--out", "out"]
    for mode in ("c0", "c1"):
        apg = _parse_args(
            [*flags, "--study-control", mode, "--method", "apg", "--study-bptt", "32"]
        )
        assert apg.study_control == mode and apg.seat_width_um == 25.0
        ppo = _parse_args([*flags, "--study-control", mode, "--method", "ppo"])
        assert ppo.study_bptt is None and ppo.study_control == mode
    for invalid in (
        ["--study-control", "c0", "--nut-brake", "damped", "--method", "apg"],
        ["--study-control", "c1", "--method", "ppo", "--study-bptt", "16"],
        ["--method", "apg", "--study-bptt", "32"],
    ):
        with pytest.raises(SystemExit):
            _parse_args([*flags, *invalid])


@pytest.mark.no_sim
def test_apg_rollback_keeps_lr_and_does_not_mutate_optimizer_anchor() -> None:
    """Restoring a second time must recover the same moments and input scale."""
    import copy
    from examples.learning.diff_mujoco_rl.run_gradient_study import _restore_apg_anchor

    policy = torch.nn.Linear(1, 1, bias=False)
    normalizer = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)
    trainer = SimpleNamespace(
        policy=policy,
        observation_normalizer=normalizer,
        algorithm=SimpleNamespace(optimizer=optimizer),
    )
    policy.weight.grad = torch.ones_like(policy.weight)
    optimizer.step()
    anchor = copy.deepcopy(
        (policy.state_dict(), optimizer.state_dict(), normalizer.state_dict())
    )
    optimizer.param_groups[0]["lr"] = 0.001
    for _ in range(2):
        optimizer.step()
        with torch.no_grad():
            normalizer.weight.add_(2)
        _restore_apg_anchor(trainer, anchor)
        assert optimizer.param_groups[0]["lr"] == 0.001
        assert optimizer.state[policy.weight]["step"].item() == 1
        assert torch.equal(policy.weight, anchor[0]["weight"])
        assert torch.equal(normalizer.weight, anchor[2]["weight"])
