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

import pytest
import torch

from examples.learning.diff_mujoco_rl.core.runner import build_actor_only
from examples.learning.diff_mujoco_rl.run_manipulation import _posture_targets
from examples.learning.diff_mujoco_rl.tasks.table_lift import (
    TableLift,
    _lift_status,
    _pad_candidates,
    _pad_loads,
    _side_masks,
)
from examples.learning.diff_mujoco_rl.tasks.panda_pin import _pin_status

pytestmark = pytest.mark.no_sim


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
