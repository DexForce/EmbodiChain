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

"""Check the native cable arm against the Isaac Lab asset and MuJoCo C."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from examples.learning.diff_mujoco_rl.tasks.native_cable_arm import (
    NativeCableArm,
    NativeCableArmFK,
)

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.no_sim

_HOME = [0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741, 0.03, 0.03]


def test_cable_arm_uses_authored_pads_and_a_passive_follower() -> None:
    arm = NativeCableArmFK()
    m = arm.mj_model
    assert m.ngeom == 13
    assert m.nu == 8
    assert m.actuator_ctrllimited.all()
    np.testing.assert_allclose(m.actuator_ctrlrange, m.jnt_range[:8])
    np.testing.assert_allclose(m.jnt_solref[3], [0.00048047258, 1.02011871])
    np.testing.assert_allclose(m.jnt_solref[7], [0.00459901895, 0.32972538])
    assert (m.opt.iterations, m.opt.ls_iterations, m.opt.tolerance) == (100, 50, 1e-6)
    np.testing.assert_array_equal(m.actuator_trnid[:, 0], np.arange(8))
    np.testing.assert_allclose(
        m.actuator_gainprm[:, 0], [600] * 4 + [250, 150, 50, 1000]
    )
    np.testing.assert_allclose(
        m.actuator_biasprm[:, 2], [-50] * 4 + [-30, -25, -15, -100]
    )
    np.testing.assert_allclose(m.jnt_actfrcrange[:, 1], [87] * 4 + [12] * 3 + [500, 1])
    np.testing.assert_allclose(m.opt.gravity, [0, 0, -9.81])
    np.testing.assert_array_equal(m.body_gravcomp, 0.0)
    assert m.neq == 1 and m.eq_type[0] == mujoco.mjtEq.mjEQ_JOINT
    np.testing.assert_allclose(m.eq_solref[0], [0.005, 1.0])
    np.testing.assert_allclose(m.geom("hand_capsule").size[:2], [0.04, 0.06])
    for side in ("left", "right"):
        pad = m.geom(f"{side}_finger_pad")
        np.testing.assert_allclose(pad.size, [0.00875, 0.0076, 0.00825])
        np.testing.assert_allclose(pad.pos, [0.0, 0.00758, 0.04525])
    d = mujoco.MjData(m)
    d.qpos[:] = _HOME
    d.ctrl[:] = _HOME[:8]
    d.ctrl[-1] = 0.01
    mujoco.mj_step(m, d, nstep=100)
    assert d.ncon == 0
    assert d.qpos[7] < 0.015
    assert d.qpos[8] == pytest.approx(d.qpos[7], abs=5e-5)


def test_world_poses_and_velocities_match_mujoco_at_each_frame_origin() -> None:
    arm = NativeCableArmFK(dtype=torch.float64)
    m = arm.mj_model
    d = mujoco.MjData(m)
    rng = np.random.default_rng(11)
    states = np.tile(_HOME + [0.0] * 9, (4, 1))
    states[:, :7] += rng.normal(0, 0.15, (4, 7))
    # Independent finger offsets exercise the actual slides, rather than
    # assuming a perfectly symmetric opening under load.
    states[:, 7:9] = rng.uniform(0.005, 0.04, (4, 2))
    states[:, 9:] = rng.normal(size=(4, 9))
    state = torch.tensor(states, requires_grad=True)
    frames, velocities = arm.kinematics(state)
    jac = np.empty((6, 9))
    for i, row in enumerate(states):
        d.qpos[:], d.qvel[:] = np.split(row, 2)
        mujoco.mj_forward(m, d)
        for j, name in enumerate(
            ("panda_hand", "panda_leftfinger", "panda_rightfinger")
        ):
            body = m.body(name).id
            mujoco.mj_jacBody(m, d, jac[:3], jac[3:], body)
            np.testing.assert_allclose(
                frames[i, j].detach().numpy(),
                np.r_[d.xpos[body], d.xquat[body, [1, 2, 3, 0]]],
                atol=1e-12,
            )
            np.testing.assert_allclose(
                velocities[i, j].detach().numpy(), jac @ d.qvel, atol=1e-12
            )
    assert torch.autograd.gradcheck(arm.kinematics, (state,), fast_mode=True)


@pytest.mark.gpu
def test_cable_arm_rigid_step_and_reaction_vjp_match_mujoco() -> None:
    """Hold the target and hand loads for one 120 Hz servo interval."""
    if not torch.cuda.is_available():
        pytest.skip("Needs CUDA")
    pytest.importorskip("dexsim.engine.newton_physics._pure_mujoco_forest_gpu")
    arm = NativeCableArm(4)
    m = NativeCableArmFK().mj_model
    rng = np.random.default_rng(11)
    state = np.tile(_HOME + [0.0] * 9, (4, 1))
    state[:, :7] += rng.normal(0.0, 0.05, (4, 7))
    state[:, 9:] = rng.normal(0.0, 0.01, (4, 9))
    target = state[:, :8] + rng.normal(0.0, 0.02, (4, 8))
    target[:, 7] = 0.015
    # Exercise the imported Newton drive before the total torque saturates.
    # At the first substep this commands 12 - .15 * 30 = 7.5 N m.
    state[0, 13] = 0.15
    target[0, 4] = state[0, 4] + 0.06
    wrench = rng.normal(0.0, 0.3, (4, 3, 6))
    gravity = np.zeros((4, 3))
    gravity[:, 2] = [-0.0001, -2.5, -4.905, -9.81]
    probe = rng.normal(size=state.shape)

    def reference(x: np.ndarray, u: np.ndarray, f: np.ndarray) -> np.ndarray:
        result = np.empty_like(x)
        for i in range(len(x)):
            m.opt.gravity[:] = gravity[i]
            d = mujoco.MjData(m)
            d.qpos[:], d.qvel[:] = np.split(x[i], 2)
            d.xfrc_applied[-3:] = f[i]
            ref = np.clip(u[i], *m.actuator_ctrlrange.T)
            kp = m.actuator_gainprm[:, 0]
            max_force = np.array([100] * 4 + [12] * 3 + [200])
            for _ in range(4):
                force = np.clip((ref - d.qpos[:8]) * kp, -max_force, max_force)
                d.ctrl[:] = d.qpos[:8] + force / kp
                mujoco.mj_step(m, d)
            result[i] = np.r_[d.qpos, d.qvel]
        return result

    args = (state, target, wrench)
    tensors = tuple(
        torch.tensor(a, device="cuda:0", dtype=torch.float32, requires_grad=True)
        for a in args
    )
    result = tensors[0]
    for _ in range(4):
        result = arm.step(
            result, tensors[1], tensors[2], tensors[0].new_tensor(gravity)
        )
    np.testing.assert_allclose(
        result.detach().cpu().numpy(), reference(*args), atol=1e-5
    )
    loss = (result * torch.as_tensor(probe, device=result.device)).sum()
    gradients = torch.autograd.grad(loss, tensors)
    for index, grad in enumerate(gradients):
        direction = rng.normal(size=args[index].shape)
        plus, minus = list(args), list(args)
        plus[index] = args[index] + 1e-6 * direction
        minus[index] = args[index] - 1e-6 * direction
        fd = ((reference(*plus) - reference(*minus)) * probe).sum(1) / 2e-6
        vjp = (grad.cpu().numpy() * direction).reshape(len(state), -1).sum(1)
        np.testing.assert_allclose(vjp, fd, atol=1e-5, rtol=2e-4)
