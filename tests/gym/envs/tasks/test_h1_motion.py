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

"""H1 calibration, frame conversion, clipping, and physical auto-reset checks."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from embodichain.data_pipeline.datasets import MotionLibrary
from embodichain.extensions.robots.dexforce.h1 import _tracking as profile
from embodichain.extensions.tasks.locomotion.tracking._packed import _state, _pack
from embodichain.lab.gym.utils.registration import get_env_spec


def test_h1_calibration_and_registration() -> None:
    spec = get_env_spec("MotionTrackingRL-v1")
    assert spec.supports_rl and spec.max_episode_steps == 500
    names = profile.JOINTS
    assert len(set(names)) == 31 and len(profile.TRACKED_LINKS) == 23
    assert names[16:19] == ("waist_y_joint", "waist_x_joint", "waist_z_joint")
    gains = profile.drives()
    assert all(tuple(values) == names for values in gains.values())
    assert all(scale > 0 for scale in profile.SCALES)
    assert gains["stiffness"]["l_knee_y_joint"] == 176.421
    assert gains["armature"]["r_ankle_x_joint"] == pytest.approx(0.00551458)
    assert (
        profile.REST[names.index("l_shoulder_x_joint")]
        == -profile.REST[names.index("r_shoulder_x_joint")]
        == 0.2
    )


def test_h1_gyro_conversion() -> None:
    """A local X gyro on a yawed root must become a world Y angular velocity."""
    x = torch.zeros(1, 75)
    x[:, 3] = x[:, 6] = 2**-0.5
    # The cache stores 7 root values, 31 angles, 6 root rates and 31 joint rates.
    x[:, 37] = 0.25
    x[:, 38] = 0.5
    x[:, 41] = 1.0
    x[:, 44] = -0.75
    s = _state(x)
    assert s["q"][0, -1] == 0.25 and s["qd"][0, 0] == -0.75
    torch.testing.assert_close(s["v"], torch.tensor([[0.5, 0.0, 0.0]]))
    torch.testing.assert_close(s["w"], torch.tensor([[0.0, 1.0, 0.0]]))
    s["quat"] = x[:, 3:7].roll(-1, 1)
    torch.testing.assert_close(_pack(s), x)


@pytest.mark.usefixtures("h1_motion_asset")
@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.slow
def test_h1_forward_only_same_step_reset(tmp_path: Path) -> None:
    """Use the installed H1 asset and a small synthetic archive, without LAFAN1."""
    poses = np.zeros((16, 38), np.float32)
    poses[:, 2] = 1.065
    poses[:, 6] = 1
    poses[8:, 0] = 2
    poses[7, 7] = 0.01
    motion = tmp_path / "library.npz"
    MotionLibrary(
        poses,
        np.zeros((16, 37), np.float32),
        [8, 8],
        ["left", "right"],
        profile.JOINTS,
        50.0,
    ).save_npz(motion)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy,sys;runpy.run_path(sys.argv[1])['_exercise'](sys.argv[2])",
            str(Path(__file__).resolve()),
            str(motion),
        ],
        check=True,
    )


def _exercise(motion: str) -> None:
    from embodichain.extensions.tasks.locomotion.tracking._training.backends.packed import (
        make_env,
    )

    from embodichain.utils.utility import load_config

    # Two physics ticks with two solver substeps must still advance 20 ms.
    gym = load_config(
        "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.h1.dexuni.yaml"
    )
    gym["physics_config"].update(physics_dt=0.01, num_substeps=2)
    gym["env"]["sim_steps_per_control"] = 2
    gym["num_envs"] = 2
    gym["env"]["extensions"]["motion_tracking"]["motion_path"] = motion
    e = make_env(gym, seed=0, evaluation=True)
    try:
        from embodichain.extensions.tasks.locomotion.tracking.motion_tracking import (
            MotionTrackingEnv,
        )

        assert type(e) is MotionTrackingEnv
        assert e.solver_steps == 4
        assert e.step_dt == pytest.approx(0.02) and e.single_action_space.shape == (31,)
        obs, _ = e.reset(options={"reset_ids": [1, 0], "motion_frames": [8, 6]})
        assert e.packed.frame.tolist() == [6, 8]
        assert obs["policy"].shape == (2, 1760) and obs["critic"].shape == (2, 1031)
        state = _state(e.packed.x)
        state["pos"] = state["pos"] + e.packed.x.new_tensor([0.3, -0.4, 0.2])
        moved = e.packed.observe(state, e.packed.frame, e.packed.history)
        actor = e.packed.observe(
            {"rot": state["rot"]}, e.packed.frame, e.packed.history, actor_only=True
        )
        torch.testing.assert_close(actor, obs["policy"])
        torch.testing.assert_close(moved["policy"], actor)
        assert not torch.equal(moved["critic"], obs["critic"])
        assert e.packed.targets(e.packed.frame)[0, 0].item() == pytest.approx(0.01)
        torch.testing.assert_close(
            e.packed.targets(e.packed.frame)[1], torch.zeros_like(e.rest)
        )
        # A perfect model reaches clip end in row zero only. Preserve that
        # row's last reward while suppressing the terminal value bootstrap.
        from embodichain.extensions.tasks.locomotion.tracking._training.backends.packed_imagination import (
            _Imagined,
        )
        from embodichain.extensions.models.dynamics.rwm.robot_state import (
            pack_robot_state,
            unpack_robot_state,
        )

        def predict(state, control, *, features):
            return pack_robot_state(_state(e.packed.reference[e.packed.frame + 1]))

        sim = _Imagined(e, predict, None, 1)
        sim.frame, sim.prev, sim.bias, sim.history = (
            e.packed.frame,
            e.packed.prev,
            e.packed.bias,
            e.packed.history,
        )
        sim.state = pack_robot_state(_state(e.packed.x))
        sim.features = None
        _, reward, _, _, signals = sim.step(torch.zeros_like(e.packed.prev))
        assert reward[0] > 0
        assert signals["continuation"][0] == 0 and signals["continuation"][1] > 0

        # Compare a full differentiable rollout and its replay against eager
        # execution, including gradients through the previous action/history.
        def dynamics(state, control, *, features):
            return state + torch.nn.functional.pad(0.001 * control, (18, 31))

        def rollout(model, value):
            frames = [5, 8] if value > 0 else [9, 4]
            model.frame = torch.tensor(frames, device=e.device)
            model.state = pack_robot_state(_state(e.packed.x))
            model.features = e.task.features(
                _state(e.packed.x), e.task.links(_state(e.packed.x))
            )
            model.history, model.prev, model.bias = (
                e.packed.history,
                e.packed.prev,
                e.packed.bias,
            )
            model._index = 0
            first = torch.full_like(e.packed.prev, value, requires_grad=True)
            o, r, _, _, _ = model.step(first)
            u = 0.2 * o["policy"][:, :31] + 0.03
            last, next_r, _, _, info = model.step(u)
            # Compare against the original single-step reference calculation,
            # including after replaying the graph at different start frames.
            with torch.no_grad():
                expected, _ = e.task.reward(
                    unpack_robot_state(model.state),
                    e.motion.frame(model.frame),
                    u,
                    first,
                )
                torch.testing.assert_close(next_r, expected, rtol=0, atol=0)
            loss = (r + next_r + last["critic"].square().mean(-1) * 0.001).sum()
            (grad,) = torch.autograd.grad(loss, first)
            return tuple(
                x.detach().clone()
                for x in (
                    grad,
                    last["policy"],
                    last["critic"],
                    next_r,
                    info["continuation"],
                )
            )

        eager = _Imagined(e, dynamics, None, 2)
        graph = _Imagined(e, dynamics, None, 2)
        graph.graph_enabled = True
        for value in (0.02, -0.03):
            expected = rollout(eager, value)
            assert expected[0].abs().max() > 0
            torch.testing.assert_close(
                rollout(graph, value), expected, rtol=1e-5, atol=1e-6
            )
        assert graph._reference_links is not None
        a = torch.zeros((2, 31), device=e.device, requires_grad=True)
        obs, r, term, timeout, info = e.step(a)
        assert term.tolist() == [True, False] and not timeout.any()
        assert info["continuation"][0] == 0 and info["continuation"][1] > 0
        assert e.packed.frame[1] == 9 and e.elapsed_steps.tolist() == [0, 1]
        assert info["terminal_observation"]["policy"].shape == (2, 1760)
        assert not torch.equal(
            obs["policy"][0], info["terminal_observation"]["policy"][0]
        )
        # Independent physical evaluation must not overwrite collection state.
        old = e.packed.x.clone()
        e.packed.advance(
            e.packed.reference[e.packed.frame], e.packed.frame, torch.ones_like(a)
        )
        torch.testing.assert_close(e.packed.x, old, rtol=0, atol=0)
        e.reset(options={"reset_ids": [0], "motion_frames": [0]})
        torch.testing.assert_close(e.packed.x[1], old[1])
        e.max_episode_steps = 2
        _, r2, _, timeout, info = e.step(a)
        assert timeout.tolist() == [False, True] and torch.equal(
            timeout, info["terminal_observation_mask"]
        )
        assert not any(
            v.requires_grad for v in (r, r2, e.packed.x, e.packed.obs["policy"])
        )
        assert not e.sim_cfg.physics_cfg.requires_grad
        original = e.read_state()
        injected = {k: v[:1].clone() for k, v in original.items()}
        injected["pos"][:, 0] += 0.25
        e.write_state(torch.tensor([0], device=e.device), injected)
        actual = e.read_state()
        torch.testing.assert_close(actual["pos"][:1], injected["pos"])
        for key in original:
            torch.testing.assert_close(actual[key][1], original[key][1])
        with pytest.raises(ValueError, match="successor"):
            e.reset(options={"motion_frames": [7, 9]})
    finally:
        e.close()
