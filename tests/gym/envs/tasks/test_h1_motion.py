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
from embodichain.extensions.tasks.locomotion.tracking.h1_motion import _state, _pack
from embodichain.lab.gym.utils.registration import get_env_spec


def test_h1_calibration_and_registration() -> None:
    spec = get_env_spec("DexForceH1MotionRL-v1")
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


@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("deployment", ["dexuni", "dexuni_shac"])
def test_h1_same_step_reset(tmp_path: Path, deployment: str) -> None:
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
            "import runpy,sys;runpy.run_path(sys.argv[1])['_exercise'](sys.argv[2],sys.argv[3])",
            str(Path(__file__).resolve()),
            str(motion),
            deployment,
        ],
        check=True,
    )


def _exercise(motion: str, deployment: str) -> None:
    from examples.learning.motion_tracking._h1_runtime import CONFIG, make_env

    e = make_env(
        2,
        motion=Path(motion),
        evaluation=True,
        gym_config=f"{CONFIG}/env.{deployment}.yaml",
    )
    try:
        assert e.step_dt == pytest.approx(0.02) and e.single_action_space.shape == (31,)
        obs, _ = e.reset(options={"reset_ids": [1, 0], "motion_frames": [8, 6]})
        assert e.frame.tolist() == [6, 8]
        assert obs["policy"].shape == (2, 1760) and obs["critic"].shape == (2, 1031)
        assert e.targets(e.frame)[0, 0].item() == pytest.approx(0.01)
        torch.testing.assert_close(e.targets(e.frame)[1], torch.zeros_like(e.rest))
        a = torch.zeros((2, 31), device=e.device, requires_grad=True)
        obs, r, term, timeout, info = e.step(a)
        assert term.tolist() == [True, False] and not timeout.any()
        assert e.frame[1] == 9 and e.elapsed_steps.tolist() == [0, 1]
        assert info["terminal_observation"]["policy"].shape == (2, 1760)
        assert not torch.equal(
            obs["policy"][0], info["terminal_observation"]["policy"][0]
        )
        # Independent physical evaluation must not overwrite collection state.
        old = e.x.clone()
        e.advance(e.reference[e.frame], e.frame, torch.ones_like(a))
        torch.testing.assert_close(e.x, old, rtol=0, atol=0)
        e.reset(options={"reset_ids": [0], "motion_frames": [0]})
        torch.testing.assert_close(e.x[1], old[1])
        e.max_episode_steps = 2
        _, r2, _, timeout, info = e.step(a)
        assert timeout.tolist() == [False, True] and torch.equal(
            timeout, info["terminal_observation_mask"]
        )
        if deployment == "dexuni_shac":
            (grad,) = torch.autograd.grad(r2[1] + r[1], a)
            assert grad.isfinite().all() and grad[1].norm() > 0 and not grad[0].any()
            f = e.frame.clone()
            assert not e.detach_state()["policy"].requires_grad and torch.equal(
                f, e.frame
            )
        else:
            assert not any(v.requires_grad for v in (r, r2, e.x, e.obs["policy"]))
            assert not e.sim_cfg.physics_cfg.requires_grad
        with pytest.raises(ValueError, match="successor"):
            e.reset(options={"motion_frames": [7, 9]})
    finally:
        e.close()
