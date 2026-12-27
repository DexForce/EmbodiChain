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
from embodichain.extensions.robots._motion import load_tracking_profile
from embodichain.lab.gym.utils.registration import get_env_spec


@pytest.mark.requires_tasks
def test_h1_calibration_and_registration() -> None:
    spec = get_env_spec("MotionTrackingRL-v1")
    assert spec.supports_rl and spec.max_episode_steps == 500
    profile = load_tracking_profile("dexforce/h1")
    names = profile.joint_names
    assert len(set(names)) == 31 and len(profile.tracked_links) == 23
    assert names[16:19] == ("waist_y_joint", "waist_x_joint", "waist_z_joint")
    gains = profile.drives
    assert all(tuple(values) == names for values in gains.values())
    assert all(scale > 0 for scale in profile.scale)
    assert gains["stiffness"]["l_knee_y_joint"] == 176.421
    assert gains["armature"]["r_ankle_x_joint"] == pytest.approx(0.00551458)
    assert (
        profile.rest[names.index("l_shoulder_x_joint")]
        == -profile.rest[names.index("r_shoulder_x_joint")]
        == 0.2
    )


@pytest.mark.usefixtures("h1_motion_asset")
@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.slow
def test_h1_history_and_same_step_reset(tmp_path: Path) -> None:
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
        load_tracking_profile("dexforce/h1").joint_names,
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
    from embodichain.extensions.tasks.locomotion.tracking._training.config import (
        compose,
        deployment,
    )
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import build_env

    path = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.h1.dexuni.yaml"
    gym = deployment(
        compose(
            {"trainer": {"gym_config": path}, "workflow": {"preset": "blinkmimic"}},
            Path.cwd(),
        )
    ).gym
    gym["physics_config"].update(physics_dt=0.01, num_substeps=2)
    gym["env"]["sim_steps_per_control"] = 2
    gym["num_envs"] = 2
    gym["env"]["extensions"]["motion_tracking"].update(
        motion_path=motion,
        xy_feedback=True,
        observation_noise=False,
        reset_noise=False,
        domain_randomization=False,
        adaptive_sampling=False,
    )
    e = build_env(gym["id"], base_env_cfg=config_to_cfg(gym))
    try:
        assert e.solver_steps == 4
        floor = next(item for item in e.cfg.background if item.uid == "floor")
        assert floor.attrs.collision_props.rest_offset == pytest.approx(0.001)
        assert e.cfg.robot.joint_drive_props.limit_stiffness is None
        assert e.step_dt == pytest.approx(0.02) and e.single_action_space.shape == (31,)
        obs, _ = e.reset(options={"motion_frames": [6, 8]})
        assert e.motion_frame.tolist() == [6, 8]
        actual = e.sim.get_rigid_object("floor").get_friction()
        assert actual.tolist() == pytest.approx([0.5, 0.5])
        torch.testing.assert_close(
            e.capture_transition_start()["context"][:, 0], actual
        )
        assert obs["policy"].shape == (2, 1840)
        action = torch.zeros(2, 31, device=e.device)
        obs, _, term, timeout, info = e.step(action)
        assert timeout.tolist() == [True, False] and not term.any()
        assert info["transition"]["frame"].tolist() == [7, 9]
        assert info["transition"]["target_qpos"][0, 0].item() == pytest.approx(0.01)
        assert e.elapsed_steps.tolist() == [0, 1]
        assert not e.sim_cfg.physics_cfg.requires_grad
        before = obs["policy"][1].clone()
        e.reset(options={"reset_ids": [0], "motion_frames": [1]})
        torch.testing.assert_close(e.get_obs()["policy"][1], before)
        assert e.motion_frame.tolist() == [1, 9]
        preview, _ = e.reset(
            options={"motion_frames": [1, 8], "reference_history": True}
        )
        history = preview["policy"][:, : -e.task.goal_dim].view(
            2, e.task.cfg.history_steps, -1
        )
        torch.testing.assert_close(history[1], history[1, -1].expand_as(history[1]))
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
