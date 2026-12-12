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

"""Read a public community scene's initialized state in mjlab."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from ._catalog import PLAYGROUND, PLAYGROUND_REV, Replay, download, load_script

TASKS = {
    "long-jump": "PlatformJump",
    "backflip": "Flip",
    "basketball": "Basketball",
    "chimney-enter": "Approach",
    "chimney-climb": "Chimney",
    "chimney-exit": "Exit",
    "desk-climb": "FloorDeskBlind",
    "desk-getup": "DeskRecoveryBlind",
}
PLAY_OVERRIDES = {
    "long-jump": {"MICRODUCK_PJ_GAP": "0.30", "MICRODUCK_PJ_DROP": "0.25"},
    "backflip": {
        "MICRODUCK_FLIP_DIR": "back",
        "MICRODUCK_FLIP_H_MIN": "0.8",
        "MICRODUCK_FLIP_H_MAX": "0.8",
        "MICRODUCK_FLIP_MAT_VISUAL": "0",
        "MICRODUCK_FLIP_HOP_FATAL": "0",
    },
}


class ReleaseReset:
    """Use the release environment to produce its initial configuration."""

    def __init__(
        self,
        replay: Replay,
        source: Path,
        duration: float,
        *,
        seed: int | None = None,
        device: str | None = None,
    ) -> None:
        os.environ.update(PLAY_OVERRIDES.get(replay.motion, {}))
        if replay.motion.startswith("desk-"):
            desk = source / "experiments/desk-climb/source"
            sys.path.insert(0, str(desk / "src"))
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
        import mjlab_microduck.tasks  # noqa: F401

        task = f"Mjlab-{TASKS[replay.motion]}-MicroDuck"
        if replay.motion == "basketball":
            from mjlab_microduck.tasks.microduck_basketball_env_cfg import (
                make_microduck_basketball_env_cfg,
            )

            cfg = make_microduck_basketball_env_cfg(play=True, blind=True, history=1)
            ranges = cfg.commands["twist"].ranges
            ranges.lin_vel_x = ranges.lin_vel_y = ranges.ang_vel_z = (0.0, 0.0)
        else:
            cfg = load_env_cfg(task, play=True)
        cfg.seed = (
            seed if seed is not None else (101 if replay.motion == "basketball" else 28)
        )
        desk_bank = None
        if replay.motion == "desk-getup":
            cfg.events["reset_stair_ladder"].params.update(
                floor_spawn_prob=0.0, desk_probability=1.0
            )
            bank_repo_path = "experiments/desk-climb/training/balanced-bank.json"
            bank = download(
                f"https://raw.githubusercontent.com/{PLAYGROUND}/{PLAYGROUND_REV}/{bank_repo_path}",
                source.parent / "inputs/desk-balanced-bank.json",
                "ea67251601549ca81f4368c030333211eb8310f4be4a0688b4d762dda8df70ea",
            )
            desk_bank = json.loads(bank.read_text())["qpos"]
        cfg.scene.num_envs = 1
        cfg.episode_length_s = duration + 1
        cfg.auto_reset = False
        self.clip = load_rl_cfg(task).clip_actions
        presentation = load_script(source / "scripts/chimney_presentation.py")
        cfg.scene.entities["robot"] = presentation.recolored_robot_cfg(
            cfg.scene.entities["robot"], "cream"
        )
        presentation.configure_video_cfg(cfg, width=640, height=480)
        cfg.viewer.azimuth = 110
        cfg.viewer.elevation = -15
        if replay.motion.startswith("chimney-"):
            cfg.viewer.distance = 1.35
        elif replay.motion in {"basketball", "desk-getup"}:
            cfg.viewer.distance = 1.45
        else:
            cfg.viewer.distance = 2.0
        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.env = ManagerBasedRlEnv(cfg=cfg, device=device)
        if desk_bank is not None:
            # The upstream reset supports injected bank data and otherwise
            # expects the original author's absolute training path.
            self.env._desk_pose_bank = torch.as_tensor(
                desk_bank, device=device, dtype=torch.float32
            )
        self.robot = self.env.scene["robot"]
        self.physics_dt = cfg.sim.mujoco.timestep
        self.decimation = cfg.decimation

    def reset(self) -> np.ndarray:
        """Return the release actor's reset observation."""
        observation, _ = self.env.reset()
        return observation["actor"][0].cpu().numpy()

    def close(self) -> None:
        """Close the release reset session."""
        self.env.close()
