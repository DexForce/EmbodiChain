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

"""Run two PushCube arenas on CPU and inspect the first time limit."""

from __future__ import annotations

import gymnasium as gym
import torch

from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config


def main() -> None:
    """Stagger two episode clocks while keeping the physical scene unchanged."""
    path = resolve_config_path(
        "embodichain/extensions/tasks/configs/tasks/manipulation/"
        "push_cube/env.configured_rl.yaml"
    )
    deployment = load_config(path)
    deployment.update(num_envs=2, device="cpu", headless=True, renderer="no-render")
    deployment["max_episode_steps"] = 3
    cfg = config_to_cfg(deployment, source_path=path)

    with gym.make(deployment["id"], cfg=cfg) as env:
        obs, info = env.reset(seed=7)
        action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        obs, reward, terminated, truncated, info = env.step(action)
        print("Action and reward shapes", action.shape, reward.shape)
        print("Cube transforms", obs["object"]["cube_pos"].shape)
        print("Goal positions", obs["object"]["goal_pos"].shape)

        # Start a new episode only in row 1, then advance both rows twice.
        obs, info = env.reset(options={"reset_ids": [1]})
        for _ in range(2):
            obs, reward, terminated, truncated, info = env.step(action)
            outcome = info["task_outcome"]
            print(
                "Steps",
                outcome["steps"].tolist(),
                "accepted",
                outcome["accepted"].tolist(),
            )
            print("Terminated", terminated.tolist(), "truncated", truncated.tolist())
            if "terminal_env_ids" in info:
                print("Reset rows", info["terminal_env_ids"].tolist())
                terminal = info["terminal_observation"]
                print("Final cube transforms", terminal["object"]["cube_pos"].shape)
                print("Live cube transforms", obs["object"]["cube_pos"].shape)


if __name__ == "__main__":
    main()
