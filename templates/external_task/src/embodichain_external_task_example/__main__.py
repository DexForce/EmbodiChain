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

"""Run a short headless rollout of the installed slider task."""

from __future__ import annotations

import os

__all__: list[str] = []


def main() -> None:
    """Reset the registered environment and check that the slider moves."""
    os.environ.setdefault("EMBODICHAIN_SIM_EXIT_PROCESS", "0")

    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import build_env, discover_task_packages
    from embodichain.lab.sim import SimulationManager
    from embodichain.utils.utility import load_config

    discover_task_packages()
    from .tasks.configs import SLIDER_CONFIG

    config = load_config(SLIDER_CONFIG)
    cfg = config_to_cfg(config, source_path=SLIDER_CONFIG)
    env = build_env(config["id"], cfg)
    try:
        env.reset(seed=0)
        start = env.robot.get_qpos().clone()
        target = start.new_full(start.shape, 0.1)
        for _ in range(8):
            env.step(target)
        end = env.robot.get_qpos()
        if not bool((end > start).all()):
            raise RuntimeError("The slider did not move toward the target.")
        print(f"Slider moved from {start.item():.3f} m to {end.item():.3f} m.")
    finally:
        env.close()
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
