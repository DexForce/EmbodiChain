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

"""Measured drawer travel of the open drawer task."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

_TASK = (
    Path(__file__).resolve().parents[4]
    / "extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/open_drawer"
)


def _run_open_drawer_episode(source: Path) -> None:
    """Open the Default drawer once and measure how far its rail moved."""
    from embodichain.lab.gym.envs.demo import execute_demo_episode
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.lab.gym.utils.registration import REGISTERED_ENVS, make
    from embodichain.utils.utility import load_config

    payload = load_config(source)
    payload.update(
        headless=True, device="cpu", renderer="no-render", enable_sensor=False, seed=0
    )
    cfg = config_to_cfg(payload, source_path=source)
    cfg.dataset = None
    cfg.filter_dataset_saving = True
    preset = REGISTERED_ENVS[
        payload["id"]
    ].task_program_registration.robot_profile_binding.presets[0]
    slide = preset.skill_option_templates["simulation.articulation_link_slide"]

    env = make(payload["id"], cfg=cfg)
    try:
        env.reset(seed=0, options={"save_data": False})
        drawer = env.sim.get_articulation("drawer")
        rail = drawer.joint_names.index("cabinet_to_drawer")
        start = float(drawer.get_qpos(target=False)[0, rail])
        assert start == pytest.approx(0.0, abs=0.005)
        result = execute_demo_episode(env)
        assert result.completed and result.all_success, result.to_metadata()
        # The program has no opening validator, so a stalled rail still
        # completes the skill. Require the configured pull within the skill's
        # 20 mm goal tolerance.
        opened = float(drawer.get_qpos(target=False)[0, rail])
        assert opened - start == pytest.approx(slide.translation_distance, abs=0.02)
    finally:
        env.close()


@pytest.mark.requires_sim
@pytest.mark.subprocess_sim
@pytest.mark.gpu
@pytest.mark.parametrize("robot", ["ur5", "franka"])
def test_open_drawer_pulls_the_rail_open(robot: str) -> None:
    """Reject a completed episode whose drawer did not travel the pull."""
    from task_program_support import prepare_grasp_cache

    deployment = _TASK / f"task.{robot}.yaml"
    prepare_grasp_cache(deployment)
    path = Path(__file__).resolve()
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; from pathlib import Path; "
            "runpy.run_path(sys.argv[1])['_run_open_drawer_episode'](Path(sys.argv[2]))",
            str(path),
            str(deployment),
        ],
        cwd=path.parents[4],
        text=True,
        capture_output=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
