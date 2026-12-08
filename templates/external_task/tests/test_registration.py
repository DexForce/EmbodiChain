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

"""Verify discovery and resources using the installed external task package."""

from __future__ import annotations

from pathlib import Path

from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import discover_task_packages, get_env_spec
from embodichain.utils.utility import load_config


def test_installed_task_registration() -> None:
    """Discover the task and decode its deployment without starting a simulator."""
    assert "external_slider" in discover_task_packages()

    from embodichain_external_task_example.tasks.configs import SLIDER_CONFIG

    config = load_config(SLIDER_CONFIG)
    assert config["id"] == "ExternalSlider-v0"
    spec = get_env_spec(config["id"])
    assert spec.cls.__module__ == (
        "embodichain_external_task_example.tasks.classic_control.slider"
    )
    cfg = config_to_cfg(config, source_path=SLIDER_CONFIG)
    robot_asset = SLIDER_CONFIG.with_name("slider.urdf")
    assert Path(cfg.robot.fpath) == robot_asset
    assert robot_asset.is_file()
