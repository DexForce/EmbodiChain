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
from __future__ import annotations

from typing import TYPE_CHECKING

from embodichain.extensions.robots.franka.cfg import FrankaCfg
from embodichain.utils import configclass

if TYPE_CHECKING:
    from embodichain.lab.sim.cfg import RobotCfg

__all__ = ["FrankaPandaCfg", "create_franka_native_hand_cfg"]


@configclass
class FrankaPandaCfg(FrankaCfg):
    """Legacy selector for the historical FR3 model, now a bare arm.

    ``robot_type="panda"`` keeps selecting the historical FR3 asset family.
    Mount a hand explicitly through an embodiment or ordinary RobotCfg overrides.
    """

    robot_type: str = "panda"

    def _build_defaults(self, init_dict: dict | None = None) -> None:
        values = dict(init_dict or {})
        self.robot_type = values.pop("robot_type", self.robot_type)
        if self.robot_type != "panda":
            raise ValueError(
                f"Unknown Franka robot_type: {self.robot_type!r}; expected panda"
            )
        if values.get("arm_model", "fr3") != "fr3":
            raise ValueError(
                "FrankaPanda keeps the historical FR3 model; use FrankaCfg for Panda"
            )
        values["arm_model"] = "fr3"
        super()._build_defaults(values)
        self.uid = "FrankaPanda"


if __name__ == "__main__":
    import argparse

    import numpy as np

    np.set_printoptions(precision=5, suppress=True)

    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import RenderCfg, physics_cfg_for_backend

    parser = argparse.ArgumentParser(description="Launch the Franka Panda robot")
    parser.add_argument(
        "--physics",
        choices=("default", "newton"),
        default="default",
        help="Physics backend to launch (default: default).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Runtime device override; otherwise the selected backend default is used.",
    )
    args = parser.parse_args()

    config = SimulationManagerCfg(
        headless=True,
        device=args.device,
        num_envs=1,
        physics_cfg=physics_cfg_for_backend(args.physics),
        render_cfg=RenderCfg(renderer="hybrid"),
    )
    with SimulationManager(config) as sim:
        cfg = FrankaPandaCfg.from_dict({"robot_type": "panda"})
        robot = sim.add_robot(cfg=cfg)
        sim.prepare()
        sim.open_window()

        from IPython import embed

        embed()  # noqa: F401


def create_franka_native_hand_cfg(
    overrides: dict[str, object] | None = None,
) -> RobotCfg:
    """Resolve the official explicit FR3/hand assembly without creating a Gym."""
    from pathlib import Path

    from embodichain.extensions.tasks.configs import get_config_path
    from embodichain.lab.gym.utils.composition import resolve_gym_components
    from embodichain.lab.sim.utility.cfg_utils import merge_robot_cfg
    from embodichain.robot_registry import resolve_robot_cfg

    path = get_config_path("components/embodiments/franka_panda.yaml")
    physical = resolve_gym_components(
        {"embodiment": {"component": str(path)}}, base_dir=Path(path).parent
    )
    values = dict(physical.config["robot"])
    cfg = resolve_robot_cfg(values.pop("class_type"), values)
    return merge_robot_cfg(cfg, dict(overrides or {}))
