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

"""Run two independent six-axis arms with synthetic joint calibration errors.

Run with: python -m scripts.tutorials.gym.calibrated_arms --device cpu
"""

from __future__ import annotations

import argparse
import json

import torch

from embodichain.data import get_data_path
from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv
from embodichain.lab.gym.envs.types import ControllerAction
from embodichain.lab.gym.envs.wrapper.replay import ReplayWrapper
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.sim import SimulationManager


def build_demo(device: str, distribution: str, *, record: bool = False) -> EmbodiedEnv:
    """Create a two-root workcell. All nominal offsets and variances are illustrative."""
    robots = []
    arms = []
    for uid, y in (("left", 0.36), ("right", -0.36)):
        robots.append(
            dict(
                uid=uid,
                fpath=get_data_path("CobotMagicArm/CobotMagicWithGripperV100.urdf"),
                init_pos=[0.0, y, 0.8],
                init_qpos=[-0.3, 1.0, -1.2, 0.0, 0.6, 0.0, 0.05, 0.05],
                control_parts={"arm": [f"joint{i}" for i in range(1, 7)]},
            )
        )
        base = torch.eye(4, dtype=torch.float64)
        base[:3, 3] = torch.tensor([0.0, y, 0.8], dtype=torch.float64)
        arms.append(
            dict(
                arm_id=uid,
                robot_uid=uid,
                part="arm",
                base_link="arm_base",
                base=base.tolist(),
                joint_names=["joint2", "joint3", "joint4", "joint5"],
            )
        )
    # No wrist cameras here. Each arm contributes six base and four zero coordinates.
    cov = 1e-6 * torch.eye(20, dtype=torch.float64)
    cov[3, 13] = cov[13, 3] = 0.7e-6
    profile = dict(
        schema="embodichain.calibration/1",
        units=["m", "rad"],
        source="synthetic",
        arms=arms,
        posterior=dict(kind="gaussian", shift=[0.0] * 20, cov_theta=cov.tolist()),
    )
    event = dict(
        func="ApplyCalibratedRandomization",
        mode="reset",
        params=dict(
            entity_cfgs=[{"uid": r["uid"]} for r in robots],
            profile=profile,
            distribution=distribution,
        ),
    )
    cfg = config_to_cfg(
        dict(
            id="CalibratedArms-v0",
            physics="default",
            headless=True,
            enable_ground_plane=False,
            render_cfg={"renderer": "no-render"},
            num_envs=2,
            device=device,
            enable_sensor=False,
            robot={"robots": robots},
            env={"events": {"calibration": event}},
            max_episode_steps=100,
        ),
        _register_env=False,
    )
    cfg.record_trajectory = record
    cfg.trajectory_auto_save = False
    return EmbodiedEnv(cfg)


def main() -> None:
    """Execute encoder targets, reset a subset, then replay the first sample."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--distribution",
        choices=["off", "nominal", "joint_gaussian"],
        default="joint_gaussian",
    )
    parser.add_argument(
        "--trajectory", help="Save one row to a .pt file and replay it on both rows."
    )
    args = parser.parse_args()
    env = build_demo(args.device, args.distribution, record=bool(args.trajectory))
    try:
        obs, _ = env.reset(seed=42)
        episode = env.get_demo_episode_metadata(1)["calibration"]
        command = obs["robot", "qpos"].clone()
        command[:, 1] += 0.01
        env.step(command)
        if args.trajectory:
            # Physical plans are converted once, before dispatch. The file
            # stores encoder actions alongside native state for each instance.
            plan = {
                uid: r.get_qpos()[:, None].repeat(1, 2, 1)
                for uid, r in env.robots.items()
            }
            for targets in plan.values():
                targets[:, 1, 2] += 0.01
            for action in ControllerAction.from_calibrated_trajectory(
                env.calibration, plan, layout="robot"
            ):
                env.step(action)
            env.save_trajectory(args.trajectory, env_ids=[1])
        env.reset(options={"reset_ids": [1]})
        env.reset(options={"reset_ids": [1], "calibration_replay": {1: episode}})
        if args.trajectory:
            replay = ReplayWrapper(env, args.trajectory)
            replay.reset()
            for _ in range(replay.control_max_step + 1):
                replay.step(None)
        print(json.dumps(episode, indent=2))
    finally:
        env.close()
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
