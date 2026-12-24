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

import argparse
from embodichain.cli.sim import (
    _demo_device_kwargs,
    add_sim_args_to_parser,
    add_seed_arg_to_parser,
    resolve_seed,
)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI options without initializing simulation resources."""
    parser = argparse.ArgumentParser(
        description="Demo for running a random reach environment."
    )
    add_sim_args_to_parser(parser)
    parser.set_defaults(physics="newton")
    add_seed_arg_to_parser(parser, scope="task environment")
    return parser


if __name__ == "__main__":
    # Parse before importing optional simulation/planning dependencies.
    _cli_args = build_parser().parse_args()


import torch
import numpy as np
import gymnasium as gym

from embodichain.lab.gym.envs import BaseEnv, EnvCfg
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.visualization import VisualizationCfg
from embodichain.lab.sim.types import EnvAction, EnvObs
from embodichain.lab.sim.shapes import CubeCfg
from embodichain.lab.sim.objects import RigidObject, Robot
from embodichain.lab.sim.cfg import (
    RenderCfg,
    physics_cfg_for_backend,
    RobotCfg,
    RigidObjectCfg,
    CollisionPropertiesCfg,
    RigidBodyPhysicsCfg,
)
from embodichain.lab.gym.utils.registration import register_env


@register_env("RandomReach-v1", override=True)
class RandomReachEnv(BaseEnv):

    robot_init_qpos = np.array(
        [1.57079, -1.57079, 1.57079, -1.57079, -1.57079, -3.14159]
    )

    def __init__(
        self,
        num_envs=1,
        headless=False,
        device: str | torch.device | None = None,
        renderer="hybrid",
        physics_cfg="newton",
        seed: int | None = None,
        visualization: VisualizationCfg | None = None,
        gpu_id: int = 0,
        **kwargs,
    ) -> None:
        env_cfg = EnvCfg(
            seed=seed,
            sim_cfg=SimulationManagerCfg(
                headless=headless,
                arena_space=2.0,
                device=device,
                gpu_id=gpu_id,
                render_cfg=RenderCfg(renderer=renderer),
                physics_cfg=physics_cfg_for_backend(physics_cfg),
                visualization=visualization or VisualizationCfg(),
            ),
            num_envs=num_envs,
        )

        super().__init__(
            cfg=env_cfg,
            **kwargs,
        )

    def _declare_robot(self, **kwargs) -> Robot:
        from embodichain.data import get_data_path

        file_path = get_data_path("UniversalRobots/UR10/UR10.urdf")

        return self.sim.add_robot(
            cfg=RobotCfg(
                uid="ur10",
                fpath=file_path,
                init_pos=(0, 0, 1),
                init_qpos=self.robot_init_qpos,
            )
        )

    def _setup_robot(self, **kwargs) -> Robot:
        robot = self.robot
        if robot is None:
            raise RuntimeError("UR10 was not declared before simulation prepare.")

        qpos_limits = robot.body_data.qpos_limits[0].cpu().numpy()
        self.single_action_space = gym.spaces.Box(
            low=qpos_limits[:, 0], high=qpos_limits[:, 1], dtype=np.float32
        )

        return robot

    def _prepare_scene(self, **kwargs) -> None:
        size = 0.03
        # Create a kinematic cube object without collision.
        self.cube: RigidObject = self.sim.add_rigid_object(
            cfg=RigidObjectCfg(
                uid="cube",
                shape=CubeCfg(size=[size, size, size]),
                attrs=RigidBodyPhysicsCfg(
                    collision_props=CollisionPropertiesCfg(
                        collision_enabled=False,
                    ),
                ),
                init_pos=(0.0, 0.0, 0.5),
                body_type="kinematic",
            ),
        )

    def _update_sim_state(self, **kwargs) -> None:
        pose = torch.eye(4, device=self.device)
        pose = pose.unsqueeze_(0).repeat(self.num_envs, 1, 1)
        pose[:, :3, 3] += torch.rand(self.num_envs, 3, device=self.device) * 0.5 - 0.25
        self.cube.set_local_pose(pose=pose)

    def _step_action(self, action: EnvAction) -> EnvAction:
        self.robot.set_qpos(qpos=action)
        return action

    def _extend_obs(self, obs: EnvObs, **kwargs) -> EnvObs:
        obs["cube_position"] = self.cube.get_local_pose()[:, :3]
        return obs


if __name__ == "__main__":
    import time

    from embodichain.lab.visualization import visualization_cfg_from_args

    args = _cli_args
    seed = resolve_seed(args.seed)
    print(f"[INFO]: Environment seed: {seed}", flush=True)

    with gym.make(
        "RandomReach-v1",
        seed=seed,
        num_envs=args.num_envs,
        headless=args.headless,
        **_demo_device_kwargs(args),
        renderer=args.renderer,
        physics_cfg=args.physics,
        visualization=visualization_cfg_from_args(args),
    ) as env:
        home = torch.as_tensor(
            env.unwrapped.robot_init_qpos,
            dtype=torch.float32,
            device=env.unwrapped.device,
        ).expand(args.num_envs, -1)
        for episode in range(10):
            obs, info = env.reset()
            start = time.perf_counter()
            for step in range(100):
                # Sample each joint within 0.1 rad of its initial angle.
                action = home + 0.2 * torch.rand_like(home) - 0.1
                obs, reward, terminated, truncated, info = env.step(action)
                if step == 0:
                    print("Cube positions (m)", obs["cube_position"])

            elapsed = time.perf_counter() - start
            steps = 100 * args.num_envs
            print(f"Episode {episode}: {steps} steps, {steps / elapsed:.2f} FPS")
