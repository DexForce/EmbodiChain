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
        physics_cfg="default",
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
        # Currently, we use this workaround for visualization purposes.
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
        # You can also use `cube = self.sim.get_rigid_object("cube")` to access obj.
        # obs["cube_position"] = self.cube.get_local_pose()[:, :3]
        return obs


if __name__ == "__main__":
    import argparse
    import time

    from embodichain.cli.sim import (
        add_sim_args_to_parser,
        add_seed_arg_to_parser,
        resolve_seed,
    )
    from embodichain.lab.visualization import visualization_cfg_from_args

    parser = build_parser()
    args = _cli_args
    seed = resolve_seed(args.seed)
    print(f"[INFO]: Environment seed: {seed}", flush=True)

    env = gym.make(
        "RandomReach-v1",
        seed=seed,
        num_envs=args.num_envs,
        headless=args.headless,
        **_demo_device_kwargs(args),
        renderer=args.renderer,
        physics_cfg=args.physics,
        visualization=visualization_cfg_from_args(args),
    )

    with env.unwrapped.sim, env:
        for episode in range(10):
            print("Episode:", episode)
            env.reset()
            start_time = time.time()
            total_steps = 0

            for i in range(100):
                action = env.action_space.sample()
                action = torch.as_tensor(
                    action, dtype=torch.float32, device=env.get_wrapper_attr("device")
                )

                init_pose = env.unwrapped.robot_init_qpos
                init_pose = (
                    torch.as_tensor(
                        init_pose,
                        dtype=torch.float32,
                        device=env.get_wrapper_attr("device"),
                    )
                    .unsqueeze_(0)
                    .repeat(env.get_wrapper_attr("num_envs"), 1)
                )
                action = (
                    init_pose
                    + torch.rand_like(
                        action,
                        dtype=torch.float32,
                        device=env.get_wrapper_attr("device"),
                    )
                    * 0.2
                    - 0.1
                )

                obs, reward, done, truncated, info = env.step(action)
                total_steps += env.get_wrapper_attr("num_envs")

            end_time = time.time()
            elapsed_time = end_time - start_time
            if elapsed_time > 0:
                fps = total_steps / elapsed_time
                print(f"Total steps: {total_steps}")
                print(f"Elapsed time: {elapsed_time:.2f} seconds")
                print(f"FPS: {fps:.2f}")
            else:
                print("Elapsed time is too short to calculate FPS.")
