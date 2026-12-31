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
import time
from embodichain.cli.sim import _demo_device_kwargs, add_sim_args_to_parser


def build_parser() -> argparse.ArgumentParser:
    """Build CLI options without initializing simulation resources."""
    parser = argparse.ArgumentParser(description="Run the batch robot simulation.")
    add_sim_args_to_parser(parser)
    parser.set_defaults(physics="newton")
    parser.add_argument(
        "--sensor_type",
        type=str,
        default="camera",
        choices=["stereo", "camera"],
        help="Type of camera sensor to use.",
    )

    return parser


if __name__ == "__main__":
    # Parse before importing optional simulation/planning dependencies.
    _cli_args = build_parser().parse_args()


import numpy as np
import matplotlib.pyplot as plt

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    RenderCfg,
    physics_cfg_for_backend,
    RigidObjectCfg,
    LightCfg,
)
from embodichain.lab.visualization import visualization_cfg_from_args
from embodichain.lab.sim.shapes import MeshCfg
from embodichain.lab.sim.objects import RigidObject, Light
from embodichain.lab.sim.sensors import (
    Camera,
    StereoCamera,
    CameraCfg,
    StereoCameraCfg,
)
from embodichain.data import get_data_path


def main(args):
    config = SimulationManagerCfg(
        headless=True,
        **_demo_device_kwargs(args),
        num_envs=args.num_envs,
        arena_space=2,
        render_cfg=RenderCfg(renderer=args.renderer),
        physics_cfg=physics_cfg_for_backend(args.physics),
        visualization=visualization_cfg_from_args(args),
    )
    with SimulationManager(config) as sim:
        _simulate(sim, args)


def _simulate(sim: SimulationManager, args: argparse.Namespace) -> None:

    rigid_obj: RigidObject = sim.add_rigid_object(
        cfg=RigidObjectCfg(
            uid="obj",
            shape=MeshCfg(fpath=get_data_path("Chair/chair.glb")),
            init_pos=(0, 0, 0.2),
        )
    )

    sim.prepare()

    if not args.headless or getattr(args, "web", False):
        sim.open_viewer()

    import torch

    torch.set_printoptions(precision=4, sci_mode=False)

    eye = (0.0, 0, 2.0)
    target = (0.0, 0.0, 0.0)
    if args.sensor_type == "stereo":
        camera: StereoCamera = sim.add_sensor(
            sensor_cfg=StereoCameraCfg(
                width=640,
                height=480,
                extrinsics=CameraCfg.ExtrinsicsCfg(eye=eye, target=target),
            )
        )
    else:
        camera: Camera = sim.add_sensor(
            sensor_cfg=CameraCfg(
                width=640,
                height=480,
                extrinsics=CameraCfg.ExtrinsicsCfg(eye=eye, target=target),
            )
        )

    # TODO: To be removed
    sim.reset_objects_state()

    t0 = time.time()
    camera.update()
    print(f"Camera update time: {time.time() - t0:.4f} seconds")

    data_frame = camera.get_data()

    t0 = time.time()
    rgba = data_frame["color"].cpu().numpy()
    if args.sensor_type == "stereo":
        rgba_right = data_frame["color_right"].cpu().numpy()

    # plot rgba into a grid of images
    grid_x = np.ceil(np.sqrt(args.num_envs)).astype(int)
    grid_y = np.ceil(args.num_envs / grid_x).astype(int)
    fig, axs = plt.subplots(grid_x, grid_y, figsize=(12, 6), squeeze=False)
    axs = axs.flatten()
    for i in range(args.num_envs):

        if args.sensor_type == "stereo":
            image = np.concatenate((rgba[i], rgba_right[i]), axis=1)
        else:
            image = rgba[i]
        axs[i].imshow(image)
        axs[i].axis("off")
        axs[i].set_title(f"Env {i}")

    try:
        if getattr(args, "web", False):
            plt.close(fig)
            # Sensors keep their last task-rendered frames; observer navigation
            # and browser commands remain responsive without physics stepping.
            while sim.is_viewer_open:
                sim.poll_viewer()
                time.sleep(0.02)
        elif args.headless:
            plt.savefig("camera_data.png")
        else:
            plt.show()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    import argparse

    parser = build_parser()
    args = _cli_args
    main(args)
