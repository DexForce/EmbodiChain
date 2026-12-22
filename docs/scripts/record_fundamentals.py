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

"""Record a Fundamentals experiment with the SDK's headless OfflineRT renderer.

From the checkout root, run python -m docs.scripts.record_fundamentals 1.
Use 1–6 for Fundamentals or cha for the advanced cloth and gel scene.
Use the matching simulation dependencies, a rendering GPU, ImageIO with
FFmpeg, Pillow and DejaVu Sans. The lessons themselves need no video tools.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    LightCfg,
    NewtonPhysicsCfg,
    RenderCfg,
    RigidObjectCfg,
    VisualObjectCfg,
)
from embodichain.lab.sim.material import VisualMaterialCfg
from embodichain.lab.sim.sensors import CameraCfg
from embodichain.lab.sim.shapes import CubeCfg
from scripts.tutorials.advanced import multiphysics as multi
from scripts.tutorials.basics import (
    cloth_contact,
    joints,
    objects,
    parallel,
    scene,
    states,
)
from docs.scripts._lesson_video import encode


def _colored(cfg: RigidObjectCfg) -> RigidObjectCfg:
    """Style a copy so recording never changes the headless lesson."""
    colors = {
        "table": [0.08, 0.18, 0.26, 1.0],
        "cube": [0.95, 0.22, 0.03, 1.0],
        "smooth": [0.02, 0.62, 0.54, 1.0],
        "rough": [0.97, 0.23, 0.04, 1.0],
        "ball": [0.97, 0.66, 0.04, 1.0],
    }
    cfg = deepcopy(cfg)
    cfg.shape.visual_material = VisualMaterialCfg(base_color=colors[cfg.uid])
    return cfg


def record(idx: int | str, folder: Path, output: Path) -> None:
    """Capture one native exposure per physics step, then encode at 30 fps."""
    cfgs = {
        1: ((0.85, -0.60, 0.76), (0.50, 0.10, 0.51), 1550, 100),
        2: ((0.15, -0.45, 1.44), (0.15, 0.00, 0.425), 1360, 50),
        3: ((0.62, -0.28, 0.68), (0.52, 0.10, 0.574), 1640, 10),
        4: ((0.85, -0.69, 0.84), (0.50, 0.10, 0.61), 1000, 60),
        5: ((0.0, -1.4, 0.28), (0.0, 0.0, 0.28), 1480, 200),
        6: ((0.32, -1.40, 0.84), (0.0, 0.0, 0.395), 1800, 100),
        "cha": ((0.55, -1.14, 0.65), (0.0, 0.0, 0.155), 1470, 180),
    }
    eye, focus, f, steps = cfgs[idx]
    count = 4 if idx == 4 else 1
    width, height = 1280 // count, 560
    values = []
    root = folder / str(idx)
    root.mkdir(exist_ok=True)
    sim_cfg = SimulationManagerCfg(
        headless=True,
        startup_summary="off",
        enable_ground_plane=False,
        num_envs=count,
        arena_space=2.0,
        physics_cfg=(
            multi.physics_config()
            if idx == "cha"
            else NewtonPhysicsCfg(device="cuda:0", physics_dt=0.01)
        ),
        render_cfg=RenderCfg(renderer="rt"),
    )
    with SimulationManager(sim_cfg) as sim:
        if idx == 6:
            ball = sim.add_rigid_object(cfg=cloth_contact.BALL)
            sheet = sim.add_deformable_object(cfg=cloth_contact.sheet_config())
            # The rails mark the two fixed edges and have no collision geometry.
            for side, x in (("left", -0.30), ("right", 0.30)):
                sim.add_visual_object(
                    VisualObjectCfg(
                        uid=side,
                        init_pos=(x, 0.0, cloth_contact.HEIGHT),
                        shape=CubeCfg(
                            size=(0.027, 0.40, 0.027),
                            visual_material=VisualMaterialCfg(
                                base_color=[0.08, 0.18, 0.26, 1.0]
                            ),
                        ),
                    )
                )
        elif idx == "cha":
            cloth, gel = multi.build_scene(sim, 12000.0)
        elif idx == 5:
            model = root / "lever.urdf"
            model.write_text(joints.URDF, encoding="utf-8")
            hinge = sim.add_articulation(cfg=joints.HINGE_CFG.replace(fpath=str(model)))
            robot = sim.add_robot(cfg=joints.ROBOT_CFG.replace(fpath=str(model)))
        elif idx == 2:
            sim.add_rigid_object(_colored(objects.TABLE_CFG))
            bodies = [sim.add_rigid_object(_colored(cfg)) for cfg in objects.BODY_CFGS]
        else:
            lesson = {1: scene, 3: states, 4: parallel}[idx]
            sim.add_rigid_object(_colored(lesson.TABLE_CFG))
            cube = sim.add_rigid_object(_colored(lesson.CUBE_CFG))
        for name, direction, intensity in [
            ("key", (-0.45, 0.32, -1), 3.0),
            ("fill", (0.6, -0.5, -1), 1.3),
        ]:
            sim.add_light(
                LightCfg(
                    uid=name,
                    light_type="direction",
                    direction=direction,
                    intensity=intensity,
                )
            )
        cam = sim.add_sensor(
            CameraCfg(
                uid="preview",
                width=width,
                height=height,
                near=0.01,
                far=12.0,
                intrinsics=(f, f, width / 2, height / 2),
                enable_color=True,
                enable_depth=False,
                extrinsics=CameraCfg.ExtrinsicsCfg(
                    eye=eye, target=focus, up=(0.0, 0.0, 1.0)
                ),
            )
        )
        sim.prepare()
        if idx == 5:
            robot.set_qpos(
                qpos=torch.tensor([[joints.TARGET]], device=sim.device), target=True
            )
        if idx == 4:
            poses = cube.get_local_pose().clone()
            poses[:, 2] = torch.tensor(parallel.START_HEIGHTS, device=sim.device)
            cube.set_local_pose(poses)
        if idx == 3:
            cube.set_velocity(
                lin_vel=torch.tensor(
                    [[states.LAUNCH_SPEED, 0.0, 0.0]], device=sim.device
                )
            )
        if idx == 2:
            for body in bodies:
                body.set_velocity(
                    lin_vel=torch.tensor(
                        [[objects.LAUNCH_SPEED, 0.0, 0.0]], device=sim.device
                    )
                )

        def sample(i: int) -> None:
            sim.render_camera_group([cam.group_id])
            cam.update(fetch_only=True)
            frame = cam.get_data()["color"][..., :3].cpu().numpy()
            if idx == 6:
                state = [
                    ball.get_local_pose()[0, 2].item(),
                    (
                        cloth_contact.HEIGHT - sheet.data.nodal_pos_w[0, :, 2].min()
                    ).item(),
                ]
            elif idx == "cha":
                state = [
                    multi.vertical_span(m.data.nodal_pos_w).item() for m in (cloth, gel)
                ]
            elif idx == 5:
                state = [
                    hinge.get_qpos().item(),
                    robot.get_qpos().item(),
                    joints.TARGET,
                ]
            elif idx == 2:
                state = [b.get_local_pose()[0, 0].item() for b in bodies]
            elif idx == 3:
                state = (
                    cube.get_local_pose()[0, :3].tolist()
                    + cube.body_state[0, 7:10].tolist()
                )
            else:
                state = cube.get_local_pose()[:, 2].tolist()
            Image.fromarray(np.hstack(frame)).save(
                root / f"{i:03}.png", compress_level=1
            )
            values.append([sim.physics_step_index, *state])

        for _ in range(6):
            sim.render_camera_group([cam.group_id])
        sample(0)
        for i in range(1, steps + 1):
            sim.update(step=1, render_final_step=False)
            sample(i)
        if idx in (3, 4, "cha"):
            sim.reset_objects_state(env_ids=[1, 3] if idx == 4 else [0])
            for _ in range(4):
                sim.render_camera_group([cam.group_id])
            sample(steps + 1)
    encode(output, idx, root, np.asarray(values))


def main() -> None:
    """Record one lesson per process to keep renderer ownership explicit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lesson", choices=["1", "2", "3", "4", "5", "6", "cha"])
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory for the MP4 recording and its poster.",
    )
    args = parser.parse_args()
    advanced = args.lesson == "cha"
    output = args.output or Path("docs/source/_static/tutorials") / (
        "advanced" if advanced else "fundamentals"
    )
    with TemporaryDirectory() as folder:
        record("cha" if advanced else int(args.lesson), Path(folder), output)


if __name__ == "__main__":
    main()
