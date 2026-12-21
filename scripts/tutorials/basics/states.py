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

"""Launch the cube, read its measured state and restore its starting pose."""

from __future__ import annotations

import torch

from embodichain.lab.sim.objects import RigidObject
from scripts.tutorials.basics.scene import add_tabletop, make_sim


def launch(cube: RigidObject) -> None:
    """Change horizontal speed without changing the starting pose."""
    cube.set_velocity(lin_vel=torch.tensor([[0.4, 0.0, 0.0]]))


def main() -> None:
    """Compare horizontal travel before contact with speed times duration."""
    with make_sim() as sim:
        cube = add_tabletop(sim)
        sim.prepare()
        start = cube.get_local_pose().clone()
        launch(cube)
        sim.update(step=10)
        dx = cube.get_local_pose()[0, 0] - start[0, 0]
        print(f"After {sim.simulation_time:.2f} s: dx = {dx.item():.3f} m")
        print("Linear velocity (m/s)", cube.body_state[0, 7:10])

        sim.reset_objects_state()
        print("Reset position (m)", cube.get_local_pose()[0, :3])
        print("Reset velocity (m/s)", cube.body_state[0, 7:10])
        print("Physics step", sim.physics_step_index)


if __name__ == "__main__":
    main()
