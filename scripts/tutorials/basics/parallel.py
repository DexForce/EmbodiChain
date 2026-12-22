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

"""Measure four drops in parallel, then reset only two arenas."""

from __future__ import annotations

import torch

from embodichain.lab.sim.objects import RigidObject
from scripts.tutorials.basics.scene import (
    DROP_SOLREF,
    SIDE,
    TABLE_Z,
    add_tabletop,
    make_sim,
)


def set_heights(cube: RigidObject) -> None:
    """Assign one release height to each row of the batched pose."""
    poses = cube.get_local_pose().clone()
    poses[:, 2] = torch.tensor([0.50, 0.60, 0.70, 0.80])
    cube.set_local_pose(poses)


def main() -> None:
    """Identify each first crossing of a one-millimetre height threshold."""
    with make_sim(count=4) as sim:
        cube = add_tabletop(sim, solref=DROP_SOLREF)
        sim.prepare()
        set_heights(cube)
        print("Starting heights (m)", cube.get_local_pose()[:, 2])

        threshold = TABLE_Z + SIDE / 2 + 0.001
        arrival = torch.full((sim.num_envs,), -1)
        for step in range(1, 61):
            sim.update(step=1)
            near_table = cube.get_local_pose()[:, 2] <= threshold
            arrival[near_table & (arrival == -1)] = step
        print("First step near the table", arrival.tolist())
        print("Settled heights (m)", cube.get_local_pose()[:, 2])

        reset_rows = [1, 3]
        sim.reset_objects_state(env_ids=reset_rows)
        print(f"After resetting rows {reset_rows} (m)", cube.get_local_pose()[:, 2])


if __name__ == "__main__":
    main()
