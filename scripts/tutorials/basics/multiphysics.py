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

"""Measure a cloth drape and the compression of a falling gel cube."""

from __future__ import annotations

import argparse
import math

import torch

from embodichain.lab.sim import SimulationManager
from embodichain.lab.visualization import VisualizationCfg
from examples.sim.dexunicha._scene import simulation
from examples.sim.dexunicha.cloth_and_gel import add_cloth_and_gel


def vertical_span(nodes: torch.Tensor) -> torch.Tensor:
    """Return the distance between the highest and lowest nodes per arena."""
    z = nodes[..., 2]
    return z.amax(dim=1) - z.amin(dim=1)


def measure(sim: SimulationManager, youngs: float) -> None:
    """Compare rigid pose, cloth drape and gel compression in one scene."""
    cloth, gel = add_cloth_and_gel(sim, youngs=youngs)
    sim.prepare()
    beam = sim.get_rigid_object("beam")
    start = gel.data.nodal_pos_w.clone()
    minimum = vertical_span(start)
    for _ in range(180):
        sim.update(step=1)
        minimum = torch.minimum(minimum, vertical_span(gel.data.nodal_pos_w))

    print(f"Beam centre height: {beam.get_local_pose()[0, 2].item():.3f} m")
    print(
        f"Cloth vertical span: {1000 * vertical_span(cloth.data.nodal_pos_w).item():.1f} mm"
    )
    print(f"Minimum gel height: {1000 * minimum.item():.1f} mm")
    sim.reset_objects_state(env_ids=[0])
    torch.testing.assert_close(gel.data.nodal_pos_w, start, atol=1e-6, rtol=0)
    print("Gel nodes restored at step", sim.physics_step_index)


def main() -> None:
    """Change the gel stiffness without rebuilding the mesh by hand."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--youngs", type=float, default=12000.0, help="Young's modulus (Pa)"
    )
    args = parser.parse_args()
    if not math.isfinite(args.youngs) or args.youngs <= 0:
        parser.error("--youngs must be a finite positive value in pascals.")
    if not torch.cuda.is_available():
        parser.error("This exercise needs a CUDA GPU. See the recording in lesson 05.")
    sim = simulation(
        headless=True, visualization=VisualizationCfg(), graph=True, video=None
    )
    try:
        measure(sim, args.youngs)
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
