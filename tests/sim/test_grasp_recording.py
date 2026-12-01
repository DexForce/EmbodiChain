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

from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.subprocess_sim
def test_recorded_tiles_only_see_their_own_arena(tmp_path: Path) -> None:
    video = tmp_path / "arena.mp4"
    subprocess.run([sys.executable, __file__, str(video)], check=True, timeout=120)
    reader = cv2.VideoCapture(str(video))
    try:
        ok, first = reader.read()
        assert ok and first.shape == (256, 256, 3)
        # Check the decoded pixels. With a shared camera, both colored markers
        # would be visible since the arena origins differ by only 2 mm.
        red, green = first[:128, :128], first[:128, 128:]
        for tile, own, neighbor in ((red, 2, 1), (green, 1, 2)):  # OpenCV BGR
            rgb = tile.astype(np.int16)
            excess = rgb[..., own] - rgb[..., neighbor]
            assert np.count_nonzero(excess > 50) > 80
            assert np.count_nonzero(excess < -50) < 5
        assert first[132:].max() <= 5  # The second grid row has no arenas.

        reader.set(cv2.CAP_PROP_POS_FRAMES, reader.get(cv2.CAP_PROP_FRAME_COUNT) - 1)
        ok, last = reader.read()
        assert ok and last[4:124, 132:252].max() <= 5
        assert last[:128, :128, 2].max() > 100
    finally:
        reader.release()


def _record_markers(video: Path) -> None:
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.affordance.grasp._arena_video import (
        record_arena_video,
        recording_render_cfg,
    )
    from embodichain.lab.sim.cfg import VisualObjectCfg
    from embodichain.lab.sim.material import VisualMaterialCfg
    from embodichain.lab.sim.shapes import CubeCfg

    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=2,
            arena_space=0.002,
            enable_ground_plane=False,
            render_cfg=recording_render_cfg(),
        )
    )
    try:
        markers = []
        for name, color, x in (("red", [1, 0, 0], 0.075), ("green", [0, 1, 0], -0.075)):
            markers.append(
                sim.add_visual_object(
                    VisualObjectCfg(
                        uid=name,
                        init_pos=(x, 0.0, 0.09),
                        shape=CubeCfg(
                            size=(0.07, 0.07, 0.07),
                            visual_material=VisualMaterialCfg(
                                base_color=[*color, 1], emissive=color
                            ),
                        ),
                    )
                )
            )
        sim.prepare()
        # Each arena keeps its own color. Move the other copy outside the view.
        for marker, hidden in zip(markers, ([1], [0]), strict=True):
            pose = marker.get_local_pose(to_matrix=True, env_ids=hidden)
            pose[:, 2, 3] += 10
            marker.set_local_pose(pose, env_ids=hidden)
        with record_arena_video(sim, video) as recorder:
            for active_rows in (2, 1):
                recorder.active_rows = active_rows
                for _ in range(8):
                    sim.update(step=1, render_final_step=False)
                    recorder.step()
    finally:
        sim.destroy(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    _record_markers(Path(sys.argv[1]))
