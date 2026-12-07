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

"""Check the separation of measured poses from source geometry."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def test_pose_archive_keeps_geometry_in_local_sidecar(tmp_path: Path) -> None:
    mujoco = pytest.importorskip("mujoco")
    from examples.learning.microduck_policies._catalog import sha256_file
    from examples.learning.microduck_policies._scene_trace import SceneTrace

    model = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <asset>
            <mesh name="tetra" vertex="0 0 0 1 0 0 0 1 0 0 0 1"
                  face="0 2 1 0 1 3 0 3 2 1 2 3"/>
          </asset>
          <worldbody>
            <body name="trunk_base">
              <geom name="display" type="mesh" mesh="tetra" group="2"/>
            </body>
          </worldbody>
        </mujoco>
        """)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    trace = SceneTrace(SimpleNamespace(model=model, data=data))
    trace.observe(SimpleNamespace(control_step=0, policy_time=0.0))
    path = tmp_path / "motion.npz"
    trace.write(path, "test")
    geometry = path.with_suffix(".geometry.npz")

    with np.load(path, allow_pickle=False) as poses:
        assert set(poses.files) == {"metadata", "poses", "root", "time"}
        assert json.loads(str(poses["metadata"]))["geometry_sha256"] == sha256_file(
            geometry
        )
    with np.load(geometry, allow_pickle=False) as sidecar:
        assert sidecar["mesh_0_vertices"].shape == (4, 3)
