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

"""Capture geometry poses for filming measured replay states in EmbodiChain."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from embodichain.extensions.playground.presentations.motion_lab._geometry import (
    SceneGeometry,
)
from embodichain.extensions.playground.scenarios.microduck._catalog import sha256_file
from embodichain.extensions.playground.scenarios.microduck._replay import (
    CONTROL_HZ,
    FPS,
)


class SceneTrace(SceneGeometry):
    """Observe the replay's read-only geometry projection at video cadence."""

    def __init__(self, host) -> None:
        super().__init__(host.model, host.data)
        self.frames: list[np.ndarray] = []
        self.roots: list[np.ndarray] = []
        self.times: list[float] = []
        self.last_control = -1

    def observe(self, frame) -> dict:
        """Record one source-order geometry transform per output frame."""
        control = frame.control_step
        if control > self.last_control and control % (CONTROL_HZ // FPS) == 0:
            self.frames.append(self.poses())
            self.roots.append(self.data.xpos[self.root].copy())
            self.times.append(frame.policy_time)
            self.last_control = control
        return {}

    def write(self, path: Path, policy: str) -> None:
        """Write metadata and numeric arrays without pickle or renderer state."""
        path.parent.mkdir(parents=True, exist_ok=True)
        geometry = path.with_suffix(".geometry.npz")
        np.savez_compressed(geometry, **self.meshes)
        np.savez_compressed(
            path,
            metadata=json.dumps(
                {
                    "version": 2,
                    "policy": policy,
                    "fps": FPS,
                    "parts": self.parts,
                    "geometry_sha256": sha256_file(geometry),
                }
            ),
            poses=np.stack(self.frames),
            root=np.asarray(self.roots, dtype=np.float32),
            time=np.asarray(self.times),
        )
