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


"""Six-axis grasp allocation and measured internal wrench feedback."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from embodichain.compute.geometry._grasp_wrench import _PatchGrasp, _demand
from embodichain.lab.sim.sensors.contact._pad_resultants import _pad_resultants

if TYPE_CHECKING:
    from tensordict import TensorDict
    from embodichain.lab.sim.atomic_skills.primitives._team_transport import (
        _LoadSharing,
    )
    from embodichain.lab.sim.objects.rigid_object import RigidObject

__all__: list[str] = []


class _WrenchControl:
    """Use the physical mass frame and keep plan targets per physical row."""

    def __init__(
        self,
        load: _LoadSharing,
        body: RigidObject,
        rows: torch.Tensor,
        masses: list[float],
        limits: np.ndarray,
        gravity: np.ndarray,
        dt: float,
    ) -> None:
        from ._avoidance_world import _numpy

        frame = _numpy(body.body_data.com_pose[rows])
        principal = _numpy(body.get_inertia()[rows])
        if (
            not np.isfinite(principal).all()
            or np.any(principal <= 0)
            or not np.isfinite(frame).all()
            or not np.allclose(frame[:, :3], load.com_m, atol=1e-5)
        ):
            raise ValueError(
                "Six-axis transport requires positive inertia and matching physical COM"
            )
        rotation = Rotation.from_quat(frame[:, 3:]).as_matrix()
        self.inertia = (rotation * principal[:, None, :]) @ rotation.transpose(0, 2, 1)
        self.model = _PatchGrasp(
            np.array([c.object_to_eef for c in load.carriers]).reshape(-1, 4, 4),
            np.array([c.patch_half_extents_m for c in load.carriers]),
            np.array([c.weight for c in load.carriers]),
            np.array(load.com_m),
            load.friction,
            load.preload_n,
            load.reserve,
        )
        self.mass = masses
        self.gravity = gravity
        self.dt = dt
        self.limits = np.minimum(limits, [c.max_normal_n for c in load.carriers])
        self.paths: list[np.ndarray | None] = [None] * len(rows)
        self.start = np.zeros(len(rows), dtype=int)
        self.static = np.zeros((len(rows), self.model.n, 2, 6))
        self.valid = np.zeros(len(rows), dtype=bool)
        poses = _numpy(body.get_local_pose(True)[rows])
        for i, pose in enumerate(poses):
            demand = self.required(i, pose[None])
            result = self.model.allocate(demand, self.limits[i])
            if result is not None and self.mass[i] > 0:
                self.static[i] = result[0]
                self.valid[i] = True
        force = self.static[..., :3]
        pressure = (force * self.model.normals).sum(-1)
        self.squeeze = pressure.mean(-1)
        shear = force - pressure[..., None] * self.model.normals
        self.required_normal = torch.as_tensor(
            np.linalg.norm(shear, axis=-1) / load.friction,
            device=rows.device,
            dtype=torch.float32,
        )
        self.support = np.einsum(
            "bni,bi->bn", self.static[..., :3].sum(2), poses[:, 2, :3]
        )
        self.offsets = np.zeros((len(rows), self.model.n, 6))
        self.feedback = np.zeros_like(self.offsets)
        self.admittance = load.admittance_m_ns
        self.diagnostics: dict = {}

    def required(self, i: int, poses: np.ndarray) -> np.ndarray:
        return _demand(
            poses, self.dt, self.mass[i], self.model.com, self.inertia[i], self.gravity
        )

    def begin(self, active: torch.Tensor) -> dict:
        selection = active.detach().cpu().numpy()
        self.offsets[selection] = 0.0
        self.feedback[selection] = 0.0
        self.diagnostics = {
            "inertia_kg_m2": self.inertia.tolist(),
            "static_pad_wrenches": self.static.tolist(),
            "peak_required_moment_nm": [None] * len(self.paths),
        }
        return self.diagnostics

    def plan(self, i: int, poses: np.ndarray, start: int) -> bool:
        demand = self.required(i, poses)
        result = self.model.allocate(demand, self.limits[i], self.squeeze[i])
        if result is None:
            return False
        self.paths[i] = self.model.stations(result)
        self.start[i] = start
        self.diagnostics["peak_required_moment_nm"][i] = float(
            np.linalg.norm(demand[:, 3:], axis=1).max()
        )
        return True

    def observe(
        self,
        data: TensorDict,
        rows: torch.Tensor,
        body_ids: torch.Tensor,
        pad_ids: torch.Tensor,
        duration: float,
        poses: np.ndarray,
        index: int,
        active: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        """Project measured minus requested wrist wrenches into the grasp kernel."""
        rotation = poses[:, :3, :3]
        com = poses[:, :3, 3] + rotation @ self.model.com
        raw, invalid = _pad_resultants(
            data, rows, body_ids, pad_ids, data["position"].new_tensor(com), duration
        )
        measured = raw[..., 0]
        # Measured shear is independent of the squeeze model. A sustained
        # violation of its conservative cone triggers the same loss gate.
        shear = torch.linalg.vector_norm(raw[..., 1:4], dim=-1)
        sliding = (shear > self.model.mu * measured + 1e-5).any(dim=(1, 2))
        good = active & ~invalid & (measured > 0.05).all(dim=(1, 2))
        # One transfer of reduced resultants to the host-side Jacobian solver.
        vector = (
            torch.cat((raw[..., 4:].sum(2).flatten(1), good[:, None]), dim=1)
            .detach()
            .cpu()
            .numpy()
        )
        usable = vector[:, -1].astype(bool)
        vector = vector[:, :-1].reshape(-1, self.model.n, 6)
        f = vector[..., :3] @ rotation
        m = vector[..., 3:] @ rotation - np.cross(self.model.tcp, f)
        target = np.zeros_like(self.offsets)
        for i, plan in enumerate(self.paths):
            if plan is not None:
                # The sensor reports the preceding command, including at lift entry.
                target[i] = plan[np.clip(index - self.start[i] - 1, 0, len(plan) - 1)]
        error = np.concatenate((f, m), axis=-1) - target
        internal = self.model.internal(error)
        internal[~usable] = 0.0
        self.feedback[~usable] = 0.0
        self.feedback += 0.25 * (internal - self.feedback)
        increment = self.feedback.copy()
        increment[..., 3:] /= self.model.radius**2
        self.offsets -= self.dt * self.admittance * increment
        # Bound the group correction together, allowing at most 1 mm or 0.25 degrees.
        scale = np.maximum(
            np.linalg.norm(self.offsets[..., :3], axis=-1) / 0.001,
            np.linalg.norm(self.offsets[..., 3:], axis=-1) / np.deg2rad(0.25),
        )
        self.offsets /= np.maximum(1.0, scale.max(axis=1))[:, None, None]
        return measured, invalid, sliding, self.offsets
