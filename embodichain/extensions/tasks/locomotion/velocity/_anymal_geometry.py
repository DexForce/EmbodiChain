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

"""Control-frame ground contact measurements for the ANYmal-C comparison."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from embodichain.utils.device_utils import current_warp_stream

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager

__all__: list[str] = []


@wp.kernel
def _mark_ground_contacts(
    count: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    ground: wp.array(dtype=wp.bool),
    rows: wp.array(dtype=wp.int32),
    hits: wp.array(dtype=wp.int32),
):
    index = wp.tid()
    if index >= count[0]:
        return
    first = shape0[index]
    second = shape1[index]
    if ground[first]:
        wp.atomic_max(hits, rows[second], 1)
    else:
        wp.atomic_max(hits, rows[first], 1)


class _GroundContactHistory:
    """Query one static plane and update its link events once per control frame."""

    def __init__(
        self,
        sim: SimulationManager,
        foot_links: tuple[str, ...],
        illegal_links: tuple[str, ...],
    ) -> None:
        import newton
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        self._device = sim.device
        self._backend = get_newton_backend(sim.get_world())
        if self._backend is None or self._backend.model is None:
            raise ValueError(
                "ANYmal-C geometry measurements require a prepared Newton scene"
            )
        self._model = model = self._backend.model
        links = foot_links + illegal_links
        columns = {name: column for column, name in enumerate(links)}
        body_rows = np.full(model.body_count, -1, dtype=np.int32)
        for body, (label, world) in enumerate(
            zip(model.body_label, model.body_world.numpy(), strict=True)
        ):
            column = columns.get(label.rsplit("/", 1)[-1])
            if column is not None and 0 <= world < sim.num_envs:
                body_rows[body] = world * len(links) + column
        shape_body = model.shape_body.numpy()
        ground = (shape_body < 0) & (model.shape_type.numpy() == newton.GeoType.PLANE)
        shape_rows = np.where(shape_body >= 0, body_rows[shape_body], -1).astype(
            np.int32
        )
        pairs = model.shape_contact_pairs.numpy()
        first, second = pairs.T
        keep = (ground[first] & (shape_rows[second] >= 0)) | (
            ground[second] & (shape_rows[first] >= 0)
        )
        pairs = pairs[keep]
        mapped_rows = shape_rows[pairs].max(axis=1)
        if not np.array_equal(
            np.unique(mapped_rows), np.arange(sim.num_envs * len(links))
        ):
            raise ValueError(
                "Ground collision pairs must cover every tracked ANYmal-C link in every arena"
            )

        self._pipeline = newton.CollisionPipeline(
            model,
            broad_phase="explicit",
            shape_pairs_filtered=wp.array(pairs, dtype=wp.vec2i, device=model.device),
            reduce_contacts=False,
        )
        self._contacts = self._pipeline.contacts()
        self._hits = torch.zeros(
            (sim.num_envs, len(links)), dtype=torch.int32, device=self._device
        )
        self._kernel_arrays = (
            self._contacts.rigid_contact_count,
            self._contacts.rigid_contact_shape0,
            self._contacts.rigid_contact_shape1,
            wp.array(ground, dtype=wp.bool, device=model.device),
            wp.array(shape_rows, dtype=wp.int32, device=model.device),
            wp.from_torch(self._hits.flatten()),
        )
        feet = (sim.num_envs, len(foot_links))
        self.touching = torch.zeros(feet, dtype=torch.bool, device=self._device)
        self.first_contact = torch.zeros_like(self.touching)
        self.air_time = torch.zeros(feet, device=self._device)
        self.last_air_time = torch.zeros_like(self.air_time)
        self.illegal = torch.zeros(
            (sim.num_envs, len(illegal_links)), dtype=torch.bool, device=self._device
        )
        self.capacity = self._contacts.rigid_contact_max
        self._count = wp.to_torch(self._contacts.rigid_contact_count)[:1]
        self.peak_count = torch.zeros_like(self._count)

    def sample(self, dt: float) -> None:
        if self._backend.model is not self._model:
            raise RuntimeError(
                "Recreate the ANYmal-C benchmark environment after a topology change"
            )
        stream = current_warp_stream(self._device)
        self._hits.zero_()
        with wp.ScopedStream(stream):
            self._pipeline.collide(self._backend.state_0, self._contacts)
            wp.launch(
                _mark_ground_contacts,
                dim=self.capacity,
                inputs=self._kernel_arrays,
                device=self._model.device,
                stream=stream,
            )
        torch.maximum(self.peak_count, self._count, out=self.peak_count)

        foot_count = self.touching.shape[1]
        feet = self._hits[:, :foot_count] != 0
        self.first_contact.copy_(feet & ~self.touching)
        self.air_time.add_(dt)
        self.last_air_time.copy_(
            torch.where(self.first_contact, self.air_time, self.last_air_time)
        )
        self.air_time.masked_fill_(feet, 0.0)
        self.touching.copy_(feet)
        self.illegal.copy_(self._hits[:, foot_count:] != 0)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None) -> None:
        rows = (
            slice(None)
            if env_ids is None
            else torch.as_tensor(env_ids, device=self._device, dtype=torch.long)
        )
        self.touching[rows] = False
        self.first_contact[rows] = False
        self.air_time[rows] = 0.0
        self.last_air_time[rows] = 0.0
        self.illegal[rows] = False
