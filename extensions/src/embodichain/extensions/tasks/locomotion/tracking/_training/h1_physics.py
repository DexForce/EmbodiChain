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

"""H1 physical transitions for learned-model collection and direct SHAC."""

from __future__ import annotations

from typing import Any

import mujoco_warp as mjw
import torch
import numpy as np
from torch import Tensor
import warp as wp

from embodichain.extensions.robots.dexforce.h1 import _tracking as profile

__all__: list[str] = []


@wp.kernel
def _check_contacts(
    count: wp.array(dtype=int),
    world: wp.array(dtype=int),
    distance: wp.array(dtype=float),
    position: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=wp.mat33),
    invalid: wp.array(dtype=int),
):
    i = wp.tid()
    if i < count[0]:
        if not (
            wp.isfinite(distance[i])
            and wp.isfinite(position[i])
            and wp.isfinite(frame[i])
        ):
            wp.atomic_or(invalid, world[i], 1)


class ForwardDynamics:
    """Step an independent MuJoCo Warp data buffer using the calibrated scene model.

    Each call starts at its supplied state, including after an evaluation or
    checkpoint restore. No history or output tensor aliases the scratch buffers.
    """

    def __init__(self, solver: Any, device: torch.device) -> None:
        self.device = device
        self.model = solver.mjw_model
        template = solver.mjw_data
        self.stream = wp.stream_from_torch(torch.cuda.Stream(device=device))
        with wp.ScopedStream(self.stream):
            # Newton normally sets the GPU timestep on its first live scene update.
            self.model.opt.timestep.fill_(profile.PHYSICS_DT)
            self.data = mjw.make_data(
                solver.mj_model,
                nworld=template.nworld,
                naconmax=template.naconmax,
                njmax=template.njmax,
            )
            self.invalid = wp.zeros(
                template.nworld, dtype=wp.int32, device=self.stream.device
            )
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.ctrl = wp.to_torch(self.data.ctrl)
        self._invalid = wp.to_torch(self.invalid)
        self._overflow = wp.to_torch(self.data.overflow)
        self.graph = None

    def _substep(self) -> None:
        d = self.data
        # Match independent packed-state transitions. A previous clip must
        # never supply the solver's warm start for the next physical sample.
        d.time.zero_()
        d.qacc_warmstart.zero_()
        mjw.step(self.model, d)
        wp.launch(
            _check_contacts,
            dim=d.naconmax,
            inputs=[
                d.nacon,
                d.contact.worldid,
                d.contact.dist,
                d.contact.pos,
                d.contact.frame,
                self.invalid,
            ],
            device=self.stream.device,
        )

    @torch.no_grad()
    def __call__(self, x: Tensor, control: Tensor) -> tuple[Tensor, Tensor]:
        if self.graph is None:
            with wp.ScopedStream(self.stream):
                self._substep()
                with wp.ScopedCapture(
                    stream=self.stream, force_module_load=False
                ) as capture:
                    self._substep()
                self.graph = capture.graph
        self.qpos.copy_(x[:, : profile.NQ])
        self.qvel.copy_(x[:, profile.NQ :])
        self.ctrl.copy_(control)
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedStream(stream):
            self.invalid.zero_()
            self.data.overflow.zero_()
            for _ in range(profile.STEPS_PER_CONTROL):
                wp.capture_launch(self.graph, stream=stream)
        ok = (self._invalid == 0) & (self._overflow == 0)
        return torch.cat((self.qpos, self.qvel), dim=1), ok


class AdjointDynamics:
    """Retain the native DexUni graph for all four substeps of one control."""

    def __init__(self, service: Any) -> None:
        if service is None or not np.isclose(service.dt, profile.PHYSICS_DT):
            raise ValueError("H1 SHAC requires an enabled 5 ms DexUni MuJoCo adjoint")
        self.service = service

    def __call__(self, x: Tensor, control: Tensor) -> tuple[Tensor, Tensor]:
        finite = []
        for _ in range(profile.STEPS_PER_CONTROL):
            x, contacts = self.service.step_mujoco(x, control)
            finite.append(contacts.raw.detach().isfinite().all((1, 2)))
        return x, torch.stack(finite).all(0)
