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

"""Batch independent floating-base targets with Newton's analytical IK Jacobian."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import newton
import newton.ik as ik
import torch
import warp as wp

__all__: list[str] = []


class PoseFitter:
    """Reuse a single robot, fixed-capacity Newton workspaces and named coordinates."""

    def __init__(
        self,
        urdf: str,
        joints: tuple[str, ...],
        links: tuple[str, ...],
        weights: list[tuple[float, float]],
        capacity: int,
        device: torch.device,
    ) -> None:
        doc = ET.fromstring(urdf)
        for link in doc.findall("link"):
            for shape in link.findall("visual") + link.findall("collision"):
                link.remove(shape)
        builder = newton.ModelBuilder()
        builder.add_urdf(
            ET.tostring(doc, encoding="unicode"),
            floating=True,
            joint_damping_mode="passive",
        )
        bodies = [name.rsplit("/", 1)[-1] for name in builder.body_label]
        addresses = {
            name.rsplit("/", 1)[-1]: start
            for name, start in zip(builder.joint_label, builder.joint_q_start)
        }
        order = [*range(7), *(addresses[name] for name in joints)]
        if sorted(order) != list(range(len(order))) or len(builder.joint_q) != len(
            order
        ):
            raise ValueError("IK requires one floating root and scalar motion joints")
        self.order = torch.tensor(order, device=device)
        self.x = torch.empty((capacity, len(order)), device=device)
        self.capacity = capacity
        self.device = device
        model = builder.finalize(device=str(device))
        self.model = model
        self.positions = torch.zeros((len(links), capacity, 3), device=device)
        self.rotations = torch.zeros((len(links), capacity, 4), device=device)
        objectives = []
        for i, (name, (pos, rot)) in enumerate(zip(links, weights, strict=True)):
            body = bodies.index(name)
            objectives.extend(
                [
                    ik.IKObjectivePosition(
                        body,
                        wp.vec3(0.0),
                        wp.from_torch(self.positions[i], dtype=wp.vec3),
                        weight=pos,
                    ),
                    ik.IKObjectiveRotation(
                        body,
                        wp.quat_identity(),
                        wp.from_torch(self.rotations[i], dtype=wp.vec4),
                        weight=rot,
                    ),
                ]
            )
        objectives.append(
            ik.IKObjectiveJointLimit(
                model.joint_limit_lower, model.joint_limit_upper, weight=4.0
            )
        )
        self.solver = ik.IKSolver(model, capacity, objectives, jacobian_mode="analytic")
        self.q = wp.from_torch(self.x)
        self.graph = None
        self.stream = wp.Stream(str(device)) if device.type == "cuda" else None

    def solve(self, seed: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        """Solve an independent block without leaking padded rows into the next one."""
        n = len(seed)
        self.x[:n, self.order] = seed
        self.positions[:, :n] = goals[:, :, :3].transpose(0, 1)
        self.rotations[:, :n] = goals[:, :, 3:].transpose(0, 1)
        if n < self.capacity:
            self.x[n:] = self.x[n - 1]
            self.positions[:, n:] = self.positions[:, n - 1 : n]
            self.rotations[:, n:] = self.rotations[:, n - 1 : n]
        if self.device.type == "cuda":
            torch_stream = torch.cuda.current_stream(self.device)
            external = wp.stream_to_torch(self.stream)
            external.wait_stream(torch_stream)
            with wp.ScopedStream(self.stream), torch.cuda.stream(external):
                if self.graph is None:
                    self.solver.step(self.q, self.q, iterations=1)
                    self.x[:n, self.order] = seed
                    with wp.ScopedCapture() as capture:
                        self.solver.step(self.q, self.q, iterations=12)
                    self.graph = capture.graph
                wp.capture_launch(self.graph)
            torch_stream.wait_stream(external)
        else:
            self.solver.step(self.q, self.q, iterations=12)
        return self.x[:n].index_select(1, self.order)
