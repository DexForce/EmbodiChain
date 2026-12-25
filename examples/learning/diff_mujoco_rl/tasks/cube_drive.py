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

"""Opt-in Panda drive diagnostics for the public NVIDIA policy.

This split integration approximates PhysX drive constraints. The original
asset, contact model, observations and action semantics remain distinct from
the optional dual-actuator, speed-limited historical-drive comparison.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from copy import deepcopy
from typing import Literal

import mujoco
import numpy as np
import torch

from ..core.fk import BatchedMuJoCoFK, quat_wxyz_to_mat

__all__ = ["CubeDrive", "DriveProfile", "prepare_drive"]

DriveProfile = Literal[
    "authored", "v3_split", "legacy_split", "v3_resolve", "legacy_resolve"
]


def prepare_drive(
    xml: str, profile: DriveProfile
) -> tuple[str, np.ndarray | None, np.ndarray | None]:
    """Transform the 6.2 scene for an explicit, opt-in drive comparison.

    For a linear position drive a backward-Euler velocity solve uses
    D = kd + dt kp, M_eff = M + dt D, tau = kp(target - q) - D v.
    Assemble M_eff before computing contact, and move the D v term into
    the differentiable target to avoid applying the damping twice. At torque
    saturation and speed limits this differs from a simultaneous solve.
    """
    if profile == "authored":
        return xml, None, None
    if profile not in ("legacy_split", "v3_split", "v3_resolve", "legacy_resolve"):
        raise ValueError(f"Unknown Panda drive profile {profile!r}")
    root = ET.fromstring(xml)
    actuator = root.find("actuator")
    equality = root.find("equality")
    key = root.find(".//key")
    if (
        actuator is None
        or len(actuator) != 8
        or key is None
        or equality is None
        or len(equality) != 1
    ):
        raise ValueError("Expected the authored Panda scene with a single finger mimic")
    if profile in ("legacy_split", "legacy_resolve"):
        root.remove(equality)
        other = deepcopy(actuator[-1])
        other.set("name", "panda_finger_joint2")
        other.set("joint", "panda_finger_joint2")
        actuator.append(other)
        key.set("ctrl", key.attrib["ctrl"] + " 0.04")
        for i, drive in enumerate(actuator):
            drive.set("kp", "80" if i < 7 else "2000")
            drive.set("kv", "4" if i < 7 else "100")
    mm = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    force_range = (
        mm.actuator_forcerange[:7].copy() if profile.endswith("_resolve") else None
    )
    if force_range is not None and not mm.actuator_forcelimited[:7].all():
        raise ValueError("Expected a torque limit for each Panda hinge")
    ratio = []
    for i, drive in enumerate(actuator):
        joint = root.find(f".//joint[@name='{drive.attrib['joint']}']")
        if joint is None or i != mm.actuator_trnid[i, 0]:
            raise ValueError("Unexpected Panda joint ordering")
        kp = float(drive.attrib["kp"])
        damping = float(drive.attrib["kv"]) + mm.opt.timestep * kp
        armature = (
            0.001
            if i < 7 and profile in ("legacy_split", "legacy_resolve")
            else mm.dof_armature[i]
        )
        joint.set("armature", str(armature + mm.opt.timestep * damping))
        drive.set("kv", "0")
        if force_range is not None and i < 7:
            # Enforce drive limits before adding the independent constraint
            # impulse, never on the sum of drive and speed-limit torques.
            drive.attrib.pop("forcerange")
            drive.set("forcelimited", "false")
        ratio.append(damping / kp)
    return ET.tostring(root, encoding="unicode"), np.asarray(ratio), force_range


class CubeDrive:
    """Project the nine robot velocities in their joint kinetic metric.

    The split profile projects after the contact solve. The resolve profile
    does one additional solve with the predicted arm reaction.
    The cube and all task-level action targets are untouched. No straight
    through derivative is used, including on saturated joint velocities.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        fk: BatchedMuJoCoFK,
        ratio: np.ndarray,
        force_range: np.ndarray | None = None,
    ) -> None:
        if (
            (model.nq, model.nv, model.nbody) != (16, 15, 13)
            or not np.array_equal(model.jnt_bodyid[:9], [2, 3, 4, 5, 6, 7, 8, 10, 11])
            or model.jnt_pos[:9].any()
        ):
            raise ValueError("Expected the Panda serial chain and parallel fingers")

        def data(x: object) -> torch.Tensor:
            return torch.as_tensor(x, device=fk.device, dtype=torch.float32)

        self.fk = fk
        self.dt = float(model.opt.timestep)
        self.ratio = data(ratio)
        self.effort = None if force_range is None else data(force_range)
        if force_range is not None and model.actuator_forcelimited[:7].any():
            raise ValueError("Newton must not clip the added speed reaction")
        self.gain = data(model.actuator_gainprm[:7, 0])
        self.limit = data(
            [2.175] * 4 + [2.61] * 3 + [0.2] * 2
            if model.nu == 9
            else [20.0] * 4 + [25.0] * 3 + [float("inf")] * 2
        )
        self.armature = data(model.dof_armature[:9]).diag()
        self.axis = data(model.jnt_axis[:9])
        self.offs = data(model.body_ipos[2:12])
        self.mass = data(model.body_mass[2:12])
        self.rotation = quat_wxyz_to_mat(data(model.body_iquat[2:12]))
        self.inertia = data(model.body_inertia[2:12])
        # Rows are the 7 arm links, fixed hand and 2 fingers. Columns are
        # the hinge axes, followed by the two independent slide axes.
        self.hinges = data(np.arange(10)[:, None] >= np.arange(7))[None, :, :, None]
        self.slides = data(np.eye(10)[:, 8:10])[None, :, :, None]

    def metric(self, q: torch.Tensor) -> torch.Tensor:
        """Assemble the 9-by-9 joint inertia by contracting the COM Jacobians."""
        p, r = self.fk.forward(q)
        p, r = p[:, 2:12], r[:, 2:12]
        com = p + (r @ self.offs[..., None]).squeeze(-1)
        axes = (torch.cat((r[:, :7], r[:, 8:]), dim=1) @ self.axis[..., None]).squeeze(
            -1
        )
        jw = axes[:, None, :7] * self.hinges
        lever = com[:, :, None] - p[:, None, :7]
        jv = torch.cat(
            (torch.linalg.cross(jw, lever), axes[:, None, 7:] * self.slides), dim=2
        )
        jv0 = jv.transpose(-1, -2).flatten(1, 2)
        linear = (jv * self.mass[None, :, None, None]).transpose(-1, -2).flatten(1, 2)
        local = jw @ (r @ self.rotation)
        ang = (local * self.inertia[None, :, None, :]).transpose(-1, -2).flatten(1, 2)
        angular = local.transpose(-1, -2).flatten(1, 2).transpose(1, 2) @ ang
        return (
            self.armature
            + jv0.transpose(1, 2) @ linear
            + torch.nn.functional.pad(angular, (0, 2, 0, 2))
        )

    def command(self, state: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Apply the velocity term in drive space, before each 10 ms step."""
        command = target - self.ratio * state[:, 16 : 16 + target.shape[1]]
        if self.effort is None:
            return command
        tau = (command[:, :7] - state[:, :7]) * self.gain
        bounded = torch.clamp(tau, self.effort[:, 0], self.effort[:, 1])
        return torch.cat((state[:, :7] + bounded / self.gain, command[:, 7:]), dim=1)

    def project(self, metric: torch.Tensor, raw: torch.Tensor) -> torch.Tensor:
        """Solve the velocity box QP using a batched primal-dual active set.

        Use a fixed iteration budget to avoid per-step host synchronizations.
        Only the final active-set solve contributes to the derivative.
        """
        diag = metric.diagonal(dim1=1, dim2=2)
        signed = raw
        for i in range(6):
            active = signed.abs() > self.limit
            bounds = torch.where(active, signed.clamp(-self.limit, self.limit), 0.0)
            free = (~active).to(raw.dtype)
            block = metric * free[:, :, None] * free[:, None, :] + torch.diag_embed(
                active.to(raw.dtype)
            )
            offset = (bounds - raw) * active
            rhs = -(metric @ offset[..., None]).squeeze(-1) * free
            correction = torch.linalg.solve_ex(block, rhs.unsqueeze(-1)).result.squeeze(
                -1
            )
            solution = torch.where(active, bounds, raw + correction)
            if i < 5:
                signed = (
                    solution - (metric @ (solution - raw)[..., None]).squeeze(-1) / diag
                ).detach()
        return solution.clamp(-self.limit, self.limit)

    def correct(
        self, state: torch.Tensor, trial: torch.Tensor, command: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Add the predicted arm speed reaction to the bounded drive command.

        Re-evaluate the *same* step so the carried object sees contact with the
        limited arm. Only revolute joints need this correction. The finger
        boxes remain part of the joint velocity projection, with their own
        drives. There is no extra integrated step or additional control sample.
        """
        if self.effort is None:
            raise ValueError("Velocity correction requires external drive limits")
        metric = self.metric(state[:, :16])
        raw = trial[:, 16:25]
        speed = self.project(metric, raw)
        impulse = (metric[:, :7] @ (speed - raw)[..., None]).squeeze(-1)
        # Enforce exact structural zeros on inactive joints.
        impulse = torch.where(speed[:, :7].abs() >= self.limit[:7], impulse, 0.0)
        addition = impulse / (self.dt * self.gain)
        updated = torch.cat((command[:, :7] + addition, command[:, 7:]), dim=1)
        change = torch.linalg.solve_ex(
            metric, torch.nn.functional.pad(impulse, (0, 2))[..., None]
        ).result.squeeze(-1)
        return updated, metric, change

    def integrate(
        self,
        state: torch.Tensor,
        trial: torch.Tensor,
        metric: torch.Tensor | None = None,
        change: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project robot velocity only after re-evaluating its contact impulse.

        Subtract the first reaction before computing the final projection.
        Otherwise an overestimated first reaction could stay active even
        after the contact solve has released that constraint.
        """
        raw = trial[:, 16:25]
        if metric is None:
            metric = self.metric(state[:, :16])
        speed = self.project(metric, raw if change is None else raw - change)
        return torch.cat(
            (
                trial[:, :9] + self.dt * (speed - raw),
                trial[:, 9:16],
                speed,
                trial[:, 25:],
            ),
            dim=1,
        )
