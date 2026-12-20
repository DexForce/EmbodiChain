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
"""Offline SO-101 arm and 108 independent, bounded prismatic keys.

The adjoint requires a dense Jacobian and at most 60 generalized velocities.
Keep all the keys, splitting their diagonal mass matrix from the arm. At every
physics substep the spherical tips transfer equal and opposite normal forces
to the moving boxes and the arm. The plate is a fixed box.
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
import torch.nn.functional as F
from ._lab_dex import mul, conj, rotate
from ..supermimic.arx5_base import quat_to_rotvec_wxyz, rotvec_to_quat_wxyz

ASSETS = Path(__file__).with_name("models")


__all__: list[str] = ["KeyPhysics", "arm_xml"]


def arm_xml() -> str:
    r = ET.parse(ASSETS / "lab_so101.xml").getroot()
    world = r.find("worldbody")
    world.remove(world.find("body[@name='keyboard']"))
    for j in world.iter("joint"):
        j.set("frictionloss", "0")
    for drive in list(r.find("actuator"))[6:]:
        r.find("actuator").remove(drive)
    r.find("option").attrib.update(jacobian="dense", solver="Newton")
    ET.SubElement(r.find("option"), "flag", multiccd="enable")
    for k in r.findall("keyframe"):
        r.remove(k)
    return ET.tostring(r, encoding="unicode")


def _pick(a: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    return a.gather(1, i)


class KeyPhysics:
    def setup_keys(self) -> None:
        m = self.mj_model
        new = self.q.new_tensor
        with np.load(ASSETS / "lab_keyboard.npz") as data:
            self.boards = new(data["keys"])
            self.plates = new(data["case"])
            self.backspace = int(data["backspace"])
            self.labels = data["labels"].tolist()
        assert self.boards.shape == (19, 108, 16) and self.backspace == 13
        assert m.nq == m.nu == 6 and m.body("gripper").id == 6 and m.nbody == 8
        assert np.all(m.body_parentid[1:] == np.arange(7)) and not m.jnt_pos.any()
        self.base_p = new(m.body_pos[1])[None]
        self.base_r = new(m.body_quat[1])[None]
        self.chain = [
            (
                new(m.body_pos[i + 2])[None],
                new(m.body_quat[i + 2])[None],
                new(m.jnt_axis[i])[None],
            )
            for i in range(6)
        ]
        self.tips_local = new(
            [[-0.0079, -0.000218121, -0.0981274], [-0.006802, -0.076604, 0.0189]]
        )[None]
        self.com_local = new(m.body_ipos[6:8])[None]
        self.kp = new(m.actuator_gainprm[:, 0])
        self.kd = -new(m.actuator_biasprm[:, 2])
        self.force_limit = new(m.actuator_forcerange[:, 1])
        self.eye3 = torch.eye(3, device=self.device)
        self.eye5 = torch.eye(5, device=self.device)
        self.id5 = torch.arange(5, device=self.device)
        self.id108 = torch.arange(108, device=self.device)
        self.hover = new([0.0, 0.0, 0.02])
        self.arm_origin = new([0.285, 0.0, 0.0])
        self.axis_z = new([0.0, 0.0, 1.0])
        self._home_axis = F.normalize(self.tips_local[:, 0], dim=-1)

    def fk_jaws(self, q: torch.Tensor, ik: bool = False) -> tuple[torch.Tensor, ...]:
        n = q.shape[0]
        p = self.base_p.expand(n, -1)
        r = self.base_r.expand(n, -1)
        positions = []
        axes = []
        turns = []
        for i, (off, ori, ax) in enumerate(self.chain):
            p = p + rotate(r, off.expand(n, -1))
            r = mul(r, ori.expand(n, -1))
            positions.append(p)
            axes.append(rotate(r, ax.expand(n, -1)))
            h = q[:, i : i + 1] / 2
            r = mul(r, torch.cat((h.cos(), ax * h.sin()), 1))
            if i >= 4:
                turns.append(r)
        jaw_q = torch.stack(turns, 1)
        jaw_p = torch.stack(positions[-2:], 1)
        tip = jaw_p + rotate(jaw_q, self.tips_local.expand(n, -1, -1))
        jac_axis = torch.stack(axes, 1)
        diff = tip[:, :, None, :] - torch.stack(positions, 1)[:, None]
        jac = torch.linalg.cross(jac_axis[:, None], diff)
        if ik:
            return (
                tip[:, 0],
                jaw_q[:, 0],
                jac[:, 0, :5].transpose(1, 2),
                jac_axis[:, :5].transpose(1, 2),
            )
        com = jaw_p + rotate(jaw_q, self.com_local.expand(n, -1, -1))
        return tip, com, jac

    def ik(
        self, q: torch.Tensor, target: torch.Tensor, iters: torch.Tensor
    ) -> torch.Tensor:
        # Position DLS for 1..4 updates, adding the desired finger pitch in
        # the positional null space on the last two iterations.
        for i in range(4):
            tip, r, j, w = self.fk_jaws(q, ik=True)
            jt = j.transpose(1, 2)
            pinv = jt @ torch.linalg.inv_ex(j @ jt + 0.0025 * self.eye3)[0]
            dq = pinv @ (target - tip).unsqueeze(-1)
            if i >= 2:
                if i == 2:
                    finger = rotate(r, self._home_axis.expand_as(tip))
                    des = torch.cat(
                        (
                            F.normalize(finger[:, :2], dim=-1),
                            -torch.ones_like(tip[:, :1]),
                        ),
                        1,
                    ) * (0.5**0.5)
                    axis = F.normalize(torch.linalg.cross(finger, des), dim=-1)
                    mag = (finger * des).sum(-1, keepdim=True).clamp(-1, 1).acos()
                    goal = mul(rotvec_to_quat_wxyz(axis * mag), r)
                error = quat_to_rotvec_wxyz(mul(goal, conj(r)))
                wt = w.transpose(1, 2)
                dr = (
                    wt
                    @ torch.linalg.inv_ex(w @ wt + 0.0025 * self.eye3)[0]
                    @ error.unsqueeze(-1)
                )
                dq = dq + (self.eye5 - pinv @ j) @ dr
            updated = (q[:, :5] + dq.squeeze(-1).clamp(-0.2, 0.2)).clamp(
                self.lo[:5], self.hi[:5]
            )
            q = torch.cat((torch.where(iters > i, updated, q[:, :5]), q[:, 5:6]), 1)
        return q

    def geometry(self, layout: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # layout columns: board index, case height, roll and yaw perturbation.
        ids = layout[:, 0].long()
        keys = self.boards.index_select(0, ids)
        plate = self.plates.index_select(0, ids)
        roll = layout[:, 2] / 2
        yaw = (layout[:, 3] - torch.pi / 2) / 2
        c, s = roll.cos(), roll.sin()
        a, b = yaw.cos(), yaw.sin()
        q = torch.stack((a * c, a * s, b * s, b * c), 1)
        origin = self.arm_origin + layout[:, 1:2] * self.axis_z
        deck = mul(q, plate[:, 3:7].roll(1, 1))
        normal = rotate(deck, self.axis_z.expand_as(origin))
        centers = origin[:, None] + rotate(
            q[:, None].expand(-1, 108, -1), keys[:, :, :3]
        )
        base = origin + rotate(q, plate[:, :3])
        return keys, plate, centers, base, deck, normal

    def key_contact(
        self, x: torch.Tensor, scene: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        keys, plate, centers, base, deck, normal = scene
        arm = x[:, :12]
        v = arm[:, 6:]
        z, zd = x[:, 12:120], x[:, 120:228]
        tip, com, jac = self.fk_jaws(arm[:, :6])
        vel = (jac[:, :, :5] * v[:, None, :5, None]).sum(2)
        vel = torch.stack((vel[:, 0], vel[:, 1] + jac[:, 1, 5] * v[:, 5:6]), 1)
        local = rotate(conj(deck)[:, None].expand(-1, 2, -1), tip - base[:, None])
        vz = (vel * normal[:, None]).sum(-1)
        # Broad phase on detached XY distance to the rectangles. Two fingertips
        # of radius 5 mm each can overlap at most four neighbouring key tops.
        with torch.no_grad():
            origins = rotate(
                conj(deck)[:, None].expand(-1, 108, -1), centers - base[:, None]
            )
            side = (local[:, :, None, :2] - origins[:, None, :, :2]).abs() - keys[
                :, None, :, 7:9
            ]
            nearest = (
                side.relu()
                .square()
                .sum(-1)
                .topk(4, dim=2, largest=False)
                .indices.flatten(1)
            )
        xy = origins.gather(1, nearest[:, :, None].expand(-1, -1, 3))
        half = keys[:, :, 7:10].gather(1, nearest[:, :, None].expand(-1, -1, 3))
        delta = local[:, :, None, :].expand(-1, 2, 4, 3).reshape(x.shape[0], 8, 3) - xy
        d2 = (delta[:, :, :2].abs() - half[:, :, :2]).relu().square().sum(-1)
        radius2 = 0.005**2
        reach = (radius2 - d2).clamp_min(1.0e-12).sqrt()
        overlap = reach + half[:, :, 2] + _pick(z, nearest) - delta[:, :, 2]
        speed = vz[:, :, None].expand(-1, 2, 4).reshape(x.shape[0], 8) - _pick(
            zd, nearest
        )
        # Compliant sphere-box top contact, using a bounded normal force.
        force = torch.where(
            (d2 < radius2) & (overlap > 0),
            (2400.0 * overlap - 4.0 * speed).clamp(0.0, 80.0),
            0.0,
        )
        down = torch.zeros_like(z).scatter_add(1, nearest, force)
        case_depth = plate[:, None, 9] + 0.005 - local[:, :, 2]
        over_plate = (local[:, :, :2].abs() < plate[:, None, 7:9] + 0.005).all(2)
        case_force = torch.where(
            over_plate & (case_depth > 0),
            (2400.0 * case_depth - 4.0 * vz).clamp(0.0, 80.0),
            0.0,
        )
        normal_load = force.view(-1, 2, 4).sum(2) + case_force
        force_world = normal_load[:, :, None] * normal[:, None]
        torque = torch.linalg.cross(tip - com, force_world)
        wrench = F.pad(torch.cat((force_world, torque), 2), (0, 0, 5, 0))
        # Semi-implicit Euler with implicit spring/damping and prismatic stops.
        mass, low, high, kp, kd, cap = keys[:, :, 10:].unbind(2)
        dt = self.dt
        external = -down - 9.81 * mass * normal[:, 2:3]
        vn = (mass * zd + dt * (external - kp * z)) / (mass + dt * kd + dt * dt * kp)
        spring = (-kp * (z + dt * vn) - kd * vn).clamp(-cap, cap)
        vn = zd + dt * (external + spring) / mass
        zn = (z + dt * vn).clamp(low, high)
        vn = torch.where((zn <= low) | (zn >= high), 0.0, vn)
        return wrench, zn, vn, normal_load.max(1, keepdim=True).values
