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
"""Batched primitive contacts and differentiable Kuka state transitions."""

from __future__ import annotations
import csv
import json
from xml.etree import ElementTree as ET
import numpy as np
import torch
from torch import Tensor
import warp as wp

from ._lab_dex import ASSETS, T, mul, rotate, choose, xyzw
from ._lab_dex_grad import GradEnv
from ._lab_kuka import Kuka
from ._lab_model import _model
from ._kuka_reward import measure, returns, outcome
from ._lab_bank import euler

__all__ = ["KukaGrad"]


def primitives(xml: str) -> tuple[str, list[int]]:
    """Use fixed analytic shapes. Only the selected family's margin is active."""
    tree = ET.fromstring(xml)
    tree.remove(tree.find("asset"))
    b = tree.find(".//body[@name='object']")
    b.remove(b.find("geom"))
    # Non-centred cone keeps the full free-joint sparsity pattern.
    ref = _model((ASSETS / "kuka_14_approx.xml").read_text())
    j = ref.body("object").id

    def fmt(v):
        return " ".join(str(x) for x in v)

    ET.SubElement(
        b,
        "inertial",
        pos=fmt(ref.body_ipos[j]),
        quat=fmt(ref.body_iquat[j]),
        mass=".2",
        diaginertia=fmt(ref.body_inertia[j] + 0.01),
    )
    owners = []

    def add(i, kind, size, z=0.0):
        ET.SubElement(
            b,
            "geom",
            name="object" if not owners else f"prop_{len(owners)}",
            type=kind,
            size=fmt(size),
            pos=fmt([0, 0, z]),
            friction=".5 .005 .0001",
        )
        owners.append(i)

    with (ASSETS / "objects.csv").open() as f:
        for i, row in enumerate(csv.DictReader(f)):
            p = json.loads(row["dimensions"])
            if i < 6:
                add(i, "box", np.array(p["extents"]) / 2)
            elif i < 8:
                add(i, "sphere", [p["radius"]])
            elif i < 14:
                add(i, "capsule", [p["radius"], p["height"] / 2])
            else:
                # Inscribed-axis spheres tangent to the lateral surface.
                # The first also touches the base. The final one ends near the tip.
                h, r = p["height"], p["radius"]
                sin = r / np.hypot(r, h)
                start = h * sin / (1 + sin)
                for remaining in np.geomspace(h - start, 0.006, 7):
                    add(i, "sphere", [remaining * sin], h - remaining)
    return ET.tostring(tree, encoding="unicode"), owners


class KukaGrad(GradEnv, Kuka):
    observe = Kuka.observe

    def bind(self, xml: str, n: int, precision: str, seed: int) -> None:
        xml, self._owners = primitives(xml)
        super().bind(xml, n, precision, seed)

    def __init__(self, n: int, precision: str, seed: int, reorient: bool) -> None:
        super().__init__(n, precision, seed, reorient)
        self.expand("geom_margin")
        m = self.mj_model
        ids = np.flatnonzero(m.geom_bodyid == self.obj)
        assert (
            ids[0] == self.obj_geom
            and ids[-1] == m.ngeom - 1
            and len(ids) == len(self._owners)
        )
        self._active = (
            self.shape_id[:, None] == self.shape_id.new_tensor(self._owners)[None]
        )
        self._fields["geom_margin"][:, self.obj_geom :] = torch.where(
            self._active, 0.0, -10.0
        )
        finger = np.full(m.ngeom, -1, dtype=np.int64)
        for i, b in enumerate(self._tips):
            finger[m.geom_bodyid == b] = i
        self._finger = self.shape_id.new_tensor(finger)
        self._site_idx = self.shape_id.new_tensor(self.sites)
        self._site_joints = self.anc[self._site_idx][
            :, self.q.new_tensor(m.jnt_bodyid[:23], dtype=torch.long)
        ].contiguous()
        self._warmstart = T(self.d.qacc_warmstart)
        self._geom = T(self.d.contact.geom)
        self._frame = T(self.d.contact.frame)
        self._address = T(self.d.contact.efc_address)
        self._efc = T(self.d.efc.force)
        self._axis = T(self.d.xaxis)
        self._anchor = T(self.d.xanchor)
        self._slots_range = torch.arange(self.adjoint.max_contacts, device=self.device)[
            None
        ]
        self._rows = torch.arange(n, device=self.device)[:, None]
        self._lower = self.q.new_tensor([-0.7, -0.25, 0.55])
        self._extent = self.q.new_tensor([0.4, 0.5, 0.4])
        self._angles = self.q.new_tensor([6.28, 6.28, 0.0])
        self._diagnostics = self.q.new_zeros(4)
        self._before_reset = False

    def randomize(self) -> None:
        # Preserve the original PRNG stream: one friction draw per object.
        m = self.mj_model
        scale = self.q.new_ones(self.num_envs, m.nbody)
        scale[:, self.obj] = 0.2 + 2.3 * self.random()
        fr = 0.5 + 0.5 * self.random(self.obj_geom + 1)
        fr = torch.cat((fr[:, :-1], fr[:, -1:].expand(-1, len(self._owners))), 1)
        self._fields["dof_armature"][:, 7:23] = self._refs["dof_armature"][
            :, 7:23
        ] * torch.exp(np.log(0.1) * self.random(16))
        self.set_params(
            self._all,
            scale,
            fr,
            0.5 + 1.5 * self.random(23),
            0.5 + 1.5 * self.random(23),
        )

    @property
    def _phys_state(self) -> Tensor:
        return self._x

    @_phys_state.setter
    def _phys_state(self, value: Tensor) -> None:
        self._x = value

    def reset(self, *, seed=None, options=None):
        with torch.no_grad():
            self.history = self.history.detach()
            self.best = self.best.detach()
            obs, info = Kuka.reset(self, seed=seed, options=options)
            self.begin()
        return obs, info

    def launch(self, name, fn):
        if self.graph_capture_mode:
            with wp.ScopedStream(self.adjoint._warp_stream, sync_enter=False):
                fn()
        else:
            super().launch(name, fn)

    def advance(self, ctrl):
        x = self._x
        for _ in range(self.control_substeps):
            self._warmstart.zero_()
            x, contact = self.adjoint.step(x, ctrl, None, params=self._params)
            self._invalid += 1 - self.adjoint.last_adjoint_valid.float()
            self.launch("capacity", self._count)
        with torch.no_grad():
            self.q.copy_(x[:, :30])
            self.v.copy_(x[:, 30:])
        self._step_count = self._step_count + 1
        return x, contact

    def fingers(self, contact: Tensor) -> Tensor:
        # Read the slots for the last substep, before any other adjoint call.
        idx = self.adjoint._slots.long().clamp(0, self._geom.shape[0] - 1)
        slots = self._slots_range < self.adjoint._counts.view(-1, 1)
        a, b = self._geom[idx].long().unbind(-1)
        oa, ob = a >= self.obj_geom, b >= self.obj_geom
        finger = self._finger[torch.where(oa, b, a).clamp(0, len(self._finger) - 1)]
        valid = slots & (oa | ob) & (finger >= 0)
        sign = torch.where(oa, 1.0, -1.0)
        vec = contact[..., 16:17] * contact[..., 4:7]
        force = torch.where(valid[..., None], sign[..., None] * vec, 0.0)
        return force.new_zeros(self.num_envs, 4, 3).scatter_add_(
            1, finger.clamp_min(0)[..., None].expand_as(force), force
        )

    def poses(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # Exact hinge Jacobian. World axes and anchors are refreshed by MJWarp
        # at the endpoint. Its buffers are recycled, so keep private snapshots.
        p = self.xpos.index_select(1, self._site_idx)
        q = self.quat.index_select(1, self._site_idx)
        if x.requires_grad:
            da = x[:, :23] - x[:, :23].detach()
            axis = self._axis[:, :23].clone()
            delta = da[..., None] * axis
            weights = self._site_joints[None]
            w = weights @ delta
            shift = weights @ torch.linalg.cross(self._anchor[:, :23].clone(), delta)
            p = p + torch.linalg.cross(w, p) + shift
            q = q + 0.5 * mul(torch.cat([torch.zeros_like(w[..., :1]), w], -1), q)
        return p, q

    @staticmethod
    def unpack(h: Tensor) -> Tensor:
        return torch.cat(
            [c.flatten(1) for c in h.split((4, 7, 23, 23, 23, 35, 12, 192), 2)], 1
        )

    def frame(self, x, p, q, force, action):
        def noise(t, std):
            if self.evaluating:
                return t
            return t + (2 * self.random(*t.shape[1:]) - 1) * (std * self.difficulty)

        quat = x[:, 26:30]
        cloud = rotate(quat[:, None], self.points) + x[:, None, 23:26]
        return torch.cat(
            [
                noise(xyzw(quat), 0.03),
                self.goal[:, :3],
                xyzw(self.goal[:, 3:]),
                action,
                noise(x[:, :23], 0.1),
                noise(x[:, 30:53], 0.2),
                noise(torch.cat([p, xyzw(q)], 2).flatten(1), 0.01).clamp(-2, 2),
                force.flatten(1).clamp(-20, 20),
                noise(cloud.flatten(1), 0.01).clamp(-2, 2),
            ],
            1,
        )

    def command(self, mask):
        self.best = torch.where(mask[:, None], torch.inf, self.best)
        self.countdown = torch.where(mask, 4 + 2 * self.random(), self.countdown)
        pos = self._lower + self.random(3) * self._extent
        rpy = (self.random(3) - 0.5) * self._angles
        self.goal = choose(mask, torch.cat((pos, euler(rpy)), 1), self.goal)

    def step(self, action: Tensor):
        action = action.to(device=self.device, dtype=torch.float32)
        x, contact = self.advance(self._x[:, :23] + 0.1 * action)
        self.launch("kinematics", self.forward)
        p, q = self.poses(x)
        force = self.fingers(contact)
        term, trunc, abnormal = outcome(
            x, self.limits, self.difficulty, self._step_count, self.max_episode_steps
        )
        done = term | trunc
        metrics = measure(x, p, force, self.goal, self.limits)
        r, self.best, hit = returns(
            self.reorient, action, metrics, self.best, self.threshold
        )
        self.success = self.success | hit
        f = self.frame(x, p, q, force, action)
        info = {
            "terminal_observation": self.unpack(
                torch.cat((self.history[:, 1:], f[:, None]), 1)
            )
        }
        if getattr(self, "record", False):
            info.update(
                state=x.detach(),
                force=force.detach().norm(dim=2),
                goal=self.goal,
                abnormal=abnormal,
                bottom=self.bottom(),
            )
        with torch.no_grad():
            self._diagnostics.add_(
                torch.stack(
                    [done.sum(), (done & self.success).sum(), abnormal.sum(), hit.sum()]
                )
            )
            self.monitor.update(done, self.success)
            if not self.evaluating:
                self.level = (
                    self.level + done.float() * (2 * self.success.float() - 1)
                ).clamp(0, 10)
                frac = self.level.mean() / 10
                self.difficulty = torch.where(frac < 0.1, self.difficulty, frac)
            self.gravity[:, 2] = torch.where(
                done, -9.81 * self.difficulty, self.gravity[:, 2]
            )
            self.q.copy_(choose(done, self.monitor.draw(self, done), self.q))
            self.v.masked_fill_(done[:, None], 0.0)
            self._step_count = torch.where(done, 0, self._step_count)
            self.success = self.success & ~done
            self.launch("kinematics", self.forward)
        self._x = choose(done, torch.cat([self.q, self.v], 1), x)
        self._prev_action = torch.where(done[:, None], 0.0, action)
        self._last_con_out = torch.where(done[:, None, None], 0.0, contact.detach())
        self.countdown = self.countdown - 1 / 30
        self.command(done | (self.countdown <= 0))
        p = choose(done, self.xpos.index_select(1, self._site_idx), p)
        q = choose(done, self.quat.index_select(1, self._site_idx), q)
        force = torch.where(done[:, None, None], 0.0, force)
        frame = self.frame(self._x, p, q, force, self._prev_action)
        self.history = choose(
            done, frame[:, None], torch.cat([self.history[:, 1:], frame[:, None]], 1)
        )
        self.obs = self.unpack(self.history)
        return self.obs, r, term, trunc, info

    def detach_state(self) -> Tensor:
        self._x = self._x.detach()
        self._prev_action = self._prev_action.detach()
        self.best = self.best.detach()
        self.history = self.history.detach()
        self.obs = self.unpack(self.history)
        return self.obs

    def _extra_checkpoint_tensors(self):
        m = self.monitor
        return (
            self.history,
            self.goal,
            self.countdown,
            self.best,
            self.success,
            self.level,
            self.difficulty,
            self.gravity.clone(),
            m.slots,
            m.history,
            m.ptr,
            m.used,
            self._diagnostics,
            self._invalid,
        )

    def _restore_extra_checkpoint_tensors(self, extra):
        m = self.monitor
        (
            self.history,
            self.goal,
            self.countdown,
            self.best,
            self.success,
            self.level,
            self.difficulty,
            gravity,
            m.slots,
            m.history,
            m.ptr,
            m.used,
            self._diagnostics,
            self._invalid,
        ) = extra
        self.gravity.copy_(gravity)
        self.obs = self.unpack(self.history)

    def restore_checkpoint_state(self, state_tensors, metadata):
        self._x, self._prev_action, self._last_con_out = state_tensors[:3]
        self._step_count = metadata["step_count"].clone()
        self._restore_extra_checkpoint_tensors(state_tensors[3:])
        return self.obs
