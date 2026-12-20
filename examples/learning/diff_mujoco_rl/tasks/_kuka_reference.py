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
"""Isaac Lab v3 Kuka-Allegro state tasks with the 16-object reset library."""

from __future__ import annotations


from xml.etree import ElementTree as ET

import numpy as np
import torch
import warp as wp

from ._lab_bank import Monitor, build_bank, euler, shapes
from ._lab_dex import DexEnv, ASSETS, T, angle, choose, rotate, xyzw
from ._lab_model import _model, _scales


@wp.kernel
def _sensors(
    count: wp.array(dtype=int),
    worlds: wp.array(dtype=int),
    geoms: wp.array(dtype=wp.vec2i),
    addr: wp.array2d(dtype=int),
    frame: wp.array(dtype=wp.mat33),
    force: wp.array2d(dtype=float),
    mapping: wp.array(dtype=int),
    obj: int,
    result: wp.array3d(dtype=float),
):
    i = wp.tid()
    if i >= count[0]:
        return
    a = geoms[i][0]
    b = geoms[i][1]
    if a != obj and b != obj:
        return
    finger = mapping[wp.where(a == obj, b, a)]
    if finger < 0:
        return
    w = worlds[i]
    normal = float(0.0)
    for j in range(4):
        r = addr[i, j]
        if r >= 0 and r < force.shape[1]:
            normal += force[w, r]
    for j in range(3):
        wp.atomic_add(
            result, w, finger, j, wp.where(b == obj, -normal, normal) * frame[i][0, j]
        )


class Kuka(DexEnv):
    obs_dim = 1595
    action_dim = 23
    max_episode_steps = 360
    evaluating = False

    def __init__(self, n, precision, seed, reorient):
        self.reorient = reorient
        xml = [p.read_text() for p in sorted(ASSETS.glob("kuka_*_approx.xml"))]
        assert len(xml) == 16
        tree = ET.fromstring(xml[0])
        for i, x in enumerate(xml[1:], 1):
            mesh = ET.fromstring(x).find("asset/mesh")
            mesh.set("name", f"prop{i}")
            tree.find("asset").append(mesh)
        # Compile the common layout with the offset-COM cone to retain full free-joint coupling.
        tree.find(".//geom[@name='object']").set("mesh", "prop14")
        self.bind(ET.tostring(tree, encoding="unicode"), n, precision, seed)
        m = self.mj_model
        self.shape_id = torch.randint(16, (n,), device=self.device, generator=self.rng)
        self.props = shapes(self, seed)
        self.sites = [self.palm] + [
            m.body(f"{k}_biotac_tip").id for k in ("index", "middle", "ring", "thumb")
        ]
        self.obj_geom = m.geom("object").id
        self.expand(
            "body_ipos body_iquat geom_size geom_pos geom_quat geom_dataid geom_rbound geom_aabb dof_armature"
        )
        variants = [_model(x) for x in xml]
        for key in (
            "body_ipos",
            "body_iquat",
            "body_inertia",
            "body_mass",
            "geom_size",
            "geom_pos",
            "geom_quat",
            "geom_rbound",
            "geom_aabb",
        ):
            dst = self._fields[key]
            data = dst.new_tensor(
                np.stack([getattr(c, key) for c in variants])
            ).reshape(16, *dst.shape[1:])
            dst.copy_(data[self.shape_id])
            self._refs[key] = dst.clone()
        self._fields["geom_dataid"][:, self.obj_geom] = self.shape_id.int()
        self._refs["body_inertia"][:, self.obj] += 0.01 * _scales.get()[0]
        self.gravity = self.q.new_zeros(n, 3)
        self.w.opt.gravity = wp.from_torch(self.gravity, dtype=wp.vec3)
        self.limits = self.q.new_tensor(
            [1.7104, 1.7104, 1.7453, 2.2689, 2.4435, 3.1416, 3.1416] + 16 * [9.52]
        )
        self.contact_force = wp.zeros((n, 4, 3), dtype=wp.float32)
        mapping = np.full(m.ngeom, -1, np.int32)
        for i, finger in enumerate(self._tips):
            mapping[m.geom_bodyid == finger] = i
        self.mapping = wp.array(mapping, dtype=wp.int32)
        self.force = T(self.contact_force)
        self.banks = {}
        self.goal = self.q.new_zeros(n, 7)
        self.countdown = self.q.new_zeros(n)
        self.best = self.q.new_zeros(n, 2)
        self.threshold = self.q.new_tensor([0.0025, 0.015])
        self.success = self._all.clone()
        self.level = self.q.new_zeros(n)
        self.difficulty = self.q.new_zeros(())
        self.history = self.q.new_zeros(n, 5, 319)

    def randomize(self):
        m = self.mj_model
        scale = self.q.new_ones(self.num_envs, m.nbody)
        scale[:, self.obj] = 0.2 + 2.3 * self.random()
        friction = 0.5 + 0.5 * self.random(m.ngeom)
        self._fields["dof_armature"][:, 7:23] = self._refs["dof_armature"][
            :, 7:23
        ] * torch.exp(np.log(0.1) * self.random(16))
        self.set_params(
            self._all,
            scale,
            friction,
            0.5 + 1.5 * self.random(23),
            0.5 + 1.5 * self.random(23),
        )

    def physics(self):
        super().physics()
        c = self.d.contact
        self.contact_force.zero_()
        wp.launch(
            _sensors,
            dim=c.geom.shape[0],
            inputs=[
                self.d.nacon,
                c.worldid,
                c.geom,
                c.efc_address,
                c.frame,
                self.d.efc.force,
                self.mapping,
                self.obj_geom,
                self.contact_force,
            ],
        )

    def bottom(self):
        return self.q[:, 25] + rotate(
            self.q[:, None, 26:], self.vertices[self.shape_id]
        )[..., 2].amin(1)

    def command(self, mask):
        self.best.masked_fill_(mask[:, None], float("inf"))
        self.countdown.copy_(torch.where(mask, 4 + 2 * self.random(), self.countdown))
        pos = self.q.new_tensor([-0.7, -0.25, 0.55]) + self.random(
            3
        ) * self.q.new_tensor([0.4, 0.5, 0.4])
        rpy = (self.random(3) - 0.5) * self.q.new_tensor([6.28, 6.28, 0.0])
        self.goal.copy_(choose(mask, torch.cat((pos, euler(rpy)), 1), self.goal))

    def restart(self, mask):
        self.gravity[:, 2] = torch.where(
            mask, -9.81 * self.difficulty, self.gravity[:, 2]
        )
        self.q.copy_(choose(mask, self.monitor.draw(self, mask), self.q))
        self.force.masked_fill_(mask[:, None, None], 0)
        self.v.masked_fill_(mask[:, None], 0)
        self._step_count.masked_fill_(mask, 0)
        self._prev_action.masked_fill_(mask[:, None], 0)
        self.success.masked_fill_(mask, False)
        self.launch("kinematics", self.forward)

    def observe(self, reset, terminal=False):
        def noise(x, std):
            if self.evaluating:
                return x
            return x + (2 * self.random(*x.shape[1:]) - 1) * (std * self.difficulty)

        pose = torch.cat(
            [self.xpos[:, self.sites], xyzw(self.quat[:, self.sites])], 2
        ).flatten(1)
        cloud = rotate(self.q[:, None, 26:], self.points) + self.q[:, None, 23:26]
        frame = torch.cat(
            [
                noise(xyzw(self.q[:, 26:]), 0.03),
                self.goal[:, :3],
                xyzw(self.goal[:, 3:]),
                self._prev_action,
                noise(self.q[:, :23], 0.1),
                noise(self.v[:, :23], 0.2),
                noise(pose, 0.01).clamp(-2, 2),
                self.force.flatten(1).clamp(-20, 20),
                noise(cloud.flatten(1), 0.01).clamp(-2, 2),
            ],
            1,
        )
        h = choose(
            reset, frame[:, None], torch.cat((self.history[:, 1:], frame[:, None]), 1)
        )
        if not terminal:
            self.history = h
        return torch.cat(
            [chunk.flatten(1) for chunk in h.split((4, 7, 23, 23, 23, 35, 12, 192), 2)],
            1,
        )

    def reset(self, *, seed=None, options=None):
        seed = self.seed if seed is None else seed
        self.rng.manual_seed(seed)
        self.randomize()
        key = (self.evaluating, seed)
        if key not in self.banks:
            state = self.rng.get_state()
            self.banks[key] = build_bank(self, self.evaluating, seed)
            self.rng.set_state(state)
        self.bank = self.banks[key]
        self.monitor = Monitor(self, len(self.bank) // 16)
        self.level.fill_(10.0 if self.evaluating else 0.0)
        self.difficulty.fill_(float(self.evaluating))
        self.restart(self._all)
        self.command(self._all)
        self.obs = self.observe(self._all)
        return self.obs, {}

    def score(self, action, abnormal):
        force = self.force.norm(dim=2)

        def grip(t):
            return (force[:, 3] > t) & (force[:, :3] > t).any(1)

        good = grip(0.01)
        pos = self.q[:, 23:26]
        reach = (self.xpos[:, self.sites] - pos[:, None]).norm(dim=2).amax(1)
        dist = (pos - self.goal[:, :3]).norm(dim=1)
        rot = angle(self.q[:, 26:], self.goal[:, 3:])
        errors = torch.stack([dist, rot], 1)
        self.best = torch.where(torch.isinf(self.best), errors, self.best)
        improved = grip(0.1)[:, None] & (errors < self.best - self.threshold)
        self.best = torch.where(improved, errors, self.best)
        r = -0.01 * action.square().sum(1) - 50.0 * abnormal
        r += 0.05 * (1 - torch.tanh(reach / 0.4)) * grip(1.0).float().clamp_min(0.1)
        r += good.float() + 0.025 * (force > 0.01).sum(1) + 5.0 * improved[:, 0]
        pos_term = 1 - torch.tanh(dist / 0.05)
        hit = good & (dist < 0.05)
        if self.reorient:
            r += 10.0 * improved[:, 1]
            hit &= rot < 0.5
            r += 10.0 * good * pos_term * (1 - torch.tanh(rot / 0.5))
        else:
            r += 10.0 * good * pos_term.square()
        self.success |= hit
        return r / 30

    @torch.no_grad()
    def step(self, action):
        self.integrate(self.q[:, :23] + 0.1 * action)
        self.launch("kinematics", self.forward)
        self._prev_action.copy_(action)
        x, y, z = self.q[:, 23:26].unbind(1)
        abnormal = (self.v[:, :23].abs() > self.limits).any(1)
        term = (
            (x < -1.5)
            | (x > 0.5)
            | (y.abs() > 2)
            | (z < 0.3 * (1 - self.difficulty))
            | (z > 2)
            | abnormal
        )
        trunc = self._step_count >= self.max_episode_steps
        done = term | trunc
        reward = self.score(action, abnormal)
        details = {"terminal_observation": self.observe(~self._all, terminal=True)}
        if getattr(self, "record", False):
            details.update(
                state=self._phys_state,
                goal=self.goal.clone(),
                force=self.force.norm(dim=2),
                abnormal=abnormal,
                bottom=self.bottom(),
            )
        self.monitor.update(done, self.success)
        if not self.evaluating:
            self.level.add_(done.float() * (2 * self.success.float() - 1)).clamp_(0, 10)
            frac = self.level.mean() / 10
            self.difficulty.copy_(torch.where(frac < 0.1, self.difficulty, frac))
        self.restart(done)
        self.countdown -= 1 / 30
        self.command(done | (self.countdown <= 0))
        return self.finish(reward, term, trunc, self.observe(done), details)
