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
"""Batched Lab dexterity rollouts with per-world MJWarp parameters."""

from __future__ import annotations


import os
import re
from pathlib import Path
import numpy as np
import gymnasium as gym
import torch
import torch.nn.functional as F
import mujoco_warp as mjw
import warp as wp

from ._lab_model import _model, _scales
from ..core.base_env import DiffMuJoCoBaseEnv

ASSETS = Path(__file__).parent / "models/dexterity"
T = wp.to_torch


def mul(a, b):
    u, v = a[..., 1:], b[..., 1:]
    w, t = a[..., :1], b[..., :1]
    return torch.cat(
        [
            w * t - (u * v).sum(-1, keepdim=True),
            w * v + t * u + torch.linalg.cross(u, v),
        ],
        -1,
    )


def conj(a):
    return torch.cat((a[..., :1], -a[..., 1:]), -1)


def rotate(q, v):
    cross = torch.linalg.cross(q[..., 1:], v)
    return v + 2 * (q[..., :1] * cross + torch.linalg.cross(q[..., 1:], cross))


def angle(a, b):
    q = mul(a, conj(b))
    return 2 * torch.atan2(q[..., 1:].norm(dim=-1), q[..., 0].abs())


def xyzw(q):
    return q.roll(-1, -1)


def choose(mask, a, b):
    return torch.where(mask.view(-1, *([1] * (b.ndim - 1))), a, b)


class DexEnv(DiffMuJoCoBaseEnv):
    """Forward-only environment. Physical differentiation is not enabled."""

    control_substeps = 8
    dt = 1 / 240
    graph_capture_mode = False
    upstream_contact = False

    def bind(self, xml, n, precision, seed):
        self.device = torch.device("cuda:0")
        wp.init()
        wp.set_device("cuda:0")
        self.num_envs = n
        self.precision_mode = precision
        self.seed = seed
        self.friction_scale = _scales.get()[1]
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        # Opt-in, forward-only runs: contact settings closer to Isaac Lab's Newton scene (elliptic cone,
        # single-point convex contacts, joint dry friction, solver warm start kept between substeps).
        self.upstream_contact = os.getenv("LAB_DEX_CONTACT", "") == "upstream"
        if self.upstream_contact:
            for a, b in (
                ("pyramidal", "elliptic"),
                ('multiccd="enable"', 'multiccd="disable"'),
                ('frictionloss="0"', 'frictionloss="0.01"'),
            ):
                assert a in xml, a
                xml = xml.replace(a, b)
        # Opt-in: robot links do not feel gravity (Isaac Lab's Allegro asset sets disable_gravity).
        if os.getenv("LAB_DEX_GRAVCOMP", "0") == "1":
            xml = re.sub(
                r'<body name="(?!object")([^"]+)"', r'<body name="\1" gravcomp="1"', xml
            )
        m = self.mj_model = _model(xml)
        self.nq, self.nv, self.nu = m.nq, m.nv, m.nu
        self.action_dim = self.nu
        self.obj = m.body("object").id
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(self.action_dim,), dtype=np.float32
        )
        self.w = mjw.put_model(m)
        self.d = mjw.make_data(m, nworld=n, nconmax=256, njmax=512)
        self.q = T(self.d.qpos)
        self.v = T(self.d.qvel)
        self.xpos = T(self.d.xpos)
        self.quat = T(self.d.xquat)
        self._step_count = torch.zeros(n, device=self.device, dtype=torch.long)
        self._prev_action = self.q.new_zeros(n, m.nu)
        self.initial = self.q.new_tensor(m.key_qpos[0])
        self.lo, self.hi = self.q.new_tensor(m.jnt_range[: m.nu]).T
        self._stats = self._step_count.new_zeros(3)
        self.counters = wp.zeros(3, dtype=wp.int32, device="cuda:0")
        self._fields = {}
        self._refs = {}
        self._graphs = {}
        self._warm = {}
        self._all = self._step_count == 0
        self.expand(
            "body_mass body_subtreemass body_inertia body_invweight0 dof_invweight0 geom_friction actuator_gainprm actuator_biasprm"
        )
        anc = np.eye(m.nbody)
        for j in reversed(range(1, m.nbody)):
            anc[:, m.body_parentid[j]] += anc[:, j]
        self.anc = self.q.new_tensor(anc)
        self._mask = self.q.new_tensor(m.geom_bodyid > 0, dtype=torch.bool)
        self._objmask = self.q.new_tensor(
            np.arange(m.nbody) == self.obj, dtype=torch.bool
        )
        self._base_gain = self._refs["actuator_gainprm"][..., 0]
        self._base_kv = -self._refs["actuator_biasprm"][..., 2]
        self._tips = [
            m.body(f"{p}_link_3").id for p in ("index", "middle", "ring", "thumb")
        ]
        self.tips = torch.tensor(self._tips, device=self.device)
        self.palm = m.body("palm_link").id
        self.sim_stream = torch.cuda.Stream()
        self._stream = wp.stream_from_torch(self.sim_stream)

    def expand(self, names):
        for k in names.split():
            ref = getattr(self.w, k)
            orig = T(ref).clone()
            v = orig.expand(self.num_envs, *orig.shape[1:]).contiguous().clone()
            self._refs[k] = orig
            self._fields[k] = v
            setattr(self.w, k, wp.from_torch(v, dtype=ref.dtype))

    def random(self, *shape):
        return torch.rand(
            (self.num_envs, *shape), device=self.device, generator=self.rng
        )

    def random_quat(self):
        return F.normalize(
            torch.randn((self.num_envs, 4), device=self.device, generator=self.rng),
            dim=-1,
        )

    def set_params(self, mask, scale, friction, kp, kd):
        f = self._fields

        def assign(buf, v):
            buf.copy_(choose(mask, v, buf))

        assign(f["body_mass"], scale * self._refs["body_mass"])
        assign(f["body_inertia"], scale[:, :, None] * self._refs["body_inertia"])
        f["body_subtreemass"].copy_(f["body_mass"] @ self.anc)
        assign(
            f["geom_friction"][..., 0],
            torch.where(
                self._mask,
                self.friction_scale * friction,
                self._refs["geom_friction"][..., 0],
            ),
        )
        assign(f["actuator_gainprm"][..., 0], kp * self._base_gain)
        assign(f["actuator_biasprm"][..., 1], -kp * self._base_gain)
        assign(f["actuator_biasprm"][..., 2], -kd * self._base_kv)
        self.launch("constants", self.constants)

    def constants(self):
        mjw.set_const_0(self.w, self.d)

    def launch(self, name, fn):
        self.sim_stream.wait_stream(torch.cuda.current_stream())
        with wp.ScopedStream(self._stream):
            if name in self._graphs:
                wp.capture_launch(self._graphs[name])
            elif name in self._warm:
                with wp.ScopedCapture() as cap:
                    fn()
                self._graphs[name] = cap.graph
                wp.capture_launch(cap.graph)
            else:
                fn()
                self._warm[name] = True

        torch.cuda.current_stream().wait_stream(self.sim_stream)

    def physics(self):
        for _ in range(self.control_substeps):
            if not self.upstream_contact:
                self.d.qacc_warmstart.zero_()
            mjw.step(self.w, self.d)
            wp.launch(
                _capacity,
                dim=self.num_envs,
                inputs=[self.d.nefc, self.d.overflow, self.d.nacon, self.counters],
            )

    def forward(self):
        mjw.kinematics(self.w, self.d)
        mjw.com_pos(self.w, self.d)
        mjw.com_vel(self.w, self.d)

    def integrate(self, targets):
        T(self.d.ctrl).copy_(targets)
        self.launch("step", self.physics)
        self._step_count += 1

    @property
    def _phys_state(self):
        return torch.cat((self.q, self.v), 1)

    def detach_state(self):
        return self.obs

    def _sample_initial_state(self, *args):
        return self.initial.expand(self.num_envs, -1)

    def _action_to_ctrl(self, action):
        return action

    def _compute_obs(self, *args):
        return self.obs

    def _compute_reward_and_done(self, *args, **kwargs):
        raise NotImplementedError

    def finish(self, reward, term, trunc, pre, details):
        self.obs = pre
        details.setdefault("terminal_observation", pre)
        return self.obs, reward, term, trunc, details


@wp.kernel
def _capacity(
    rows: wp.array(dtype=wp.int32),
    overflow: wp.array(dtype=wp.int32),
    nacon: wp.array(dtype=wp.int32),
    out: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    wp.atomic_max(out, 0, rows[i])
    if overflow[i] != 0:
        wp.atomic_add(out, 1, 1)
    if i == 0:
        wp.atomic_max(out, 2, nacon[0])
