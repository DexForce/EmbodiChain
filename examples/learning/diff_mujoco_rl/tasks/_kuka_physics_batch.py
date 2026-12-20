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
"""Share the MuJoCo step workspace between slices of the original PPO batch.

Keep RNG, resets, policy, curriculum, rollouts, sensors, contact settings, and
optimizer vectorized across all lanes. Only independent solver calls are sliced.
"""

from __future__ import annotations

from types import MethodType
import torch
import warp as wp
import mujoco_warp as mjw
from examples.learning.diff_mujoco_rl.tasks._lab_dex import DexEnv, T
from examples.learning.diff_mujoco_rl.tasks._lab_kuka import Kuka


def install(size=2048):
    orig = Kuka.__init__

    def init(e, n, precision, seed, reorient):
        if n <= size:
            return orig(e, n, precision, seed, reorient)
        assert n % size == 0
        make = mjw.make_data

        def make_slice(model, *, nworld, **kw):
            assert nworld == n
            return make(model, nworld=size, **kw)

        mjw.make_data = make_slice
        try:
            orig(e, n, precision, seed, reorient)
        finally:
            mjw.make_data = make
        full_to_small = {}
        for name, y in e._fields.items():
            ref = getattr(e.w, name)
            tmp = torch.empty_like(y[:size])
            setattr(e.w, name, wp.from_torch(tmp, dtype=ref.dtype))
            full_to_small[name] = (y, tmp)
        gravity = torch.zeros_like(e.gravity[:size])
        e.w.opt.gravity = wp.from_torch(gravity, dtype=wp.vec3)
        tmp_force = wp.zeros((size, 4, 3), dtype=wp.float32)
        e.contact_force = tmp_force
        force_view = T(tmp_force)
        for name in ["q", "v", "xpos", "quat"]:
            temp = getattr(e, name)
            setattr(e, name, temp.new_zeros((n,) + temp.shape[1:]))
        q, v, p, r, ctrl = [
            T(getattr(e.d, k)) for k in ["qpos", "qvel", "xpos", "xquat", "ctrl"]
        ]
        # The simulation is time-invariant. Preserve each lane's clock too.
        clock = T(e.d.time)
        time = clock.new_zeros((n,) + clock.shape[1:])
        launch = e.launch

        def run(self, name, fn):
            assert name in ("kinematics", "constants", "step"), name
            for start in range(0, n, size):
                ix = slice(start, start + size)
                for big, small in full_to_small.values():
                    small.copy_(big[ix])
                q.copy_(self.q[ix])
                v.copy_(self.v[ix])
                if name == "step":
                    ctrl.copy_(self._cmd[ix])
                    gravity.copy_(self.gravity[ix])
                    clock.copy_(time[ix])
                self.num_envs = size
                try:
                    launch(name, fn)
                finally:
                    self.num_envs = n
                if name == "kinematics":
                    self.xpos[ix].copy_(p)
                    self.quat[ix].copy_(r)
                if name == "constants":
                    for big, small in full_to_small.values():
                        big[ix].copy_(small)
                if name == "step":
                    self.q[ix].copy_(q)
                    self.v[ix].copy_(v)
                    self.force[ix].copy_(force_view)
                    time[ix].copy_(clock)

        def integrate(self, targets):
            self._cmd = targets
            self.launch("step", self.physics)
            self._step_count += 1

        e.launch = MethodType(run, e)
        e.integrate = MethodType(integrate, e)
        print("Physics workspace lanes", size, "training lanes", n, flush=True)

    Kuka.__init__ = init
