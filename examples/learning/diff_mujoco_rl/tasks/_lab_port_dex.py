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
"""Static-parameter variant of the Lab dexterity binding for the port tasks.

Use the Lab contact budgets rather than over-allocating an Allegro-sized
adjoint tape in every environment and at every substep. Retain per-world tables
for the engine parameter staging path, with identical nominal values.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import warp as wp
import mujoco_warp as mjw
from ._lab_dex import DexEnv, T
from ._lab_model import _model

__all__: list[str] = ["PortDex"]


class PortDex(DexEnv):
    nconmax = 64
    njmax = 256

    def bind(self, xml: str, n: int, precision: str, seed: int) -> None:
        self.device = torch.device("cuda:0")
        wp.init()
        wp.set_device("cuda:0")
        self.num_envs = n
        self.precision_mode = precision
        self.seed = seed
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        m = self.mj_model = _model(xml)
        self.nq, self.nv, self.nu = m.nq, m.nv, m.nu
        self.single_observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            -1.0, 1.0, shape=(self.action_dim,), dtype=np.float32
        )
        self.w = mjw.put_model(m)
        self.d = mjw.make_data(m, nworld=n, nconmax=self.nconmax, njmax=self.njmax)
        self.q, self.v = T(self.d.qpos), T(self.d.qvel)
        self._refs, self._fields = {}, {}
        self.expand(
            "body_mass body_subtreemass body_inertia body_invweight0 dof_invweight0 geom_friction actuator_gainprm actuator_biasprm"
        )
        self.initial = self.q.new_tensor(m.key_qpos[0] if m.nkey else m.qpos0)
        self.lo, self.hi = self.q.new_tensor(m.jnt_range[: m.nu]).T
        self._step_count = torch.zeros(n, device=self.device, dtype=torch.long)
        self._prev_action = self.q.new_zeros(n, self.action_dim)
        self.counters = wp.zeros(3, dtype=wp.int32, device="cuda:0")
        self._graphs, self._warm = {}, {}
        self.sim_stream = torch.cuda.Stream()
        self._stream = wp.stream_from_torch(self.sim_stream)
