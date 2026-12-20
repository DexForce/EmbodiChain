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
"""Step the Lab dexterity environments through the analytic adjoint.

The mixin keeps the forward environment's MJWarp model, per-world parameter
tables, reset and randomization code, and replaces only what has to carry
gradients: the physics step, the observation and the reward.
"""

from __future__ import annotations

from dataclasses import replace

import newton
import torch
import warp as wp
from dexsim.engine.newton_physics import DexUniSolverCfg
from dexsim.engine.newton_physics._pure_mujoco_forest_gpu import (
    PureMuJoCoForestGPUAdjoint,
)
from dexsim.engine.newton_physics.newton_backend import _build_solver

from ..core.base_env import make_adjoint_config
from ._lab_dex import T, _capacity, mul, rotate

__all__: list[str] = []

# Only read while the solver shell is built; the stepped model is the forward
# environment's own MJWarp model.
_SHELL_OPTIONS = {
    "solver": "newton",
    "integrator": "implicitfast",
    "cone": "pyramidal",
    "iterations": 100,
    "ls_iterations": 50,
    "ccd_iterations": 35,
    "tolerance": 1e-6,
    "impratio": 1.0,
    "njmax": 512,
    "nconmax": 256,
    "update_data_interval": 1,
    "enable_multiccd": True,
    "use_mujoco_contacts": True,
}


class GradEnv:
    """Mixin placed before a forward ``DexEnv`` subclass."""

    def bind(self, xml: str, n: int, precision: str, seed: int) -> None:
        super().bind(xml, n, precision, seed)
        src = newton.ModelBuilder()
        src.add_mjcf(xml, enable_self_collisions=True, parse_mujoco_options=False)
        batch = newton.ModelBuilder()
        batch.replicate(src, n)
        shell = _build_solver(
            batch.finalize(device="cuda:0"),
            DexUniSolverCfg(
                mujoco_joints=tuple(range(batch.joint_count)),
                request_body_acceleration=False,
                mujoco_options=dict(_SHELL_OPTIONS),
            ),
            builder=batch,
        )
        inner = shell.mujoco_solver
        inner.mj_model, inner.mjw_model, inner.mjw_data = self.mj_model, self.w, self.d
        config = make_adjoint_config(precision)
        slots = getattr(self, "adjoint_slots", None)
        if slots:
            # Reserve fewer saved gradient contacts only. Leave both physics
            # capacities and all solver settings untouched. Count every contact.
            config = replace(config, max_contacts=slots)
            self.world_counts = wp.zeros(n, dtype=wp.int32, device="cuda:0")
            self.peak_contacts = wp.zeros(1, dtype=wp.int32, device="cuda:0")
        self.adjoint = PureMuJoCoForestGPUAdjoint(shell, self.dt, config=config)
        if self.adjoint.unsupported_collider_pairs:
            raise RuntimeError(str(self.adjoint.unsupported_collider_pairs[:4]))
        self._shell = shell
        self._invalid = torch.zeros(n, device=self.device)
        self._bind_chain()

    def _bind_chain(self) -> None:
        """Tables for the fixed-base hinge chains that end in ``self._tips``."""
        m = self.mj_model
        keep = set()
        for b in self._tips:
            while b:
                keep.add(int(b))
                b = int(m.body_parentid[b])
        self._chain = []
        new = self.q.new_tensor
        for b in sorted(keep):
            count = int(m.body_jntnum[b])
            j = int(m.body_jntadr[b])
            assert count == 0 or (count == 1 and m.jnt_type[j] == 3)
            self._chain.append(
                (
                    b,
                    int(m.body_parentid[b]),
                    new(m.body_pos[b])[None],
                    new(m.body_quat[b])[None],
                    (
                        None
                        if not count
                        else (
                            int(m.jnt_qposadr[j]),
                            int(m.jnt_dofadr[j]),
                            new(m.jnt_pos[j])[None],
                            new(m.jnt_axis[j])[None],
                        )
                    ),
                )
            )
        self._identity = new([1.0, 0.0, 0.0, 0.0])
        self._ipos = new(m.body_ipos[self._tips])[None]

    def tip_kinematics(self, q: torch.Tensor, v: torch.Tensor):
        """Pose of the tip bodies and velocity of their centers of mass."""
        zero = q.new_zeros(q.shape[0], 3)
        one = self._identity.expand(q.shape[0], 4)
        frames = {0: (zero, one, zero, zero)}
        cross = torch.linalg.cross
        for b, parent, offset, turn, joint in self._chain:
            p0, q0, w, u0 = frames[parent]
            p = p0 + rotate(q0, offset.expand_as(p0))
            r = mul(q0, turn.expand_as(q0))
            u = u0 + cross(w, p - p0)
            if joint is not None:
                qadr, dadr, jpos, axis = joint
                arm = jpos.expand_as(p)
                anchor = p + rotate(r, arm)
                u = u + cross(w, anchor - p)
                w = w + rotate(r, axis.expand_as(p)) * v[:, dadr, None]
                half = 0.5 * q[:, qadr, None]
                r = mul(r, torch.cat((half.cos(), half.sin() * axis), 1))
                p = anchor - rotate(r, arm)
                u = u + cross(w, p - anchor)
            frames[b] = (p, r, w, u)
        p, r, w, u = (torch.stack(a, 1) for a in zip(*(frames[b] for b in self._tips)))
        return p, r, u + cross(w, rotate(r, self._ipos.expand_as(p))), w

    def _count(self) -> None:
        wp.launch(
            _capacity,
            dim=self.num_envs,
            inputs=[self.d.nefc, self.d.overflow, self.d.nacon, self.counters],
        )

        if getattr(self, "adjoint_slots", None):
            self.world_counts.zero_()
            wp.launch(
                _peak_contacts,
                dim=self.d.naconmax,
                inputs=[
                    self.d.nacon,
                    self.d.contact.worldid,
                    self.world_counts,
                    self.peak_contacts,
                    self.counters,
                    self.adjoint_slots,
                ],
            )

    def _step_params(self) -> dict[str, torch.Tensor]:
        f = self._fields
        return dict(
            body_mass=f["body_mass"][:, 1:].contiguous(),
            geom_friction=f["geom_friction"][:, :, 0].contiguous(),
            actuator_kp=f["actuator_gainprm"][:, :, 0].contiguous(),
            actuator_kv=(-f["actuator_biasprm"][:, :, 2]).contiguous(),
        )

    def refresh(self) -> None:
        """Hand the per-world tables written by a reset to the adjoint."""
        self._params = self._step_params()
        # Engines without the model sync take the per-world tables through the step parameters only.
        sync = getattr(self.adjoint, "sync_model_from_mjwarp", None)
        if sync is not None:
            sync()

    def begin(self) -> None:
        """Start differentiable state from the buffers a full reset filled."""
        self._x = torch.cat((self.q, self.v), 1).clone()
        self._prev = torch.zeros_like(self._prev_action)
        self._last_con_out = self._x.new_zeros(
            self.num_envs, self.adjoint.max_contacts, 17
        )
        self.refresh()

    def advance(self, ctrl: torch.Tensor):
        """Run one control step and mirror the result in the MJWarp buffers."""
        x, total = self._x, None
        warm = T(self.d.qacc_warmstart)
        for _ in range(self.control_substeps):
            warm.zero_()
            x, contact = self.adjoint.step(x, ctrl, None, params=self._params)
            self._invalid += 1.0 - self.adjoint.last_adjoint_valid.float()
            if self.graph_capture_mode:
                with wp.ScopedStream(
                    self.adjoint._warp_stream, sync_enter=False, sync_exit=False
                ):
                    self._count()
            else:
                self.launch("capacity", self._count)
            total = contact if total is None else total + contact
        with torch.no_grad():
            self.q.copy_(x[:, : self.nq])
            self.v.copy_(x[:, self.nq :])
        self._step_count += 1
        return x, total / self.control_substeps

    def settle(self, x, contact, action, done):
        """Swap in the reset lanes and return the next observation."""
        fresh = torch.cat((self.q, self.v), 1)
        lane = done[:, None]
        self._x = torch.where(lane, fresh, x)
        self._prev = torch.where(lane, torch.zeros_like(action), action)
        self._last_con_out = torch.where(
            done[:, None, None], torch.zeros_like(contact), contact
        )
        # Graph replay is supported on the default, constant-physics preset.
        if not self.graph_capture_mode and bool(done.any()):
            self.refresh()
        return self.features(self._x, self._prev)

    @property
    def _phys_state(self) -> torch.Tensor:
        return self._x

    def observe(self) -> torch.Tensor:
        return self.features(torch.cat((self.q, self.v), 1), self._prev_action)

    def detach_state(self) -> torch.Tensor:
        self._x = self._x.detach()
        self._prev = self._prev.detach()
        self._last_con_out = self._last_con_out.detach()
        self.obs = self.features(self._x, self._prev)
        return self.obs

    def reset(self, *, seed=None, options=None):
        with torch.no_grad():
            super().reset(seed=seed, options=options)
        self.begin()
        self.obs = self.features(self._x, self._prev)
        return self.obs, {}


@wp.kernel
def _peak_contacts(
    count: wp.array(dtype=wp.int32),
    world: wp.array(dtype=wp.int32),
    per_env: wp.array(dtype=wp.int32),
    peak: wp.array(dtype=wp.int32),
    capacity: wp.array(dtype=wp.int32),
    slots: int,
):
    i = wp.tid()
    if i < count[0]:
        n = wp.atomic_add(per_env, world[i], 1) + 1
        wp.atomic_max(peak, 0, n)
        if n > slots:
            wp.atomic_add(capacity, 1, 1)
