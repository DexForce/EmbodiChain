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

"""Read-only public view over DexUni differentiable rigid-body dynamics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import (
        DifferentiableContactView,
        FunctionalSolverState,
    )

__all__ = ["DifferentiableDynamicsView"]


class DifferentiableDynamicsView:
    """Public read-only handle for indexing and reading differentiable MuJoCo state.

    Isolates task implementations from DexSim and MuJoCo private solver objects
    while keeping all tensor accessors differentiable and CUDA-Graph-safe.
    """

    def __init__(
        self,
        service: Any,
        num_envs: int,
        *,
        controlled_joints: Sequence[str] = (),
    ) -> None:
        adjoint = getattr(service, "adjoint", None)
        mj_model = getattr(adjoint, "_model", None)
        if mj_model is None:
            raise RuntimeError(
                "DifferentiableDynamicsView requires a prepared DexUni pure_mujoco adjoint."
            )
        self._service = service
        self._adjoint = adjoint
        self._inner = getattr(adjoint, "_inner", None)
        self._mj_model = mj_model
        self._num_envs = int(num_envs)
        self._device = torch.device(service.device)
        self._nq = int(mj_model.nq)
        self._nv = int(mj_model.nv)
        self._nu = int(mj_model.nu)
        self._num_movable_bodies = max(int(mj_model.nbody) - 1, 0)
        self._actuator_names = tuple(service.param_spec.actuator_names)
        self._controlled_joints = tuple(controlled_joints)
        self._qpos0 = torch.as_tensor(
            np.asarray(mj_model.qpos0, dtype=np.float32), device=self._device
        ).clone()

        self._bodies_per_world: int | None = None
        self._body_to_newton_local: tuple[int, ...] | None = None
        if self._inner is not None and hasattr(self._inner, "model"):
            total_bodies = int(self._inner.model.body_count)
            if self._num_envs > 0 and total_bodies % self._num_envs == 0:
                self._bodies_per_world = total_bodies // self._num_envs
                raw_map = self._inner.mjc_body_to_newton.numpy()[0]
                self._body_to_newton_local = tuple(
                    int(raw_map[b]) % self._bodies_per_world
                    for b in range(len(raw_map))
                )

        self._world_origin_cache: dict[int, torch.Tensor] = {}

        # Index native position actuators (biasprm[:, 1] < 0) by MuJoCo joint id.
        pos_acts_by_jid: dict[int, list[int]] = {}
        for act_idx in range(self._nu):
            if float(mj_model.actuator_biasprm[act_idx, 1]) < 0.0:
                jid = int(mj_model.actuator_trnid[act_idx, 0])
                pos_acts_by_jid.setdefault(jid, []).append(act_idx)
        self._pos_acts_by_jid = pos_acts_by_jid

    @property
    def num_envs(self) -> int:
        """Number of parallel environments."""
        return self._num_envs

    @property
    def device(self) -> torch.device:
        """Device hosting functional dynamics tensors."""
        return self._device

    @property
    def nq(self) -> int:
        """Generalized position coordinate dimension per world."""
        return self._nq

    @property
    def nv(self) -> int:
        """Generalized velocity dimension per world."""
        return self._nv

    @property
    def nu(self) -> int:
        """Total native actuator count per world."""
        return self._nu

    @property
    def num_movable_bodies(self) -> int:
        """Number of movable MuJoCo bodies per world (excluding worldbody)."""
        return self._num_movable_bodies

    @property
    def bodies_per_world(self) -> int:
        """Number of Newton bodies per environment in ``state.physical['body_q']``."""
        if self._bodies_per_world is None:
            raise RuntimeError(
                "Per-world Newton body mapping is unavailable on this dynamics backend."
            )
        return self._bodies_per_world

    @property
    def actuator_names(self) -> tuple[str, ...]:
        """Native actuator names in solver order."""
        return self._actuator_names

    @property
    def controlled_joints(self) -> tuple[str, ...]:
        """Controlled joint names declared via ``DifferentiationCfg.controlled_joints``."""
        return self._controlled_joints

    @property
    def qpos0(self) -> torch.Tensor:
        """Detached default generalized coordinates ``(nq,)`` on ``device``."""
        return self._qpos0.clone()

    def _resolve_id(self, obj_type: int, count: int, name: str, kind: str) -> int:
        import mujoco

        mj_model = self._mj_model
        exact = int(mujoco.mj_name2id(mj_model, obj_type, name))
        if exact >= 0:
            return exact
        matches = [
            idx
            for idx in range(count)
            if (full := mujoco.mj_id2name(mj_model, obj_type, idx) or "") == name
            or full.endswith(f"_{name}")
            or full.endswith(f"/{name}")
            or f"/{name}_" in full
        ]
        if len(matches) != 1:
            names = [mujoco.mj_id2name(mj_model, obj_type, i) for i in range(count)]
            raise KeyError(
                f"Expected unique MuJoCo {kind} matching {name!r}, "
                f"found {matches} in {names}."
            )
        return matches[0]

    def _joint_id(self, name: str) -> int:
        import mujoco

        return self._resolve_id(
            int(mujoco.mjtObj.mjOBJ_JOINT),
            int(self._mj_model.njnt),
            name,
            "joint",
        )

    def _body_id(self, name: str) -> int:
        import mujoco

        return self._resolve_id(
            int(mujoco.mjtObj.mjOBJ_BODY),
            int(self._mj_model.nbody),
            name,
            "body",
        )

    def _position_actuator_index(self, joint_name: str) -> int:
        jid = self._joint_id(joint_name)
        acts = self._pos_acts_by_jid.get(jid, ())
        if len(acts) != 1:
            raise ValueError(
                f"Expected a unique position actuator (biasprm[:, 1] < 0) for "
                f"joint {joint_name!r}, found indices {list(acts)}."
            )
        return acts[0]

    def joint_qpos_index(self, name: str) -> int:
        """Return the scalar ``qpos`` address of a named joint."""
        return int(self._mj_model.jnt_qposadr[self._joint_id(name)])

    def joint_qpos_indices(self, names: Sequence[str]) -> torch.Tensor:
        """Return a 1-D ``torch.long`` tensor of ``qpos`` addresses on ``device``."""
        return torch.tensor(
            [self.joint_qpos_index(name) for name in names],
            dtype=torch.long,
            device=self._device,
        )

    def joint_dof_index(self, name: str) -> int:
        """Return the scalar ``qvel`` / DOF address of a named joint."""
        return int(self._mj_model.jnt_dofadr[self._joint_id(name)])

    def joint_dof_indices(self, names: Sequence[str]) -> torch.Tensor:
        """Return a 1-D ``torch.long`` tensor of DOF addresses on ``device``."""
        return torch.tensor(
            [self.joint_dof_index(name) for name in names],
            dtype=torch.long,
            device=self._device,
        )

    def joint_limits(self, names: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(low, high)`` float32 joint range tensors on ``device``."""
        jids = [self._joint_id(name) for name in names]
        low = torch.tensor(
            [float(self._mj_model.jnt_range[jid, 0]) for jid in jids],
            dtype=torch.float32,
            device=self._device,
        )
        high = torch.tensor(
            [float(self._mj_model.jnt_range[jid, 1]) for jid in jids],
            dtype=torch.float32,
            device=self._device,
        )
        return low, high

    def position_actuator_indices(self, joint_names: Sequence[str]) -> tuple[int, ...]:
        """Resolve native position-actuator slot indices for ``joint_names``."""
        return tuple(self._position_actuator_index(name) for name in joint_names)

    def position_actuator_limits(
        self, joint_names: Sequence[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(low, high)`` control limits for position-actuated joints.

        Uses ``actuator_ctrlrange`` when the actuator is control-limited and
        falls back to the joint's ``jnt_range`` otherwise.
        """
        mj_model = self._mj_model
        lows: list[float] = []
        highs: list[float] = []
        for name in joint_names:
            jid = self._joint_id(name)
            act_idx = self._position_actuator_index(name)
            if bool(mj_model.actuator_ctrllimited[act_idx]):
                lows.append(float(mj_model.actuator_ctrlrange[act_idx, 0]))
                highs.append(float(mj_model.actuator_ctrlrange[act_idx, 1]))
            else:
                lows.append(float(mj_model.jnt_range[jid, 0]))
                highs.append(float(mj_model.jnt_range[jid, 1]))
        return (
            torch.tensor(lows, dtype=torch.float32, device=self._device),
            torch.tensor(highs, dtype=torch.float32, device=self._device),
        )

    def joint_position_stiffness(self, name: str) -> float:
        """Return the position-drive proportional stiffness ``kp`` of a joint."""
        act_idx = self._position_actuator_index(name)
        return float(-self._mj_model.actuator_biasprm[act_idx, 1])

    def free_joint_addresses(
        self, body_name: str | None = None
    ) -> tuple[int, int, int]:
        """Return ``(qpos_adr, dof_adr, local_body_index)`` for a free joint.

        When ``body_name`` is omitted, the model must contain exactly one free
        joint. When provided, resolves the named body and validates that it
        owns a free joint.
        """
        import mujoco

        mj_model = self._mj_model
        free_type = int(mujoco.mjtJoint.mjJNT_FREE)
        if body_name is None:
            free_jids = [
                j
                for j in range(int(mj_model.njnt))
                if int(mj_model.jnt_type[j]) == free_type
            ]
            if len(free_jids) != 1:
                raise RuntimeError(
                    f"Expected 1 free joint when body_name is omitted, found {len(free_jids)}."
                )
            jid = free_jids[0]
            mj_bid = int(mj_model.jnt_bodyid[jid])
        else:
            mj_bid = self._body_id(body_name)
            jnt_num = int(mj_model.body_jntnum[mj_bid])
            jid = int(mj_model.body_jntadr[mj_bid])
            if jnt_num < 1 or int(mj_model.jnt_type[jid]) != free_type:
                raise ValueError(
                    f"Body {body_name!r} does not have a free joint (jnt_num={jnt_num})."
                )
        local_body = (
            self._body_to_newton_local[mj_bid]
            if self._body_to_newton_local is not None
            else mj_bid - 1
        )
        return (
            int(mj_model.jnt_qposadr[jid]),
            int(mj_model.jnt_dofadr[jid]),
            local_body,
        )

    def body_local_index(self, name: str) -> int:
        """Return the per-world Newton body index for ``name``."""
        if self._body_to_newton_local is None:
            raise RuntimeError(
                "Per-world Newton body mapping is unavailable on this dynamics backend."
            )
        return self._body_to_newton_local[self._body_id(name)]

    def body_local_indices(self, names: Sequence[str]) -> torch.Tensor:
        """Return a 1-D ``torch.long`` tensor of per-world Newton body indices."""
        return torch.tensor(
            [self.body_local_index(name) for name in names],
            dtype=torch.long,
            device=self._device,
        )

    def body_wrench_slot(self, name: str) -> int:
        """Return the movable-body slot index into the ``wrench`` tensor."""
        slot = self._body_id(name) - 1
        if slot < 0 or slot >= self._num_movable_bodies:
            raise ValueError(
                f"Body {name!r} is not a movable body (wrench slot {slot})."
            )
        return slot

    def body_mass(self, name: str) -> float:
        """Return the scalar mass (kg) of the named MuJoCo body."""
        return float(self._mj_model.body_mass[self._body_id(name)])

    def world_origins(self, mocap_index: int = 0) -> torch.Tensor:
        """Return per-world ``(num_envs, 3)`` base origin offsets on ``device``.

        For fixed-base articulations lowered to mocap roots (``nmocap > 0``),
        reads each world's ``mocap_pos[:, mocap_index]``. When the scene has no
        mocap bodies and ``mocap_index == 0``, returns zeros.
        """
        cached = self._world_origin_cache.get(mocap_index)
        if cached is not None:
            return cached
        nmocap = int(getattr(self._mj_model, "nmocap", 0))
        if nmocap > mocap_index and self._inner is not None:
            origins = torch.as_tensor(
                self._inner.mjw_data.mocap_pos.numpy()[:, mocap_index],
                dtype=torch.float32,
                device=self._device,
            ).clone()
        elif nmocap == 0 and mocap_index == 0:
            origins = torch.zeros(
                (self._num_envs, 3), dtype=torch.float32, device=self._device
            )
        else:
            raise IndexError(
                f"Requested mocap_index={mocap_index} for scene with nmocap={nmocap}."
            )
        self._world_origin_cache[mocap_index] = origins
        return origins

    def mujoco_state(self, state: FunctionalSolverState) -> torch.Tensor:
        """Return the differentiable ``(num_envs, nq + nv)`` MuJoCo state tensor."""
        return state.history["mujoco_state"]

    def qpos(self, state: FunctionalSolverState) -> torch.Tensor:
        """Return differentiable generalized positions ``(num_envs, nq)``."""
        return state.history["mujoco_state"][:, : self._nq]

    def qvel(self, state: FunctionalSolverState) -> torch.Tensor:
        """Return differentiable generalized velocities ``(num_envs, nv)``."""
        return state.history["mujoco_state"][:, self._nq :]

    def empty_mujoco_state(
        self, batch_size: int | None = None, *, use_qpos0: bool = False
    ) -> torch.Tensor:
        """Allocate a detached zero ``(B, nq + nv)`` buffer, optionally seeded with ``qpos0``."""
        count = self._num_envs if batch_size is None else int(batch_size)
        st = torch.zeros(
            (count, self._nq + self._nv), dtype=torch.float32, device=self._device
        )
        if use_qpos0:
            st[:, : self._nq] = self._qpos0.unsqueeze(0)
        return st

    def body_poses(
        self,
        state: FunctionalSolverState,
        bodies: int | str | Sequence[int | str] | torch.Tensor,
        *,
        origin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return differentiable ``(pos, quat_xyzw)`` for one or more bodies.

        Args:
            state: Current functional solver state.
            bodies: Single body index/name or sequence/tensor of per-world local
                body indices.
            origin: Optional ``(num_envs, 3)`` per-world origin offset subtracted
                from world positions.

        Returns:
            ``(pos, quat_xyzw)`` shaped ``(B, 3)`` / ``(B, 4)`` for a single
            body, or ``(B, K, 3)`` / ``(B, K, 4)`` for multiple bodies.
        """
        body_q = state.physical["body_q"].reshape(
            self._num_envs, self.bodies_per_world, 7
        )
        if isinstance(bodies, str):
            sel: int | torch.Tensor = self.body_local_index(bodies)
        elif isinstance(bodies, int):
            sel = bodies
        elif isinstance(bodies, torch.Tensor):
            sel = bodies
        else:
            sel = torch.tensor(
                [
                    self.body_local_index(b) if isinstance(b, str) else int(b)
                    for b in bodies
                ],
                dtype=torch.long,
                device=self._device,
            )
        selected = body_q[:, sel]
        pos = selected[..., :3]
        if origin is not None:
            if pos.ndim == 3 and origin.ndim == 2:
                pos = pos - origin.unsqueeze(1)
            else:
                pos = pos - origin
        return pos, selected[..., 3:7]

    def body_velocities(
        self,
        state: FunctionalSolverState,
        bodies: int | str | Sequence[int | str] | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return differentiable ``(lin_vel, ang_vel)`` for one or more bodies.

        Args:
            state: Current functional solver state.
            bodies: Single body index/name or sequence/tensor of per-world local
                body indices.

        Returns:
            ``(lin_vel, ang_vel)`` shaped ``(B, 3)`` / ``(B, 3)`` for a single
            body, or ``(B, K, 3)`` / ``(B, K, 3)`` for multiple bodies.
        """
        body_qd = state.physical["body_qd"].reshape(
            self._num_envs, self.bodies_per_world, 6
        )
        if isinstance(bodies, str):
            sel: int | torch.Tensor = self.body_local_index(bodies)
        elif isinstance(bodies, int):
            sel = bodies
        elif isinstance(bodies, torch.Tensor):
            sel = bodies
        else:
            sel = torch.tensor(
                [
                    self.body_local_index(b) if isinstance(b, str) else int(b)
                    for b in bodies
                ],
                dtype=torch.long,
                device=self._device,
            )
        selected = body_qd[:, sel]
        return selected[..., :3], selected[..., 3:6]

    def adjoint_valid(self, state: FunctionalSolverState) -> torch.Tensor:
        """Return per-environment ``(num_envs,)`` boolean adjoint validity mask.

        Args:
            state: Functional solver state produced by a differentiable step.

        Returns:
            Boolean tensor of shape ``(num_envs,)`` on ``device``. Defaults to
            all ``True`` when the solver does not emit ``adjoint_valid`` history.
        """
        raw = state.history.get("adjoint_valid")
        if raw is None:
            return torch.ones((self._num_envs,), dtype=torch.bool, device=self._device)
        return raw.to(device=self._device, dtype=torch.bool)

    def body_wrench_tensor(self, body: int | str, wrench: torch.Tensor) -> torch.Tensor:
        """Pack a ``(B, 6)`` wrench onto ``body``'s slot in ``(B, num_movable_bodies, 6)``."""
        slot = self.body_wrench_slot(body) if isinstance(body, str) else int(body)
        if slot < 0 or slot >= self._num_movable_bodies:
            raise IndexError(
                f"Wrench slot {slot} out of bounds for {self._num_movable_bodies} movable bodies."
            )
        zeros = torch.zeros_like(wrench)
        return torch.stack(
            [
                wrench if idx == slot else zeros
                for idx in range(self._num_movable_bodies)
            ],
            dim=1,
        )

    def zero_targets(
        self,
        batch_size: int | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return a zero ``(B, nu)`` native actuator target tensor on ``device``."""
        count = self._num_envs if batch_size is None else int(batch_size)
        return torch.zeros((count, self._nu), dtype=dtype, device=self._device)

    @staticmethod
    def contacts(state: FunctionalSolverState) -> DifferentiableContactView:
        """Return the differentiable contact view associated with ``state``."""
        from dexsim.engine.newton_physics import DifferentiableContactView

        return DifferentiableContactView.from_state(state)
