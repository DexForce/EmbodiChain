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

"""Scene-owned fixed constraints with one independent state row per arena."""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from embodichain.utils.math import (
    axis_angle_from_quat,
    pose_inv,
    trans_matrix_to_xyz_quat,
)
from ..common import _validated_env_ids

if TYPE_CHECKING:
    from ..cfg import RigidConstraintCfg
    from ..sim_manager import SimulationManager
    from .articulation import Articulation
    from .backends.constraint.base import ConstraintView
    from .rigid_object import RigidObject

__all__ = ["RigidConstraint", "RigidConstraintData"]

_Ids = Sequence[int] | torch.Tensor | None


def _frame(value: np.ndarray | None, count: int, device: torch.device) -> torch.Tensor:
    matrix = (
        torch.eye(4, dtype=torch.float32, device=device)
        if value is None
        else torch.as_tensor(value, dtype=torch.float32, device=device)
    )
    return matrix.expand(count, 4, 4)


class RigidConstraintData:
    """Dense snapshots in arena order, including inactive rows.

    All poses use metres and xyzw quaternions. The two local frames define
    the constraint target. Read ``active`` to mask inactive rows in observations.
    """

    def __init__(self, view: ConstraintView, frames: torch.Tensor) -> None:
        self._view = view
        # Rollout events can create these buffers under inference mode. Reset
        # and scene teardown must also be able to update them outside that scope.
        with torch.inference_mode(False):
            self._frames = frames.detach().clone()
            self._active = torch.zeros(
                len(frames), dtype=torch.bool, device=frames.device
            )

    @property
    def active(self) -> torch.Tensor:
        """Enabled mask of shape (N,), independent of native handle validity."""
        return self._active.clone()

    @property
    def local_pose_a(self) -> torch.Tensor:
        """Constraint frame in body A coordinates, shape (N, 7)."""
        return trans_matrix_to_xyz_quat(self._frames[:, 0])

    @property
    def local_pose_b(self) -> torch.Tensor:
        """Constraint frame in body B coordinates, shape (N, 7)."""
        return trans_matrix_to_xyz_quat(self._frames[:, 1])

    def _relative(self) -> torch.Tensor:
        a, b = self._view.poses()
        return pose_inv(a) @ b

    @property
    def relative_pose(self) -> torch.Tensor:
        """Live pose of body B in body A coordinates, shape (N, 7)."""
        return trans_matrix_to_xyz_quat(self._relative())

    def _residual(self) -> torch.Tensor:
        return pose_inv(self._frames[:, 0]) @ self._relative() @ self._frames[:, 1]

    @property
    def pose_error(self) -> torch.Tensor:
        """Frame B in frame A, shape (N, 6), translation [m] and rotation vector [rad]."""
        pose = trans_matrix_to_xyz_quat(self._residual())
        return torch.cat((pose[:, :3], axis_angle_from_quat(pose[:, 3:])), dim=-1)


class RigidConstraint:
    """A stable scene declaration with independently activatable arenas.

    Use :meth:`SimulationManager.add_rigid_constraint` and prepare the scene.
    The legacy constructor also accepts an existing batch of native handles.
    """

    def __init__(
        self,
        cfg: RigidConstraintCfg,
        constraint_handles: list[Any] | None = None,
        rigid_object_a: RigidObject | Articulation | None = None,
        rigid_object_b: RigidObject | Articulation | None = None,
        device: torch.device = torch.device("cpu"),
        *,
        manager: SimulationManager | None = None,
        view: ConstraintView | None = None,
        on_demand: bool = False,
    ) -> None:
        self.cfg = cfg
        self._uid = cfg.name
        self._initial_enabled = cfg.enabled
        self._on_demand = on_demand
        self.rigid_object_a = rigid_object_a
        self.rigid_object_b = rigid_object_b
        self.device = device
        self._manager = weakref.ref(manager) if manager is not None else None
        self._view = view
        self._handles = constraint_handles if constraint_handles is not None else []
        self._count = manager.num_envs if manager is not None else len(self._handles)
        self._data: RigidConstraintData | None = None
        self._revision: int | None = None
        self._closed = False

    @property
    def uid(self) -> str:
        """Name within the manager's constraint registry."""
        return self._uid

    @property
    def num_envs(self) -> int:
        """Number of arenas, including inactive ones."""
        return self._count

    @property
    def is_bound(self) -> bool:
        """Whether the scene has bound this declaration to a live view."""
        return self._data is not None and not self._closed and self._view.is_ready

    @property
    def data(self) -> RigidConstraintData:
        """Dense device state available after preparation."""
        if not self.is_bound:
            raise RuntimeError(f"Constraint {self.uid!r} needs a live, prepared scene.")
        return self._data

    @property
    def constraint_handles(self) -> list[Any]:
        """Compatibility handles with None for every inactive arena."""
        if self._manager is None:
            return self._handles
        return self._view.handles(self) if self.is_bound else [None] * self.num_envs

    def _has_active(self) -> bool:
        return self.is_bound and bool(self.data._active.any())

    def _matches_endpoints(self, cfg: RigidConstraintCfg) -> bool:
        return self.cfg.body_a == cfg.body_a and self.cfg.body_b == cfg.body_b

    def _matches_solver_params(
        self, cfg: RigidConstraintCfg, *, allow_omitted: bool = False
    ) -> bool:
        if (
            not allow_omitted or cfg.newton_solref is not None
        ) and self.cfg.newton_solref != cfg.newton_solref:
            return False
        if (
            not allow_omitted or cfg.newton_solimp is not None
        ) and self.cfg.newton_solimp != cfg.newton_solimp:
            return False
        return True

    def _indices(self, env_ids: _Ids) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        if isinstance(env_ids, torch.Tensor):
            if env_ids.dtype == torch.bool:
                if env_ids.shape != (self.num_envs,):
                    raise ValueError("Constraint masks must have shape (num_envs,).")
                return env_ids.to(self.device).nonzero(as_tuple=True)[0]
            if env_ids.ndim != 1 or env_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    "Constraint env_ids must be a vector of integer indices."
                )
            ids = env_ids.to(device=self.device, dtype=torch.long)
            if (
                bool(((ids < 0) | (ids >= self.num_envs)).any())
                or ids.unique().numel() != ids.numel()
            ):
                raise ValueError("Constraint env_ids must be unique and in range.")
            return ids
        return torch.tensor(
            _validated_env_ids(env_ids, self.num_envs),
            device=self.device,
            dtype=torch.long,
        )

    def _targets(
        self, cfg: RigidConstraintCfg, ids: torch.Tensor, *, capture: bool
    ) -> torch.Tensor:
        a = (
            self._initial[ids, 0]
            if capture
            else _frame(cfg.local_frame_a, self.num_envs, self.device)[ids]
        )
        if capture or cfg.local_frame_b is None:
            pose_a, pose_b = self._view.poses(ids)
            b = pose_inv(pose_b) @ pose_a @ a
        else:
            b = _frame(cfg.local_frame_b, self.num_envs, self.device)[ids]
        return torch.stack((a, b), dim=1)

    def _bind(self, revision: int) -> None:
        """Capture defaults once. Rebuilds replay live targets without recapturing."""
        if self._revision == revision:
            return
        ids = self._indices(None)
        if self._data is None:
            self._initial = self._targets(self.cfg, ids, capture=False)
            self._data = RigidConstraintData(self._view, self._initial)
            try:
                # The first create() activates only its selection. The enabled
                # flag still defines subsequent resets for all arenas.
                if self._initial_enabled and not self._on_demand:
                    self.reset()
            except Exception:
                self._data = None
                raise
        else:
            self._view.write(ids, self.data._active, self.data._frames)
        self._revision = revision

    def _apply(
        self, ids: torch.Tensor, active: torch.Tensor, frames: torch.Tensor
    ) -> None:
        if not ids.numel():
            return
        self._view.write(ids, active, frames)
        self.data._frames[ids] = frames
        self.data._active[ids] = active

    def _activate(
        self, ids: torch.Tensor, cfg: RigidConstraintCfg, *, capture: bool
    ) -> None:
        if ids.numel():
            frames = self._targets(cfg, ids, capture=capture)
            self._apply(ids, torch.ones_like(ids, dtype=torch.bool), frames)

    def attach(self, env_ids: _Ids = None) -> None:
        """Capture the current relative pose and activate previously inactive arenas.

        Args:
            env_ids: Arena indices or a full boolean mask. Omit for all arenas.
        """
        ids = self._indices(env_ids)
        self._activate(ids[~self.data._active[ids]], self.cfg, capture=True)

    def enable(self, env_ids: _Ids = None) -> None:
        """Activate inactive arenas with their initially configured frames.

        Args:
            env_ids: Arena indices or a full boolean mask. Omit for all arenas.
        """
        self.set_enabled(True, env_ids)

    def detach(self, env_ids: _Ids = None) -> None:
        """Release selected arenas without deleting the definition.

        Args:
            env_ids: Arena indices or a full boolean mask. Omit for all arenas.
        """
        self.set_enabled(False, env_ids)

    def set_enabled(self, enabled: bool | torch.Tensor, env_ids: _Ids = None) -> None:
        """Apply a boolean command per selected arena. Unchanged rows keep their frames.

        Args:
            enabled: Boolean scalar or vector in selection order. Rising edges
                use the initially configured frames. Use attach for a fresh capture.
            env_ids: Arena indices or a full boolean mask. Omit for all arenas.
        """
        ids = self._indices(env_ids)
        target = torch.as_tensor(enabled, device=self.device)
        if target.dtype != torch.bool or target.shape not in ((), ids.shape):
            raise ValueError("Expected a bool or one boolean per selected arena.")
        target = target.expand_as(ids)
        changed = self.data._active[ids] != target
        ids, target = ids[changed], target[changed]
        self._apply(ids, target, self._initial[ids])

    def reset(self, env_ids: _Ids = None) -> None:
        """Restore the initial frames and activation state without moving bodies.

        Args:
            env_ids: Arena indices or a full boolean mask. Omit for all arenas.
        """
        ids = self._indices(env_ids)
        active = self.data._active
        if not self._initial_enabled:
            ids = ids[active[ids]]
        self._apply(
            ids,
            torch.full_like(ids, self._initial_enabled, dtype=torch.bool),
            self._initial[ids],
        )

    def get_name(self, env_id: int) -> str:
        """Return the legacy per-arena constraint name.

        Args:
            env_id: Arena index.

        Returns:
            The base name with an index suffix for replicated scenes.
        """
        return self.uid if self.num_envs <= 1 else f"{self.uid}_{env_id}"

    def _active_env_ids(self, env_ids: _Ids) -> list[int]:
        if self.is_bound:
            ids = self._indices(env_ids)
            return ids[self.data._active[ids]].tolist()
        if self._manager is not None:
            return []
        return [
            i
            for i in _validated_env_ids(env_ids, self.num_envs)
            if self._handles[i] is not None
        ]

    def get_relative_transform(self, env_ids: _Ids = None) -> list[np.ndarray]:
        """Read the transform of constraint frame B in frame A.

        Args:
            env_ids: Optional arena indices or a full mask.

        Returns:
            One 4x4 matrix per active selected arena in caller order.
        """
        ids = self._active_env_ids(env_ids)
        if self.is_bound:
            return list(self.data._residual()[ids].cpu().numpy())
        return [self._handles[i].get_relative_transform() for i in ids]

    def get_local_pose(
        self, actor_index: int, env_ids: _Ids = None
    ) -> list[np.ndarray]:
        """Read the joint frame in the requested body's local coordinates.

        Args:
            actor_index: Zero for A or one for B.
            env_ids: Optional arena indices or a full mask.

        Returns:
            One 4x4 matrix per active selected arena in caller order.
        """
        if actor_index not in (0, 1):
            raise ValueError("actor_index must be 0 or 1.")
        ids = self._active_env_ids(env_ids)
        if self.is_bound:
            return list(self.data._frames[ids, actor_index].cpu().numpy())
        return [self._handles[i].get_local_pose(actor_index) for i in ids]

    def is_valid(self, env_ids: _Ids = None) -> list[bool]:
        """Report validity of active handles only.

        Args:
            env_ids: Optional arena indices or a full mask.

        Returns:
            A bool per active selected handle. Use ``data.active`` for a dense mask.
        """
        ids = self._active_env_ids(env_ids)
        if self.is_bound:
            return self._view.validity(ids)
        return [self._handles[i].is_valid() for i in ids]

    def _close(self) -> None:
        if self._closed:
            return
        if self.is_bound:
            self.detach()
        self._view.close()
        self._view = self._data = self._initial = None
        self._closed = True

    def destroy(
        self, env_ids: _Ids = None, arena_resolver: Callable[[int], Any] | None = None
    ) -> None:
        """Unregister this batch through its owner, or detach only selected arenas.

        Args:
            env_ids: If provided, release these arenas and keep the declaration.
            arena_resolver: Required only for manually wrapped native handles.
        """
        if self._closed:
            return
        if self._manager is not None:
            if env_ids is not None:
                self.detach(env_ids)
            else:
                manager = self._manager()
                if manager is not None:
                    manager.delete_rigid_constraint(self.uid)
            return
        if arena_resolver is None:
            raise RuntimeError(
                "Standalone constraints need an arena_resolver to remove native joints."
            )
        for i in self._active_env_ids(env_ids):
            arena_resolver(i).remove_constraint(self.get_name(i))
            self._handles[i] = None
