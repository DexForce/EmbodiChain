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

"""Fixed constraints in the MuJoCo partition of a composed DexUni scene."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import newton
import torch
import warp as wp
from dexsim.engine.newton_physics.backend_registry import get_newton_backend
from dexsim.engine.newton_physics.runtime_control import RuntimeControlContext
from dexsim.spawn.adapters.newton_adapter import NewtonSpawnAdapter

from embodichain.utils.device_utils import current_warp_stream

if TYPE_CHECKING:
    from dexsim.engine.newton_physics.newton_backend import NewtonBackend
    from dexsim.environment import Arena
    from dexsim.scene import Scene
    from dexsim.spawn import SceneDesc
    from embodichain.lab.sim.cfg import RigidConstraintCfg
    from embodichain.lab.sim.sim_manager import SimulationManager

__all__: list[str] = []

_Endpoint = tuple[str, str | None]


@dataclass(frozen=True)
class _WeldSpec:
    first: _Endpoint
    second: _Endpoint
    solref: tuple[float, float] | None = None
    solimp: tuple[float, float, float, float, float] | None = None


def _body_id(scene: Scene, prefix: str, endpoint: _Endpoint) -> int:
    uid, link = endpoint
    if link is None:
        body = getattr(scene.get_object(prefix + uid)._physics_binding, "body_id", None)
    else:
        binding = scene.get_articulation(prefix + uid)._physics_binding
        body = next((item.body_id for item in binding.links if item.name == link), None)
    if body is None or body < 0:
        raise ValueError(f"No Newton body for {uid!r} (link {link!r}).")
    return int(body)


class _WeldAdapter(NewtonSpawnAdapter):
    """Append disabled welds to each Newton template before DexSim replicates it.

    DexSim 0.7 rejects SceneDesc.newton with a global ground and per-arena
    objects. At this boundary the template has resolved body IDs, including
    identically named links on different robots. Spawn still owns replication,
    state transfer on rebuild and all native resources.
    """

    def __init__(self) -> None:
        super().__init__()
        self.pairs: dict[str, _WeldSpec] = {}
        self.rows: dict[str, torch.Tensor] = {}
        self._context: RuntimeControlContext | None = None
        self.dirty = False

    @property
    def context(self) -> RuntimeControlContext:
        if self._context is None:
            raise RuntimeError("Welds require a prepared scene.")
        return self._context

    def _build_scene(
        self,
        result: Scene,
        arena: Arena,
        arena_index: int,
        scene: SceneDesc,
        path_prefix: str,
        backend: NewtonBackend,
        world_index: int,
        **kwargs: Any,
    ) -> None:
        super()._build_scene(
            result,
            arena,
            arena_index,
            scene,
            path_prefix,
            backend,
            world_index,
            **kwargs,
        )
        if result.arenas.names[0] == "default":
            return
        if self.pairs and backend.uses_mjmpm:
            raise NotImplementedError("DexUni MJMPM cannot solve rigid welds.")
        for name, spec in self.pairs.items():
            newton.solvers.mujoco.add_equality_weld(
                backend.builder,
                _body_id(result, path_prefix, spec.first),
                _body_id(result, path_prefix, spec.second),
                label=f"embodichain_weld_{name}",
                relpose=wp.transform_identity(),
                enabled=False,
                solref=spec.solref,
                solimp=spec.solimp,
            )

    def reserve(self, manager: SimulationManager, cfg: RigidConstraintCfg) -> None:
        """Validate and reserve one named pair, once per scene."""
        scene = manager._spawn_scene
        builder = scene.builder
        pair = (
            (cfg.rigid_object_a_uid, cfg.link_name_a),
            (cfg.rigid_object_b_uid, cfg.link_name_b),
        )
        for uid, link in pair:
            if link is None and manager._rigid_objects[uid].is_static:
                raise ValueError(f"Static weld endpoint {uid!r} has no Newton body.")
        scene._require_mutable_topology()
        backend = get_newton_backend(builder.world)
        if builder.is_finalized:
            # Reject unsupported links/partitions before replacing a live model.
            owned = set(backend.dexuni.mujoco_bodies or ())
            for arena in scene.arena_names:
                for endpoint in pair:
                    if _body_id(builder.result, arena + "/", endpoint) not in owned:
                        raise NotImplementedError(
                            "Both weld endpoints must belong to DexUni's MuJoCo partition."
                        )
        # Install only on this manager. The finalized Scene retains its own
        # adapter reference for subsequent rebuilds.
        if not isinstance(builder._adapter, NewtonSpawnAdapter):
            raise RuntimeError("The active DexSim adapter cannot author Newton welds.")
        self.pairs[cfg.name] = _WeldSpec(
            first=pair[0],
            second=pair[1],
            solref=cfg.newton_solref,
            solimp=cfg.newton_solimp,
        )
        if builder.is_finalized:
            builder.result._backend_binding = self
            backend.mark_rebuild_required()
        else:
            builder._adapter = self

    def bind(self, manager: SimulationManager, result: Scene) -> None:
        """Resolve logical arenas after cloning, sorting and MuJoCo compaction."""
        # A new model invalidates every old row, even if only one pair fails
        # validation. Keep all views unbound until the mapping is complete.
        self._context = None
        self.dirty = False
        self.rows.clear()
        if not self.pairs:
            return
        backend = get_newton_backend(result.world)
        solver = backend.mujoco_solver
        if solver is None:
            raise NotImplementedError(
                "Rigid constraints require a dynamic DexUni MuJoCo partition."
            )
        # The compact solver can silently omit equalities spanning two owners.
        projection = backend.get_mujoco_index_map("mujoco:equality_constraint").numpy()
        mapping = solver.mjc_eq_to_newton_eq.numpy()
        compiled = set(projection[mapping[mapping >= 0]].tolist())
        labels = backend.model.mujoco.equality_constraint_label
        by_label = {}
        for row in compiled:
            label = labels[row]
            if label in by_label and "/embodichain_weld_" in label:
                raise ValueError(f"Ambiguous Newton equality label {label!r}.")
            by_label[label] = row
        resolved = {}
        for name in self.pairs:
            try:
                ids = [
                    by_label[f"{arena}/embodichain_weld_{name}"]
                    for arena in manager._spawn_scene.arena_names
                ]
            except KeyError as exc:
                raise NotImplementedError(
                    f"Weld {name!r} was not compiled for every arena. Both endpoints must belong to DexUni's MuJoCo partition."
                ) from exc
            resolved[name] = torch.tensor(ids, device=manager.device)
        self._context = RuntimeControlContext(backend, result)
        self.rows = resolved

    def flush(self) -> None:
        """Publish all changed rows with one notification before stepping."""
        if self.dirty:
            with wp.ScopedStream(
                current_warp_stream(torch.device(str(self.context.device)))
            ):
                self.context.notify_model_changed(
                    newton.ModelFlags.CONSTRAINT_PROPERTIES
                )
            self.dirty = False

    def close(self) -> None:
        self.rows.clear()
        self.pairs.clear()
        self._context = None
        self.dirty = False
