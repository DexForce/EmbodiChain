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
"""World-owned Newton (Warp) physics backend configuration."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from operator import index
from typing import TYPE_CHECKING
import weakref

import warp as wp
import numpy as np

from embodichain.lab.sim.cfg.physics import _effective_newton_solver_type

from .base import PhysicsBackend

if TYPE_CHECKING:
    from ..objects.backends.constraint.base import ConstraintView
    from ..objects import Articulation, RigidObject
    from ..cfg import RigidConstraintCfg
    import dexsim
    import torch

    from embodichain.lab.sim.sim_manager import SimulationManagerCfg
    from embodichain.lab.sim.objects.fluid import FluidObject
    from embodichain.lab.sim._runtime_controls import _SceneInitialJointStates
    from embodichain.lab.sim.sensors.base_sensor import SensorCfg
    from ._joint_wrench import _JointWrenchSource
    from ..spawn.constraints import _WeldAdapter

__all__ = ["NewtonPhysicsBackend"]


def is_newton_gradient_mode(result) -> bool:
    """Return whether a finalized Spawn result uses Newton gradients."""
    if result is None or getattr(result, "backend", None) != "newton":
        return False
    from dexsim.engine.newton_physics.backend_registry import get_newton_backend

    backend = get_newton_backend(result.world)
    if backend is None:
        return False
    return bool(
        backend.cfg.requires_grad
        or (backend.model is not None and backend.model.requires_grad)
    )


class NewtonPhysicsBackend(PhysicsBackend):
    """The Warp-based Newton physics backend integrated through DexSim."""

    name = "newton"

    def __init__(self, manager) -> None:
        super().__init__(manager)
        self._differentiable_runtime = None
        self._runtime_device: str | None = None
        self._configured_solver_type: str | None = None
        self._rne_available = False
        self._joint_wrenches_enabled = False
        self._joint_wrenches: _JointWrenchSource | None = None
        self._fluid_render_clip_key: tuple[object, ...] | None = None
        self._fluid_render_clip_z: torch.Tensor | None = None
        self._fluid_render_dirty = False
        self._joint_defaults: _SceneInitialJointStates | None = None
        self._welds: _WeldAdapter | None = None

    @property
    def solver_type(self) -> str | None:
        """Return the configured or scene-resolved Newton solver type."""
        world = getattr(self._manager, "_world", None)
        if world is not None:
            from dexsim.engine.newton_physics.backend_registry import (
                get_newton_backend,
            )

            backend = get_newton_backend(world)
            if backend is not None:
                return str(backend.solver_type)
        return self._configured_solver_type

    # -- construction / world-config activation ------------------------- #

    @property
    def cuda_graph_status(self) -> str:
        """Return the World-owned graph state without triggering capture."""
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        backend = get_newton_backend(self._manager._world)
        return backend.cuda_graph_status if backend is not None else "pending"

    def configure_world(self, world_config, sim_config: "SimulationManagerCfg") -> None:
        importlib.import_module("dexsim.engine.newton_physics")

        newton_physics_cfg = sim_config.physics_cfg
        newton_cfg = newton_physics_cfg.to_dexsim_cfg(
            gpu_id=sim_config.gpu_id,
            num_envs=sim_config.num_envs,
        )
        self._configured_solver_type = _effective_newton_solver_type(
            newton_cfg.solver_cfg
        )
        self._runtime_device = str(newton_cfg.device)
        self._rne_available = (
            self._configured_solver_type == "mujoco_warp"
            and self._runtime_device.startswith("cuda")
            and not newton_cfg.requires_grad
            and not getattr(newton_cfg.solver_cfg, "use_mujoco_cpu", True)
            and getattr(newton_cfg.solver_cfg, "rne_mode", "disabled") != "disabled"
        )
        self._joint_wrenches_enabled = newton_physics_cfg.enable_joint_wrenches
        if self._joint_wrenches_enabled and not self._rne_available:
            raise NotImplementedError(
                "Joint wrench acquisition requires CUDA Newton MuJoCo Warp with RNE enabled."
            )
        world_config.newton_cfg = newton_cfg

    def _create_body_acceleration_reader(
        self, asset_uid: str, link_name: str | None
    ) -> Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None:
        if not self._rne_available or link_name is not None:
            return None
        asset = self._manager._rigid_objects.get(asset_uid)
        if asset is None or asset.is_non_dynamic or asset.body_data is None:
            return None

        data = asset.body_data

        def read() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return data.lin_acc, data.ang_acc, data.com_pose[:, :3]

        return read

    def activate(self, sim_config: "SimulationManagerCfg") -> None:
        del sim_config
        # WorldConfig.newton_cfg registers the World-owned NewtonBackend.
        # SceneBuilder.finalize() completes its model; no second manager-level
        # activation or rebuild domain participates.

    def prepare_spawn_runtime(self, result: "dexsim.scene.Scene") -> None:
        """Check the topology of rigid scenes with per-arena solver ownership."""
        if self._welds is not None:
            self._welds.bind(self._manager, result)
        sim_config = self._manager.sim_config
        joint_count = sim_config.physics_cfg.dexuni_mujoco_joints_per_arena
        if joint_count is None:
            return

        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        backend = get_newton_backend(result.world)
        expected = joint_count * sim_config.num_envs
        actual = backend.model.joint_count
        if actual != expected:
            raise ValueError(
                f"DexUni MuJoCo ownership expected {expected} joints in "
                f"{sim_config.num_envs} arenas, but the finalized model has {actual}."
            )

    @property
    def supports_rigid_constraints(self) -> bool:
        """Only composed, non-gradient DexUni with a live MuJoCo solve supports welds."""
        solver_type = self.solver_type
        if solver_type is None:
            return True  # Family capability before a World selects a solver.
        if solver_type != "dexuni":
            return False
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        world = getattr(self._manager, "_world", None)
        if world is None:
            return True
        backend = get_newton_backend(world)
        return (
            backend is not None
            and not backend.cfg.requires_grad
            and not backend.uses_mjmpm
            and backend.cfg.solver_cfg.joint_mode == "dynamic"
            and (backend.model is None or backend.mujoco_solver is not None)
        )

    def _create_constraint_view(
        self,
        cfg: RigidConstraintCfg,
        first: RigidObject | Articulation,
        second: RigidObject | Articulation,
    ) -> ConstraintView:
        from ..objects.backends.constraint.newton import NewtonConstraintView
        from ..spawn.constraints import _WeldAdapter

        if self._welds is None:
            self._welds = _WeldAdapter()
        self._welds.reserve(self._manager, cfg)
        return NewtonConstraintView(self._welds, cfg, first, second)

    def _create_joint_wrench_reader(
        self,
        asset_uid: str,
        joint_name: str,
        offset: SensorCfg.OffsetCfg,
        force: torch.Tensor,
        torque: torch.Tensor,
        valid: torch.Tensor,
    ) -> Callable[[], None]:
        if self._joint_wrenches is None:
            raise NotImplementedError(
                "JointWrench requires NewtonPhysicsCfg.enable_joint_wrenches=True."
            )
        manager = self._manager
        if asset_uid not in manager._articulations and asset_uid not in manager._robots:
            raise ValueError(
                f"Asset {asset_uid!r} does not provide articulation joints."
            )
        handles = manager._spawn_scene.handles(asset_uid)
        if len(handles) != manager.num_envs:
            raise NotImplementedError(
                "JointWrench requires an articulation in every arena."
            )
        return self._joint_wrenches.create_reader(
            handles, joint_name, offset, force, torque, valid
        )

    def _has_deformable_connections(self) -> bool:
        manager = self._manager
        builder = getattr(getattr(manager, "_spawn_scene", None), "builder", None)
        scene_desc = getattr(builder, "scene_desc", None)
        return len(getattr(scene_desc, "attachments", ())) > 0 or getattr(
            manager, "_has_deformable_runtime_control", False
        )

    def _has_plasticity(self) -> bool:
        return any(
            getattr(obj, "has_plasticity", False) is True
            for obj in getattr(self._manager, "_deformable_objects", {}).values()
        )

    def _prepare_scene_build(self) -> None:
        """Seed declared articulation poses before DexSim resolves attachment anchors."""
        manager = self._manager
        if self._joint_wrenches_enabled and self._joint_wrenches is None:
            from ._joint_wrench import _JointWrenchSource

            source = _JointWrenchSource()
            manager.add_runtime_control(source)
            self._joint_wrenches = source
        cables = getattr(manager, "_cable_objects", {})
        if (
            not cables
            and not self._has_deformable_connections()
            and not self._has_plasticity()
            and self.solver_type != "dexunicha"
        ):
            return
        from embodichain.lab.sim._runtime_controls import (
            _InitialJointState,
            _SceneInitialJointStates,
        )

        articulations = {**manager._robots, **manager._articulations}
        # Normalize the entire input before registration so an invalid config
        # cannot leave an incomplete set of initialization controls behind.
        positions = {
            uid: (
                None
                if obj.cfg.init_qpos is None
                else _InitialJointState.normalize_positions(obj.cfg.init_qpos)
            )
            for uid, obj in articulations.items()
        }
        attached_articulations: set[str] = set()
        for cable in cables.values():
            for anchor in (cable.cfg.start_attachment, cable.cfg.end_attachment):
                if anchor is not None and anchor.target in positions:
                    attached_articulations.add(anchor.target)
                    if positions[anchor.target] is not None and np.any(
                        positions[anchor.target] != 0
                    ):
                        raise NotImplementedError(
                            f"Cable {cable.uid!r} attachment to {anchor.target!r} "
                            "with nonzero init_qpos requires a DexSim authoring "
                            "API that applies initial joint poses before attachment "
                            "construction; the current model-initialization hook "
                            "runs too late. No scene has been committed."
                        )
        scene = manager._spawn_scene
        if scene.builder.is_finalized:
            return
        seeds = tuple(
            _InitialJointState(
                f"{arena_name}/{uid}",
                values,
                mimic_stabilizer=articulations[
                    uid
                ].cfg.root_props.newton_mimic_stabilizer,
                has_permanent_attachment=uid in attached_articulations,
                joint_names=getattr(
                    articulations[uid].cfg, "init_qpos_joint_names", None
                ),
            )
            for uid, values in positions.items()
            if (values is None and cables) or (values is not None and values.size)
            for arena_name in scene.arena_names
        )
        # Spawn only accepts additions to its pending control list. Refresh the
        # group we own, so a failed build can remove or replace any articulation
        # without duplicating or modifying caller-registered controls.
        if self._joint_defaults is not None:
            self._joint_defaults.replace(seeds)
        elif seeds:
            control = _SceneInitialJointStates(seeds)
            scene.builder.add_runtime_control(control)
            self._joint_defaults = control

    def _reset_scene_state(
        self, env_ids: Sequence[int] | None, excluded_uids: set[str]
    ) -> list[int] | None:
        """Restore world history or an explicitly isolated set of material objects."""
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        manager = self._manager
        backend = get_newton_backend(getattr(manager, "_world", None))
        mjmpm = getattr(backend, "uses_mjmpm", False)
        cha = (
            getattr(backend, "solver_type", self._configured_solver_type) == "dexunicha"
        )
        plastic = self._has_plasticity()
        cables = getattr(manager, "_cable_objects", {})
        if excluded_uids and not mjmpm and self._has_deformable_connections():
            connections = set(getattr(manager, "_deformable_controls", {}))
            connections.update(
                item.name
                for item in getattr(
                    manager._spawn_scene.builder.scene_desc, "attachments", ()
                )
            )
            if excluded_uids.intersection(connections):
                raise NotImplementedError(
                    "Deformable attachments and controls cannot be excluded "
                    "independently of their owners."
                )
        if excluded_uids and (plastic or cables):
            # Replay can keep the robot and background while resetting just
            # the active material objects. Never widen a partial request.
            materials = {**manager._deformable_objects, **cables}
            rigid = (
                set(manager._robots)
                | set(manager._articulations)
                | set(manager._rigid_objects)
                | set(manager._rigid_object_groups)
            )
            selected = materials.keys() - excluded_uids
            physical_exclusions = excluded_uids.intersection(rigid | materials.keys())
            if (
                physical_exclusions
                and selected
                and not (rigid - excluded_uids)
                and not mjmpm
            ):
                from ..common import _validated_env_ids

                ids = _validated_env_ids(env_ids, manager.num_envs)
                if not ids:
                    return []
                scene = manager.spawn_result
                if scene is None:
                    raise RuntimeError("Object reset requires a prepared Spawn scene.")
                scene.reset_objects(
                    [
                        materials[uid]._entities[i]
                        for uid in materials
                        if uid in selected
                        for i in ids
                    ]
                )
                for uid in selected.intersection(manager._deformable_objects):
                    materials[uid].restore_visual_material(env_ids=ids)
                return ids
        if mjmpm or cha or plastic or self._has_deformable_connections():
            import torch

            owner = "Plasticity" if plastic else "Deformable connection"
            if cha:
                owner = "DexUniCHA"
            elif mjmpm:
                owner = "Material-point"

            result = manager.spawn_result
            if result is None:
                raise RuntimeError(f"{owner} reset requires a prepared Spawn scene.")
            physical = (
                set(manager._deformable_objects)
                | set(cables)
                | set(manager._robots)
                | set(manager._articulations)
                | set(manager._rigid_objects)
                | set(manager._rigid_object_groups)
            )
            if excluded_uids.intersection(physical):
                raise NotImplementedError(
                    f"{owner} episode reset owns the complete selected arena."
                )
            if isinstance(env_ids, torch.Tensor):
                env_ids = env_ids.detach().cpu().reshape(-1).tolist()
            ids = (
                list(range(manager.num_envs))
                if env_ids is None
                else [index(env_id) for env_id in env_ids]
            )
            if any(env_id < 0 or env_id >= manager.num_envs for env_id in ids):
                raise IndexError(
                    f"Environment IDs {ids!r} are outside [0, {manager.num_envs})."
                )
            if len(set(ids)) != len(ids):
                raise ValueError(f"{owner} reset requires unique environment IDs.")
            if ids:
                names = (
                    None
                    if len(ids) == manager.num_envs
                    else [manager._spawn_scene.arena_names[i] for i in ids]
                )
                result.reset(arenas=names, reset_clock=False)
                if cha or plastic:
                    for rigid in manager._rigid_objects.values():
                        rigid._reset_appearance(ids)
                        rigid._restore_default_physical_properties(ids)
                    for group in manager._rigid_object_groups.values():
                        group._restore_default_physical_properties(ids)
                    for deformable in manager._deformable_objects.values():
                        deformable.restore_visual_material(env_ids=ids)
                for controls in getattr(manager, "_material_point_cuts", {}).values():
                    for env_id in ids:
                        controls[env_id].prepare_episode_reset(tuple(ids))()
                # Explicit state writes can change the Newton model's joint
                # defaults. Composed mounts retain their model-owned FK pose.
                restore_joints = mjmpm or cha or plastic
                for articulation in (
                    *manager._robots.values(),
                    *manager._articulations.values(),
                ):
                    if restore_joints:
                        articulation.reset(ids, clear_dynamics=False)
                    interpolated_targets = getattr(
                        articulation, "_interpolated_targets", None
                    )
                    if interpolated_targets is not None:
                        interpolated_targets.reset(ids)
                    # Scene.reset restores joint state but leaves the previous
                    # episode's position, velocity and effort commands in place.
                    if articulation.dof:
                        zeros = torch.zeros(
                            (len(ids), articulation.dof),
                            dtype=torch.float32,
                            device=articulation.device,
                        )
                        articulation.set_state(
                            env_ids=ids,
                            qvel=zeros if restore_joints else None,
                            target_qpos=(
                                None if restore_joints else articulation.get_qpos()[ids]
                            ),
                            target_qvel=zeros,
                            qf=zeros,
                        )
            return ids
        if not cables:
            return None
        physical_uids = (
            set(manager._robots)
            | set(manager._articulations)
            | set(manager._rigid_objects)
            | set(manager._rigid_object_groups)
            | set(manager._deformable_objects)
            | set(cables)
        )
        if physical_uids.intersection(excluded_uids):
            raise NotImplementedError(
                "Cable episode reset requires every physical asset in selected "
                "environments; no objects have been reset."
            )
        cable = next(iter(cables.values()))
        cable._require_bound()
        ids = cable._resolve_env_ids(env_ids)
        if ids:
            result = manager.spawn_result
            if result is None:
                raise RuntimeError("Cable reset requires a prepared Spawn scene.")
            arenas = [
                result.arenas.index(manager._spawn_scene.arena_names[i]) for i in ids
            ]
            result.reset_arenas(arenas)
        return ids

    def sync_render_state(self, result: "dexsim.scene.Scene") -> None:
        """Publish Newton state through DexSim's render bridge without stepping."""
        if not self._manager.has_native_renderer:
            return
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        backend = get_newton_backend(result.world)
        if backend is None:
            raise RuntimeError(
                "Newton backend is unavailable for render-state synchronization."
            )
        fluids = getattr(self._manager, "_fluid_objects", {})
        clipped = [f for f in fluids.values() if f.cfg.render.clip_below_z is not None]
        native_stream = producer_stream = None
        if fluids and str(backend.state_0.particle_q.device).startswith("cuda"):
            import torch

            # DexSim stages fluid positions asynchronously on CUDA's default
            # stream. Order the Newton step and clipping before that copy, and
            # complete the copy before a camera consumes the staged geometry.
            device = torch.device(str(backend.state_0.particle_q.device))
            producer_stream = torch.cuda.current_stream(device)
            warp_stream = wp.stream_to_torch(backend.state_0.particle_q.device)
            if producer_stream.cuda_stream != warp_stream.cuda_stream:
                producer_stream.wait_stream(warp_stream)
            native_stream = torch.cuda.default_stream(device)
            if self._fluid_render_dirty:
                # A previous staged copy may still occupy the native double
                # buffer. Drain it before submitting a newer explicit write;
                # otherwise the renderer can silently discard the new state.
                flush = getattr(result.world, "_flush_render_updates", None)
                if not callable(flush):
                    raise RuntimeError(
                        "This DexSim build cannot synchronize fluid render updates."
                    )
                status = flush()
                if status is not None and int(status) < 0:
                    raise RuntimeError("Could not drain previous fluid render updates.")
        if not clipped:
            self._fluid_render_clip_key = None
            self._fluid_render_clip_z = None
            positions = None
        else:
            ranges = []
            for fluid in clipped:
                for entity in fluid._entities:
                    start = entity._physics_binding.particle_start
                    ranges.append(
                        (
                            start,
                            start + entity.particle_count,
                            fluid.cfg.render.clip_below_z,
                        )
                    )
            positions = self._clip_fluid_render_positions(
                wp.to_torch(backend.state_0.particle_q), tuple(ranges)
            )
        if native_stream is not None:
            if native_stream.cuda_stream != producer_stream.cuda_stream:
                native_stream.wait_stream(producer_stream)
        try:
            if positions is None:
                backend.sync_to_dexsim(result.world)
            else:
                backend.render_sync.sync(
                    result.world,
                    backend.state_0.body_q,
                    wp.from_torch(positions, dtype=wp.vec3),
                    simulation_time=backend.sim_time,
                )
        finally:
            if native_stream is not None:
                native_stream.synchronize()
        self._fluid_render_dirty = False

    def _clip_fluid_render_positions(
        self,
        positions: torch.Tensor,
        ranges: tuple[tuple[int, int, float], ...],
    ) -> torch.Tensor:
        """Create an owned render copy with one comparison and one selection.

        A full-buffer fluid uses a scalar cutoff. Mixed particle scenes cache
        immutable per-particle cutoffs; changing layout, dtype, device or CUDA
        stream replaces that cache. Each output owns fresh storage so a later
        publication cannot overwrite data still consumed by the render bridge.
        """
        import torch

        if len(ranges) == 1 and ranges[0][:2] == (0, len(positions)):
            self._fluid_render_clip_key = None
            self._fluid_render_clip_z = None
            return torch.where(
                positions[:, 2:3] < ranges[0][2], float("nan"), positions
            )

        # Cache reads and initialization stay on the same Torch stream. A stream
        # change gets a new tensor, leaving the old allocation's lifetime ordered
        # on its creation stream without adding a device-wide synchronization.
        stream = (
            torch.cuda.current_stream(positions.device).cuda_stream
            if positions.is_cuda
            else None
        )
        key = (positions.shape, positions.dtype, positions.device, stream, ranges)
        if key != self._fluid_render_clip_key:
            cutoffs = positions.new_full((len(positions), 1), float("-inf"))
            for start, end, height in ranges:
                cutoffs[start:end].fill_(height)
            self._fluid_render_clip_z = cutoffs
            self._fluid_render_clip_key = key
        assert self._fluid_render_clip_z is not None
        return torch.where(
            positions[:, 2:3] < self._fluid_render_clip_z, float("nan"), positions
        )

    @property
    def supports_dexuni_fluids(self) -> bool:
        """Whether DexSim exposes the composed DexUni/DFSPH configuration."""
        if self.solver_type != "dexuni":
            return False
        from dexsim.engine.newton_physics import DexUniSolverCfg

        return "sph_cfg" in getattr(DexUniSolverCfg, "__dataclass_fields__", {})

    def _prepared_dexuni_fluid(self) -> tuple[object | None, object | None]:
        """Resolve the fluid component owned by a prepared DexUni backend."""
        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        backend = get_newton_backend(self._manager._world)
        if backend is None or backend.solver_type != "dexuni":
            return None, None
        # DexSim names this internal component sph_solver. It is not an
        # independently selected Newton solver in EmbodiChain.
        return backend, getattr(backend, "sph_solver", None)

    @property
    def supports_fluid_worlds(self) -> bool:
        """Whether the prepared DexUni fluid supports isolated worlds and reset."""
        if not self.supports_dexuni_fluids:
            return False
        _, solver = self._prepared_dexuni_fluid()
        return bool(
            getattr(solver, "supports_world_isolation", False)
            and getattr(solver, "supports_world_reset", False)
        )

    def invalidate_fluid_state(self, env_ids: Sequence[int] | None = None) -> None:
        """Clear selected DexUni fluid history after an explicit state write.

        Args:
            env_ids: Local worlds to clear, or all local worlds when omitted.
                Shared boundary history remains unchanged. Legacy single-world
                artifacts rebaseline their optional SDF history directly.
        """
        backend, solver = self._prepared_dexuni_fluid()
        if solver is None:
            raise RuntimeError("Prepared DexUni fluid solver required.")
        assert backend is not None
        backend.invalidate_cuda_graph("fluid state write")
        self._fluid_render_dirty = True
        if getattr(solver, "supports_world_reset", False):
            mask = [
                env_ids is None or i in env_ids
                for i in range(backend.model.world_count)
            ] + [False]
            solver.reset(
                backend._runtime.current_state,
                world_mask=wp.array(mask, dtype=wp.bool, device=backend.model.device),
                flags=0,
            )
            return
        boundary = solver.sdf_boundary
        if boundary is not None and boundary._body_q_prev is not None:
            boundary._body_q_prev.assign(backend.state_0.body_q)
        reset_warm_start = getattr(solver, "reset_dfsph_warm_start", None)
        if reset_warm_start is not None:
            reset_warm_start()

    def fluid_diagnostics(self, fluid: FluidObject) -> dict[str, object]:
        """Read detached DexUni fluid diagnostics without stepping."""
        import torch

        _, solver = self._prepared_dexuni_fluid()
        if solver is None:
            raise RuntimeError("Prepared DexUni fluid solver required.")
        density = wp.to_torch(solver.particle_density)
        values = []
        for entity in fluid._entities:
            start = entity._physics_binding.particle_start
            values.append(density[start : start + entity.particle_count].clone())
        return {
            "particle_density": torch.stack(values),
            "volume_map_enabled": solver.volume_map_boundary is not None,
            "sdf_penalty_enabled": solver.sdf_boundary is not None,
            "boundary_shape_count": (
                0
                if solver.volume_map_boundary is None
                else solver.volume_map_boundary.shape_count
            ),
            "rest_density_kg_m3": solver.rest_density,
            "viscosity": solver.viscosity,
        }

    def _step(self, physics_dt: float) -> None:
        """Let the manager batch window and offscreen consumers after stepping."""
        if self._welds is not None:
            self._welds.flush()
        self._manager._world.update(physics_dt, sync_to_dexsim=False)

    @property
    def _requires_step_render_sync(self) -> bool:
        return self._manager.sim_config.physics_cfg.sync_to_renderer is True

    def prepare_for_teardown(self) -> None:
        """Release Newton render views while Spawn still owns their parents."""
        if self._runtime_device is not None and self._runtime_device.startswith("cuda"):
            wp.synchronize_device(self._runtime_device)

        self._fluid_render_clip_key = None
        self._fluid_render_clip_z = None
        self._fluid_render_dirty = False
        if self._welds is not None:
            self._welds.close()
            self._welds = None

        world = getattr(self._manager, "_world", None)
        if world is None:
            return

        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        backend = get_newton_backend(world)
        if backend is not None:
            # NewtonRenderSync retains native link-node wrappers. They must be
            # released before Scene.close() drops the owning skeletons;
            # otherwise pybind can destruct a child after its native parent.
            backend.render_sync.clear()

    @property
    def newton_manager(self):
        """Reject access to the removed, independently owned Newton manager."""
        raise RuntimeError(
            "NewtonManager is not part of Spawn scene ownership. Use "
            "SimulationManager.spawn_result and its Spawned*/Batch APIs."
        )

    @property
    def differentiable_runtime(self):
        """Return the differentiable facade over the Spawn-owned runtime."""
        if self._differentiable_runtime is None:
            from embodichain.lab.sim.diff.runtime import NewtonDifferentiableRuntime

            owner_ref = weakref.ref(self)

            def backend_provider():
                owner = owner_ref()
                if owner is None:
                    return None
                result = owner._manager.spawn_result
                if result is None:
                    return None
                from dexsim.engine.newton_physics.backend_registry import (
                    get_newton_backend,
                )

                return get_newton_backend(result.world)

            self._differentiable_runtime = NewtonDifferentiableRuntime(backend_provider)
        return self._differentiable_runtime

    # -- scene ---------------------------------------------------------- #
    def get_scene(self):
        raise RuntimeError(
            "Newton Spawn scenes do not expose a PhysicsScene. Use "
            "SimulationManager.spawn_result and its Spawned*/Batch APIs."
        )

    # -- capabilities --------------------------------------------------- #
    @property
    def supports_cables(self) -> bool:
        """Newton supports cables with explicit DexUni on CUDA."""
        return True

    @property
    def supports_volume_deformables(self) -> bool:
        return True

    @property
    def supports_surface_deformables(self) -> bool:
        return True

    @property
    def supports_robot(self) -> bool:
        # Robots are SpawnedArticulations in the World-owned Newton model.
        return True

    @property
    def supports_rigid_object_group(self) -> bool:
        # Groups are env-major views over the Scene rigid-body batch, which
        # provides the same state and mass-property API on Newton.
        return True

    @property
    def supports_contact_sensor(self) -> bool:
        """Check contact support again once the native solver is resolved."""
        solver_type = self.solver_type
        if solver_type is None:
            return True
        is_dexuni = solver_type.lower().endswith("dexuni")
        if is_dexuni:
            from dexsim.scene import ContactBuffer

            # Mixed DexUni reports require per-row quantity validity.
            if not hasattr(ContactBuffer, "impulse_valid"):
                return False
        world = getattr(self._manager, "_world", None)
        if world is None:
            return True

        from dexsim.engine.newton_physics.backend_registry import get_newton_backend

        backend = get_newton_backend(world)
        if not getattr(
            getattr(backend, "dexuni", None), "supports_contact_query", True
        ):
            return False
        mujoco_solver = getattr(backend, "mujoco_solver", None)
        runtime = getattr(backend, "_runtime", None)
        if (
            mujoco_solver is None
            and solver_type == "mujoco_warp"
            and runtime is not None
        ):
            # Detect the CPU report hook before rejecting a sensor would
            # finalize an unsupported scene on older SDKs.
            solver_cfg = getattr(getattr(backend, "cfg", None), "solver_cfg", None)
            if getattr(solver_cfg, "use_mujoco_cpu", False) and not hasattr(
                runtime, "_cpu_contact_solver"
            ):
                return False
        if not getattr(mujoco_solver, "use_mujoco_cpu", False):
            return True

        # The SDK exposes no public CPU report availability check. Detect the
        # bound contact source so rc1 and earlier development builds keep
        # their existing capability limits.
        if getattr(runtime, "_cpu_contact_solver", None) is mujoco_solver:
            return True

        # Older one-way DexUni still supplies VBD geometry on its own.
        features = getattr(getattr(backend, "solver", None), "features", None)
        return (
            is_dexuni
            and getattr(features, "backend", None) == "coupled"
            and not getattr(features, "two_way_coupling_enabled", False)
        )
