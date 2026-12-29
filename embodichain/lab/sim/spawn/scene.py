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

"""Thin EmbodiChain coordination around DexSim Spawn."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Callable, Literal

from ._usd_assets import _UsdTextureFiles
from .usd import _has_native_gaussian_renders
from .._material_presets import (
    _AssetMaterialDesc,
    _MaterialResources,
    _validate_backend,
)

if TYPE_CHECKING:
    from dexsim.spawn import ConstraintDesc, ObjectDesc

__all__ = ["SpawnScene"]

_AssetKind = Literal[
    "visual_object",
    "rigid_object",
    "rigid_object_group",
    "articulation",
    "soft_object",
    "material_points",
    "cloth_object",
    "fluid_object",
    "cable_object",
]


@dataclass(slots=True)
class _AssetDeclaration:
    kind: _AssetKind
    descriptor: Any
    facade: Any | None
    source_configurator: Callable[[Any], None] | None = None
    declaration_only: bool = False


class SpawnScene:
    """Map EmbodiChain asset declarations onto one DexSim Spawn scene.

    DexSim owns declaration materialization, stable handles, and topology
    revisions. EmbodiChain resolves and configures source metadata before the
    first backend build so Newton does not materialize an articulation twice.
    """

    def __init__(
        self,
        world: Any,
        *,
        num_envs: int,
        spacing: tuple[float, float, float] = (0.0, 0.0, 0.0),
        renderer: str | None = None,
        collision_policy: Literal["isolated", "shared"] = "isolated",
    ) -> None:
        from dexsim.spawn import SceneBuilder

        self.builder = SceneBuilder(world)
        self._num_envs = num_envs
        self.builder.replicate(
            count=num_envs,
            spacing=spacing,
            name_format="arena_{i}",
            collision_policy=collision_policy,
        )
        self._assets: dict[str, _AssetDeclaration] = {}
        self._reserved_visual_names: set[str] = set()
        self._usd_texture_files = _UsdTextureFiles()
        self._usd_source_files = ExitStack()
        if renderer is None:
            from dexsim.types import Renderer

            renderer = {
                Renderer.NORENDER: "no-render",
                Renderer.HYBRID: "hybrid",
                Renderer.FASTRT: "fast-rt",
                Renderer.OFFLINERT: "rt",
            }[world.get_renderer_type()]
        self._material_resources = _MaterialResources(world, renderer)
        self._resource_material_definitions: dict[str, _AssetMaterialDesc] = {}
        self._pending_material_assignments: (
            dict[tuple[str, int, str | None], list[Any]] | None
        ) = None

    def _resolve_materials(self, materials: dict[str, Any]) -> dict[str, Any]:
        """Resolve package images before DexSim creates native materials."""
        resolved = self._usd_texture_files.resolve(materials)
        for uid, descriptor in resolved.items():
            existing = self._material_definition(uid)
            if existing is not None and existing != descriptor:
                raise ValueError(f"Conflicting visual material definition for {uid!r}.")
        resources = {
            uid: desc
            for uid, desc in resolved.items()
            if isinstance(desc, _AssetMaterialDesc)
        }
        for desc in resources.values():
            _validate_backend(desc, self._material_resources.renderer)
        for uid, desc in resources.items():
            if self._material_resources.renderer != "no-render":
                self._material_resources.resolve(desc)
            self._resource_material_definitions[uid] = desc
        # Native Spawn's simplified MaterialDesc path cannot express these
        # definitions. Bind the exact loaded child directly on each RenderDesc.
        # NoRender retains only metadata and never invokes a native loader.
        native = {uid: desc for uid, desc in resolved.items() if uid not in resources}
        if (
            getattr(getattr(self, "_material_resources", None), "renderer", None)
            == "no-render"
        ):
            # NoRender has no texture or alpha-mode consumer. Retain authored
            # recipes for metadata/identity while avoiding rendering-only
            # resource creation and setters in its native adapter input.
            from dexsim.spawn import MaterialDesc

            if not hasattr(self, "_no_render_material_definitions"):
                self._no_render_material_definitions = {}
            for uid, desc in native.items():
                if isinstance(desc, MaterialDesc):
                    self._no_render_material_definitions[uid] = desc
                    omitted = {
                        item.name: None
                        for item in fields(desc)
                        if item.name.endswith("_map")
                    }
                    omitted.update(
                        alpha_mode=None,
                        unlit=None,
                        depth_write=None,
                        transmission_bounce_limit=None,
                    )
                    native[uid] = replace(desc, **omitted)
        return native

    def _material_definition(self, uid: str) -> Any | None:
        if uid in getattr(self, "_no_render_material_definitions", {}):
            return self._no_render_material_definitions[uid]
        return getattr(self, "_resource_material_definitions", {}).get(
            uid, self.builder.materials.get(uid)
        )

    @contextmanager
    def _native_material_scope(self) -> Iterator[None]:
        """Keep visual definitions while excluding native NoRender texture loads."""
        if (
            getattr(getattr(self, "_material_resources", None), "renderer", None)
            != "no-render"
        ):
            yield
            return
        materials = self.builder.materials
        saved = dict(materials)
        materials.clear()
        try:
            yield
        finally:
            materials.clear()
            materials.update(saved)

    def _bind_resource_materials(self, descriptor: Any) -> None:
        definitions = getattr(self, "_resource_material_definitions", {})
        if not definitions or self._material_resources.renderer == "no-render":
            return
        if isinstance(descriptor, (tuple, list)):
            for member in descriptor:
                self._bind_resource_materials(member)
            return
        render_material = getattr(descriptor, "render_material", None)
        if isinstance(render_material, _AssetMaterialDesc):
            _, descriptor.render_material = self._material_resources.resolve(
                render_material
            )
        reference = getattr(descriptor, "material_ref", None)
        if reference in definitions:
            _, descriptor.material = self._material_resources.resolve(
                definitions[reference]
            )
        for name in ("renders", "links", "mesh", "visual_mesh"):
            value = getattr(descriptor, name, None)
            if value is not None:
                self._bind_resource_materials(value)
        for variant in (getattr(descriptor, "env_variants", None) or {}).values():
            self._bind_resource_materials(variant)

    @property
    def arena_names(self) -> tuple[str, ...]:
        """Names of the replicated per-environment Arenas."""
        return tuple(self.builder.replicate_plan.env_names())

    def __contains__(self, uid: str) -> bool:
        return uid in self._assets

    def _require_available_uid(self, uid: str) -> None:
        if (
            uid in self._assets
            or uid in getattr(self, "_reserved_visual_names", ())
            or any(
                item.name == uid
                for item in getattr(
                    getattr(self.builder, "scene_desc", None), "attachments", ()
                )
            )
            or any(
                item.name == uid
                for collection in ("mesh_objects", "scene_entities")
                for item in getattr(self.builder, collection, ())
            )
        ):
            raise ValueError(f"Spawn asset uid is already declared: {uid!r}.")

    def _require_unreserved_render_paths(
        self, arena_names: Iterable[str], names: Iterable[str]
    ) -> None:
        """Reject render paths reserved for deferred Gaussian companions."""
        if not self._reserved_visual_names:
            return
        replica_names = set(self.arena_names)
        for arena_name, name in zip(arena_names, names, strict=True):
            prefix = "" if arena_name == "default" else f"{arena_name}/"
            path = name if name.startswith(prefix) else f"{prefix}{name}"
            arena, _, local_name = path.partition("/")
            if arena in replica_names and local_name in self._reserved_visual_names:
                raise ValueError(
                    f"Scene path is reserved for a Gaussian companion: {path}"
                )

    def _require_compatible_particles(self, *, cables: bool, particles: bool) -> None:
        """Check both the incoming declaration and the native scene inventory."""
        if (cables and (particles or self._has_particles)) or (
            particles and self._has_cables
        ):
            raise NotImplementedError(
                "Cable episode reset does not support fluid or deformable particles in the same arena."
            )

    @property
    def _has_particles(self) -> bool:
        return len(getattr(self.builder, "particle_sets", ())) > 0 or any(
            item.kind
            in {"soft_object", "cloth_object", "fluid_object", "material_points"}
            for item in self._assets.values()
        )

    @property
    def _has_cables(self) -> bool:
        return len(getattr(self.builder, "cables", ())) > 0 or any(
            item.kind == "cable_object" for item in self._assets.values()
        )

    def _preflight_declaration(self, kind: _AssetKind, uid: str) -> bool:
        """Validate a declaration and return whether it is metadata-only."""
        self._require_available_uid(uid)
        if getattr(self.builder, "backend", None) == "newton" and kind in {
            "material_points",
            "cloth_object",
            "soft_object",
            "fluid_object",
        }:
            from dexsim.spawn import MaterialPointSetDesc

            for particle in getattr(self.builder, "particle_sets", ()):
                if isinstance(particle, MaterialPointSetDesc) != (
                    kind == "material_points"
                ):
                    raise ValueError(
                        "Material-point and other particle models cannot share a DexUni scene."
                    )
        self._require_compatible_particles(
            cables=kind == "cable_object",
            particles=kind
            in {"soft_object", "cloth_object", "fluid_object", "material_points"},
        )
        declaration_only = (
            kind == "visual_object"
            and getattr(getattr(self, "_material_resources", None), "renderer", None)
            == "no-render"
        )
        if not declaration_only:
            self._require_mutable_topology()
        return declaration_only

    def _validate_rigid_variants(self, descriptor: Any) -> None:
        """Check variant compatibility before publishing or replacing assets."""
        if isinstance(descriptor, (tuple, list)):
            for member in descriptor:
                self._validate_rigid_variants(member)
            return
        variants = getattr(descriptor, "env_variants", None) or {}
        if variants:
            if getattr(self.builder, "backend", None) != "newton":
                raise NotImplementedError(
                    "Per-environment rigid variants require the Newton backend."
                )
            if max(variants) >= self._num_envs:
                raise ValueError(
                    "env_variants contains an index outside the configured environment count."
                )

    def _register_material_batches(self, batches: Iterable[dict[str, Any]]) -> None:
        """Check all material definitions before publishing a declaration batch."""
        definitions = {}
        for batch in batches:
            for uid, desc in batch.items():
                if uid in definitions and definitions[uid] != desc:
                    raise ValueError(
                        f"Conflicting visual material definition for {uid!r}."
                    )
                definitions[uid] = desc
        if definitions:
            self.builder.materials.update(self._resolve_materials(definitions))

    def declare(
        self,
        kind: _AssetKind,
        uid: str,
        descriptor: Any,
        *,
        facade: Any | None = None,
        materials: dict[str, Any] | None = None,
        configure_source: Callable[[Any], None] | None = None,
        constraints: list[ConstraintDesc] | None = None,
    ) -> None:
        """Add a descriptor and associate it with an EmbodiChain facade."""
        declaration_only = self._preflight_declaration(kind, uid)
        self._validate_rigid_variants(descriptor)
        if materials:
            self.builder.materials.update(self._resolve_materials(materials))
        self._bind_resource_materials(descriptor)
        self._initialize_facade_declaration(facade, descriptor)
        binding = None
        from ..cfg.visuals import (
            _file_visual_binding_elements,
            _uses_descriptor_visuals,
        )

        file_elements = _file_visual_binding_elements(getattr(facade, "cfg", None))

        if (
            facade is not None
            and not _uses_descriptor_visuals(getattr(facade, "cfg", None))
            and (
                getattr(getattr(facade, "cfg", None), "visuals", None) is not None
                or getattr(getattr(facade, "cfg", None), "link_visuals", {})
                or file_elements is not None
            )
        ):
            from ._visuals import _VisualBinding
            from dexsim.scene import Scene

            if self._material_resources.renderer != "no-render":
                if (
                    self.builder.backend != "dexsim"
                    and kind != "visual_object"
                    and file_elements is None
                ):
                    raise NotImplementedError(
                        "Explicit visual composition on physics objects requires the Default backend."
                    )
                if not hasattr(Scene, "clear_visual_meshes"):
                    raise RuntimeError(
                        "Visual composition requires DexSim Scene.clear_visual_meshes; use the qualified integration build."
                    )
                binding = _VisualBinding(facade, self)
                facade._visual_binding = binding

        declaration = _AssetDeclaration(
            kind=kind,
            descriptor=descriptor,
            facade=facade,
            source_configurator=configure_source,
            declaration_only=declaration_only,
        )
        if declaration_only:
            self._assets[uid] = declaration
            return

        if kind == "fluid_object":
            with self._native_material_scope():
                declaration.descriptor = self.builder.add_fluid(
                    descriptor.name,
                    descriptor.positions,
                    pose=descriptor.pose,
                    density=descriptor.density,
                    particle_spacing=descriptor.particle_spacing,
                    particle_radius=descriptor.particle_radius,
                    render_radius=descriptor.render_radius,
                    render_mode=descriptor.render_mode,
                    mesh_surface=descriptor.mesh_surface,
                    material=descriptor.render_material,
                    per_env=descriptor.per_env,
                )
        elif kind == "rigid_object_group":
            with self._native_material_scope():
                declaration.descriptor = tuple(
                    self.builder.add_object(member) for member in descriptor
                )
        elif constraints:
            from dexsim.spawn import SceneDesc

            # Validate the articulation and all its endpoints together before
            # declaring either the robot or its constraints.
            scene = SceneDesc(articulations=[descriptor], constraints=constraints)
            with self._native_material_scope():
                declaration.descriptor = self.builder.add_scene(scene)[0]
        else:
            if (
                kind == "articulation"
                and configure_source is not None
                and (self.builder.is_finalized or self.builder.result is not None)
                and self._can_resolve_before_materialization()
            ):
                self._resolve_articulation_source(descriptor)
                configure_source(descriptor)
                self._bind_resource_materials(descriptor)
                declaration.source_configurator = None
            add_name = {
                "visual_object": "add_object",
                "rigid_object": "add_object",
                "articulation": "add_articulation",
                "material_points": "add_material_point_set",
                "soft_object": "add_soft_object",
                "cloth_object": "add_cloth_object",
                "cable_object": "add_cable",
            }[kind]
            with self._native_material_scope():
                owner_name_exists = binding is not None and any(
                    entity.name == descriptor.name
                    for entity in self.builder.scene_desc.iter_entities()
                )
                try:
                    declaration.descriptor = getattr(self.builder, add_name)(descriptor)
                except Exception:
                    if binding is not None:
                        remove = (
                            self.builder.remove_articulation
                            if kind == "articulation"
                            else self.builder.remove_object
                        )
                        if not owner_name_exists:
                            remove(descriptor.name)
                        facade._visual_binding = None
                    raise
        self._assets[uid] = declaration
        if binding is not None:
            try:
                binding.declare()
            except Exception:
                facade._visual_binding = None
                self.remove(uid)
                raise
        self._configure_materialized_source(uid)
        # A Newton replacement retains the old same-path handles until commit.
        # Bind the new facade only after those handles have been replaced.
        pending_newton = (
            getattr(self.builder, "backend", None) == "newton"
            and self.builder.is_finalized
            and self.builder.has_pending_changes
        )
        handles = () if pending_newton else self.handles(uid)
        if facade is not None and handles:
            facade.attach_spawn_handles(handles)

    def resolve_sources(self) -> None:
        """Resolve and configure declarations before backend materialization."""
        if self.builder.is_finalized:
            return

        builder_resolver = getattr(self.builder, "resolve_sources", None)
        if builder_resolver is not None:
            builder_resolver()
        elif getattr(self.builder, "backend", None) == "newton":
            for declaration in self._assets.values():
                if (
                    declaration.kind == "articulation"
                    and declaration.source_configurator is not None
                ):
                    self._resolve_articulation_source(declaration.descriptor)
        else:
            return

        for declaration in self._assets.values():
            configure = declaration.source_configurator
            if configure is None:
                continue
            configure(declaration.descriptor)
            self._bind_resource_materials(declaration.descriptor)
            declaration.source_configurator = None

    def track(
        self,
        kind: _AssetKind,
        uid: str,
        descriptor: Any,
        *,
        facade: Any | None = None,
    ) -> None:
        """Track a descriptor that was already added to ``SceneBuilder``."""
        if uid in self._assets:
            raise ValueError(f"Spawn asset uid is already declared: {uid!r}.")
        self._initialize_facade_declaration(facade, descriptor)
        declaration = _AssetDeclaration(kind, descriptor, facade)
        self._assets[uid] = declaration
        handles = self.handles(uid)
        if facade is not None and handles:
            facade.attach_spawn_handles(handles)

    def remove(self, uid: str) -> None:
        """Remove a declared asset from its DexSim owner."""
        self._require_removable(uid)
        declaration = self._assets[uid]
        binding = getattr(declaration.facade, "_visual_binding", None)
        if binding is not None:
            binding.remove()
            declaration.facade._visual_binding = None
        if getattr(declaration, "declaration_only", False):
            del self._assets[uid]
            return
        if declaration.kind == "rigid_object_group":
            for member in declaration.descriptor:
                self.builder.remove_object(member.name)
        else:
            remove_name = {
                "visual_object": "remove_object",
                "rigid_object": "remove_object",
                "articulation": "remove_articulation",
            }[declaration.kind]
            removed = getattr(self.builder, remove_name)(declaration.descriptor.name)
            if removed is None:
                raise KeyError(f"Spawn asset is absent from SceneBuilder: {uid!r}.")
        del self._assets[uid]
        pending = getattr(self, "_pending_material_assignments", None)
        if pending is not None:
            self._pending_material_assignments = {
                key: materials for key, materials in pending.items() if key[0] != uid
            }

    def _require_removable(self, uid: str) -> None:
        """Validate removal before mounted render resources are detached."""
        declaration = self._assets[uid]
        if getattr(declaration, "declaration_only", False):
            return
        if declaration.kind in {
            "material_points",
            "soft_object",
            "cloth_object",
            "fluid_object",
            "cable_object",
        }:
            raise NotImplementedError(
                "DexSim Spawn does not yet expose pending removal for "
                f"{declaration.kind.replace('_', ' ')}."
            )
        self._require_mutable_topology()

    def _require_mutable_topology(self) -> None:
        """Reject unsupported Newton rebuilds before changing scene resources."""
        if self.builder.is_finalized and (self._has_cables or self._has_particles):
            raise NotImplementedError(
                "DexSim does not support physical topology changes in finalized "
                "cable or particle scenes; recreate the simulation."
            )

    def commit(self) -> Any:
        """Finalize once or let the current ``Scene`` consume pending changes."""
        if not self.builder.is_finalized:
            self.resolve_sources()
            with self._native_material_scope():
                result = self.builder.finalize()
        else:
            result = self.builder.result
            assert result is not None
            if self.builder.has_pending_changes or result.needs_rebuild:
                if getattr(self, "_pending_material_assignments", None) is None:
                    self._pending_material_assignments = (
                        self._capture_material_assignments()
                    )
                with self._native_material_scope():
                    result = result.rebuild(self.builder)

        for uid in self._assets:
            self._configure_materialized_source(uid)
        self.builder.result = result
        return result

    def _capture_material_assignments(
        self,
    ) -> dict[tuple[str, int, str | None], list[Any]]:
        """Snapshot current per-segment assignments before native resources rebuild."""
        from embodichain.lab.sim.material import _capture_render_materials

        assignments = {}
        for uid, declaration in self._assets.items():
            facade = declaration.facade
            if facade is None or not getattr(facade, "is_spawn_bound", False):
                continue
            links = facade.link_names if declaration.kind == "articulation" else [None]
            for instance_idx, entity in enumerate(self.handles(uid)):
                for link in links:
                    render_body = (
                        entity.get_render_body()
                        if link is None
                        else entity.get_render_body(link)
                    )
                    if render_body is not None:
                        assignments[(uid, instance_idx, link)] = (
                            _capture_render_materials(render_body)
                        )
        return assignments

    def _restore_material_assignments(self) -> None:
        """Replay current assignments; retain the snapshot when preparation must retry."""
        from embodichain.lab.sim.material import _restore_render_materials

        assignments = getattr(self, "_pending_material_assignments", None)
        if assignments is None:
            return
        for (uid, instance_idx, link), materials in assignments.items():
            if uid not in self._assets:
                continue
            entity = self.handles(uid)[instance_idx]
            render_body = (
                entity.get_render_body()
                if link is None
                else entity.get_render_body(link)
            )
            if render_body is None or render_body.get_mesh_count() != len(materials):
                raise RuntimeError(f"Render material topology changed for {uid!r}.")
            _restore_render_materials(render_body, materials)
        self._pending_material_assignments = None

    def bind(self) -> None:
        """Complete post-finalize runtime binding for declared facades.

        Native entity creation belongs to ``SceneBuilder`` and its backend
        adapter. This method only attaches handles that were unavailable during
        declaration, then lets each facade create its result-dependent
        Batch/Data state through ``bind_spawn()``. Eager Default handles may
        already be attached; deferred Newton handles are resolved here.
        """
        result = self.builder.result
        if result is None or not self.builder.is_finalized:
            raise RuntimeError("Spawn scene must be materialized before binding.")

        self._restore_material_assignments()
        pending = []
        for uid, declaration in self._assets.items():
            facade = declaration.facade
            if facade is None or not facade.is_declared:
                continue
            if (
                declaration.kind == "visual_object"
                and getattr(
                    getattr(self, "_material_resources", None), "renderer", None
                )
                == "no-render"
            ):
                # NoRender has no transform batch for render-only actors.
                # Keep their geometry/material declarations without binding.
                continue
            if not facade._entities:
                facade.attach_spawn_handles(self.handles(uid))
            if declaration.kind == "articulation":
                from ..objects.backends.newton import _requires_mujoco_reset

                if _requires_mujoco_reset(result):
                    pending.append(facade)
                    continue
            facade.bind_spawn(result)

        if not pending:
            return
        retained = [
            item.facade
            for item in self._assets.values()
            if item.kind == "articulation"
            and item.facade is not None
            and item.facade.is_spawn_bound
        ]
        if len(pending) == 1 and not retained:
            pending[0].bind_spawn(result)
        else:
            from ..objects.backends.scene import _reset_mujoco_articulations

            # Keep every facade retryable if binding or the shared reset fails.
            with ExitStack() as bindings:
                for obj in pending:
                    bindings.enter_context(obj._spawn_binding(result))
                # Rebuilds keep existing robots live. Append them after the new
                # rows to satisfy the complete-world restriction without rehoming.
                handles = [
                    handle for obj in (*pending, *retained) for handle in obj._entities
                ]
                _reset_mujoco_articulations(
                    result.create_articulation_batch(handles), pending, None
                )

    def bind_visuals(self) -> None:
        """Bind render companions after physical and sensor metadata is ready."""
        for declaration in self._assets.values():
            binding = getattr(declaration.facade, "_visual_binding", None)
            if binding is not None:
                binding.bind(self.builder.result)

    def sync_visuals(self) -> None:
        """Publish owner-local visual transforms without advancing physics."""
        for declaration in self._assets.values():
            binding = getattr(declaration.facade, "_visual_binding", None)
            if binding is not None:
                binding.sync()

    def _gaussian_capture_state(self) -> dict[str, object]:
        """Snapshot instance parameters without copying source point arrays."""
        state = {}
        for uid, declaration in self._assets.items():
            binding = getattr(declaration.facade, "_visual_binding", None)
            if binding is not None:
                if binding.has_gaussians:
                    state[uid] = binding.describe()
            elif declaration.facade is not None and _has_native_gaussian_renders(
                declaration.descriptor
            ):
                state[uid] = declaration.facade.get_visual_elements()
        return state

    @property
    def has_visual_composition(self) -> bool:
        """Whether any declaration owns explicit companion visuals."""
        return any(
            getattr(d.facade, "_visual_binding", None) is not None
            for d in self._assets.values()
        )

    @property
    def has_gaussians(self) -> bool:
        """Whether managed declarations contain Gaussian resources."""
        return any(
            (
                binding.has_gaussians
                if (binding := getattr(d.facade, "_visual_binding", None)) is not None
                else _has_native_gaussian_renders(d.descriptor)
            )
            for d in self._assets.values()
        )

    def prepare_runtime_config(self, result: Any) -> None:
        """Apply facade configuration required before backend initialization.

        Default Direct GPU simulation snapshots some native articulation
        properties during initialization. Articulation facades therefore get
        a narrow pre-bind hook after materialization but before the manager
        initializes backend runtime buffers.
        """
        if result is not self.builder.result or not self.builder.is_finalized:
            raise RuntimeError("Spawn scene must be materialized before runtime setup.")

        for uid, declaration in self._assets.items():
            facade = declaration.facade
            if facade is None or declaration.kind != "articulation":
                continue
            if not facade._entities:
                facade.attach_spawn_handles(self.handles(uid))
            facade._prepare_spawn_runtime_config(result)

    def close(self) -> None:
        """Release Spawn resources and facade references."""
        result = self.builder.result
        self._pending_material_assignments = None
        for declaration in self._assets.values():
            binding = getattr(
                getattr(declaration, "facade", None), "_visual_binding", None
            )
            if binding is not None:
                binding.handles.clear()
                binding._scene_gaussian_handles.clear()
                binding.gaussian_batch = None
                binding.materials.clear()
                binding.default_materials.clear()
                declaration.facade._visual_binding = None
        try:
            if result is not None:
                result.close()
        finally:
            self.builder.result = None
            self._assets.clear()
            getattr(self, "_reserved_visual_names", set()).clear()
            self._usd_texture_files.close()
            self._usd_source_files.close()
            getattr(self, "_no_render_material_definitions", {}).clear()
            if hasattr(self, "_material_resources"):
                self._material_resources.close()
                self._resource_material_definitions.clear()

    def handles(self, uid: str) -> tuple[Any, ...]:
        """Return currently materialized handles for one logical asset."""
        result = self.builder.result
        if result is None:
            return ()
        declaration = self._assets[uid]
        if declaration.kind == "rigid_object_group":
            paths = tuple(
                f"{arena}/{member.name}"
                for arena in self.arena_names
                for member in declaration.descriptor
            )
        elif declaration.descriptor.per_env:
            paths = tuple(
                f"{arena}/{declaration.descriptor.name}" for arena in self.arena_names
            )
        else:
            paths = (declaration.descriptor.name,)
        if any(path not in result.handles for path in paths):
            return ()
        return tuple(result.handles[path] for path in paths)

    def rigid_geometry_descriptor(self, uid: str) -> ObjectDesc:
        """Borrow the authored geometry of a declared rigid or visual object."""
        declaration = self._assets[uid]
        if declaration.kind not in ("rigid_object", "visual_object"):
            raise ValueError(f"{uid!r} has no rigid geometry descriptor.")
        return declaration.descriptor

    def _initialize_facade_declaration(
        self, facade: Any | None, descriptor: Any
    ) -> None:
        """Give a Spawn facade the instance count owned by this scene.

        The duck-typed fallback keeps ``SpawnScene`` usable by lightweight
        callers that only need descriptor tracking and do not expose an
        EmbodiChain object facade.
        """
        if facade is None:
            return
        initialize = getattr(facade, "_initialize_spawn_declaration", None)
        if initialize is not None:
            initialize(self._num_envs if getattr(descriptor, "per_env", True) else 1)

    def _resolve_articulation_source(self, descriptor: Any) -> None:
        """Resolve one descriptor through the available DexSim boundary."""
        builder_resolver = getattr(
            self.builder,
            "resolve_articulation_source",
            None,
        )
        if builder_resolver is not None:
            builder_resolver(descriptor)
            # Keep the invalid-source COM policy identical when a newer
            # SceneBuilder supplies its own resolver implementation.
            from embodichain.lab.sim.spawn.source import _clear_invalid_source_com

            _clear_invalid_source_com(descriptor)
            return

        from embodichain.lab.sim.spawn.source import resolve_articulation_source

        resolve_articulation_source(self.builder, descriptor)

    def _can_resolve_before_materialization(self) -> bool:
        """Return whether exact source metadata is available before add."""
        return (
            getattr(self.builder, "resolve_articulation_source", None) is not None
            or getattr(self.builder, "backend", None) == "newton"
        )

    def _configure_materialized_source(self, uid: str) -> None:
        """Apply a pending source config to an eager Default articulation."""
        declaration = self._assets[uid]
        configure = declaration.source_configurator
        if configure is None or declaration.kind != "articulation":
            return

        handles = self.handles(uid)
        if not handles:
            return

        result = self.builder.result
        assert result is not None
        if result.backend != "dexsim":
            raise RuntimeError(
                "Newton articulation source configuration must run before "
                "SceneBuilder.finalize()."
            )

        prototype = declaration.descriptor
        source = (
            prototype
            if getattr(prototype, "links", None) or getattr(prototype, "joints", None)
            else handles[0].articulation_desc
        )
        # The Default URDF loader owns the native source mass properties but
        # does not copy them into ``LinkDesc``. Capture them before compiling
        # the sparse overlay, then apply only explicitly configured link
        # physics. This keeps the source tensor intact by default while still
        # presenting both backends with one resolved descriptor contract.
        from embodichain.lab.sim.spawn.source import (
            _apply_dexsim_source_overlay,
            _capture_dexsim_source_physics,
            _retain_dexsim_source_descriptor,
        )

        _capture_dexsim_source_physics(handles[0], source)
        configure(source)
        if getattr(source, "_embodichain_preserve_source_physics", False):
            for handle in handles:
                _retain_dexsim_source_descriptor(handle, source)
        else:
            for handle in handles:
                _apply_dexsim_source_overlay(handle, source)
        declaration.source_configurator = None
