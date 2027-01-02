# Physics configuration and source overlays

Read this for backend resolution and portable-versus-native property ownership.
Return to the [simulation overview](simulation-system.md) for lifecycle entry.

## Backend, solver and device resolution

`SimulationManagerCfg.physics_cfg` selects the backend by config type.
`cfg/physics.py` owns `PhysicsBackendCfg`, `DefaultPhysicsCfg` and
`NewtonPhysicsCfg`; do not add another backend string to the manager config.
Gym's file-owned selector and composition rules belong to
[environment configuration](../env-framework/configuration.md).

An explicit manager `device` (or legacy `sim_device`) overrides the physics
config device. Omission preserves the backend default. Environment tensors
use `sim.device`; `gpu_id` selects the render GPU and fills an unindexed CUDA
device, not a separate environment tensor device.

Native threading is internal to the manager. When converting to
`dexsim.WorldConfig`, retain DexSim's default thread mode and set
`cpu_num=1` for both backends. The native zero value selects an automatic
CPU budget. These settings do not configure Newton solver parallelism.

`DefaultPhysicsCfg.cache_material` controls native material reuse.
`DefaultPhysicsCfg.num_substeps` divides each manager physics interval into
native integration steps (default one). Manager time, control/observer intervals
and render publication keep the outer interval. This permits integration
refinement without changing task durations; it does not add controller updates
or contact observations between native steps.
`SimulationManagerCfg.scene_node_capacity` sets World capacity before creation;
`None` retains the native default. Gym accepts the former in `physics_config`
and the latter at the top level through `config_to_cfg()`.

`SimulationManagerCfg.enable_ground_plane` controls creation of the built-in
physical/render plane, defaults true, and is not a runtime visibility switch.
Contact-free or model-authored-boundary scenes disable it explicitly. A Gym
environment component owns this setting; deployments cannot repeat it.

Newton `solver_cfg=None` preserves DexSim's scene-aware `DexUniSolverCfg`.
The default `composed` kernel resolves ownership and contacts from the complete
Spawn scene. Explicit configuration uses `solver_type: dexuni` and
`kernel: cha` to select DexUniCHA. Put CHA settings under
`cha_options`, or pass a native `DexUniCHASolverCfg` in Python. CHA requires
CUDA without gradients. Preflight and `NewtonPhysicsBackend.solver_type`
resolve it to `dexunicha`. See [deformables](deformables.md#dexunicha-cloth)
for its material and attachment requirements.

For composed scenes, `contact_mode="auto"` retains the native contact-path
policy; automatic dynamic rigid scenes keep articulations and free rigid bodies
in `pure_mujoco` even when Newton collision detection is selected
(`use_mujoco_contacts=False`, reported with `ownership_reason` and
`contact_reason` in `get_solver_diagnostics()`). Expert settings use the native option groups
(`vbd_options`, `mujoco_options`, `collision_options`); unknown solver names
are rejected for mappings and native config objects, and flat DexUni options
are rejected by native validation.
Rigid-only environments can opt into DexUni's native MuJoCo path for the whole
scene with `dexuni_mujoco_joints_per_arena`. Supply the number of finalized
joints in one arena, including fixed and free-body joints. The manager expands
ownership across arenas and checks the finalized joint count. This option is
exclusive with explicit native joint and articulation selectors.
Fluid settings belong under [DexUni's nested DFSPH configuration](fluids.md);
there is no separate DFSPH solver family. Composed robot presets select
`newton_dexuni` before the MuJoCo aliases and portable fallbacks. CHA picks
`newton_dexunicha` before the portable Newton and default presets. Gradient mode
requires an explicit `semi_implicit` solver, composed DexUni with an enabled MuJoCo
adjoint, or a direct/named provider supporting the requested gradient mode.
Sleeping remains opt-in. Forward DexUni accepts `mujoco_options.enable_sleeping`
and optional `nvmax_buckets`. Articulation `root_props.newton_sleep_policy`
sets per-tree eligibility without enabling the solver feature. Preserve the
source policy when omitted. Pure MuJoCo contact and inertia writes wake
affected worlds when their ownership is known.
For CUDA `pure_mujoco`, pair `requires_grad=True` with a
native `MuJoCoAdjointCfg` or its field mapping under `solver_cfg.adjoint`
(defaulting to `mesh_contact_mode="manifold"` and
`unsupported_pair_policy="warn"`; set `mujoco_options.enable_multiccd=True`
for non-plane convex mesh pairs, and keep native MuJoCo contacts,
`update_data_interval=1`, and dense or CSR sparse constraints).
DexSim sizes omitted `njmax` from topology, contact dimensions, cone and
adjoint contact slots. Explicit budgets retain 16-row alignment.
The analytic path keeps Warp model gradients off and owns its forward
CUDA graph independently of Newton step capture.

Functional Scene calls additionally require the provider's
functional dynamics service. Python callers pass DexSim's
`ProviderNewtonSolverCfg` with a provider class/zero-argument factory directly
through `solver_cfg`; this path does not inspect installed metadata. DexSim
creates fresh instances per model build. Installed `dexsim.newton_solvers`
names pass through to DexSim's `RegisteredNewtonSolverCfg`; unregistered names
remain errors. Read exact solver options/defaults in `cfg/physics.py` and the
installed DexSim config types; do not substitute a
hardcoded fallback when an expected DexSim API is absent.
`mesh_bvh_constructor` selects the mesh and heightfield query acceleration
structure. `None` keeps the native default.

The spring-slider provider lives only in
`scripts/tutorials/sim/simple_newton_solver/`; see its
[tutorial](../../../docs/source/tutorial/simple_newton_solver.rst) for functional
Scene stepping. It is not a packaged solver or registered entry point.

Articulation initialization also calls `reset(clear_dynamics=False)` without a
later coordinated clear. Preserve its position hold targets and mimic target
propagation when the solver accepts them. Query the finalized public
`Scene.dynamics_capabilities().supported_control_fields`; only an explicit
exclusion of `joint_target_q` suppresses that command. Released SDKs predating
extensions retain their unrestricted target behavior. Extension SDKs missing
the query require an upgrade instead of guessing support from solver names.

`collision_cfg` owns the external Newton contact pipeline. Its
`update_interval=None` updates at the first local solver substep; positive `k`
updates at `0, k, 2k, ...`, reusing contacts between updates. `collision_cfg=None`
omits that pipeline. Solvers using internal contacts (including composed DexUni and
MuJoCo-Warp with `use_mujoco_contacts=True`) need their own configuration;
external-pipeline tuning does not configure internal contact generation.
The manual differentiable trajectory requires the external pipeline; see
[differentiable environment](../differentiable-env/differentiable-env.md).
CHA uses the external pipeline. Its optional
`collision_cfg.enable_rigid_soft_full_surface_contact` requests face and edge
witnesses on supporting SDK builds.

DexUni preserves its one-way contact policy unless `coupling="two_way"` is
explicit. Two-way feedback requires dynamically integrated MuJoCo joints and
supports full-surface rigid-soft feedback in current DexSim builds. Native
validation owns compatible contact modes and option combinations. Prescribed kinematic trajectories
cannot respond to contact reactions. Forward solver expert options through
`NewtonPhysicsCfg.solver_cfg`; DexSim owns their validation and dispatch.
The current [DFSPH composition](fluids.md) remains one-way even when DexUni's
rigid/soft coupling options are set to two-way.
Articulation gravity compensation and passive damping are separate creation
settings; see [articulation adapters](articulation-adapters.md).
`async_sync`, `rigid_transform_sync_mode`, `capture_acquire_timeout` and
`capture_wait_log_interval` pass straight to DexSim `NewtonCfg`. Solver
diagnostics (graph status, effective VBD options, contact capacity) are read
from `sim.spawn_result.get_solver_diagnostics()` after `prepare()`.

`add_rigid_constraint()` returns a stable scene-owned batch across any two
distinct owners (rigid-to-rigid, articulation-to-rigid, or
articulation-to-articulation). The shared
`objects/constraint.py` facade owns activation masks, initial and live frames
and selected reset. `attach()` captures `inv(T_B) @ T_A @ frame_A`, while
`enable()` restores the declared target. Legacy create activates selected rows
and preserves the first configuration's reset default. Only fully released
on-demand pairs can reuse a name for different endpoints or Newton solver
parameters. `destroy()` unregisters
through the manager. Both backends restore configured activation (default off)
when either endpoint resets.
`objects/backends/constraint/` owns native view writes. Default manages arena
joints and ignores `newton_solref`/`newton_solimp`. Composed non-gradient
DexUni requires both endpoints in the dynamic MuJoCo partition and forwards
optional `newton_solref`/`newton_solimp` to `add_equality_weld()`.
`spawn/constraints.py` reserves template rows before
replication, verifies the solver projection and coalesces notifications before
stepping. A new pair after prepare requires a mutable model rebuild. Rebind
replays live frames and configured `solref`/`solimp`. A failed weld mapping
invalidates the views until the
next successful bind. Generic USD `ConstraintDesc` remains Default-only.

The manager
rechecks contact support after Newton solver resolution. DexUni requires
per-row `ContactBuffer` quantity validity. DexUni MJMPM uses particle contact
impulses as its contact interface. SDK builds with CPU MuJoCo contact reporting
expose solved impulses through `ContactSensor`. One-way coupled DexUni can
expose VBD geometry with unavailable impulse quantities. Inspect the query's
aggregate capabilities and each row's quantity validity. See
[sensors](../sensor-system/sensor-system.md).

## Sparse source physics

`asset_physics_mode="preserve"` retains source physics;
`"overlay"` applies non-`None` config fields after source translation. The
same policy covers USD rigid objects and USD/URDF articulations. Generic rigid
objects/articulations preserve by default; Robot configs overlay their authored
drives. Preserve mode keeps the source actor and scale even when saved config
fields contain legacy defaults; explicit actor/scale changes require overlay.
Preserve-mode articulation configs warn about ignored overlay fields.
Root import intent is handled separately in
[articulation adapters](articulation-adapters.md).

Unset USD actor type, scale, root flags and placement retain parsed source
values. An explicit singleton `source_pose_mode` replaces, preserves or offsets
the source transform. Singleton translation resolves a runtime-owned config
copy, preserving caller placement intent for repeated imports and Gym
replacement comparisons. Returned facade configs store resolved absolute poses
in `config` mode, so copying them for replacement retains source offsets and
scene placement without applying them again. Sparse pose keys preserve explicit
zero values; only omitted pose fields retain source placement in `auto` mode.
Non-USD rigid and URDF articulation imports keep their
dynamic/unit-scale and fixed-root defaults respectively. Whole-scene
`add_usd(UsdImportCfg(...))` applies sparse dictionary fields before Spawn
declaration. Source subtree and variants belong to its `source`; namespace and
scene placement belong to the import recipe.

`RigidBodyPhysicsCfg` is the single grouped schema. `mass_props`,
`rigid_props`, `collision_props` and `material_props` each own one physical
concept; concrete subclasses/local backend discriminators carry native fields.
`None` means leave source/backend intent unchanged. `link_attrs` carries the
same partial schema. Never replace a parsed source descriptor wholesale with
a sparse config, and never write link physics for a joint-only overlay.

`MassPropertiesCfg.recompute_inertia` explicitly discards source inertia so
geometry plus effective mass/density can derive it. Explicit inertia and
recomputation are mutually exclusive. Positive mass can preserve a valid
source tensor; density requires recomputation. Invalid source inertia with
collision geometry takes the shared geometry-derived fallback. Default source
capture must preserve replication collision filters while filling mass/COM.
COM adapters follow the [quaternion boundary](simulation-system.md#quaternion-and-pose-convention).

## Geometry and contact policy

Static Newton terrain uses `MeshCollisionCfg(approximation="heightfield",
heightfield_resolution=...)`. The collision adapter must fetch the cooked
height grid and native cell diagonals. Source triangles and render geometry
cannot stand in for that surface.

`MeshCfg.collision` owns collision approximation and cooking, including Newton
SDF/hydroelastic settings. The strategy is explicit, not inferred from numeric
parameters. Rigid physics and articulation link overlays do not own cooking;
imported articulation geometry retains its source approximation. Parser
compatibility and current algorithm defaults stay in `shapes.py`,
`cfg/rigid_object.py` and `spawn/descriptors.py`, not duplicated here.

Portable `contact_offset/rest_offset` becomes Newton margin/gap:
`rest_offset → margin`, `contact_offset - effective_margin → gap`. Native
margin/gap take precedence; an ambiguous standalone contact offset is rejected
for Newton. Source overlays remain sparse. The compiler separately fills the
application's missing imported-shape gap after source resolution, even in
preserve mode, without replacing explicit zero, margins or materials. Inspect
`spawn/descriptors.py` for these application defaults rather than altering
DexSim global defaults.

Newton `condim`, `contype` and `conaffinity` belong in collision descriptors
before preparation; friction coefficients and raw MuJoCo `solref`, `solimp` and
`solmix` belong in material properties. Explicit `solref` retains its native
positive or direct-mode meaning. New typed declarations use only
`NewtonRigidBodyMaterialCfg`; it owns validation. Legacy dictionary input with
collision-owned raw contact keys migrates once in `RigidBodyPhysicsCfg.from_dict`
with a deprecation warning. Explicit non-None material values win in that block;
after migration, link-local values override global material values normally.
Sparse global and named-link robot overlays preserve portable preset fields
when promoting collision/material groups to a backend subtype. Nested compound
and variant collision mesh paths, including each decoded particle-only boundary,
resolve through the Gym data-root loader.
Use per-link overlays for contact intent, not
finalized solver-array mutations. `has_particle_collision` is
per-shape participation; Arena isolation remains scene-owned.

Rigid USD import rejects a parsed disabled body with authored child colliders
but no retained collision pieces. Use direct compound construction if the
installed USD parser drops these colliders.

File-backed Newton collision queries read each prepared shape independently,
including cooked hulls, local poses and scales. Explicit particle-only boundaries
are excluded from rigid planner geometry; disabling ordinary rigid contacts keeps
their geometry queryable. Static model transforms are returned in the owning body
frame. A disabled default ground accepts an idempotent collision-disable request;
enabling or editing a nonexistent ground fails before descriptor access.

`DefaultRigidBodyPropertiesCfg.has_gravity` is Default-native configuration,
not a portable cross-solver gravity feature; source assets need overlay mode
to apply it. Runtime `Articulation.set_gravity(enable, env_ids)` currently
delegates to native entities through `objects/backends/controls.py`. It does
not expose per-link selection or a rigid-object equivalent. Do not infer a
Newton capability or automatic reset baseline from this native helper.

## Change sites and validation

`cfg/rigid.py`, `cfg/rigid_object.py`, `cfg/articulation.py` and `cfg/asset.py`
own physics schema and parsing; `shapes.py` owns mesh configuration.
`spawn/descriptors.py` owns translation/merging and
`spawn/source.py` resolves imported metadata. Use `physics/` for manager-level
backend policy. Robot preset selection belongs to `SimulationManager.add_robot()`
and [robot context](../robot-system/robot-system.md).

Focused coverage: `tests/sim/test_rigid_physics_cfg.py`,
`tests/sim/test_sim_manager_cfg.py`, `tests/sim/test_cfg.py`,
`tests/sim/spawn/test_descriptors.py`, `tests/sim/spawn/test_source.py`, and
`tests/sim/objects/test_backend_physics_helpers.py`. Select tests for the affected
property, particularly sparse overlays, inertia fallback and backend rejection.
