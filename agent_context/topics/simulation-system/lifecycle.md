# Simulation lifecycle and runtime controls

Read this for manager/Spawn ordering, mutation, reset and native lifetime.
Return to the [simulation overview](simulation-system.md) for ownership.

## Readiness and topology

`SimulationManager.prepare()` in `embodichain/lab/sim/sim_manager.py` owns
readiness; `spawn/scene.py` owns declaration coordination. The ordering is:

1. If unfinalized or dirty, detach parented cameras before rebuilding their
   native parents. Run the backend pre-build validation/initialization hook,
   then resolve/configure sources and commit Spawn topology.
2. Apply Default articulation root properties before Direct GPU buffers capture
   them. Delegate runtime setup to `PhysicsBackend.prepare_spawn_runtime()`.
3. Replay the current per-segment [material assignments](materials.md) captured
   before rebuilding, then bind declared facades in place; publish their state through
   `PhysicsBackend.sync_render_state()` without a physics step.
4. Attach parented cameras and publish the ready topology revision only after
   every stage succeeds.

Newton source metadata/overlays precede its immutable model build; Default
configures materialized sources. Failed source resolution/configuration stays
pending. A later preparation retries incomplete runtime, facade, render or
camera work without unnecessarily recommitting topology. Revision markers
advance after success; never mark a partially constructed facade bound.

`BaseEnv._setup_scene()` assembles the scene headlessly and propagates the
environment count; the environment prepares before metadata-dependent setup.
Standalone callers declare their entire initial scene before preparing. Viser
may start an empty server during construction, but that must not finalize it.

## Runtime mutations

Runtime rigid-object addition/removal prepares immediately. For same-UID
replacement use `replace_rigid_object()` or `replace_rigid_objects()` rather
than separate removal/addition: configurations are translated before mutation,
then replacements are declared and prepared once. Batch UIDs must be distinct
and already present; an empty batch does not prepare. Returned facades follow
input order. Discard replaced handles; replacements receive new physical
baselines while other assets retain runtime state. Native preparation failure
propagates without rollback. Randomization requiring the replacements runs
after this boundary.

Spawn-owned asset removal checks pending-removal and topology restrictions
before detaching mounted cameras or marker groups. A rejected removal leaves
the asset, sensors and marker attachments usable. NoRender declaration-only
visual objects remain removable without rebuilding physical topology.

Pending Newton topology/descriptor changes requiring a new immutable model
become usable only after preparation. Keep model rebuilding in Spawn; object
facades must not create a second runtime ownership path.

`SimulationManager.get_newton_contact_properties` and
`set_newton_contact_properties` reuse the bound rigid or articulation batch.
Rows follow `env_ids`, columns follow `link_names`. Reads gather the first
shape and writes update every shape. DexSim checks the entire selection,
including scheduled writers, before committing. Rebuild-only options stay in
creation-time configuration. Cable and plastic deformable resets delegate
to `batch.reset(rows=...)`. A mixed selection uses one `Scene.reset_objects`
call for cross-object preflight.

## Reset and native lifetime

`RigidBodyData`, `ArticulationData` and `RigidBodyGroupData` capture resolved
mass, inertia and COM baselines after materialization. Their leading layouts
are environment, environment/link and environment/object respectively.
`default_mass`, `default_inertia` and `default_com_pose` are initialization
snapshots: setters/randomizers must not mutate them. Reset restores selected
rows before episode initialization events run.

Visual and semantic environment selections share strict index validation before
geometry reads or visibility writes. Descriptor-owned visual operations use each
selected row's effective variant config. A visibility command rejects any selected
row without explicit visuals before writing; reset restores only selected explicit
visual rows, preserving implicit and unselected visibility.

Manager reset covers all Newton articulations in each selected solver world.
For sparse MuJoCo input, `SpawnScene.bind()` and manager resets group the
initial positions and dynamics clear into a single native write. On reset,
write selected free bodies and rigid groups before this operation so their
state reaches the next solver step. The batch adapter in
`objects/backends/scene.py` pads mixed DOF counts and carries
retained robots' state through topology changes. Single-robot resets use
`Articulation.set_state(clear_dynamics=True)`. With every-step input sync,
the manager can still restore individual poses before clearing the batch.
Excluding a subset of articulations in a MuJoCo world is rejected before
facade changes.
Other resource exclusions and environment selections remain honored.

Default root-pose writes reuse their Scene batch to publish descendant poses.
A standalone selected CUDA kinematics update waits on the
Torch stream that produced its indices before calling the native API.

The backend may handle physical reset atomically before the per-object path.
Newton scenes containing cables use a complete `Scene.reset_arenas()` boundary;
the manager retains visual-object, light and sensor reset ownership, including
their environment selections and exclusions. Physical exclusions and runtime property restoration are
unsupported in this path; see [cable state and reset](deformables.md#cable-objects).

DexUniCHA seeds configured joint positions before Spawn captures model defaults.
The manager resets complete selected Arenas with `Scene.reset(reset_clock=False)`
to restore solver history and physical state. Physical exclusions fail before
reset. Explicit state writes can change Newton's joint defaults. Restore
configured positions and hold targets, clear velocities and efforts, and
reset materials, mass properties and interpolation caches for selected rows.

Use `with SimulationManager(cfg) as sim:` or call `sim.close()` from the
owner. Both perform instance-local teardown without exiting the process.
A successful close is idempotent. A failed close reports its error without
retrying partial destruction. A failed constructor unregisters its own slot
before World allocation and closes its own World after allocation. On error,
clear unwound traceback frames retaining child views before teardown and
preserve the primary error. Keep borrowed views in a function that returns
before context exit. A Python `with` statement does not create a new scope.

The owner closes its own simulation synchronously. No global drain or process
exit is involved. [Gym environments](../env-framework/env-framework.md) close
their own manager. Registry removal checks object identity after ID reuse.

`_release_resources()` stops visualization and unregisters this instance even
on failure. `_release_world()` stops recording/window rendering, calls
`PhysicsBackend.prepare_for_teardown()`, and drops facade data/material references
before running GC while parents still live. Collect newly unreachable wrapper
cycles before closing Scene; a collection before dropping those references can
leave their destructors until after native parent teardown.
Newton synchronizes its resolved Warp CUDA device and releases render-link
views before Spawn closes skeletons. Cameras and result-scoped facade/batch
references are released before Scene, Arena and World teardown. Instance IDs
must remain unique among live managers; global native-world-count waiting is
safe only once no registered managers survive.

## Newton controls before preparation

Register through the manager; it expands logical UIDs into Arena paths. Tasks
must not reach into `_spawn_scene.builder`.

| Manager API | Cross-module contract |
|---|---|
| `register_kinematic_joint_trajectory()` | Declare the articulation first. Positions `[env, frames, dof]` follow public qpos order or explicit `joint_names`. Optional root poses have shape `[env, frames, 4, 4]`. Use `initialize_pose` to seed the model from the first sample. |
| `register_kinematic_nodal_trajectory()` | Declare deformable with selected nodes inactive; offsets `[env, samples, selected_nodes, 3]` are relative to finalized initial world positions |
| `register_contact_material_schedule()` | Declared rigid object/robot/articulation; piecewise-constant shape friction/stiffness/damping tracks |
| `register_particle_contact_material_schedule()` | Targeted DexUni deformable material via `uid`; omitted UID retains legacy scene-wide particle properties |
| `add_runtime_control()` | Any DexSim `RuntimeControl` without a dedicated method (for example `RealtimeJointTargetControl`); pass one scene-wide instance or a `factory(arena_name, env_index)`; targets use `f"{arena_name}/{uid}"`; returns the registered controls |

All registrations reject finalized scenes. Joint, shape-material and targeted DexUni particle-material controls remain
graph-compatible; nodal trajectories and legacy scene-wide particle-material
schedules perform host writes and disable CUDA Graph replay. Nodal `fps` enables linear
substep interpolation; without it each substep consumes a sample. Particle
indexing rules are in [deformables](deformables.md).

## Change sites and validation

Use `sim_manager.py` for lifecycle sequencing, `spawn/scene.py` for commit/bind
coordination, `physics/base.py` and backend implementations for runtime hooks,
and `_runtime_controls.py` for nodal controls and creation joint-state seeding. `BaseEnv` owns Gym ordering.

`tests/sim/test_sim_manager.py` covers retry without recommit, render sync,
camera attachment, replacement, control registration, reset and teardown.
`tests/sim/spawn/test_scene.py` covers declaration/source/binding state;
`tests/sim/test_runtime_controls.py` covers nodal behavior and one-shot joint seeding. Physical
baseline tests live with the corresponding objects under `tests/sim/objects/`.

## Batched RL controls and property writes

`_register_joint_dc_motor_control()` installs a graph-compatible motor before
scene preparation, resolving public joint names in Arena order. Effort is held
through solver substeps and refreshed at the next outer physics step.
`configure_ground_plane_collision()` sets ground geometry and Newton collision
options before preparation; calls after preparation fail.

Spawn-bound Newton articulations forward unique selected mass, principal
inertia and COM-pose writes through Scene batches. Public COM poses remain
XYZ + XYZW; the adapter converts the batch pose convention. Duplicate selections
retain ordered per-entity behavior. Matching DexSim selected-link batch methods
are required. `preserve_mesh_transform` retains authored collision mesh pose
and scale when explicitly selected in Newton collision configuration.
