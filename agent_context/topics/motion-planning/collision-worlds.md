# Collision-world integration

Read when changing planner obstacle identity, scene conversion or live pose
binding. Return to [motion planning](motion-planning.md) for other entry points.

## Owners

| Boundary | Source |
|---|---|
| Generic world declaration | `embodichain/lab/sim/motion/planners/base_planner.py` → `CollisionWorldInfo` |
| Option copying and per-attempt binding | `embodichain/lab/sim/motion/motion_generator.py` |
| cuRobo world config, cache and updates | `embodichain/lab/sim/motion/planners/curobo/curobo_planner.py` |
| Collision-shape descriptors to native scene | `embodichain/lab/sim/motion/planners/curobo/curobo_yaml.py` |
| Owned observed query/payload values and scoped motion factory | `embodichain/lab/sim/motion/planners/curobo/payload.py` |
| Registry/provider agreement | `embodichain/lab/task_program/semantics/scene.py` → `SceneRegistry` |

## Logical identity survives geometry expansion

For registry-backed planning, pass `SceneRegistry.collision_geometry_by_id()`
into `CuroboWorldCfg.rigid_objects`. Mapping keys are canonical obstacle IDs,
used for cache identity, full-world declarations, generated-name prefixes and
dynamic updates. Do not infer IDs from simulator UIDs. The sequence form is a
direct-core option that infers names and is not the registry integration path.

A logical source may expand into several physical collision shapes. Read those
through `RigidObject.get_collision_shapes()`; preserve the source ID while
fanning pose updates through each shape's local transform. Expanded physical
names are not registry IDs. A registered source lacking collision geometry
fails instead of disappearing from the world.

`curobo_yaml.py` keeps supported primitives analytic and converts mesh-backed
shapes to convex-hull ESDF voxels. Direct native mesh entries are unsupported.
Dense allocations obey `max_voxel_count`, and representation changes require
cache-version invalidation. Compatibility-only options must not silently regain
old representation-selection behavior; inspect their config definitions.
Native cylinders expose a circumscribed convex planning proxy per collider;
the simulation retains analytic cylinders. Compound pieces are never combined
into a single hull, and unsupported piece extraction fails explicitly.
Disabling contact response retains planner geometry and does not permit a
merged compound fallback. A voxel grid reaches `voxel_padding` past its mesh,
and a robot sphere whose centre lies outside the grid reads no collision, so
the planner raises the padding to the largest robot sphere plus its buffer and
the activation distance. The generated world stores obstacles at their
simulator-world poses; after building a backend the planner re-poses every
static obstacle shape in that robot's base frame, as it does for dynamic
obstacles on each update, unless the base is at the world origin.

Generated robot YAML omits self-collision metadata. Both the motion planner
and the exact trajectory collision checker load it through
`CuroboPlanner._load_runtime_robot_config()`, which supplies cuRobo's
required empty `self_collision_buffer` and `self_collision_ignore` mappings
in memory. Loading the unpatched YAML path in either consumer can dereference
`None` while building spheres. The cached YAML remains unchanged. Exact sample
validation also disables self-collision, makes each batched joint sample
contiguous, and passes `KinematicsState` to cuRobo's public world cost rather
than the native `validate()` wrapper. Joint-limit and world-collision
costs must both be zero for a sample to pass. Reuse an existing backend with
the same control part and batch size for validation, including a backend
created for EEF planning; only a cold validation call creates a joint backend.
Disable self-collision in both solver rollouts and the selected graph planner's
`resources_config.rollout_config`; RRT and PRM have separate configuration owners.

`CuroboPlannerCfg.self_collision` opts in to planning-time self-collision. The
runtime config then carries an ignore list from cuRobo's `RobotBuilder`
(neighbouring links and default-configuration overlaps, without pruning sampled
pairs) and locks joints outside the control part at their observed positions,
so an idle arm is avoided where it is. `RobotBuilder` reads only URDF links,
so a runtime TCP added through `extra_links` is replaced by its parent link
when the ignore list is computed. A cached backend is rebuilt once those
joints move beyond `self_collision_lock_tolerance`. The cached YAML and exact
sample validation are unchanged. A skill that plans two arms from one
observation, such as HandOver, sees the other arm where it was observed, not
where the skill will move it; keep the option off for those calls.

Shared pose conventions belong to [simulation](../simulation-system/simulation-system.md).
cuRobo goal/scene adapters alone convert `xyzw` to native `wxyz`, exactly once;
homogeneous dynamic-pose matrices need no quaternion conversion until then.

## Observed query snapshots

`CuroboQuerySnapshot` owns full observed joint positions and an explicit
`world_to_base` transform. Its optional `CuroboPayload` owns object identity,
control part, local sphere envelope and same-observation world pose. These are
runtime observations, not serialized configuration. All world providers must be
`CollisionObjectSnapshot` values projected with the same transform; the planner
does not reread live object or robot-base poses in this mode.

The opt-in supports one control part, disabled CUDA graphs, a static shared
world and preserved native samples. Without payload it supports the complete
robot environment batch in canonical row order through the existing native
BatchMotionPlanner; subsets, reordered environments and per-env worlds remain
unsupported. An omitted start uses the captured selected joint rows. The motion facade reports the world as immutable. Full qpos and world_to_base carry matching batch axes. Passive
joint locks must be identical across rows and use the observed values in both
planning and the no-payload exact-sample checker. The shared collision source
helper verifies that all supplied row poses project to the same planning-frame
world; its shape descriptors declare geometry shared by all rows. Payloads
remain B=1 and attach only to distinct buffers owned by the fresh backend's IK/optimization/
metric models, with alias deduplication and cleanup on failure/close. Arbitrary
trajectory validation with payload is unavailable because its separate checker
does not own those attachments; direct calls fail closed. Default planner
behavior without a query snapshot is unchanged.

`curobo_motion_generator()` provides a context-managed standard facade and makes
no phase decisions. Callers must choose explicit backend velocity/acceleration
options when switching strategies; a fixed-grid policy's absent acceleration
budget is not a substitute for a selected backend budget. Returned trajectories
retain ownership after closing. Native cuRobo optimizer and graph-planner
callbacks can keep device tensors in Python reference cycles after close.
Hosts requiring a measured memory boundary must first leave the query scope,
release native handles, then collect cyclic garbage and synchronize the owning
device. Close does not run a process-wide GC or empty the CUDA allocator cache;
reserved memory is not the same as live tensor allocation. See the observed-query
lifecycle regression in `tests/sim/motion/planners/test_curobo_integration.py`.
Input mesh envelopes and planner spheres do not establish native cooked
equivalence, CCD or physical task acceptance.

## Shared versus per-environment worlds

`multi_env` controls collision-world replication, not batched robot goals.
Compare obstacle poses after rebasing into each environment's robot base:
identical layouts can share one world even when arena world offsets differ.
Different robot-relative layouts require independent worlds.

Enabling `multi_env` clones the cached env-0 scene; it does not automatically
sample distinct initial poses for other environments. Objects differing by row
must be declared dynamic and supplied current `(B, 4, 4)` world poses. Keep the
cached raw scene representation until the backend's multi-env constructor has
materialized it; inspect `_materialize_multi_env_scene_model()` for that boundary.
Prepared per-environment geometry variants are rejected if their collision
shapes differ, since cloning env 0 would otherwise produce an incorrect world.

## Bind and validate before execution

`CollisionWorldInfo` declares unique complete IDs, their dynamic subset, batch
mode and update capability. `BasePlanner.with_collision_world()` is the generic
hook; `MotionGenerator.bind_collision_world()` copies options before invoking
it. cuRobo clones incoming pose tensors into its typed options. Atomic Skills
bind snapshots through the facade on each planning attempt rather than building
backend-specific obstacle options inside individual skills.

For the canonical registry path, derive dynamic names from the registry and call
`SceneRegistry.make_planning_scene_provider()` before execution. Validation
requires exact agreement of the complete `STATIC ∪ DYNAMIC` world, dynamic
registry/provider/planner subsets, update capability and batch mode. `NONE`
registrations are excluded. External perception/hardware providers use
`validate_collision_integration(..., scene_provider=...)` at the same boundary.

A single environment may infer shared mode. Multi-environment registries with
dynamic entities must choose shared/per-env explicitly. Canonical aliases resolve
before planner construction; duplicate or undeclared dynamic IDs fail early.
This validation prevents apparently successful plans against stale/incomplete
worlds, which cannot be repaired by retrying with different motion parameters.

`MotionPolicy.exclude_touched_obstacles` (off by default) leaves out of each plan
and candidate screen the dynamic entities the call touches: the objects its
endpoints hold, the entities its goal refers to and a placement's `supports`. A
relative placement keeps the reference it is placed beside. With
`dynamic_obstacle_fallback` a motion the dynamic obstacles block is planned once
more without them, and the plan then ignores those obstacles too. Candidate
screens follow it: when no candidate kept clear of them can be planned, the
call is planned once more with screens without them. A plan
compares collision revisions only for the entities it kept. When the planner
reports `CollisionWorldInfo.change_resolution` (cuRobo's opt-in
`world_change_at_collision_resolution`: the larger of activation distance and
voxel size), the scene provider counts an obstacle as moved only past that
resolution, and a move made while resting on or in an ignored entity does not
count for a plan that ignores the carrier.

## Focused validation

Use `tests/sim/motion/planners/test_curobo_planner.py` for config, conversion,
cache and live-update behavior; `test_curobo_integration.py` in that directory
covers the backend integration. Registry/provider contracts are exercised under
`tests/lab/task_program/semantics/`. Include logical-ID/compound-shape and
shared/per-env cases when changing geometry or dynamic binding.
