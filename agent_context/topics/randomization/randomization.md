# Randomization

## Entry Points

| What | Path |
|---|---|
| Randomization module root | `embodichain/lab/gym/envs/managers/randomization/` |
| Physics randomizers | `embodichain/lab/gym/envs/managers/randomization/physics.py` |
| Visual randomizers | `embodichain/lab/gym/envs/managers/randomization/visual.py` |
| Spatial randomizers | `embodichain/lab/gym/envs/managers/randomization/spatial.py` |
| Geometry randomizers | `embodichain/lab/gym/envs/managers/randomization/geometry.py` |
| `EventCfg` (how randomizers are wired) | `embodichain/lab/gym/envs/managers/cfg.py` |
| `EventManager` (runtime dispatch) | `embodichain/lab/gym/envs/managers/event_manager.py` |
| Event functors (non-randomization events) | `embodichain/lab/gym/envs/managers/events.py` |

## Overview

All randomization functions are implemented as **event functors**. They follow the standard functor signature `(env, env_ids, entity_cfg, **params) -> None` and are registered via `EventCfg` in a task's event config. The `EventManager` dispatches them at the configured mode (`startup`, `reset`, or `interval`).

The `__init__.py` of the randomization package re-exports everything via `from .physics import *` etc.

## Calibrated joint sampling

`ApplyCalibratedRandomization` in `managers/randomization/calibrated.py`
is a reset event. It consumes one `entity_cfgs` entry per physical UID.
`embodichain/lab/calibration/profile.py` owns the ordered parameter blocks,
installation constraints and posterior. Published versions exclude scene
names. Bind logical IDs to robot UIDs, parts, optional hand endpoints and
camera UIDs in the event's `params.binding` or with `profile.bind(mapping)`.
`_binding.py` validates those routes separately from physical identity.
Legacy inline declarations supply defaults. Use `calibrated` to reproduce
the verified posterior center, `nominal` for the unshifted baseline and
`off` for prepared asset geometry. An empty constraint list gives each
arm a free base. Only a fixed group or anchored bases can share a root.
`embodichain/compute/calibration/` owns tensor geometry, estimation and
bench identification. The [workflow](../../../examples/sim/task_program/calibrated_arms/calibration.md)
connects `embodichain calibration` to the Task Program example.

Use `lab/calibration/fit.py` for generic URDF chains with named encoders and
synchronized tool or board observations. Fit, projection and acceptance use
separate partitions. Keep fixed checkpoints for `verify`. It enforces the
fitted per-arm limits and any required predictive coverage using the original
noise model. Do not randomize the intrinsics of a bound wrist camera. The
`roboras.py` importer is specific to the layered Piper package. Map arms by
explicit source side, use `joint_uniform` for G3 and `joint_gaussian` for the
other main5 variants. Never apply a package's fitted offsets to unmatched
assets. The session verifies the joint geometry and camera intrinsics of
fitted and imported versions before reset. Drive and contact estimates are
diagnostics, with no implicit changes to simulation dynamics.

`CalibrationSession` binds physical instances after prepare. For Newton, write
all robot states before clearing solver history once per selected world.
Sparse MuJoCo inputs need one complete-world write for reset and rollback.
Initial poses use native state order. Read live physical bounds by row
and subtract its zero offsets for the encoder view.
Never reset a single articulation's solver history in isolation. The calibrated
Gym joint view uses encoder coordinates in profile order. Query
`env.robots[uid]` for physical robot state or FK. Never apply the same bias in
an action term or observation functor. Replay through the reset option
`calibration_replay`, keyed by selected destination row, using the calibration
record from `get_demo_episode_metadata`. Each `sample_id` covers the profile,
source draw key, native and packed joint order, initial positions and camera
intrinsics. Unseeded sessions retain a generated seed in the record. Explicit
zero is a reproducible seed. Managed control must own every packed joint.
The separate `record_digest` covers the exact numerical draw, roots and
wrist installations, which can differ slightly across devices. A rejected write invalidates the affected rows
until a successful reset. The [paired reach benchmark](../../../scripts/benchmark/robotics/calibrated_arms.py)
freezes encoder commands across the three modes to preserve zero-offset effects.

For [Task Program experts](../task-programs/execution.md#independent-calibrated-arms),
map resource endpoints to logical arm IDs. Packed planning states remain
physical. Only the Gym command boundary subtracts the sampled zero offsets.
An optional `eef` binding adds its logical `id` immediately after the
arm in `session.binding.routes`. Its native `part` uses the parent's
robot UID. A hand contributes non-mimic command columns and zero bias,
without extending the geometry parameter blocks or the posterior.

## Randomization Types

### Physics (`physics.py`)

| Function | Target | Key params |
|---|---|---|
| `randomize_rigid_object_mass` | Dynamic `RigidObject` mass/inertia | `mass_range`, `relative`, `recompute_inertia`, `min_mass` |
| `randomize_rigid_object_center_of_mass` | `RigidObject` CoM offset | `com_pos_offset_range` |
| `randomize_articulation_mass` | `Articulation` link mass/inertia | `mass_range` (uniform or per-link dict), `link_names` (regex), `relative`, `recompute_inertia`, `min_mass` |

- `relative=True` adds the sampled value to the backend-resolved initial mass
  stored in the target object's `default_mass` snapshot; repeated calls
  therefore do not accumulate for either rigid objects or articulations.
- Rigid-object and articulation mass samples are clamped to positive
  `min_mass`. By default, inertia is recomputed from the corresponding
  initialization snapshot using the mass ratio; set `recompute_inertia=False`
  only when inertia is managed separately.
- Non-dynamic rigid objects are skipped with a warning.
- `randomize_articulation_mass` supports a `dict[str, tuple]` for per-link
  ranges; when used, `link_names` is ignored.
- Link names are resolved via `resolve_matching_names` (regex matching).

### Visual (`visual.py`)

Gym filters disabled sensor and configured visual-randomization terms before
predicting renderer demand. If the World uses NoRender, it also skips built-in
native visual effects, including deterministic material setters; physical
randomization remains active. See the owning
[render selection contract](../simulation-system/rendering.md#norender-initialization).

| Function | Target | Key params |
|---|---|---|
| `set_rigid_object_visual_material` | Deterministic material set | `mat_cfg` (`VisualMaterialCfg` or dict) |
| `set_rigid_object_group_visual_material` | Group material set | `mat_cfg` |
| `randomize_visual_material` | Random material properties | (varies) |
| `randomize_camera_extrinsics` | Camera pose | `pos_range`, `euler_range` (attach mode) or `eye_range`, `target_range`, `up_range` (look-at mode) |
| `randomize_camera_intrinsics` | Camera intrinsic params | (varies) |
| `randomize_light` | Light pos/color/intensity/direction | `position_range`, `color_range`, `intensity_range`, `direction_range` |
| `randomize_emission_light` | Emission light props | (varies) |
| `randomize_indirect_lighting` | Indirect lighting | (varies) |

- Camera extrinsics auto-detect the representation and frame: if `extrinsics.eye` is set → look-at mode (eye/target/up perturbation via `look_at`); otherwise → pose mode (pos/euler perturbation via `set_local_pose`), with `extrinsics.parent` selecting parent-relative pose and `parent=None` selecting arena-frame pose.
- `set_rigid_object_visual_material` is deterministic (not random) but uses the same functor mechanism for fixed material assignment at reset.
- Visual material randomization preserves selected environments. Shared material
  instances require a full-environment selection and are mutated once per call;
  partial shared selections fail before mutation. Empty selections are no-ops.
  Solid and library tiers apply configured scalar PBR ranges. Texture pools use
  normalized source paths and remain bounded after initialization. See
  [material identity and lifetime](../simulation-system/materials.md) for
  configuration conversion, instance reuse and topology replay.
- Light randomization applies the **same values across all envs** (documented limitation).
- HDR indirect-lighting events inform the environment's automatic native-ground
  visibility; emissive mode does not. See the deployment-owned
  [ground visibility configuration](../env-framework/configuration.md#reusable-gym-deployment-components).
- ``position_range`` is ignored for global scene lights (``"sun"``, ``"direction"``). Use ``direction_range`` instead.
- ``direction_range`` is only applicable for directional light types (``"sun"``, ``"direction"``, ``"spot"``, ``"rect"``, ``"mesh"``).
- Global lights (``"sun"``, ``"direction"``) have ``num_instances == 1``; all other types are batched per environment.

### Spatial (`spatial.py`)

| Function | Target | Key params |
|---|---|---|
| `randomize_rigid_object_pose` | Object position/rotation | `position_range`, `rotation_range` (Euler degrees), `relative_position`, `relative_rotation`, `physics_update_step` |
| `randomize_robot_eef_pose` | Robot end-effector pose | `position_range`, `rotation_range` |
| `randomize_robot_qpos` | Robot joint positions | (varies) |
| `randomize_articulation_root_pose` | Articulation root | (varies) |
| `randomize_target_pose` | Stored virtual target pose | `reference_entity_cfg`, `position_range`, `store_key` |

Target sampling only writes environment state. To synchronize a scene marker,
configure the deterministic `events.set_visual_object_pose_from_env` event after
the target-producing event, using `entity_cfg` and `pose_key`. Marker geometry
and materials belong to a `visual_object` scene declaration, without rigid-body
or collision configuration. Synchronization is skipped without a native renderer;
the virtual target remains available to task logic.

- Helper: `get_random_pose(init_pos, init_rot, ...)` generates batched random 4×4 poses.
- Rotation ranges are in **degrees** (converted to radians internally).
- `relative_position=True` (default) adds offset to initial position; `relative_rotation=False` (default) replaces rotation.
- After setting pose, `clear_dynamics()` is called to zero out velocities.
- `physics_update_step > 0` triggers `env.sim.update(step=N)` to let physics settle after randomization.
- Robot joint/end-effector randomizers restore current positions and matching
  drive targets, clear dynamics only in selected environments, and publish
  through `SimulationManager.sync_render_state()` without stepping physics.
  End-effector randomization requires named `SceneEntityCfg.control_parts` and
  passes the same `env_ids` to FK/IK and state writes.

`register_info_to_env` publishes state before reading attributes and defaults to
`sim_update=False`. Explicit `sim_update=True` retains the legacy 100-step
settle, but requires all environments because physics advances the whole World.
For configurable physical settling, use `wait_for_dynamic_objects_to_settle`,
which rejects partial selections unless `allow_partial_envs=True` is explicit.

### Scene layout event

`ExpandSceneLayout` is a stateful reset event in `randomization/spatial.py`.
Configure it through ordinary `EventCfg` / `env.events`, with `SceneEntityCfg`
selections, explicit support parents, an online or saved source and the shared
scene policy. There is no separate environment-level scene-randomization switch.
The adapter caches geometry and batches selected rows. It reports owned layout
provenance through `env.episode_context.check("events/<configuration name>", rows)`;
recording eligibility is a generic environment lifecycle contract owned by
[environment execution](../env-framework/execution.md). Disjoint events cannot
clear each other's pending checks or previously rejected buffers.
It does not advance physics or certify task success. Conflicting pose/scale
randomizers for managed entities fail explicitly. Configure layout application
after other pose initialization and before observation/state-registration events.

`EventManager.seed_revision` advances for every explicit reseed, including the
same seed value. The layout event uses this to rewind its candidate/replay cursor
while retaining geometry. Ordinary selective reset retains unused candidates.
A failed preparation/application blocks persistence only for the affected rows.

### Geometry (`geometry.py`)

| Function | Target | Key params |
|---|---|---|
| `randomize_rigid_object_scale` | Single object body scale | `scale_factor_range`, `same_scale_all_axes` |
| `randomize_rigid_objects_scale` | Multiple objects | `entity_cfgs` (list), `shared_sample` |
| `randomize_rigid_object_body_scale` | *(deprecated)* | Redirects to `randomize_rigid_object_scale` |

- Scale is **multiplicative** (factor), not absolute size.
- `same_scale_all_axes=True` → single scalar sampled and replicated to x/y/z.
- `shared_sample=True` → one scale sample shared across all objects in the list.
- `_normalize_env_ids` helper: if `env_ids is None`, targets all environments.

## Event scheduling and reproducibility

Wire randomizers with named `EventCfg` entries (`mode="startup"`, `"reset"` or
`"interval"`). `interval_step` controls the interval; `is_global=True` shares a
counter, while the default uses per-row counters. Configuration and callable
scaffolding are owned by [manager-functor](../manager-functor/manager-functor.md)
and `/add-functor`.

`BaseEnv` establishes the seed before scene construction. `EventManager` derives
a stable seed from `(seed, phase, mode, functor_name, invocation)` for each
constructor/call scope. `_scoped_random_seed()` temporarily seeds Python,
NumPy, Torch CPU and the selected CUDA device, then restores their previous
states, including on exceptions.

- Class-functor construction has its own phase, separate from event calls.
- `set_seed()` resets invocation and interval counters; a repeated seed rewinds
  streams. `None` disables scoped seeding and uses the ambient RNG state.
- Adding another named functor does not consume this functor's stream.
- Renaming a functor changes its stream. Invocation order and selected row
  batches still matter; this is not an independent RNG stream per environment row.

For reproducibility changes, inspect `event_manager.py` and the effective seed
propagation in `base_env.py` / `embodied_env.py`. Run
`tests/gym/envs/test_env_seed.py` and
`tests/gym/envs/managers/test_event_manager_seed.py`.

Workspace-aware spatial sampling uses
[robot workspace](../robot-workspace/robot-workspace.md); validate it with
`tests/gym/envs/managers/test_workspace_randomization.py`.

### Range conventions

- Position ranges: `tuple[list[float], list[float]]` → `([x_min, y_min, z_min], [x_max, y_max, z_max])`
- Rotation ranges: same shape, values in **degrees**
- Mass ranges: `tuple[float, float]` → `(min, max)` or `dict[str, tuple]` for per-link
- Scale ranges: `tuple[list[float], list[float]]` → `([sx_min, sy_min, sz_min], [sx_max, sy_max, sz_max])` or `[[s_min], [s_max]]` when `same_scale_all_axes=True`

### Sampling

Randomizers use `embodichain.utils.math.sample_uniform(...)` for uniform
sampling where applicable. Physics samples are allocated on the target object's
device, not assumed to share `env.device`.
## Common Failure Modes

| Symptom | Likely cause |
|---|---|
| Randomizer silently does nothing | `entity_cfg.uid` not found in `sim.get_rigid_object_uid_list()` — all randomizers early-return on UID mismatch |
| Rigid-object mass is clamped | The sampled absolute mass or relative result was below positive `min_mass` |
| `ValueError` on link name | `mass_range` dict key doesn't match any `articulation.link_names` |
| Camera ranges are ignored | Ranges target a different representation; use the camera mode contract above to select pose or look-at ranges |
| Light randomization not per-env | By design: `randomize_light` applies same values across all envs |
| CoM randomization warning on static object | Object is `is_non_dynamic` — CoM cannot be randomized |
| Scale has no visible effect | `scale_factor_range` is `None` — function returns immediately |
| Deprecated warning on `randomize_rigid_object_body_scale` | Migrate to `randomize_rigid_object_scale` with `scale_factor_range` parameter |
| Pose randomization leaves residual velocity | `clear_dynamics()` is called, but if `physics_update_step` is not set, objects may still drift on next step |
| `env_ids` is `None` at `interval` mode | `_normalize_env_ids` converts `None` to `torch.arange(env.num_envs)` — this is safe |

### Component-owned Torch streams

`BaseEnv.get_generator(name)` returns a persistent device-local generator for
a named component. Explicit `reset(seed=...)` rewinds every registered stream;
ordinary selective reset preserves stream progress. Streams are independent by
component name, not by environment row. EventManager retains its existing scoped
RNG contract, and environment reset now invokes stateful event reset before
reset-mode events. Per-row interval counters reset only for selected rows.

`push_articulation_by_setting_velocity` lives in `managers/randomization/physics.py`.
It adds sampled disturbances to the selected articulation's root velocity and
maintains independently sampled per-row timers through EventManager reset.

Named component generators use nondeterministic entropy when the environment seed
is `None`. An explicit seed, including zero, derives stable named streams; an
ordinary reset does not rewind them.
