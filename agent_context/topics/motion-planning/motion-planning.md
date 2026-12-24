# Motion Planning

Motion owns trajectory proposals and timing. Execution, physical acceptance and
collection belong to their hosts.

## Find the owner

| Change or question | Start here |
|---|---|
| Planning interface, options and batch validation | `embodichain/lab/sim/motion/planners/base_planner.py` |
| Timed inputs/results | `embodichain/lab/sim/motion/planners/utils.py` → `PlanState`, `PlanResult` |
| Strategy, IK preparation, result normalization | `embodichain/lab/sim/motion/motion_generator.py` → `MotionGenerator` |
| Fixed-time continuous IK and Cartesian target sampling | `embodichain/lab/sim/motion/ik.py`; numeric branch search in `compute/kinematics/ik_path.py` |
| Explicit search measurements and cooperative deadlines | `embodichain/lab/sim/motion/search.py` |
| Joint-path timing | `embodichain/lab/sim/motion/planners/toppra_planner.py`, `trapezoidal_planner.py` in that directory |
| Cartesian geometry and scalar timing | `embodichain/lab/sim/motion/planners/se3.py`, `bezier.py`, `_scalar_time_law.py`, `_blend_constraints.py` in that directory |
| Sampled Cartesian geometry → timing → robot IK | `embodichain/lab/sim/motion/planners/_cartesian_profiles.py` (internal adapter) |
| Collision planning and scene conversion | `embodichain/lab/sim/motion/planners/curobo/` |
| Neural provider scene routing and retiming | `embodichain/lab/sim/motion/planners/neural_planner.py` |
| Provider contracts and registration | `embodichain/learning/inference/neural_planning.py`, `embodichain/planner_registry.py` |
| Generic ONNX/PT2 graph execution | `embodichain/learning/inference/`; [inference contract](../learning-inference/learning-inference.md) |
| Installable evaluation suites and external planner adapters | `extensions/src/embodichain/extensions/benchmarks/motion_generation/api.py`, `planners/base.py` in that package |
| Pure interpolation, resampling and retiming | `embodichain/compute/trajectory/` |
| Contact-qualified paired grasp sampling and explicit URDF surfaces | `embodichain/toolkits/graspkit/pg_grasp/coordinated.py`, `urdf_surfaces.py` in that directory |
| Articulated fingers and geometric closure | `embodichain/toolkits/graspkit/dex_grasp/`, `embodichain/compute/geometry/dexterous.py` |
| Bounded interaction pose refinement before expansion | `embodichain/lab/sim/motion/refinement.py`, with numeric fitting in `compute/trajectory/refinement.py`; [Real2Sim boundary](../data-pipeline/real2sim.md) |
| Standalone playback and B=1 expansion host lifecycle | `embodichain/lab/sim/motion/execution.py` |
| Expansion Profile loading, source adapters, candidate coordination and coverage | `embodichain/lab/sim/motion/expansion/` |
| Distinct trajectory variants for fixed waypoints | `embodichain/lab/sim/motion/expansion/variants.py` |
| Endpoint-preserving task-space deformation and trajectory IK | `embodichain/lab/sim/motion/expansion/task_space.py` |
| Phase-aligned demonstration banks, stitching and bridges | `embodichain/lab/sim/motion/expansion/stitching.py` |

## Choose the layer

`BasePlanner` returns timed trajectories; `MotionGenerator` composes strategy,
IK, backends, normalization and named-arm requests. Import the facade from
`motion.motion_generator`, not `motion.planners`. Motion parent/sibling imports
stay lazy to protect Robot initialization.

Planner construction selects the manager through `sim_instance_id`; it cannot
fall back to another manager with the same robot UID. Environment factories
copy configurations before binding their own manager.

Read [planner details](planner-details.md) for backend capabilities, limits,
normalization and bounded Cartesian recovery; [collision worlds](collision-worlds.md)
for obstacle identity and query lifetime; [IK contracts](../ik-solvers/ik-solvers.md)
for candidate frames and shapes. Atomic Skills select execution/recovery policy.
Native convex queries use the isolated Newton pipeline and preserve unavailable
threshold intervals; they do not switch silently to another backend.

## Timing and batch boundary

Planning preserves an environment axis: qpos `(B, dof)`, TCP `(B, 4, 4)`, output
positions `(B, N, dof)`. Use `PlanState.single()` for one environment.
`PlanResult.dt` is `(B, N)` per-sample arrival intervals whenever positions exist;
duration is their sum. Failed results may omit positions. Planning timing never
changes simulator `physics_dt`.

`MotionGenOptions.waypoint_modes` explicitly selects joint/Cartesian paths to
individual keyframes under fixed-grid sequential IK. Adjacent equal modes share
ordinary native requests; composition retains the total control grid and row
failure masks. No robot UID or waypoint count enables the behavior. Atomic
`MotionPolicy.phase_paths` names the PickUp/Place phases that opt into this path;
ordinary calls and other primitives retain their own planning semantics.
All inserted Place translation keyframes inherit their original phase's mode.
PickUp's explicit `cartesian_lift` and Place's `cartesian_approach` are mutually
exclusive with `phase_paths`; conflicting declarations reject before trajectory
generation.

`motion_gen` delegates timing to its backend. `ik_interp` needs explicit
start/count/dt, rejects backend-specific options and uses minimum-jerk segments
when limits apply. Adaptive timing and batched IK remain defaults. Explicit
`fixed_grid` preserves count/intervals and rejects overspeed rows against runtime
and authored joint caps; `sequential` retains previous-valid-posture seeds and
callback/RNG order. Neither mode is a generic option for other strategies.
Solvers may opt into `supports_sequential_batch_ik` only when their continuous
path hook enumerates the ordinary candidate pool against each preceding valid
seed. SSIK Warp SRS `seed_local` supplies this stronger contract, allowing
bounded path batches instead of Python point dispatch. Other solvers and active
planning budgets retain the original point-query sequence and charging rules.

Rejected rows hold their start; `rejected_candidate` retains original samples
and rejected-row identity for audit/recovery. A zero-speed hold does not prove
that its candidate passed. Required IK failures fail the row instead of dropping
waypoints. Normalization must preserve timing, derivatives, row validity and
backend diagnostics together. Sampled checks do not certify continuous collision
freedom or physical success.

`search.py` and `_budget.py` retain caller-owned cooperative deadlines and
planning charges across nested work. They do not preempt native calls. Complete
Atomic-request retries remain distinct from opt-in B=1 segment alternatives;
see [Cartesian recovery](planner-details.md#cartesian-recovery).

## Compute and execution ownership

`compute.trajectory` owns pure interpolation, differentiation, retiming and
warping; compute cannot import simulation objects. New consumers use that
package. `action_utils` retains solver-dependent adaptation and compatibility
exports. Cartesian profile geometry and joint derivatives stay in their
existing planner/compute owners, not tutorials.

`retime_to_control_grid()` rounds duration up to the command grid without
shortening it and recomputes velocity references. Standalone playback advances
unchanged physics substeps; Gym experts use their environment's command period. Writers encode
prepared actions without retiming again. See
[retiming and playback](planner-details.md#retiming-and-playback).

Gripper surface queries with CPU inputs still classify convex distances on CUDA.
Native multi-chunk calls own one query-local geometry snapshot and bounded scratch,
retain CPU point/ground transforms and all samples, and return owned reduced CPU
results. This is distinct from the simulation physics device. Visualization,
custom point-query overrides and already-device-resident callers keep their paths.

GraspKit owns sampled/native geometric qualification from explicit hand inputs;
Scene captures geometry and Robot adapters provide FK/calibration. GraspKit
performs no hardware lookup. Sampling uses the contact frame and maps to runtime
TCP once. Read the [GraspKit contract](../../../embodichain/toolkits/graspkit/README.md)
and [hand-capture ownership](../robot-system/robot-system.md#sampled-hand-geometry)
for policies, caches, offsets and finite-check limits.

## Trajectory augmentation boundary

[Trajectory expansion](trajectory-expansion.md) owns templates, operators,
permissions, deduplication and coverage within an explicit scene/initial state.
Its algorithms remain host-independent. [Expansion Engine](../expansion-engine/expansion-engine.md)
owns cross-domain collection; [scene expansion](../scene-expansion/scene-expansion.md)
owns layout proposals and host integration. [Real2Sim](../data-pipeline/real2sim.md)
owns protected source mapping and retiming.

The installed benchmark host is `embodichain.extensions.benchmarks.motion_generation`.
It owns scene lifetime, frozen cases, evaluation and artifacts. Cases that
freeze only the grasp TCP validate with the suite's fixed hand commands.
Adapters return `PlanResult` and expose `MotionGenerator` for Atomic evaluation.
Configuration preflight and runtime capability declarations remain separate. Frozen inputs do
not guarantee identical stochastic outcomes across schedules. Parallel quality
work uses spawned processes; performance replay stays serial and excludes
contended timing. Population, masked-constraint, contact-scoring and uncertainty
rules live in the [benchmark README](../../../extensions/src/embodichain/extensions/benchmarks/motion_generation/README.md)
and [design contract](../../../extensions/src/embodichain/extensions/benchmarks/motion_generation/BENCHMARK_DESIGN.md).

## Focused validation

| Boundary | Coverage |
|---|---|
| Imports, facade and result normalization | `tests/sim/motion/test_motion_imports.py`, `test_motion_generator.py`, `test_motion_generator_batched.py` |
| Planner behavior and pure timing | `tests/sim/motion/planners/`, `tests/compute/test_trajectory.py`, `test_trajectory_timing.py` |
| Playback and expansion | `tests/sim/motion/test_execution.py`, `tests/sim/motion/expansion/` |
| Benchmark protocols and installed resources | `tests/benchmark/motion_generation/`, `tests/test_benchmark_package.py` |

For stale obstacles inspect identity/capabilities; for duration or acceleration
changes inspect normalization and the destination clock before tuning limits.
Tests target production owners rather than importing tutorial implementations.

## Physical grasp validation

`embodichain.lab.sim.affordance.grasp.grasp_validation.GraspValidator` validates
one object-from-TCP pose per replicated arena. Pass `open_length` in metres per
arena to `validate()` for collision-calibrated closure. Omitting widths retains
the fixed command. For a one-sided pivot, supply the nominal TCP. Validation
applies the contact-frame translation and opposite half-angle rotation once.
`scripts/tools/gripper_open_length.py` exposes both the contact and TCP
offsets. Replay stored `grasp_pose` rows directly with their tested commands.
The hand closes, lifts, optionally moves 3 cm out and back
along world +X and then +Y, and by default holds for three seconds.
`drop_objects()` and `restore_placement()` support replay from measured resting
poses, including a different pose in each arena.

For independent fingers, `DexterousGraspPoseGenerator` returns object-relative
palm and TCP frames, world TCPs and matching active-joint contact postures.
A world direction per object preserves the configured side/top sampler.
Explicit `(B, K, 3)` or shared `(1, K, 3)` directions replace that split.
Each pair and preshape draw can pivot around the pair axis. The geometry
solver checks the open hand and straight approach against the target before
closure. Ranking, deduplication and the candidate cap precede physics.
`GraspValidator.for_dexterous_hand().validate_joint_targets()` consumes the
object-relative TCP and each row's named pregrasp, contact and preloaded
targets. It aggregates contact links into two opposing groups and keeps
measured states separate from commands. See the Revo1 example under
`scripts/tutorials/grasp/` for the separate candidate and success archives.

For offline labels, `embodichain affordance label-grasps` samples settled placements
and world-space approaches, then saves validated object-relative TCP poses under
`grasp_pose`. Sampling parameters live in `embodichain/lab/sim/affordance/grasp/config.py`.
Both formats preserve `open_length` and the tested `close_qpos` in native
`joint_names` order. By default `closing_mode=open_length` uses the opposing
physical pads' open gap and `preload_ratio` to compute a per-row `target_gap`
before testing. Fixed mode uses the configured command. Width-aware labels
bind the ordered poses, widths, gaps and commands to the job with a digest.
Planning verifies it before ranking. Regenerate earlier labels and checkpoints.
Use `--save-evidence` for placements and trial measurements. The opening
replay tool checks the saved TCP transform when present.
The [CobotMagic cup example](../../../examples/toolkits/grasp_labeling/README.md)
describes support-mode sampling, mixed-placement batches, checkpoints and the
mapping from every tested TCP and its hold/disturbance evidence to a pose NMS
representative.

Both deployment labeling commands discover mounted hands and targets from the
Task Program's sampled-grasp calls. The physical cache key includes mounted
joint limits, drives, contact settings, the physics backend, closing policy,
resolved open/grasp commands and final TCP adjustments. Rows with different
commands use their own labels. `affordance label-grasps --gym-config` writes one object-relative
pose file per key to `--output-dir` and reuses existing matching files.
With `--record-video`, the NoRender labeling process passes the resolved mesh,
mounted hand settings and label paths to a fresh FastRT process. The recorder
filters poses by the calls' approach directions in the replay placement, then
writes one 8 × 8 MP4 per hand, target and key under `<output-dir>/videos/`.

`run-task --grasp-labels` finds the matching key in the supplied directories
or files. `affordance precompute-grasp-cache` prepares full evidence in the
default cache. Planning reports missing keys before starting a grasp trajectory.
[Atomic grasp selection](../atomic-actions/affordance-sampling.md) filters the
final TCP +Z against the live approach direction (default half-angle 20°), then
checks the calibrated closing axis. It ranks eligible physical labels by
contact-frame geometric cost before waypoint IK.

The [grasp-pose-generator benchmark](../../../extensions/src/embodichain/extensions/benchmarks/grasp_pose_generator/README.md)
freezes ranked object-local TCPs. Built-in candidates default to `open_length`.
The validator resolves each `opening_m` into a native joint command before
arena packing. Out-of-range candidates keep their rank and fail at `opening`
without physical evidence. Resuming matches the closing policy and reuses
frozen targets by rank. Use `--closing-mode fixed` for earlier fixed runs.
Both `run` and `validate` use Newton with DexUni by default. The benchmark
imports each target as one dynamic rigid body. DexUni uses `coupling="auto"`
so compatible scenes run on `pure_mujoco`. Each arena is a separate Newton
world. Hands with self-collision disabled use one negative collision group so
their fingers still receive contact forces from the target. The benchmark
uses an analytical support plane and multi-point MuJoCo contacts. Per-hand
`dexuni` settings in the packaged suite configure solver substeps, drives,
pad response and link masses. The suite derives pad centers of mass and
inertia from collision geometry at the configured mass per pad. Other mass
overrides scale the source tensor when available. These settings also apply
to standalone cases. Each case records its calibration
and the backend selected for generation and validation. DexUni builds target
mesh collisions with VisACD from the whole object's visual geometry, with up to 16 hulls
per object. Select PhysX with `--physics default` to use
the asset's collision geometry.
Its suite configures the hand, drives, open/closed commands, pre-lift wait,
disturbance, object placements and attempt budgets. Generation and execution
share the hand URDF, variant, frames and open command. In a suite with a
`gripper_root`, set `use_catalog_urdf: true` for an integrated hand such as
`SO101Follower` whose jaw comes from the catalog. Width-aware hinge trials
freeze the corrected TCP with the command before packing. External candidates
use fixed closure. The leaderboard ranks by Precision@10.
Category stage rates use measured cases for sampling, pre-budget poses for
collision checks and observed trials for each physical stage. The final
pre-lift frame supplies bilateral close contact independently of the lift result.
The benchmark uses shorter disturbance and hold windows than offline labeling.
Headless benchmark suites schedule up to six independent cases by default
in spawned processes on the same GPU. `--workers` controls that limit.
`--candidate-limit` bounds the ranks per case and
`--num-envs` bounds simultaneously active arenas per case (both default to
256). PhysX suite workers can set `--physx-found-lost-pairs-capacity` before
creating each World. The two limits and explicit buffer capacity identify
checkpoints. Worker count can change when resuming the same checkpoints.
Only explicit `--resume` can reuse earlier invocations' checkpoints.
`run --dextrove-root DIR` discovers the downloaded subset's exclusive
categories and records single-rigid eligibility for the chosen backend.
For DexUni, `_dextrove.py` expands nested instances in a USD overlay before
checking connectivity. It freezes connected parts as one visual target
without requiring a Newton variant or native collisions.
The bundled desktop and DexTrove suites check `min_rest_height_m` against the
highest settled semantic vertex before antipodal sampling. The case inventory
records exclusions separately from empty candidate sets, which score zero.
Rankings and paired intervals use the placements eligible for every method.
