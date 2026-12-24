# Planner integration contracts

Read when changing a backend or the facade. Entry points and validation are in
[the overview](motion-planning.md); obstacle identity and updates belong to
[collision worlds](collision-worlds.md). Config/API defaults remain in source.

## Normalization and capabilities

`MotionGenerator` prepares Cartesian targets through `Robot.compute_batch_ik`,
batching environments and waypoints in bounded chunks. Solvers advertising
continuous batch selection receive a path seed carried between chunks. Other
solvers first solve each chunk's endpoint and interpolate joint seeds for its
interior batch; this encourages consistent branches without guaranteeing
continuous selection. Failed samples retain the last valid seed across chunks.
Required IK/FK-consistency failures fail the environment. For each row, an initial pose
whose full transform agrees with the seed FK retains the known starting joints;
the comparison aligns dtype/device with the interpolated poses, since FK may
use float32 buffers for float64 Cartesian inputs. It needs no fresh IK solution
at a singularity; an entirely confirmed starting batch is omitted from IK.
Unconfirmed starts and later poses still require successful IK and FK consistency.
`interpolate_trajectory()` raises
on any failed row; `generate()` carries per-row success in a normalized
`PlanResult`. Fixed Cartesian sample preservation requires explicit `ik_interp`;
it is not an implicit fallback from backend planning. When velocity or
acceleration limits expand such a path, `MotionGenOptions.cartesian_path_sampler`
may regenerate poses from normalized minimum-jerk progress. The callback must
end at the requested target, begin within the active IK solver's accepted pose
tolerance, and preserve the batch, dtype, and device. Without it, the facade
resamples the caller-supplied Cartesian polyline.

Preserve these coupled result rules in `motion_generator.py`:

- Missing velocities are derived from final positions and arrival intervals.
- Resampling is time-based, preserves each row's duration, recomputes velocities
  and invalidates accelerations. Unchanged samples retain native derivatives.
- `uses_sparse_joint_waypoints` lets a backend receive `start_qpos` plus goals
  without generic pre-interpolation. Free Cartesian goals become sparse IK
  waypoints; only an explicit `is_linear` request adds Cartesian path samples.
  This avoids treating interpolated samples as mandatory rest points.
  `preserve_plan_samples` keeps its native grid and derivatives through
  normalization. TrapezoidalPlanner and TOPPRA declare both. Explicit
  Cartesian-line requests retain their dense IK nodes, including joint targets
  converted through FK. Explicit native sampling options remain authoritative over
  a generic facade count.
- Failed rows hold the supplied start pose unless the backend declares
  `preserve_failed_plan_positions`; NeuralPlanner uses that capability to keep
  partial rollout evidence while reporting failure.
- Preserve `constraint_report` only while the corresponding samples remain
  unchanged. Resampling or replacing failed rows invalidates the entire report;
  generic normalization cannot reconstruct planner-specific diagnostics.
- A backend offering joint-trajectory validation rechecks resampled output
  using the resolved control part and current obstacle poses. Invalid rows fail;
  this sampled check is not continuous collision/derivative certification.

`resolve_plan_options()` copies typed caller options or obtains backend defaults
and applies supported generic timing constraints. Atomic Skills call this facade
rather than branching on concrete planner option classes.

`planners/_joint_limits.py` resolves effective speeds through
`Robot.get_qvel_limits()` and existing articulation mimic metadata. It selects
trajectory joints, reduces participating environments to their strictest caps,
and intersects speed requests with those caps. Acceleration is a planner-owned
budget, supplied through plan options or backend defaults; it is not
an inferred asset or physics limit. Partial-joint trajectories require an
explicit control part when their column mapping is ambiguous. Explicit zero
runtime speeds hold those joints; moving them must fail planning. Imported
nonpositive speeds follow DexSim's unspecified-limit semantics, and unavailable
runtime caps first use positive authored speeds from the assembled `cfg.fpath`
URDF, mapped by joint name, before planner fallbacks. Valid runtime values,
including zero, remain authoritative. The asset lookup is cached by path and
file revision; mimic projection applies after fallback.

A finite backend value does not prove that a speed was authored in the asset:
DexSim's legacy URDF reader substitutes a positive default when the field is
missing. Preserve backend import semantics instead of guessing provenance from
the number; calibrated presets can supply explicit limits. Asset zero placeholders
must not be interpreted as explicit runtime zero-speed commands.

cuRobo writes absolute speed caps into a cache-owned URDF copy and acceleration
caps into YAML in active cspace order, excluding mimic followers. Keep velocity
scales at one so loading and cloning preserve these caps. Mesh paths retain the
source asset root. cuRobo rejects controlled zero-speed joints before loading;
it cannot represent zero-width velocity intervals. `CuroboPlannerCfg.max_velocity`
optionally tightens effective Robot speeds; a request cannot loosen a valid cap.
Both it and `max_acceleration` accept a scalar or a vector in `active_joint_ids`
order. The default acceleration budget remains 15.0; CPU timing planners retain
their 0.5 default. Its YAML and backend caches include resolved speed and
acceleration vectors; changing either a request or robot limits closes and
rebuilds the affected backend. Neural planning applies generic scalar limits to
explicitly retimed requests. The
`ik_interp` path resolves robot speed caps and generic motion limits in the
facade independently of the selected planner backend.

## Backend-specific boundaries

### cuRobo pose path criteria

`CuroboPlanOptions.path_constraints` assigns data-only `CuroboPoseConstraintCfg`
values to target-arrival segments. Position and rotation projectors select
independent residual subspaces; zero disables a component. `linear_motion()`
is a convenience factory returning that same configuration. The target TCP
(`goal`) or native planning `base` frame is shared by both projectors. Endpoint
semantics remain waypoint-owned; no duplicate terminal or device fields are
exposed. Whole segments, including starts, are checked; activation windows and
monotonic progress are not implied.

Generated profiles add a massless fixed TCP tool frame from solver calibration,
so native costs and postvalidation act at the same point, including translated
offsets. Calibration participates in YAML and backend cache identity. One compiler scales
native tolerance thresholds with the uniform residual scales; angular bounds
use the equivalent quaternion-vector threshold. Scoped native updates restore
baseline criteria even on exceptions. Bounded device FK validates TCP displacement
and projected quaternion angular error with physical meter/radian bounds,
rejecting rows through the usual start hold. Preserved native samples are required; consumers
must revalidate resampled paths. Adding another pose restriction uses projector
data rather than another geometry-specific lifecycle or configuration subclass.

### TOPPRA

`toppra_planner.py` uses Warp on CPU and CUDA. Numerical ownership is in
`compute/trajectory/_toppra_warp.py` and `_warp/toppra.py`, with cooperative
CUDA inference in `_warp/toppra_cuda.py`; shared validation
lives in `_toppra_common.py`. `_toppra.py` is an offline NumPy oracle and must
not be imported by the runtime planner or Warp adapter.
Robot-backed planning retains shared speed-cap and control-part resolution,
including gradients of uncapped requested limits.
Ordinary planner calls and the reference preserve uniform not-a-knot cubic geometry, the existing waypoint
deduplication tolerance and final knot, and signed velocity/acceleration bounds
containing rest. Public planner and joint-path retiming outputs retain float64
sampling precision: narrowing joint positions before differentiating dense
samples can amplify quantization into dynamic-limit violations. Input cleanup
retains its original precision semantics. Consumers that narrow or resample
outputs must validate their resulting trajectories. Quantity sampling retains
the existing integer coercion, independently of backend or input precision.
Interval bounds are conservative; timing need not match the former external
TOPPRA package. Tiny real moves must retain positive duration.
A hand hold inserted into a moving path needs a solved rest boundary, not only
native time sampling. `ToppraPlanOptions.stop_at_waypoints` is an opt-in TIME
mode owned numerically by `_toppra_stopped.py`: solve adjacent waypoint pairs at
rest, conservatively extend each segment to exact control intervals, and merge
valid row prefixes. Shared goals retain zero velocity; failed rows remain zero
and stationary/tail rows retain endpoint holds. This changes intermediate path
geometry and timing; default spline/quantity behavior remains unchanged.
The benchmark adapter enables this mode only when the Atomic host supplies
`atomic_plan_options(control_dt=...)`. Primitive sample counts remain lower
bounds, and compiled control-grid checks still decide timing validity. NMG keeps
its complete request and original rollout budget.
Native timing does not certify an action after it inserts an intermediate hold:
splitting a moving path at its closest target-pose sample introduces a rest
boundary the original solve may not provide. Compiled dynamics remain a separate
validity check, including for retimed neural rollouts.

Warp constructs splines, bounds, controllable sets and samples on the input
device. It honors the current Torch stream and reads a scalar to size output.
CUDA inference reduces constraint planes across one block per path; all
early exits must remain uniform across the block. Inference may use fast
polygon projection, while recorded calls retain the selected-expression
projection and serial solver needed by the adjoint. Dense CPU inference sampling
shares scalar timing and interval searches across the joints of each sample;
recorded sampling retains its per-joint adjoint path.
CPU inference amortizes sufficiently large batches over a shared bounded thread
pool; small requests and adjoint-recording calls stay inline. Row blocks own
their numerical buffers, inherit Torch grad/inference modes and merge using
the global endpoint/zero-derivative/zero-dt padding contract. Ordinary inference
launches must not record into Warp's process-global tape. CPU pool state is
discarded after fork; it is not owned by an individual planner's `close()`.
Planning has no process backend, per-planner worker state or process cleanup.
The removed `backend`, `max_workers` and `mp_context` configuration fields must
be removed from callers; do not restore them as ignored compatibility options.

Warp records first-order adjoints when Torch gradient tracking is enabled and
waypoints or tensor velocity/acceleration bounds require gradients. Both time
and quantity sampling propagate position, velocity, acceleration and duration
losses through the timing solve. Scalar, per-joint and signed tensor bounds keep
their graphs on either device; TOPPRA option copies preserve these tensor
references while copying mutable containers. `torch.no_grad()` retains
ordinary forward planning.
Filtering, grid topology, sample counts and active-constraint choices are
discrete: derivatives apply locally away from their switches. Time sampling
keeps `ceil(duration / sample_dt) + 1` points uniformly spread across the full
duration, with the integer count fixed during backward. Failed rows contribute
zero gradients; stationary rows differentiate only their retained position.
Higher-order gradients are unsupported. Test finite-difference agreement,
generator option copying/resampling and CUDA backward stream behavior in the
TOPPRA tests.

Variable-length outputs pad with the terminal position without adding duration.
Per-row failures preserve other rows. Test planner contracts and the absence
of process workers in
`tests/sim/motion/planners/test_toppra_batched.py`; numerical limits, geometry,
CPU/Warp agreement and CUDA stream behavior are covered in
`tests/compute/test_toppra.py`; CPU projection, thread isolation, variable-length
assembly and pool inheritance are covered in `tests/compute/test_toppra_cpu.py`.

### Trapezoidal and Double-S

`trapezoidal_planner.py` owns sparse joint-waypoint timing and optional corner
blending. Completed rows become exact endpoint holds with zero derivatives;
padding has zero arrival intervals. Scalar Torch/Warp samplers clamp outside
trajectory time, but the joint planner owns completed-row hold semantics.

Blending splits exact or near reversals into rest-to-rest legs. Mandatory stops
retain exact positions and zero velocity/acceleration by integer sample
ownership, independently of accumulated floating-point time. A minimum duration
applies to the complete row; quantity sampling must retain every required stop.
Rows keep independent timing and use zero-time terminal padding when batched.

Straight-run compression must not accumulate small turns into an unchecked
shortcut. Blending option compatibility is checked at construction and planning
entry so mutated options cannot bypass it. Continuous derivative bounds belong
to `_blend_constraints.py`; inspect algorithm tests instead of duplicating
thresholds or formulas here.

Constraint reports use joint units, not projected scalar timing limits.
Aggregate limit summaries do not replace per-joint utilization/validity for
heterogeneous limits. Validate reports, geometry and padding together in
`tests/sim/motion/planners/test_trapezoidal_planner.py`.

### Neural policy adapter

`embodichain.extensions.models.policy.nmg.NeuralMotionGenerator` returns raw
actions from NMG model artifacts. The ORT backend loads `.onnx`, verifies an
explicit SHA256 before loading, and uses the `policy-deploy` extra. The
PyTorch backend loads a trusted `.pt2`
archive with `from_checkpoint()`, verifies its digest and preserves input
autograd through the upstream graph with frozen actor weights. The two backends
share the model observation layout. `NeuralPlanner` uses ORT, reads the
joint count and constraint capacity from the ONNX metadata, and verifies
the observation layout and fingerprint before rollout. Explicit dimension
fields only assert compatibility with the export. The planner loads model
extensions when it initializes a policy.
The NMG benchmark adapter caches the exported dimensions before case selection
using the same execution providers and CUDA options as rollout. It uses the
capacity to classify oversized cases and checks retiming against the exported
joint count. The timed construction loads the execution backend through
`MotionGenerator`. Retimed Atomic Skill benchmark requests receive the
suite's native limits through the adapter's planning-options hook.
The CUDA ORT path binds Torch observation and action buffers on the same
device. The host ORT interface checks that each input row has one action row.
Canonicalized XYZW observations use the first significant X/Y/Z component
around a half-turn to keep float32 FK roundoff from flipping their sign.

With `batch_control_parts=True`, `MotionGenerator.generate_multi_part()` can
route independent named-arm requests to `NeuralPlanner.plan_multi_part()`.
The shared actor receives arm-major `A * B` rows, while each named-arm FK call
retains its original `B` scene rows. Valid goal counts, step budgets, completion
and failure masks remain independent. Results split back into ordinary per-arm
plans; another arm's terminal padding is removed before retiming. Fixed-batch
exports must fit the packed batch. `PlanResult.policy_batching` records actual
scene/arm/actor batch sizes and shared forward calls, not a speed estimate.
CUDA arithmetic is owned by ONNX Runtime's provider options, independently of
Torch's TF32 flags. `onnx_cuda_use_tf32=None` preserves historical provider
defaults; an explicit Boolean fixes that option. The expanded Franka benchmark
disables TF32 consistently across its NMG configurations to limit batch-size
dependent numerical differences. Check actual selected provider options when
validating CUDA parity; CPU equality alone does not establish it.
The CUDA execution provider's `device_id` follows the planner's runtime device
ordinal within `CUDA_VISIBLE_DEVICES`. Quality workers on separate devices must
retain this binding; setting Torch's current device alone does not bind ORT.

Callers must establish independence before grouping requests. HandOver can batch
ready transport/receiver plans while retaining serial execution stages;
CoordinatedPlacement groups its simultaneous approaches. Dependencies and
execution order remain task-owned. Other backends and historical neural configs
use sequential facade fallback for the same ready group. Both independent
requests are evaluated before the task's failure gate, including when the first
placing arm fails; dependent phases and command execution remain blocked.
Grouping a request does not imply a packed backend. Atomic benchmark
`packed_motion_groups` diagnostics
record groups actually planned, so an enabled flag alone does not prove batching
ran when a prior stage failed.

Direct `NeuralPlanner.plan_multi_part(..., synchronize_waypoints=True)` pairs
equally many targets for two disjoint arms with the same rollout budget.
Each environment advances after both TCP or joint constraints are met. A
reached arm holds while its partner moves, with one `2 * B` actor call per
rollout step. The position limits apply per environment. TOPPRA times the
concatenated joint path under each arm's effective limits. Both results carry
the same `dt`, `waypoint_indices` and success mask.
The planner validates the two targets at each common output sample. Failed
rows hold their start, and the per-arm `policy_waypoint_indices` and rollout
prefixes retain the original arrival and waiting history. This mode supplies
paired timing for fixed-base, independent joint chains. Collision validation
and constraints on a shared payload belong to the caller's task plan.

Raw rollouts integrate one joint delta per policy step on the nominal
`NeuralPlannerCfg.dt`. A `constraints` mapping on `NeuralPlanOptions` or
`NeuralPlannerCfg` selects TOPPRA timing. Each control part intersects its
request with configured limits, generic motion budgets, and the effective
robot speed caps in joint order. A stationary joint can have a zero
acceleration bound. Tensor constraints are detached and copied when options
or configuration are constructed. The solve resamples the path and recomputes
poses. With both mappings omitted, the planner returns the nominal rollout
even when an Atomic Skill supplies a default acceleration budget.

`PlanResult.policy_rollout_positions` and `policy_rollout_lengths` retain the
original policy states and per-row valid prefixes before retiming. Sample zero
is the initial state; padded terminal holds do not represent further controls.
The facade preserves these diagnostics even if output samples change or the
output plan fails. External completion-step evaluation must match constraints
on those original states, independently of planner success and retimed output.

Runtime/training frame differences must be expressed through explicit policy
frame and TCP transforms. A shared single-arm policy can serve both arms of a
fixed-base assembly through `policy_frame_from_world_by_control_part`; every
requested arm must have an entry. The selected transform applies to targets,
rollout FK, and retimed arrival checks. Each ONNX observation describes one arm.
Acceptance uses the caller's runtime TCP origin even when the actor observes
an offset policy TCP. Undo the right-hand tool transform when measuring
position error; orientation error can move the two origins differently.
The same acceptance rule applies after retiming, without changing policy
observations or configured tolerances.
Target/FK quaternions follow the shared
[simulation convention](../simulation-system/simulation-system.md); do not
convert a value twice. Failed waypoint convergence retains native rollout
samples through the capability described above. Validate export metadata and
batched behavior in `test_neural_planner.py` and `test_neural_batched.py` under
`tests/sim/motion/planners/`.

### cuRobo backend and import isolation

Collision-model inspection uses the owning manager's `wait_for_input()` callback
so temporary native actors remain visible in Web presentation while paused.
The low-level YAML visualization helper accepts the callback explicitly.

`curobo_planner.py::_require_curobo()` lazily imports the optional backend and
restores the caller's Torch matmul precision and CUDA/cuDNN TF32 flags on success
or failure. Backend import side effects must not change numerical policy for
other planners/solvers. Native derivatives are mapped into simulator joint order;
only missing velocity segments are derived. Scene conversion and batch-world
semantics are owned by [collision worlds](collision-worlds.md).

`CuroboPlanOptions.waypoint_modalities` preserves each target's joint, position,
orientation, or full-pose meaning in mixed sequences. Partial poses change
native terminal costs and convergence criteria without adding path constraints;
reset full-pose criteria after a partial segment. Position-only conversion
requires coincident native tool and runtime TCP origins. Do not complete missing
pose components using hidden benchmark witnesses. Per-control-part backends and
root transforms support dual-arm Atomic calls; benchmark preparation and joint
budgets must cover both bound motion parts.

The benchmark TOPPRA adapter's opt-in masked route uses
`compute/kinematics/_masked_ik.py` with caller-owned batched FK. It solves active
components from the preceding joint state, preserves failed rows as failures,
then times the joint path. Joint targets supply their requested joint values;
Cartesian reference joint solutions never seed the solve. Historical homogeneous
Joint/FullPose routes retain their existing behavior. Validate component masking,
mixed order and real Franka adapter calls in
`tests/benchmark/motion_generation/test_constraint_sequences.py`.

The supported backend is cuRobo V2-Fast (0.9+). `CuroboPlannerCfg` selects
RRT or PRM initialization and enables/disables fixed-path TimeOpt; direct seeds
are attempted first. Pass the interpolation timestep into the native factory
before constructing solvers so TimeOpt and interpolation share the same settings.
Cached solvers retain these construction-time settings.
RRT lane capacity is rounded to a power of two covering batch × trajectory seeds,
so small backends avoid unused tree buffers and larger batches are not limited
to the native factory's default lane count.

cuRobo 0.9's RRT and lazy solver helpers can ignore per-solver graph flags.
Scope the effective native runtime graph switch during construction, warmup and
planning, serialize changes, and restore the caller's value on exit. This also
applies to capture-timeout fallback. While capture ownership is held, warm the
actual batch × seed lane shapes, the B-spline graph-seed fitter and complete fallback
seed merging. Graph-enabled planning also holds capture ownership so an unseen
data-dependent executor cannot overlap a Newton capture.

Two opt-in `CuroboPlannerCfg` fields change what a plan checks or prefers.
`held_object_spheres` (a positive count) fits spheres to the mesh of the object a
motion-generation endpoint holds and checks them against the world and the arm
links other than the hand; a plan those spheres block is planned again without
them. `pose_goal_configuration="nearest"` plans an unconstrained single-environment
pose segment in joint space to the successful IK solution nearest the start,
seeded with the current joints, then to the next distinct ones, before falling
back to pose planning, so repeated runs keep one arm configuration.

TimeOpt loads dynamics with simulator gravity transformed into the same cuRobo
base frame used for goals. Differing per-row gravity cannot share one native
solver and requires `enable_timeopt=False`; gravity/frame changes invalidate the
cached backend. TimeOpt uses source-model inertial data and effort limits; world
collision geometry alone does not model carried payload dynamics. Preserve native timing
and derivatives through result normalization and control-grid playback.

## Retiming and playback

`compute.trajectory.retime_joint_paths()` is the simulation-independent public
operator with explicit velocity/acceleration inputs. It returns plain tensors
`(q, qd, qdd, dt, success, lengths)`; duration is `dt.sum(-1)`. Quantity sampling
has fixed width, while time sampling pads to the maximum valid row length.
Failures have zero valid length; stationary successes retain two samples.
This API and `DifferentiableRetimingLayer` retain not-a-knot geometry, including
the repeated final knot. They share the Warp solver with the planner helper
below, which explicitly selects PCHIP instead. Both boundaries validate path
lengths before integer narrowing.

`toppra_planner.py::retime_joint_paths()` is the shared entry point for
re-parameterizing an already-planned joint path under velocity and acceleration
limits, used by planners that emit geometry without executable timing. It keeps
its mapping/enum signature and native-width float64 `PlanResult`, without
allocating padded learning outputs. It shares
TOPPRA's interval solver but uses coordinatewise PCHIP: the continuous curve
stays inside each adjacent pair's position box. C1 joins preserve velocity;
acceleration can jump, with both sides bounded on segment-aligned cells. Jerk
and collision freedom are not certified. All distinct input nodes remain in
order in output, so rollout waypoint arrivals survive retiming. Consecutive
exact repeats collapse; without timestamps they cannot specify dwell duration.
TIME samples are uniform within each geometric segment and never exceed the
requested spacing. QUANTITY keeps its requested count for moving rows and
fails rows with too many distinct nodes. Ordinary `ToppraPlanner` geometry and
sampling remain unchanged.

Explicit `arrival_indices` in TIME mode retain distinct semantic visits, even
at identical configurations, and solve each phase rest-to-rest. This can lengthen
motion; it is separate from preserving geometric knots. NeuralPlanner opts in
with `preserve_waypoint_arrivals`. `PlanResult.waypoint_indices` and
`policy_waypoint_indices` carry output and native visits; missing visits use -1
and padding never establishes an arrival. Atomic control-grid conversion and
event splits consume these identities instead of recovering visits by proximity.
Position-only composite paths encode each declared stop without a stationary
neighbor as a one-control-period hold, including terminal stops that can become
interior junctions. This extends those paths by one tick per added hold and
preserves zero velocity targets when the final composite is differentiated.
Direct full-robot conversion retains phase velocities without adding these holds.
Revalidate float32 compiled dynamics after holds and concatenation.

Call-scoped trajectory capture in `compute/trajectory/_trace.py` clones device
tensors only when enabled. Benchmark hosts own case identities and file export;
capture is quality diagnostics and must be disabled for performance replay.
All CPU/CUDA rows run on Warp, including single-row calls. Retiming outputs use
float64; poses must be recomputed from returned positions. Optional per-row
path lengths exclude rectangular tail holds. Failed rows remain zero-filled;
shorter successful rows hold their endpoint with zero derivatives and zero dt.

`compute/trajectory/timing.py` owns time-domain differentiation/resampling and
`retime_to_control_grid()`. Zero-time position changes are invalid; repeated-time
unchanged samples may represent padding/junctions. Time resampling preserves
first-arrival offset and total duration but does not certify motion limits.

Control-grid retiming requires zero first-arrival intervals. It rounds each
row's duration up to the destination clock, samples uniform source-path phase,
and recomputes qvel with zero first/last-valid and padded-hold velocities.
Source `PlanResult.dt` remains planner timing.
Atomic `trajectory_ops.to_full_robot_trajectory()` converts sampled positions
and velocities to the destination `base_qpos` dtype/device only after this
control-grid resampling. Native planner tensors remain unchanged; compiled
dynamics are evaluated on the resulting command samples.

`compute/trajectory/interpolation.py::interpolate_minimum_jerk()` expands joint
keyframes onto a fixed control interval while preserving every keyframe. The
requested sample count is a minimum; per-segment counts grow to satisfy scalar
or ordered per-joint velocity and acceleration limits, and spare samples are
distributed by joint displacement rather than equally across unequal moves.
The emitted dtype is checked on the destination grid so float32 cancellation
cannot silently violate those derivative limits.

`motion/execution.py::play_joint_trajectory()` requires `control_dt` to be an
integer multiple of `physics_dt` and advances that many unchanged substeps.
Position-plus-velocity command mode is opt-in. Gym execution instead owns its
`step_dt`; dataset encoding must not apply another retiming pass. The legacy
`ExpertJointTrajectory` wrapper is a compatibility boundary, not a second
canonical trajectory format. Terminal target policy belongs to
[Atomic Skills execution](../atomic-actions/execution.md).

## Adding or changing a planner

A planner extends `BasePlanner`, provides a unique config `planner_type`, applies
`validate_plan_options` to its `plan()` entry, and returns explicit timing with
positions. The decorator validates option type and waypoint batch consistency;
inspect it for supported single-row behavior rather than hand-validating a
second contract in the backend.

Update `MotionGenerator._support_planner_dict` and the public planner exports.
Choose sparse-waypoint, sample-preservation and failure-preservation capabilities
explicitly and test normalization through the facade. A dynamic-world backend
also implements `collision_world_info` and `with_collision_world()` without
mutating caller-owned options. Keep lazy import behavior and optional dependency
failures covered when changing registrations.

## Cartesian recovery

`MotionGenerator.generate()` and `_cartesian.py` own sampled segment recovery.
Explicit linear keyframes use fixed-grid sequential IK; pre-sampled paths retain
`preserve_cartesian_samples`. Alternatives are opt-in, B1-only and reported in
`PlanResult.recovery`, separate from complete-action retries. Exhaustion keeps
the first failed result and candidate evidence; `defer_recovery` exposes nominal
results before a caller selects recovery.

Dense attempts advance the original RNG stream; continuous IK preserves the
original time grid and its existing Torch RNG fork. Perturbed seeds are hints,
not executed waypoints: velocity checks use the actual preceding posture.
Nested searches retain their caller's cooperative deadline. Every real generation
attempt charges the host budget once; public-entry cancellation checks add no
extra planning charge and cannot preempt native work. Atomic Skills select
eligible segments and validate emitted full-robot samples after transforms.
