# Atomic Skill planning and execution

Read this when the request needs these details. [Topic overview](atomic-actions.md).

## Direct resolution path

### 1. Construct the engine

`AtomicSkillEngine` owns one `SkillPlanningServices` snapshot: robot, motion
generator, device, planner backend, trajectory builder, and command profiles.
Built-ins are installed through the engine catalog. An engine is not a global
process registry.

The standard simulation composition root is
`create_simulation_atomic_skill_engine()` in `sim_adapter.py`.

### 2. Bind resources

Each action publishes a `SkillBindingContract` with participant slots and
endpoint requirements. Direct callers may use engine binding helpers. Task
Program binds a declarative `RobotSkillProfile` to the same engine.

Bindings are immutable endpoint snapshots keyed by `(slot_id, endpoint_id)`.
They contain capabilities, semantic commands, resource claims, and runtime
targets. They do not contain live planners or mutable controller state.

### 3. Build an invocation

`SkillInvocation` contains:

- exact action `skill_id`;
- an action-owned frozen goal;
- resolved binding;
- typed action options;
- motion, tracking, and recovery policy; and
- a monotonic revision when replacing a compatible in-flight request.

The engine resolves the invocation into `ResolvedSkillRequest`. The action's
framework-owned `plan()` validates exact goal/options types and then calls the
implementation `_plan(request, context)` hook.

### 4. Choose planning or execution

- `engine.plan(invocation, context)` returns one `SkillPlan`.
- `engine.compile(invocations, context)` performs a fixed offline projection.
- `engine.start(invocations, context)` creates an observed `ExecutionSession`.
- `ExecutionRunner` drives that session against observation, command, and clock
  ports without blocking `step()`.

An opt-in `SkillPlan.continuation` requests fresh-observation planning inside
one invocation. Progress is bounded and strictly advances; rejected rows cannot
return. `PLAN_CONTINUED` records each installed chunk without consuming a retry
or resetting the invocation timeout. Intermediate chunks commit no symbolic
effects. Contact paths require execution, reject offline `compile()`, external
nominal/expanded trajectories and invocation revisions, and retain loaded joint
targets across internal holds. `PlanningContext.planning_mask` scopes geometric
reductions and IK to the session's eligible rows before selecting shared timing.

For a prequalified replay, `MoveJoints` accepts a typed full-robot
`TimedTrajectory`. Each command occupies one environment control step.
The motion binding covers all joints, and the selected rows match the planning
context. This preserves authored samples and disables replanning. The caller
qualifies the authored path.

## PlanningContext invariants

`PlanningContext` carries robot observation, scene snapshot, symbolic
`TaskState`, and authoritative `control_dt`.

When session code updates only symbolic state, use:

```python
replace(context, task=new_task_state)
```

Do not reconstruct `PlanningContext` from only robot/scene/task fields. Doing so
loses a caller-selected `control_dt` and changes trajectory timing during held
object guards, phase gates, retries, or later calls.

Focused regression coverage:

- `tests/sim/atomic_skills/test_engine_per_env.py`
- `tests/sim/atomic_skills/test_endpoint_runtime_e2e.py`

## Execution and verification

`execution.py` owns session events, attempts, ticks, state transitions, and
bounded recovery. `verification.py` owns immutable request/result values:

- `EffectVerificationRequest` / `EffectVerificationResult`;
- `HeldObjectGuardRequest` / `HeldObjectGuardResult`;
- `PhaseEffectGateRequest` / `PhaseEffectGateResult`; and
- `EffectExpectationResult`.

The runner correlates every result with the current request ID. A retry or row
mask change may replace a request, so delayed results for older IDs must not be
applied.

Held-object guards and phase-effect gates are observational:

- guards can remove an action-authorized held relation before dependent motion;
- gates can hold a named plan segment until evidence proves a transition; and
- neither mechanism creates constraints, freezes objects, or overwrites poses.

Pick gates attachment before lift. Place gates detachment before retract.
For placement after a separate supported lowering step, set
`PlaceOptions.approach_lift_height=0` to approach the release pose directly.
`lift_height` still sets the retract clearance.
HandOver owns independent source/destination transfer boundaries.

## Row-local state

Vector environments share a synchronized call and command cursor, but success,
failure, retry budgets, held relations, and eligible masks are per row.
Successful peer rows are not reactivated by a retry on another row.

Use `runner.deactivate_rows()` instead of mutating session masks directly; it
also refreshes cached verification requests.

## Scene dependencies and recovery

Scene-relative goals declare the exact entity poses they consume. The session
compares dependency revisions against fresh snapshots and replans only within
the selected `RecoveryPolicy`.

`PlanningContext.control_dt` is the authoritative control grid. Every emitted
trajectory or endpoint command must align to it; integrations must not silently
resample fractional durations.

`MotionPolicy` forwards the explicit strategy unchanged. `ik_interp` rejects
backend `plan_opts`; `motion_gen` always invokes the backend. Segments requesting
`cartesian_linear=True` preserve caller-supplied Cartesian samples and require
`ik_interp`. PushObject, Slide, Press, OpenDoor and Twist fail closed under
`motion_gen`: endpoint-only backend planning cannot certify their straight-line
or articulated contact paths, and the action must not silently fall back to IK.
Each phase retains its native time profile while retiming to the control grid;
requested phase counts are minima, so long phases expand rather than speeding
up. Composite phases use terminal holds to align lengths; they do not
distance-resample a longer native plan back into the requested count. Press
validates its final assembled arm samples through a capable backend.
Exact validation needs poses for every configured dynamic obstacle. Missing
poses fail the plan with diagnostics; they never permit unchecked success.
`dynamic_collision_mode=off` forbids filling missing poses from the scene, so
such validation requires complete explicit obstacle poses or a backend world
without dynamic obstacles.
It does not promise continuous collision freedom, a straight path between
endpoints, or a fallback to IK.

Primitive planner results are explicitly retimed before their controlled-joint
paths are embedded into a full-robot `TimedTrajectory`. Off-grid duration rounds
up to a whole control interval, qvel is recomputed from the executed samples,
and now-invalid native acceleration samples are discarded. Default `ik_interp`
policies use rest-to-rest minimum-jerk joint segments. Omitted velocity follows
the Robot's ordered per-joint caps, while an explicit scalar request is
intersected with those caps; acceleration remains a planner-owned scalar budget.
`sample_count` remains a lower bound. Exact Cartesian
paths use one global minimum-jerk progress law and batch IK for every expanded
sample, so enforcing limits does not replace contact geometry with joint-space
interpolation. Articulated paths whose geometry cannot be reconstructed from
Cartesian chords provide an exact normalized-progress sampler; OpenDoor and
Twist regenerate every expanded pose around their configured external axis.
CoordinatedPickment
uses sparse IK only as a seed, then batch-projects every shared-object waypoint
for both arms so joint interpolation cannot break the closed chain.

HandOver plans the two arm assignments from independent phase-length maps. A
mixed batch terminal-pads corresponding phases to their shared maximum before
selecting rows, which preserves handover boundaries when one assignment needs
more retimed samples. It holds both closed hands for `hold_steps` before source
release. Pour
splits rotation and return at the poured pose and inserts a physical-time dwell.
Free-hand approaches interpolate from the observed state. Place continues the
bound closing command for held rows until explicit release: a contact-blocked
measured finger position does not retain grasp pressure. Free rows keep their
observed hand state until the release segment.

Physical monitors read `ExecutionSession.active_expected_effects` and
`active_effect_candidates`, which return owned effect snapshots independently
of trajectory length. `active_plan` remains a full diagnostics snapshot; using
it in every command-cycle guard copies the complete command stream repeatedly.

A `motion_gen` plan against collision entities, with a planner that supports
world updates, records their revisions. A counted move replans it only before
the segment that produces its first gated effect (a pick's close, a place's
release), and the event names the entities that moved. Place ends its
scene-dependency window at the end of its approach.

Tracking recovery is separate from task-level semantic recovery:

- Atomic Skills owns planning failure, target/collision revision, transport
  acknowledgement, tracking error, timeout, retry, and safe stop.
- Task Program may perform bounded workflow recovery after the action reaches
a semantic effect boundary.

`MotionPolicy.velocity_limit` and `acceleration_limit` forward finite positive
scalar budgets to `MotionGenOptions` for both strategies. Omitted velocity
preserves Robot caps; the default acceleration budget is 0.5. Typed `plan_opts`
require `motion_gen`; each backend owns how they consume scalar budgets.
For `motion_gen`, an explicit `acceleration_limit=None` preserves the backend's
configured budget; `ik_interp` still requires a positive scalar. The benchmark
uses this delegation when injecting selected-planner options so task defaults
do not replace the suite's per-joint limits or invalidate prepared backends.
Configured execution policies expose the same fields under `motion`, and
requested budgets are retained in execution metadata. Use these fields when a
physically qualified task needs a lower speed than the selected robot's limits.

## Velocity target contract

`MotionPolicy.velocity_targets` selects `auto` (use trajectory velocities,
default) or `zero` (explicit position-only control).
Configured execution policies decode the same field under `motion`.
`AtomicSkill.build_plan` derives missing velocities after composite skills
have assembled their final full-robot positions and timing. By default the first
command, both ends of a stationary joint interval and terminal settling commands
use zero velocity. For consecutive explicitly timed trajectories,
`MoveJointsOptions.preserve_velocity_samples` preserves the supplied arrival
velocities across phase boundaries. Failed rows remain held.

`SimulationExecutionAdapter` always clears absent velocity references to zero;
it never substitutes observed velocities or depends on peer active masks.
It writes position and velocity targets through the existing `set_qpos` and
`set_qvel` APIs. Inactive rows hold observed positions with zero target velocity.
A nonzero damping gain is needed for the velocity error to contribute to tracking.
Active rows in one runtime frame must share one positive hold duration; zero is
reserved for terminal padding. The runner rejects mismatched durations instead
of choosing the maximum. Simulation control periods and sleeps must be integer
multiples of `physics_dt`; the adapter never rounds a motion-command request
upward. Passive runner polling, including physical-effect waits, rounds the
configured minimum cycle up to an advertised clock quantum before sleeping.

## Benchmark physical replay evidence

The benchmark extension's `scenarios/_replay_diagnostics.py` and
`atomic_replay.py` collect optional Atomic replay evidence without changing
stage scoring or controller commands. The
[benchmark README](../../../embodichain/extensions/benchmarks/motion_generation/README.md#physical-replay-diagnostics)
owns the configuration, recorded fields and timing interpretation.

## Planning budgets and adoption

`RecoveryPolicy.planning_budget` installs a complete-request ledger and optional
cooperative deadline; nested work retains the parent, and None adds neither.
Typed recovery data is immutable/finite and must match the descriptor's accepted
skill/revision type before preparation. Complete-action retries, segment
alternatives and final emitted-speed qualification are separate boundaries.

Segment recovery capability comes from the actual validation override, not a
copied class marker; configured preflight rejects unsupported combinations
before provider acquisition. Preview uses the same engine and a distinct
occurrence in an explicit same-observation projected context. Transform/final
speed checks are rejection-only; they never replace nominal external motion.

Explicit Press recovery permits at most two B1 complete plans and consumes its
contact-roll alternative only after failure. Failed phases use Motion's bounded
continuous IK on unchanged targets/time grid, not Robot's different candidate
selection hook. Final full-robot speed rejection does not start another search.

`ExecutionPlanLifecycle` adopts an owned validated attempt before dispatch.
Rejected installation latches the session against later tick/revision resumption.
The runner cancels/holds safely before its once-only abort notification.

## Goal-specific boundaries

| Primitive | Contract that callers must retain |
|---|---|
| PickUp / AxisAlign | Normalize the candidate search direction per row. IK screening and pre-grasp waypoints use the selected TCP's +Z for the approach displacement. Preserve each frozen realization and check feasibility for the requested alignment twist and offset. |
| MoveHeldObject | Keep the verified grasp while consuming ordered object poses; optional final yaw is the only freed pose component. An explicit object ID must match and reports attachment; omission retains effectless transport. |
| Slide | An explicit joint target is absolute, with calibrated axis sign and same-timestamp state. Satisfied rows hold, invalid observations fail, and mixed active directions reject. Fixed-distance mode remains separate and open-loop. |
| Pour | A supplied receiver/source-mouth target determines compensated geometry; omission retains local-axis mode. An optional `reference_object_pose` anchors local-axis tilt and return to an authored upright object pose instead of propagating a preceding endpoint error; it is exclusive with a receiver target and retains the actual start joints. `PourOptions.rotation_duration` sets an optional minimum for each tilt/return leg. Local-axis mode stretches each row's native timing before control-grid resampling and batch padding, retaining planning policy and motion limits. Hosts measure mouth alignment/height during tilt and physical outcome. |
| Held transport / Place / Pour | Continue the bound closing command until release; a contact-blocked measured aperture does not maintain closing effort. |
| ExecuteDemoSkill | Internal demonstration events do not introduce independent recovery boundaries. |


## Contact-path selection

PickUp samples grasps for one world approach direction and requires pre-grasp,
grasp, lift and downstream targets to be reachable. Its optional
`approach_tilts` also screen the approach rotated outward, from the arm base
toward the object, by each angle; a row uses the direction that leaves the most
reachable candidates, the configured one on ties. The default is unchanged.

Native rigid PickUp can require `check_open_hand_reach` with a positive
pre-grasp distance, an object mesh and calibrated open-hand geometry.
The target may be absent from ordinary grasp planning. This separate check
keeps a convex envelope for each hand collision part, including the space
swept between FK samples, and tests it against the target through pre-grasp.
Dynamic obstacle fallback is disabled. A blocked reach fails that grasp and
selection moves to the next label. The final insertion must stay within one
approach length of pre-grasp, including hand rotation and pose tolerance.
Insertion, closure and lift retain their contact checks.

Pickup's optional `cartesian_lift` and placement's `cartesian_approach` use the
existing sampled Cartesian path and joint-limit retiming with `ik_interp`.
Pickup plans a separate straight world-Z lift only after a feasible approach;
failed rows remain ineligible. Placement times each required approach leg
separately and retains both adjacent endpoints as a one-control-interval stop,
preserving exact arrivals and the independently checked acceleration bounds at
corners. Ineligible or previously failed rows bypass IK and timing for each
approach leg and retract; active rows retain their physical environment mapping,
and joint-space holds are scattered back for rejected rows. An FK hold pose is
insufficient because redundant IK can select another posture. Adaptive PickUp
and Place sampling grows to fit the required arrivals; fixed-grid budgets remain
explicit. It retains its closing pressure until release. The default paths remain
unchanged. HandOver can explicitly retract
sampled grasp TCPs through `grasp_retract_distance` before deriving transport
and handover targets. The offset is a planning declaration; acquisition,
retention and final acceptance still require the original physical evidence.
When HandOver continues an existing hold, the source hand holds its observed
closure by default. `source_hand_hold="grasp"` keeps commanding the grasp
setpoint, so a position-driven gripper keeps squeezing until it releases.
Opt-in `PickUpOptions.prefer_least_joint_motion` ranks the first reachable grasps
by IK joint travel from where the approach begins (after any initial lift),
ahead of the other reachable grasps, and chooses the symmetric roll the same
way. A fixed grasp may become its half-turn twin; where the twin's trajectory
fails, the authored grasp is planned. HandOver's
`receive_prefer_least_joint_motion` ranks the receiving grasp the same way.
Ranking reuses the reachability screen's IK solutions. `least_motion_tolerance`
counts travel within that tolerance of the least as equal, so the cache order
decides among those grasps, and `least_motion_through_transport` adds the travel
through the lift and each downstream target; both are off by default.

The reachability screen also rejects candidates whose arm configurations collide
with a static planning world, and `screen_downstream_approach` checks the
downstream configurations the same way. A straight, fixed-orientation approach
and target pair also rejects joint jumps greater than π after IK recovery.
Opt-in `max_screened_labels` screens only
the first ranked labels along each approach direction. When the planner then rejects the
selected grasp, selection moves to the label's other side and then to the next
ranked label; OpenDoor plans each selected label before committing to it.
`approach_along_grasp_axis` also applies to sampled labels, inside
`approach_alignment_max_angle`, and ranks labels validated on the object's
current resting face first. Opt-in `approach_waypoint_spacing` (PickUp approach,
Place descent) inserts poses so each freely planned step is short;
`release_clearance` (PickUp, CoordinatedPickment) keeps only labels whose width
leaves that gap to the open pads; CoordinatedPickment's
`partition_order="outermost"` tries the widest middle gap first. HandOver's
`screen_downstream_targets` takes a receiving grasp that reaches the receiver's
next placements, and a pickup followed by a hand-over by the same arm keeps only
grasps that reach the exchange and every pose of the source retreat, through its
final rise. Opt-in `exchange_toward_arm_roots` moves an existing-hold exchange
that either arm cannot take part in 1/4, 1/2 or 3/4 of the way toward the
arm-root midpoint; that pickup screen then accepts a hold reaching any of these
exchanges. Hand phases take as many control steps as the slowest finger joint
needs, at most a quarter of the sample budget. OpenDoor reads a hinge up to
0.02 rad past a limit as that limit.

## Tolerance-bounded invocation handoff

`TrackingPolicy.boundary_stop` adds a joint-motion stop gate without replacing
timed/feedback terminal acceptance or effect verification. It retains the exact
terminal command, including hand targets, until two distinct observations satisfy
the configured target error and control-grid measured-position speed tolerances.
Rows that are ready retain their terminal arm/hand targets while eligible peers
wait at the batch barrier; failed rows remain masked out.
Native qvel remains a finite-data check and is logged separately; its post-substep
value is not substituted for the control-grid derivative. Invalid rows and physical
timeouts fail closed without keeping failed rows in another terminal gate's mask.
The state resets on plan installation/recovery; snapshots preserve independent
ownership. This is not strict reference continuity, C1/C2 blending or a zero
tracking-error guarantee. `boundary_diagnostic` events identify tolerances, elapsed
physical time and per-row error/speed/readiness.

`boundary_reference_bridge` optionally separates controller-reference continuity
from measured state. Native free entry phases can receive a bounded rest-to-rest
prefix from captured drive targets to their original first sample. The original
phase name, held/contact guards and suffix remain; lengths/monitor indices shift
together. Prefix and join stencils are protected from expansion and retiming;
rebuilding cannot prepend twice. Projected observations advance owned references
without overwriting measured evidence. External nominal/unsupported phases retain
existing behavior with explicit unavailable diagnostics. Physical qualification
remains required after collision certificates are invalidated.
