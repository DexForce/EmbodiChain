# Task Program assurance and execution

Read this when the request needs these details. [Topic overview](task-programs.md).

## Execution occurrence identity

Cached semantic analyses may serve several repeated calls. The runtime supplies
the execution occurrence ID when grounding each original call; effect monitors,
guards and commands inherit that ID rather than the cached analysis index.
Direct compiler callers may omit the ID to retain workflow/index identity.
Recovery calls have a separate invocation identity, including when a composite
HandOver reuses the original analysis.

`TaskProgramEnvironmentAdapter.create_bridge` accepts immutable
`InvocationPolicyBinding` declarations sealing a named profile preset to a
compiled-program fingerprint and one `program_id/segment_id:segment_call_index`
execution ID. `task_program_fingerprint` preserves the existing nominal-source
identity algorithm. `BoundInvocationPolicies` rejects stale programs, duplicate
or unknown occurrences and parallel-branch targets before execution. Unbound
parallel execution retains its existing behavior.

Static preflight and the bridge's cached sequential analysis use the same
occurrence-aligned preset selections. The compiler links each selected call
again before analysis and grounding; it does not patch an already bound call or
mutate the Atomic engine. Selected presets must preserve the original effect
assurance. Their existing action options, motion, tracking, recovery and runner
settings own that call; unselected calls retain the host's runner override and
normal preset resolution. Re-grounding an original call retains its selection
and occurrence ID. Derived recovery calls use normal policy selection. A
composite HandOver reacquisition keeps the original occurrence's preset.
These are typed integration declarations, not new Task Program language fields
or configured-loader extensions.
The manifest check owns profile/preset validation. Scene registry IDs belong to
the host selection, not `SceneManifest`; the standard adapter checks them, while
a host constructing `TaskProgramDemoBridge` directly must validate scene ownership.

## Effect assurance and acceptance

Every `SkillPolicyPreset` explicitly selects one authority:

- `verified`: semantic state advances only from measured effect evidence;
  curated Pick/Place/HandOver calls require monitor mappings.
- `projected`: monitor mappings are forbidden and the action plan's expected
  symbolic effect is projected after command completion.

Projected execution proves the intended trajectory path completed; it does not
prove physical task success.

Keep these boundaries separate:

1. effect monitor: one Semantic Call's physical postcondition and recovery;
2. segment post-policy: environment advancement such as settling; and
3. segment validator: task or dataset acceptance.

Native grip evidence is an explicit simulation integration in
`integrations/simulation/grip_evidence.py`. Its factory owns immutable object/pad
declarations and creates the standard control-part provider through its public
observer hook. The semantic adapter translates clauses to the physical
`atomic_skills.grip_evidence.GripContactObserver`; sensors own acquisition/history
and compute owns bilateral contact arithmetic. It retains provider IDs and physical algorithm revisions; revision
2's open-hand interpretation requires explicit driver calibration and opt-in.
No task labels or control-part suffixes select a policy. Sampling/timeline lifecycle
and per-row availability belong to the [contact boundary](../sensor-system/contact-history.md).
Raw traces are observations, while report serialization and TaskSpec verdicts
remain frontend responsibilities.

Fresh grip capture uses `SimulationStateObservationCollector` with the explicit
`ObservationManager` owner. Its cheap `read_history_step_counts` query qualifies
the current row boundaries without copying the full history. The runtime's
`GripEvidenceObservationPort` performs one acquisition and owns that exact query;
the standard factory preserves sensor, robot and runtime-scope checks around it.
Collectors check episode, object, provider and clock identity before and after
the read. Query time is not a claim of a native impulse refresh or task success.

Stateful segment validators capture their incoming evidence through the optional
`begin_segment` port immediately before runtime planning starts. Lift checks use
that segment's measured baseline, including for lazy and repeated segments;
they do not observe at compile time or reset physical state. Results remain
row-local and exclude rows that were ineligible when the segment started.

`HandOver` starting from free resources covers pickup, transfer, delivery and
final release. The receiver enters from its side; after source release, the
source withdraws before delivery, and the open receiver retracts before settling.
These motions retain explicit phase boundaries. Its acquisition gates require attachment, while
the terminal effect requires both participants detached. With an already
verified source hold and an explicit policy preset selecting
`HandOverOptions.release_at_target=False`, it transfers to the destination and
leaves that resource held. The compiler never rewrites this option from live
state. Static analysis and fresh grounding reject a mismatched holder or missing
held state in eligible rows. Check evidence against the `effect_spec.clauses`
for that trace's boundary; the participant name and overall call status do not
determine the expected raw value.

For a verified pickup-to-release HandOver with zero skill retries and a
positive workflow recovery budget, source grip loss hands the affected rows to
the workflow. A recovery trace with role `reacquire` and call `hand_over`
means the original composite plans again from the observed object pose and
uses its own pickup, transfer and release gates. Each attempt consumes one
workflow recovery cycle per affected row.

`TaskProgramDemoBridge` never calls `env.step()`. It yields lazy
`DemoSegment` values so the ordinary Gym executor retains stepping, recording,
reward, reset, and persistence. Final success is published only after every
segment lifecycle completes normally.

Named geometric/held/support stability conditions execute through the standard
`SimulationSegmentPolicyPort`; they do not install another constraints registry.
The initial sample does not count toward duration. Ordinary drift resets the
object/reference anchors, while a held-state failure stays latched for the row.
Joint stability uses the actual joint coordinate and full-window range, holding
the original observed robot position. Its receipt does not claim contact safety.
The pure ``compute.trajectory.PositionRangeMonitor`` owns candidate-window
statistics; the port owns observation and hold scheduling. An execution clock
adds the final raw sample and a bounded ``joint_window`` record with actual
steps/times, per-sample validity/errors and policy/segment/native identity.
The pre-sample range anchor is retained separately as numerical initialization.
Incomplete retention is explicit and cannot prove full coverage. Unclocked
default execution retains its legacy receipt without fabricated timestamps.
Execution termination and per-row condition status remain separate. The default
invalid-row mode aborts the batch; explicit isolation lets other rows continue.
Cancelled/interrupted waits keep partial diagnostics and no success result.
Native support and qualified planar-region inputs remain distinct measurements;
missing acquisition cannot become geometric success. Pure task/report matching
stays outside Lab and can consume owned condition data without a runtime.
Mesh-envelope math belongs to Compute; qualified contact-height adaptation
belongs to sensors. Empty attachment selections perform no Robot query, and
multi-arm attachment checks reuse one inverse without changing FK or sampling.

The simulation factory owns support observer reuse and installs the same native
sensor instances in the public environment suite. A support-enabled factory
rejects overlapping unfinished bridges before replacing the clock. The adapter
checks ownership before live assembly and binds the actual returned bridge.
`execution_finished` distinguishes safely ended iteration from successful
`program_completed`: outstanding lazy segments and unacknowledged actions keep
ownership until consumed/validated or explicitly aborted. Non-support factories
retain existing assembly. Returned effect providers, live scene snapshots and
drive-target holds share the factory lifetime guard. Closing an
environment keeps the demo executor's existing abort handshake, discards/finalizes
recorders, closes runtime hooks, then destroys simulation. Close never guesses an
action acknowledgement or steps physics; incomplete manual execution remains
incomplete, and closed adapters/factories reject further assembly/acquisition.

Sequential segments reuse one static workflow analysis per uninterrupted
sequential stretch; parallel barriers stop this reuse across branches. Each
executed call still grounds from a fresh observation and checks compiler/catalog
ownership. Runtime results capture an append-only history prefix and materialize
independent history tuples when read or serialized. `SemanticCallExecutor.advance`
advances the same due cycle as `step` without constructing a result facade;
the bridge reads a result at terminal audit boundaries. Synchronous observer or clock failures abort through
the runner's cancel-then-hold boundary and retain any safe-stop failure details.

The environment-owned expert `joint_command_mode` is propagated through the
simulation factory and adapter into `RuntimeCommandFrameEncoder`. Position mode
retains the tensor qpos action. Position-velocity mode emits structured qpos and
qvel targets, requires velocity-bearing joint payloads, and assigns zero qvel to
idle, wait, inactive-row, and abort-safe holds. This changes neither Task Program
language nor the policy action space.

On active rows, normal joint-position frames retain unaddressed qpos targets
by stable environment ID. Simulation factories default to
`hold_qpos_source="observed"`, reusing captured qpos without extra robot reads.
Explicit `drive_target` mode supplies full controller targets for unaddressed
and inactive joints. Other providers retain the measured-qpos fallback unless
they supply `hold_qpos`. Inactive rows
invalidate retained targets; explicit safe stops still rebase them to the
observed qpos. A new episode creates a fresh encoder.

Simulation planning observations optionally capture the arena-local robot root
pose through the public `capture_root_pose` keyword. It is acquired in the same
observation and copied into `RobotObservation`; the default performs no root
query and leaves that field unset.

The bridge declares `progress_total_steps` only for deterministic open-loop
Pick/Place segments with fixed interpolation samples and no recovery, runner
holds, feedback settling, post-policies, or parallel execution. It links only
the current segment's calls to their policy presets; progress display never
performs full workflow analysis or downstream look-ahead. Handwritten
trajectory tasks use the same `DemoSegment` field for a known fixed trajectory
and settle suffix; paths whose emitted action count depends on runtime state
remain indeterminate in both execution styles.

## Demonstration outcome and persistence

The bridge's accepted mask remains the sole segment-quality authority. The
common demo executor records it in `DemoSegmentResult.successes`, classifies the
first authoritative failure phase in `outcome_kinds`, and writes
`segment_accepted`, `segment_attempt_id`, and `continuity_id` for every real
rollout frame. Task Program segment metadata uses `task_program_id`; LeRobot
fragment sidecars copy it to the provider-neutral `source_program_id` field.

`DemoExecutionCfg` is collector-owned, not part of the Task Program language.
Its default `continuous` mode preserves episode semantics. Its
`segment_fragments` mode persists eligible naturally executed segments as
independent LeRobot episodes, with failed fragments requiring explicit opt-in.
Current execution remains fail-closed and every frame has `continuity_id == 0`;
checkpoint capture, state restore, and suffix resume are deferred. Recorder
commit, deduplication and partial-failure behavior are owned by
[data persistence](../data-pipeline/persistence.md).

## Automatic obstacle avoidance

The [multi-arm deployment](../../../examples/sim/task_program/multi_arm_avoidance/README.md)
opts into task-owned `runtime_services.obstacle_avoidance`. The closed
`rrt_connect` declaration supplies both a motion generator and the registered
parallel validator. The generator routes adaptive `ik_interp` free-space
joint keyframes after IK, retaining the physical row order and all required
goals. `simulation/_avoidance_world.py` owns unit-scale URDF and rigid-body geometry,
including idle robots. Resolve packed joints from the active session binding
and refresh each selected row's native bounds with its measured positions
for planning and dispatch. Each held resource binds a physical carrier
frame and a semantic object. The world groups carriers by physical body,
measures their attachments and checks every shape once per pose. Contact
permissions name specific pads and supports. During single-arm placement
only exclusive holders receive contact exemptions. Empty hands may execute
explicit TCP goals with full checks. Shared holders remain attached and are
ineligible for that placement, independently of their peers. Preserve physical
row IDs when a failed approach narrows the retreat batch. Shared loads
require agreement across carriers. `simulation/_shared_path.py` projects all carriers onto a
single object path for [coordinated pickup and delivery](../../../examples/sim/task_program/cooperative_transport/README.md)
or a single combined joint target for an existing shared grasp. Partial
groups and inconsistent endpoints fail. A configured `coordinated_transport`
lowerer with `load_sharing` specializes the registered descriptor and engine
to the same numbered slots. See [group transport](../../../examples/sim/task_program/group_transport/README.md).
`simulation/_grip_control.py` allocates support, checks pad capacity and
uses contact impulses to trim jaw and wrist commands. Stroke and pressure
limits apply per row throughout motion. Track the adjusted wrist targets. When every carrier
declares `patch_half_extents_m`, `simulation/_wrench_control.py` uses the
physical mass frame and the six-axis allocator in
`compute/geometry/_grasp_wrench.py`. Require measured normal and shear
impulses. A self-relative group target is resolved once, before motion,
so a replan cannot compound the requested translation or rotation.
Check the physical transition after feedback and on ordinary waits and
post-policy holds. A rejected row brakes at its measured joints if its hold
becomes unsafe. Recovery can only resume rows that successfully planned
the original grasp. An empty initial plan may retry within the skill budget.
Track contact commands across replans. An empty carry replan must not
restart pickup. During cooperative transfer, permit shallow settling
only near the original pickup or placement. Release restores the free body.
The same scene forecasts dynamic twists and consistent kinematic movement
through `prediction_horizon_s`, including delayed starts. Each live tick
checks up to `lookahead_steps` upcoming commands before dispatch. The
parallel coordinator scopes reservations to one synchronous planning pass,
in branch order. Later branches may delay departure. Keep the merged-frame
validator and the Gym encoder's final physical transition check before
buffering. Neither sampled check certifies continuous clearance.

## Parallel and registered calls

Parallel execution requires disjoint resource claims and runtime targets,
control-grid alignment, conflict-free symbolic writes, an authoritative
`ParallelCommandSafetyValidator`, and an explicit fail-fast barrier. Resource
disjointness alone is not physical safety evidence. Nested parallel blocks are
rejected.

A semantic lane reports irreversible row losses during the control tick that
observes them. The barrier masks those rows before merging command frames and
cancels their peer lanes while surviving rows remain eligible. Rows explicitly
handed to an enabled workflow recovery stay pending at their call boundary.

A registered call payload is declarative and executable-free. The immutable
integration must provide exactly one matching lowerer factory and fingerprint
its call ID, revision, and target Atomic Skill descriptor. Use this extension
to expose shared Atomic Skills; do not place task-local motion generators in a
lowerer.
Mixed-policy expert control additionally requires a fingerprinted feedback
contract on the exact registered factory and a matching live lowerer. The
allowlisted observed Cartesian calls bind episode-owned geometry sources through
`integrations/simulation/observed_cartesian.py`; other registered calls remain
unqualified by default. The bridge still requires verified effect authority and
tracking declarations, and advances only after an actual host-step receipt.
Empty symbolic effects commit no held-object state. Program exhaustion and
feedback admission do not establish independently measured task success or
arbitrary-state recovery; unavailable plans must remain visible to collection.

Registered held effects use compiler-owned expectations, monitor grounding,
acquisition/release gates and retention guards. An attached retention-only
contract consumes an exact verified input hold for every eligible row, requires
a verified monitor, and guards the declared segments without a new acquisition
gate. Routed held-object transport uses this contract and its named Atomic goal
requests terminal retained-attachment verification.
A registered release may retain
its incoming verified hold through declared approach phases and require measured
detachment before retracting. Ordinary Place checks loss of the grasp constraint/contact before retreat, then checks both loss of grip and physical pose separation at the terminal boundary. Registered release gates retain their declared contract. Runtime validates every guard phase against each successful final plan,
after optional transforms and before dispatch, including retries. Failed plans
retain their original planning diagnostics. A lowerer may explicitly preserve
symbolic state only when it declares no effect contract. Declaring a held
effect or phase does not certify physical attachment or weaken the selected
assurance; verified acquisition still requires its measured monitor. A release
or transfer target contributes to pickup look-ahead and then ends that chain.

## MLLM boundary

`embodichain.agents.mllm.task_program` accepts untrusted JSON, reuses the
canonical decoder/validator/compiler, and requires a trusted host adapter. The
model cannot choose integrations, robot resources, live providers, or
executable lowerers. The current frontend permits the constrained node/call
subset enforced by its decoder; Task Program itself supports the complete
language.

`TaskProgramPlanLifecycleFactory` is the provider-free selection protocol for
an explicit grounded occurrence. Its composite permits at most one lifecycle
owner and rejects duplicate factory registration. Runtime hosts bind this port
explicitly; source-specific lowerers and services remain with their owning
integration layers. Semantic preflight checks planning recovery against the
actual target SkillDescriptor before grounding or physical acquisition.

## Independent calibrated arms

The [three-arm deployment](../../../examples/sim/task_program/calibrated_arms/README.md)
uses one resource endpoint per logical `arm_id` in the
[calibration profile](../randomization/randomization.md#calibrated-joint-sampling).
The simulation factory injects a packed physical planning view into the motion
generator. FK and IK route to the native robot and part, preserving selected
arena order. Do not use the encoder-space Gym robot as the planning robot.
Idle columns come from physical drive targets. The command sink converts the
assembled command once, including observed holds, and preserves sample IDs
through decoration and abort. Recheck the final command against live obstacles
after substituting any rejected-row holds. For preset evaluation, resolve
the logical endpoint to the native control part and its joint names.
A local reset revision invalidates bridges that
own that row even when replay restores the same sample ID.

Expert position control supports TOPPRA and trapezoidal planners. There is
no shared root pose or aggregate cuRobo model. A configured integration can
opt into `runtime_services.parallel_safety: calibrated_empty_arena` for fully
controlled fixed-base scalar URDFs at unit scale without ground or other physical bodies.
Pinocchio checks sampled self and inter-robot collisions in the selected
arenas for each merged parallel tick. The validator does not cover serial
transits or certify continuous clearance. Other parallel programs still need
an explicitly registered safety factory.

The [calibrated pick deployment](../../../examples/sim/task_program/calibrated_pick/README.md)
binds each grasp endpoint to its arm's logical `eef.id`. The simulation
factory validates the hand on its native robot and part. The alternative
`parallel_safety` mapping with `kind: calibrated_workcell` enables command
checks for serial actions, waiting holds and parallel ticks. The bridge
rechecks previously encoded holds against current obstacle poses. The
collision model expands direct mimic joints and reads homogeneous box,
sphere and capsule descriptors from rigid objects. Only explicit
`pad_contacts` pairs exempt declared pad links against named dynamic bodies.
This sampled check rejects a colliding command. The program owns the lift
waypoints and validation of the transported object.

## Explicit runtime observation scope

`TaskProgramEnvironmentAdapter.assemble_runtime()` and `create_bridge()` accept
an optional `runtime_scope_guard`. The standard factory forwards this host-owned
validator to `SimulationPlanningObservationProvider` and its shared scene cache.
`validate_runtime_scope()` checks both the factory lifetime and that explicit
scope without reading robot state, sensors or simulation samples. Hosts bind
actual session/episode/owner epochs; a factory-open check alone cannot establish
that an earlier bridge is still current.

One internal validator combines factory lifetime and the optional host scope.
Planning observations and the shared scene cache run that check before and after
cached or live reads. Closing the factory during acquisition rejects the result
even without a host callback; a replaced scope cannot publish a context or
snapshot. The default `None` performs no host callback and leaves legacy custom
factory calls unchanged; callers requesting a scope must use a factory
implementing the optional keyword. These checks do not acquire evidence,
create control services or select atomic skills.

## Evidence ownership across integrations

Task Engine selects declared evidence requirements and named policies from skill,
effect and TaskSpec contracts. It emits deployment declarations through the public
configured deployment loader; it does not construct sensors, infer pad links from
robot names, interpret impulses, or mutate runtime provider state. Robot/hand
calibration belongs to embodiment runtime services; task object mappings belong
to the integration and execution thresholds belong to the selected policy.

The integration resolves those declarations against exact native owners and
adapts semantic clauses to shared physical requests. Sensor acquisition/history
lives in `lab.sim.sensors`; physical grip interpretation lives in
`lab.sim.atomic_skills.grip_evidence`, including `DriverOpeningBinding.bind`
for calibrated hand-opening observations. Factories bind those declarations
before creating sensor resources; release predicates and experiment labels
remain outside raw acquisition. Contact arithmetic lives in
`compute.geometry.grip_contacts` and `compute.geometry.contact_support`.
`lab.sim.evidence` is the common frame/batch/request owner. Existing Atomic public
imports refer to the same types. No raw acquisition module imports Task Program
or Task Engine. Invocation and episode associations are maintained by the
execution host rather than fields on shared raw frames.

Changes after the contact-evidence extraction must import the sensor modules
rather than the removed integration-local contact_evidence/contact_timeline paths.
Factories may create or reuse matching sensor declarations; lifecycle, scope,
capacity, unavailable data and selective resets remain sensor contracts. Do not
turn missing acquisition into a measured negative or a successful effect.

For declared support conditions, incomplete acquisition resets only the affected
row's stable streak and keeps yielding holds until a qualified window or timeout.
`measurements.support_acquisition` retains the physical channel's validity,
errors and timestamp/row/revision identity separately from source support metadata.
The result records missing-observation counts and the last reasons. A row that
never reestablishes a successful window after missing evidence reports
`support_result_available=false`; consumers must not interpret that false result
as a measured task failure. Source-global errors still invalidate every witness.

`SimulationSegmentPolicyPort.observation_clock` exposes only the requesting
session's current observation binding; an unbound port returns None and a
superseded session rejects new reads. Same-clock binding is idempotent and the
generation belongs to the existing owner lifetime, not a global active-run
registry. Default execution, cancellation and cleanup retain their own protocols.
The environment adapter requests a fresh policy/validator session for every
bridge, including ordinary execution without nominal sources. Creating a later
bridge cannot replace the clock stored by an earlier session. Position-only
post-policy holds pass through the configured Gym action encoder, preserving the
captured positions and supplying zero velocity targets in position-velocity mode.

`SimulationSupportObservationCollector` binds before the first action to an
explicit environment and the bridge's actual policy session. Current capture
uses that session's clock ownership and the native rest-envelope COM tolerance;
recorded snapshots retain the policy's original override. Recorded reads combine
the original policy metadata with exact described raw pose fields from an
explicitly injected `ObservationManager`. The collector binds semantic fields
from its schema; optional numeric history validates buffer lifetime, actual
episode owner and temporal identities. The collector retains bridge/policy
checks. Without observation history, current capture remains available and
historical capture rejects. Raw history and T+1 timing belong to
[environment recording](../env-framework/env-framework.md#expert-trajectory-contract).
It never combines current contacts with old poses or accesses Env's private buffers.
`SimulationSupportObservationCollector` receives the host's actual
`ObservationManager` for historical reads. Full-footprint geometry is recomputed
through the existing policy session's `measure_support_geometry` using exact
recorded poses and original support metadata. It does not resample contacts or
read current poses. Invalid raw history remains unavailable before reprojection;
TaskSpec independently checks that recomputed geometry matches the bound proof.

`simulation.observations.SimulationStateObservationCollector` binds the exact
pre-execution bridge, sealed registration and initialized episode. Current pose
and joint queries validate the selected native owner before and after acquisition
and validate the observation clock.
Historical pose reads require an explicitly supplied ObservationManager and
reuse its semantic schema/raw store, including unavailable rows and original
boundary/revision/timestamp metadata. A missing original timestamp leaves only
its affected row unavailable; the read timestamp cannot substitute for it.
It does not evaluate TaskSpec conditions,
resample past state or alter execution targets.

`SimulationStateObservationCollector.capture_recorded_pour_geometry` reads one
owned snapshot from the explicitly supplied ObservationManager, then selects
exact inclusive source slots and receiver slots at the first maximum tilt.
Raw validity/errors, episode and written-boundary identity remain authoritative.
Geometry functions live in Compute and choose no Pour thresholds or release
verdicts. The collector does not read live poses or acquire new sensor samples.


## Policy stage progress

`integrations/progress.py::TaskProgramProgress` composes trusted condition nodes
and ordered `MilestoneRule` achievements in one `RuleSession`; it does not own
an executor or acquire observations. Configured policy mode still selects the
integration, embodiment skill profile and execution-policy metadata for static
semantic binding; `EmbodiedEnv` never creates their expert adapter. All declared
resources must be policy-owned and covered by actuated ActionManager joints.
Mimic followers are not separate action producers. Extensions cannot override
host-owned configuration or runtime state in this mode.

The first supported subset is explicit sequential segments and finite expanded
repeats, with instructions, contracts, named instantaneous condition validators
and condition-only prerequisites. Parallel/implicit segments, expert post-policies,
required symbolic/call-effect outcomes, temporal condition graphs and expert
segment-start baselines fail preflight. Use measured scene references or explicit
absolute thresholds for policy criteria; do not silently convert expert baselines.
The strict deployment inspector uses the same production validator.

After the canonical post-step acquisition, the host advances progress once before
RewardManager and TerminationManager consume cached results. Reset observations
and queries never advance progress. Original row IDs, expected episode IDs and
acquisition revisions qualify evidence; foreign/missing/stale rows cannot establish
achievements. Unstarted rows expect episode 0 and remain NOT_RUN until reset.
Current truth may revoke; ordered achievements remain sticky within that episode.
A later occurrence can achieve only on a transition after its predecessor.

`program_stage_reward` explicitly selects `satisfied`, `rising`, `metric` or
`first_achievement`. A first bonus requires `scope: occurrence|episode`; episode
scope pays once per authored stage name across repeats. Reads do not consume
triggers. RewardCfg weight and an explicit linear scale define shaping or a
negative penalty; metrics require one scalar per environment. Missing evidence
contributes zero. `program_stage_condition` explicitly selects `state: achieved`
or `current`; an omitted stage means every occurrence. Neither adapter invokes
expert validators or accepts expert demo metadata.

Policy success requires an explicit stage condition in `rl_task.success` and
retains deployment final/process requirements. Terminal reports keep RL execution,
physical progress, acceptance, Gym flags and persistence separate; no expert
bridge completion is required. Selected resets clear progress and bonus identity
only after terminal reports are sealed. The runnable example and limitations live
in `examples/learning/task_program_progress/README.md`.


Policy programs can additionally declare `rewards` defaults, expanded by Gym into
ordinary RewardManager terms. Measured skill objectives conjoin the existing
stage conditions and protect the final physical gate. Multi-call segments need
an explicit objective for every compiled `call_index`; progress expands these
into ordered occurrence-local criteria while retaining authored segment aliases.
Explicit milestone terms selected by stage name, occurrence or `call:N` suppress
the equivalent automatic bonus for that event.
Preflight and runtime share a selector index, including original parent IDs of
expanded multi-call segments. Authored names precede textual aliases; structural
`call_index` bindings and numeric progress occurrences remain unambiguous.
Progress graph construction rejects unmatched acceptance selectors, including
direct Python `skill_conditions` callers, before any condition can be discarded.
Measured call targets preserve call-start relative
references and effective Place orientation; the manager contract owns their
binding and topology restrictions.
The [manager-owned reward contract](../manager-functor/manager-functor.md#composed-skill-rewards)
owns configuration, observation, weighting, reset and invalid-evidence behavior.
