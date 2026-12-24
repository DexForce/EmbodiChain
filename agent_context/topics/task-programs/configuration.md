# Task Program language and semantic integration

Read this when the request needs these details. [Topic overview](task-programs.md).

## Language contract

`TaskProgramCfg` owns:

- one `program_id`;
- exact `TaskProgramIntegrationCfg` IDs;
- optional overall language ``instruction`` and named targets; and
- one bounded program tree.

Supported nodes are `SequenceCfg`, `RepeatCfg`, `SegmentCfg`, `InvokeCfg`, and
`ParallelCfg` with an owned `BarrierCfg`. Built-in call configs include
`PickCfg`, `PlaceCfg`, `HandOverCfg`, and `MoveHeldObjectCfg`;
`RegisteredSemanticCallCfg` is the allowlisted extension form. The loader's
`language/authoring.py` expands list/action shorthand into this same bounded AST
and keeps a separate source map for authored diagnostics. Canonical locations
and historical fingerprints remain stable. Demo Skill aliases require the
selected deployment catalog; raw asset paths never belong in a program call.

Task-owned targets accept `pose`, repeat-local `cyclic_pose`, and `scene_relative`.
Relative targets declare `parent` or `world_axes` and freeze at call grounding;
compilation only resolves identities. Typed retained transport uses the existing
Atomic goal and registered retention lifecycle, with verified assurance and a
standard effect monitor. The legacy registered transport remains a distinct
compatibility contract. `hold` post-policies require fresh attachment and pose
evidence throughout an acknowledged duration window, through the normal bridge.
The owning runtime observer supplies evidence; policy code never advances time.
See the [authoring guide](../../../docs/source/overview/task_program/authoring.md)
for syntax, units and target sampling rules.

For moving inputs, an explicit segment can declare `wait_before` with one
`wait_stable` policy. The Gym bridge steps the environment and filters timed-out
rows before checking prerequisites or planning calls. This hook leaves the
indices of `post` outcomes unchanged.

The program's root `instruction` owns its overall task language; each explicit
segment may declare a finer `instruction`. The compiler freezes both levels,
including repeated/parallel segments. The Gym bridge and common demo executor
bind them to the actual episode-selected program; omitted segment labels are
marked as overall-task fallbacks. See `resolve_demo_instruction` in `demo.py`
for task/direct-call/legacy precedence, shared with handwritten demonstrations. See
the [persistence contract](../data-pipeline/data-pipeline.md#persistence-contract)
for the independent task/subtask language mapping.

Choose segment boundaries around independently describable subgoals under their
required incoming task state. A segment may own one or several Semantic Calls;
sequential splitting retains task state and downstream planning look-ahead.
Keep release settling and final-state validators on the subgoal that establishes
those outcomes. Atomic trajectory phase names or arbitrary waypoint counts do
not establish semantic boundaries for an unannotated recorded demonstration.
Language instructions express intent; physical acceptance still depends on the
selected effect authority and validators, not on the presence of a label.

Measured segment validators can check lift from the segment's incoming pose,
position relative to another live rigid object or articulation link, and object
uprightness.
`object_near_relative_target` compares an object's measured position against a
fresh reference position plus a declared world-axis displacement; it does not
reuse the reference pose captured for planning.
They belong to the program's acceptance contract; a projected call completing
does not replace these measurements. The Gym tutorial at
`scripts/tutorials/gym/simple_task_program.py` shows Cartesian end-effector
motion with a tutorial-local registered call, the existing `MoveEndEffector`
Atomic Skill, and the common Gym environment and demonstration executor.

Unknown fields, duplicate keys, non-finite values, invalid exact types,
excessive depth/nodes/repeats, cyclic or executable registered payloads, and
unresolved references fail before live providers are touched.

Task Program poses follow the EmbodiChain quaternion contract. `PoseCfg` and
serialized targets require `quaternion_xyzw`; `SemanticPose` stores and reports
the same order. The configured hand-over service uses
`final_quaternion_xyzw`. Identity is `[0, 0, 0, 1]`; legacy `*_wxyz` keys are
unknown fields and are rejected rather than silently reinterpreted.

`TaskProgramCompiler` resolves canonical scene references, expands bounded
repeats and cyclic targets, assigns stable segment/call indices, preserves
parallel branches, and returns an immutable `CompiledTaskProgram`.

Catalog preflight and `SemanticCallCompiler.analyze` share held-object checks
across sequential segments. A known release requires reacquisition before
further held use. An unknown incoming hold remains a live verification
requirement. Each parallel branch and the stretch after its barrier start
independently. Opaque registered effects stop inference. Declared transport
routes can identify a retained object even when the call only names a target.

## Semantic integration

`task_program.semantics` contains:

- `calls.py`: Semantic Calls and the call catalog;
- `scene.py`: canonical references, registry, affordances, and collision roles;
- `profiles.py`: robot resources, endpoints, Atomic Skill bindings, policy
  presets, and `EffectAssurance`;
- `effects.py` / `evidence.py`: typed effects and measured evidence; and
- `integration.py`: provider-free manifests, static binding, and diagnostics.

`SimulationTaskProgramRegistration` is the standard composition root. Its
fingerprint covers scene/profile declarations, the Semantic Call catalog,
settling presets, grounders, endpoint transports, evidence and safety
factories, and registered-call lowerers. Adapter creation calls
`assert_unchanged()` and revalidates all live bindings.
`fingerprint_payload()` returns an independent, revalidated JSON declaration.
Reconstructing a registration with `dataclasses.replace` does not duplicate its
scene-derived standard grounders; duplicate custom grounders remain errors.

The configured articulation-link Slide lowerer can bind an explicit
`joint_target: {joint_name: ..., axis_sign: -1|1}`. Its call then requires
`handle` and an absolute joint `position`; direction and distance remain policy
options. The factory checks the handle's prismatic ancestor and finite limits;
multiple active ancestors require an explicit translation axis. Without this
binding the existing handle-only call keeps its factory and fingerprint. The
joint-target factory includes the authored target in its registration fingerprint.

Configured action options may add clearance waypoints before a native motion.
PickUp's `initial_lift_height` adds a world-Z offset to the starting TCP pose
before moving toward pre-grasp. PickUp's `prefer_least_joint_motion` and
HandOver's `receive_prefer_least_joint_motion` opt into joint-travel grasp ranking;
left off they are omitted from the integration identity. Slide's `push_approach_offset` adds a waypoint
at a world XYZ offset from pre-grasp for pushes. These offsets are in metres
and belong in the deployment integration.

A held-object route may set `cartesian_linear` for a straight tool stroke
with `ik_interp`. The planner derives samples from the current end effector
and the held object's target using the observed grasp transform.

Registered controls can bind Press to a link or rigid object and Twist to
a rigid object using local contact points and axes. Fabric regions bind
observed particle indices to the contact goals of PickUp and Place. Their
lowerers resolve landmarks from live material state. For a two-handed fold,
`simulation.fold_fabric` binds two distinct carry regions to CoordinatedPlacement.
Both arms plan from one observation. The shorter timed path stretches to the
longer path's duration so that the carries finish together.
The horizontal span of each carry sets
the height of its arc, and the target region sets its release clearance.
Both hands stay closed until release, which starts at the observed jaw gap.
A fabric `retract` region can supply `edge_clearance` in metres to slide the
open gripper out while lifting. The direction follows the pad faces toward
the selected edge, using live nodes relative to the material centroid to
choose the side. If the projected pad direction is ambiguous, the gripper
moves radially outward. Omitting the setting retains tool-axis withdrawal.
Use `simulation.park`
with a named home command when the deployment owns the rest posture.

`runtime_services.settle_presets` is the closed serialized route to this same
registration-owned table. Omission retains the existing dynamic presets; an
explicit table owns its complete named selection. Components may contribute
disjoint names, but duplicate ownership is rejected. Ordinary monitor fields
retain `DynamicSettleMonitorCfg`; explicit `measurement` selects
`SimulationSettleMonitorCfg`. A declared condition `kind` selects
`SimulationStabilityConditionCfg`, with normalized owned geometry and timing.
The explicit `joint_position_and_stability` kind selects
`SimulationJointStabilityConditionCfg` and requires a canonical articulation,
exact native joint, target and tolerance. These are policy parameters, not
static articulation geometry or names inferred by an engine. Its optional invalid
row policy and bounded raw retention belong to execution, and participate in the
registration fingerprint; ``to_condition_dict()`` keeps only normative values.
Support conditions include an explicit sensor UID/capacity declaration. The
scene binding supplies native pair UIDs, and the full definition is fingerprinted.

Configured environments use runnable `task.<embodiment>.yaml` deployments with
three typed selections: `environment.component`,
`task_program.{program,integration,execution_policy}`, and
`embodiment.component`. The reusable `env.yaml` owns only
embodiment-independent Gym values and physical simulation entities. All
ordinary deployment component paths resolve from `task.<embodiment>.yaml`.
Official `embodichain/extensions/tasks/configs/` references for program, integration and
execution policy use the imported SDK's packaged configs. The shared
[Gym component path contract](../env-framework/configuration.md#reusable-gym-deployment-components)
defines the owner-directory and CWD-shadow behavior.
`config_to_cfg()` checks that semantic binding targets exist in the physical
scene, validates the task's required scene/embodiment contracts, composes the
immutable integration catalog, injects its trusted profile/scene/preset
selection into the unbound program, and registers the common `EmbodiedEnv`.
The CLI may override only the program. Components have closed fields and
intentionally omit compatibility `version` values.

Physical scenes may come from an environment's `simulation.usd_scene`.
The [environment import owner](../env-framework/configuration.md#whole-scene-usd-environments)
preflights source paths/types and explicit UIDs; the existing integration still
owns logical entities, affordances and execution bindings. No GenSim workspace
or AssetRevision semantic projection is required.

External callers compose the same semantic deployment through
`integrations.load_configured_task_program_deployment`, implemented in
`integrations/composition.py`. It consumes the resolved embodiment skill profile
and the deployment's Task Program selectors, returning a fresh
`ConfiguredTaskProgramDeployment` with trusted selection, registration and a
lazy `TaskProgramAdapterFactory`. It does not register a Gym ID or create a live
simulator or adapter. Physical component checks and ordinary program loading
remain host responsibilities; configured nominal sources retain their static
program preflight. Private loader aliases remain available for existing internal
callers, with the same result types and composition rules.

The optional `runtime_services.demo_skills` named table is expanded during
composition into existing registered lowerers and occurrence-bound nominal sources.
Asset hashes, roles and held-state contracts are checked before live assembly;
each repeat occurrence is sealed to its actual compiled index and fingerprint.
Explicit old source bindings retain stale-identity rejection, and duplicate
source ownership is an error. Configured Demo Skills require one physical row
and sequential programs. Catalog planning contracts expose selected lowerer
arguments and Demo Skill roles without constructing a simulator.

Ownership is explicit rather than a generic deep merge:

- `program.yaml` owns task flow, targets, post-policies, and validators; it
  contains neither robot IDs nor an `integration` selection;
- optional `evaluation.component` owns named measured segment rules; the
  program uses `kind: condition` with a `ref` to select one;
- task-local `integration.yaml` owns required contracts, its nested semantic
  `scene_binding`, semantic defaults, action options, effect monitors, and
  task-specific runtime services;
- task-local `env.yaml` owns only physical simulation entities and ordinary
  Gym environment values, so it can also be reused by handwritten trajectories;
- `configs/components/embodiments/*.yaml` owns simulation robot construction,
  the sensor suite, and an optional `skill_profile` containing logical
  resources/endpoints, command presets, and embodiment-specific services;
- `configs/components/execution_policies/*.yaml` owns planner
  selection/configuration, motion, tracking, recovery, runner, and
  effect-assurance policy. Planner collision objects are attached from the
  selected live scene and are not serialized in the policy.

`task_program.program` accepts a path, an inline declaration, or a closed
`{component, overrides}` selector. Deployment overrides can tune the pose
values of existing named targets and the numeric thresholds of existing
validators. Validator overrides select a unique authored segment name and
validator kind within that segment. The deployment normalizes the declaration
once and retains authored diagnostic paths for strict decoding and catalog
preflight when the program is loaded.

`task_program.integration` also accepts a closed `{component, overrides}`
selector. It loads the referenced integration relative to the deployment and
applies an owned, allowlisted patch before ordinary contract/catalog validation.
Overrides may select `integration_id`, `requires.embodiment_contract`, and
existing `profile.skill_options` entries' grasp/placement tuning fields.
For sampled PickUp, `approach_alignment_max_angle` sets the allowed TCP
deviation in radians at planning time. The Franka cube deployment uses 5°
while the shared UR5 integration retains 20°. This filter can reuse the same
physical labels. Each affordance branch carries its selected label's hand target.
`skill_options` is the canonical authoring key; the legacy `action_options`
alias remains readable, and specifying both is rejected.
Existing `profile.defaults` call/slot bindings may select another explicitly
named resource; new call defaults and slots are rejected and the selected
resource must still pass ordinary capability checks.
Scene bindings, scene contracts, services and skill kinds cannot be overridden.
New resource defaults and slots cannot be introduced. Arrays replace whole
values; this is not generic deep merging. Component-owned asset paths remain relative to the integration file.
The `blocks_ranking_rgb` and `stack_blocks_two` deployments demonstrate sharing
a semantic scene while retaining explicitly calibrated robot-specific grasp parameters. Selecting a
contract still requires the embodiment and execution policy to satisfy it.

Integration transform fields also accept `{position, quaternion_xyzw}` or
`{position, rotation_matrix}` in addition to their legacy flat matrices.
`configured.py._pose_matrix` normalizes finite nonzero XYZW quaternions and
retains explicit matrix coefficients without orthogonalization. Compact forms
require exactly one orientation; coordinate-frame ownership is unchanged.
Geometry/TCP declarations retain their existing four-row matrix form as well.

Scene-root `simulation_uid` is optional when it equals `entity_id`. Normal
loading, asset materialization and pouring adaptation share
`configured.py._resolve_simulation_uid`; explicit different UIDs remain mappings,
and explicit invalid values are rejected rather than defaulted. Asset changes
retain logical entity IDs.

The read-only deployment inspector's `--explain` output identifies the concrete
physical backend and traces composed integration/policy fields to component,
inline, or deployment-override locations. `--json` includes
`resolved_configuration` and typed preset defaults. Its service view uses the
production-composed declarations, including expanded named DemoSkills; normalized
recovery fields retain their original authored key in source locations.
Built-in composite monitor
defaults are resolved through `CompositeEffectMonitorCfg`; other providers'
defaults are not inferred. Inspection neither constructs simulation nor provides
physical-effect evidence. See the task package usage for the authoring forms.

Contact-sensitive tasks may explicitly select pickup `cartesian_lift` or
placement `cartesian_approach` in skill options. They require `ik_interp` and
reuse Cartesian sampling and joint-limit retiming; ordinary calls retain their
existing path and inactive-option fingerprints. Existing placement
`cartesian_waypoint_count` remains a keyframe count. HandOver's optional
`grasp_retract_distance` backs sampled TCPs away along their approach axis;
its zero default preserves the published registration identity. None of these
options changes effect or task-acceptance thresholds.

`task_program.execution_policy` accepts a string path or a closed
`{component, overrides}` selector. `_resolve_execution_policy()` in
`integrations/_configured_composition.py` applies allowlisted motion,
timing, recovery and tracking overrides to an owned copy. The normal policy decoders
validate the result. A deployment may tune retry and replan counts, joint
position tolerances and consecutive violations. The component owns the
contract, planner selection, tracking kind and effect assurance. Paths in either form resolve from the runnable
deployment. Reuse the base policy and declare tuning in the selector instead of
copying a policy for each robot or sampling rate; the supported fields and
example are in the [task package usage](../../../extensions/src/embodichain/extensions/tasks/README.md).

Configured `motion` policies accept optional finite, strictly positive
`velocity_limit` and `acceleration_limit` values. Configured Pour action options
accept a finite, non-negative `dwell_duration`; unknown timing keys still fail
the closed-field decoder. Omitting `velocity_limit` preserves the Robot's
ordered per-joint speed caps; an explicit scalar request is intersected with
those caps rather than replacing them.

Configured motion accepts `interpolate_position_step` for native Cartesian
sampling. `MoveEndEffectorOptions.preserve_cartesian_samples` retains authored
Cartesian samples; `MoveJointsOptions.preserve_samples` consumes explicitly
sampled joint commands at the host cadence using `ik_interp`. The joint speed
check includes the step from the observed posture to the first command and every
subsequent step. Each row must satisfy the effective per-joint limits.
Registration fingerprints include shared skill goal types and declared motion
policies, even when a deployment uses their defaults.

Use `overrides.timing.by_call` to tune a semantic call by its catalog ID.
`overrides.timing.by_resource` applies after the call patch for the bound
`primary` resource. Calls with no primary slot use only the call patch.
Each patch may set `sample_count`, `velocity_limit`, `acceleration_limit`,
`interpolate_position_step` and `interpolation_mode` (`adaptive` or
`trapezoidal`). The effective policy travels with the bound invocation.
For example, `by_call: {pick: {velocity_limit: 1.2}}` limits pickup speed
while preserving the deployment's defaults for other skills.

Configured motion also accepts explicit `interpolation_mode` and `ik_seed_mode`.
`fixed_grid` requires `acceleration_limit: null` and no scalar speed override;
omission retains the existing adaptive policy and acceleration default.
`sequential` selects preceding-valid-posture IK seeds. These non-default modes
require `strategy: ik_interp`; see the [motion boundary](../motion-planning/motion-planning.md).

The configured `pour` lowerer's optional `target` binds a receiving object,
source/receiver mouth frames and usable opening radii. It lowers to a
`PourTarget` with a late-bound receiving pose; the Atomic Skill computes the
preparation and pouring path from the held transform. Keep these geometry
declarations in the integration and timing in the execution policy, rather
than placing a precomputed bottle world pose in the program. Omitting `target`
retains the original internal-axis pouring behavior.

`scene_binding.cables` declares material-state native identities without rigid
object semantics or root-pose providers. The allowlisted
`runtime_services.cable_material` binds those identities to measured material
coordinates and closed target declarations. Declared contact operations lower
to `PickUp(ContactPickUpGoal)` and `Place(ContactPlaceGoal)`; bounded observed
continuations keep feedback phases inside the same invocation. The program
owns operation ordering. Compatibility move/joint/check adapters retain their
explicit configured call contracts. Registered grounding receives eligible rows
through `PlanningContext.planning_mask`, before shared duration reductions.
The bridge captures contact references only after an
acknowledged close frame and checks material slip after every consumed action.
Measured cable conditions reject individual eligible rows. Healthy rows continue
to the next stage.
References are fresh per bridge, guarded by its episode scope, and mapped from
selected robot rows to native cable arenas. Generic pickup may omit routing
geometry. Its material targets can locate a point by arc-length inset from the
free end and offset Z from that point's observed height. Routing geometry adds
slot-specific observations to the `cables/<uid>/<measurement>` channels.
Keep routing acceptance in the deployment's named evaluation rules.

`FrankaRopeWrap-v1` and `FrankaRj45Cycle-v1` are configuration-only
deployments. `simulation.joint_trajectory_phase` selects an interval of a
runtime-planned fixed-grid trajectory. Its `motion` declaration identifies
the arm, gripper, and TCP. It supplies named poses, keyframe control steps and
gripper positions, and TCP position and rotation tolerances. The planner
resolves scene-relative poses through the assembled registry, samples
Cartesian transitions and declared axis-relative arcs, and solves ordered IK
before dispatch. Joint-space return-to-home segments use the embodiment's
configured home. TCP errors are checked against the emitted samples, while
joint position and velocity limits also cover feedback and handoff commands.

An arc declares its observed axis, radius, signed sweep, endpoint heights,
and arena-frame tool offset and orientation. Arc keyframes reference that
arc's unshifted endpoints. Wrap pickup uses `simulation.cable_pickup`; the
phase approaching the post blends from the last acknowledged pickup target
at the configured handoff. Connector feedback resolves declared reference
targets from the same runtime scene poses, then retains the observed grasp
and object offset in the active trajectory source. The engine owns the
planned samples and the live feedback source for the episode.

The reset event owns fixed-step pre-roll. Optional `evaluation.measurements`
binds a physical probe to declared scene entities and selects named reductions
over inclusive control-frame windows. Winding probes measure the cable and
bilateral grasp, and connector probes measure relative poses, attachment and
contact. Contact loss covers the whole control interval. Press observations
keep insertion depth and latch angle from the same finger-contact sample.
Terminal scalar observations feed the ordinary evaluation graph and recorder.
The observation channel identity includes the physical probe and reduction
declaration. Rule thresholds remain in the graph. The RJ45 replay tools use
the same reductions and rules on freshly simulated state. Isaac Lab groups
its physics substeps by `samples_per_control`, which also determines the
reported diagnostic rate.

The configured lowerer allowlist also exposes profile-owned Park, AxisAlign,
relative Place and coordinated transport. Their declarations in
`integrations/_configured_services.py` select exact Atomic Skill descriptors;
the closed decoder in `configured.py` owns accepted options and route fields.

The configured `kinematic_joint_replay` lowerer selects a physical replay source
by ID and maps named phases to contiguous intervals. It obtains the environment's
already verified and ordered command snapshot and emits `TimedTrajectory` /
`JointPositionGoal` for `MoveJoints`; it owns no file reader or playback cursor.
The optional `create_for_environment` factory hook receives the live host through
standard registration assembly, including selected-row factories, without
changing existing factories' `create` contract. The host is weakly referenced.

The physical `simulation.replay` declaration owns the digest and cadence.
Newton interpolates registered source positions inside each physics step while
cloth physics continues. Canonical world-space centroid fields carry the verified
mesh SHA and sorted particle selection. Ordinary `evaluation.component` supplies
`near_target` rules; source identity, topology and finite coordinates qualify
evidence. Reaching the final replay frame qualifies completion. Shared final
measurement, sealing and offline replay own physical outcomes.
Relative Place resolves a live reference plus world-axis displacement and
requires the verified held-object transform. Coordinated transport must select
the real primitive's release mode. Do not install frontend skill replacements.
`move_held_object` additionally accepts an explicit `routes` declaration instead
of its legacy single-target fields. Each route binds a canonical object, target
ID and an inert absolute or scene-relative pose, optionally preceded by
`waypoints`. `preserve_current_object_orientation` retains the carried object's
observed rotation while positions follow their declared frames. These
declarations live in `simulation/targets.py` and `simulation/transport.py`;
lowering resolves a fresh planning snapshot when waypoints or observed rotation
are requested, places every resolved pose on the planning device, then
constructs typed goals, retained-attachment effects and lookahead targets. It does not select motion policy or replace the shared
Atomic Skill. The original single-target decoder/factory and effect behavior
remain unchanged. Mixed forms
and duplicate target IDs are rejected. The optional
`RegisteredSemanticLowererSceneValidator` contract lets an immutable factory
preflight its references against `SceneManifest` before runtime assembly; routed
transport uses it for canonical object/reference checks.
The routed-3 factory uses named transport goals and verified retention-only
phases: grounding checks the exact object and every eligible input-hold row,
then guards `transport` and requests terminal attachment verification. Projected
presets reject this contract before motion planning or dispatch. The legacy
single-target factory keeps its existing effectless behavior and identity.

The configured `move_end_effector` lowerer exposes the existing Cartesian
Atomic Skill through closed named routes of arena-frame SE(3) waypoints. Its
call accepts only a configured `target` selector. Use it for empty-hand transit
or deliberate contact motion; held-object transit requires the transport
contract above. The lowerer declares `requires_unoccupied_slots = ("primary",)`,
so grounding rejects the call with `unoccupied_resource_required` when the bound
manipulator holds a verified object in any eligible environment.

The configured `material_slice` route grounds the same Cartesian call. It
selects a semantic cuboid support and a native cuttable volume. The live support
pose and material particle bounds locate each slice fraction. The blade link
and cutting edge come from the volume's cohesion binding. Blade poses become
TCP samples through the mounted tool transform. The cut deployment preserves
these samples on the control grid with sequential IK and checks the robot's
joint speed limits. Later slices align the original material footprint to the
remaining connected piece. Task Programs qualify each completed slice with
material measurements from the same cohesion graph.

Container affordances may declare a local-z release clearance while retaining
their original semantic target for final acceptance.

`motion.plan_opts.kind: trapezoidal` selects typed backend options for
`stop_at_waypoints`, `blend_tolerance`, and `collinearity_tolerance`. It requires
`strategy: motion_gen` and selects the Trapezoidal planner contract; incompatible
planner requirements fail during decoding. Policy scalar velocity/acceleration
limits are carried into these explicit options, while omitted limits retain
Robot speed caps and the planner's acceleration default. Sampling count remains
owned by `motion.sample_count`.

Embodiment `grippers` explicitly selects model-owned physical defaults. Grasp
endpoints opt into a binding with `gripper`; composition fills omitted command
presets and generator physical descriptions before strict Task Program decoding.
A standalone configured generator accepts an explicit `gripper` description or
catalog-class selection; the former `model` string/mapping route is removed.
Concrete hand Cfgs own flat physical fields and the explicit `grasp_generators`
allowlist. Composition selects a unique supported default kind, or checks an
explicit policy kind against that allowlist. An empty list grants no service;
endpoints still require an explicit binding and grasp capability. GraspKit
receives projected scalar limits and numerical geometry. Search
and collision policy retain toolkit defaults and the task allowlist. Duplicate
explicit service ownership is rejected. See the [robot binding owner](../robot-system/robot-system.md)
for assembly, source identity and TCP validation.
Set `runtime_services.grasp_pose_generator_overrides.<part>.validation_approach_directions`
when physical labels must cover specific task approaches. The label trials and
cache key use the same normalized world-frame directions of tool travel.
For suspended handles, `validation_support_up_axis` in the same override
guides placement of the isolated mesh using an object-local axis. See
[handle validation](../atomic-actions/affordance-sampling.md).
Runtime selection still checks the live object pose and arm IK.
The same per-part overrides accept `closing_mode` and `preload_ratio` for
[physical label generation](../motion-planning/motion-planning.md). Changing
the closing policy requires matching labels. An explicit grasp command
override selects fixed validation for that endpoint.
In a `run-task` deployment, `task_program.tcp_symmetry` selects the planning
policy for every grasp endpoint. An explicit deployment value overrides each
generator's policy. The default is `z_roll_180`; `none` selects original-side
labels only. Both modes read the same independently validated pairs. Asset
materialization preserves this deployment setting when rebasing the component
references, and changing it changes the generated deployment ID.
`validation_physics_config` can select the label trial's solver substeps and
Newton solver settings. These settings enter the same cache key.
Capability compatibility does not establish task-geometry compatibility. The
qualified Pika and dual-Robotiq deployments under `repeated_pick_place` and
`hand_over` select their own workspace, grasp strategy and execution policy;
reuse their complete deployment instead of transplanting an embodiment into
another robot's fixed-grasp integration. Their segment validators and physical
replay checks are independent of command-generation success.

`runtime_services.hand_geometries` declares explicit hand calibration by grasp
endpoint target ID. Its `sampled_parallel_jaw` entries reference an existing
endpoint command preset and declare motion/hand parts, the hand root, ordered
pad links and sampling bounds. `_configured_hand_geometry.py` strictly decodes
these values and creates owned `RobotHandGeometryCfg` data without reading a
robot or capturing geometry. An embodiment and task cannot both own the same
target, and this calibration has no partial override map. Omission preserves
the original integration fingerprint. Live assembly passes the data through
the existing Atomic planning services; current invocation commands remain
authoritative when a skill samples closing motion. See the
[Lab capture contract](../robot-system/robot-system.md#sampled-hand-geometry)
for supported topology, geometry and cache lifetime.

The reference embodiment `skill_profile.contract_id` and `profile_id` values
are unversioned. Versioned Gym, task-integration, or scene-registry IDs are
separate identity domains and do not imply a skill-profile version.
For `joint_position_constraint` evidence, `object_ids` is an optional explicit
narrowing. When omitted, runtime assembly scopes the embodiment service to the
selected scene's graspable rigid objects, so reusable embodiments do not name
task-local objects.

Deployments can apply bounded embodiment overrides for robot installation,
mounted tools, and physical calibration. The separate UID-keyed
`camera_overrides` selects declared ordinary cameras. Both selectors follow the
[physical composition contract](../env-framework/configuration.md#reusable-gym-deployment-components).
Task grasp-generator overrides
are similarly allowlisted. This gives one embodiment to many tasks and one
task to many compatible embodiments without copying either declaration or
admitting arbitrary merge semantics. `repeated_pick_place` and `open_drawer`
each provide UR5 and Franka deployments as reference compositions.

Physical environment, embodiment, and standalone scene expansion is owned by
`gym/utils/_component_composition.py` and also runs for ordinary handwritten
Gym tasks. Task Program integration and nested scene-binding composition is
owned by `task_program/integrations/_configured_composition.py`. An embodiment
component may omit `skill_profile`, while a scene component never owns Task
Program metadata.

Configured articulation-link Slide services sample initial articulation
geometry only when `translation_axis` is omitted. Supplying the compatibility
axis preserves the mesh-only legacy path and bypasses initial point-cloud
sampling. This keeps the explicit axis usable when non-unit `body_scale` is
rejected by the point-cloud adapter; it does not make automatic sampling
scale-aware.

Selecting a physical component does not by itself parameterize hard-coded
Python control-part names or trajectory dimensions. A configured Task Program
must select an embodiment `skill_profile`; its integration must declare a
`scene_binding` satisfying the scene and execution-policy contracts. The
removed embodiment-level and scene-level `task_program` metadata keys are not
accepted.

Within `integration.yaml.scene_binding`, every affordance is nested in an
`affordances` list under its owning `rigid_objects`,
`rigidized_articulations`, `articulations`, or `links` entry. The child keeps a
globally unique `entity_id` and a closed `kind` discriminator
(`antipodal_grasp`, `support_surface`, or `container`); the YAML does not repeat
ownership with `object_id` or `parent_id`. `rigidized_articulations` owns a
required `locked_qpos` mapping and binds a physical `simulation.articulation`
UID as a `SceneObjectRef`. Its `antipodal_grasp` child owns a required
`grasp_link`; ordinary rigid-object antipodal fields (`mesh_env_id` and
`internal_axis`) remain unchanged and are not accepted on that link-backed
child. Configured rigidized articulations accept only `collision_role: none`:
their link-local grasp mesh does not provide planner collision geometry.
Joint-position and cross-arena transform tolerances may only tighten the safe
maxima of `1e-3` and `1e-5`; native joint-limit coincidence is proven with a
fixed internal epsilon rather than an author-controlled tolerance. The
configured decoder derives those relations and normalizes the authoring
hierarchy into the flat `SimulationSceneBinding` / `SceneRegistry` index.
Scene-level affordance collections are not accepted.

A configured `antipodal_grasp` can select a calibrated end-effector pose.
`pick_object_to_eef` controls pickup and axis alignment, and
`receive_object_to_eef` controls the receiving arm of a handover. Both
transforms are relative to the rigid object's frame, or to the articulation
root for a rigidized articulation. Use a 16-value row-major rigid transform,
or a position in metres with an XYZW quaternion or rotation matrix.
An optional `pick_open_fraction` in (0, 1] scales the pre-grasp opening from
the grasp command toward the open command. It requires `pick_object_to_eef`
and affects only the selected pickup. The full release command and the
physical evidence thresholds stay unchanged. The existing trajectory planner and live
physical acquire, hold, and release verification still apply. Asset materialization
rejects inherited grasp calibration for a replaced object's affordance. With
bound arms and a calibrated receiving grasp, a free-object handover prepares
sampled grasp labels only for the pickup arm. Nearest-arm selection can still
sample a pickup grasp for either arm.

For a position-controlled gripper that needs preload against the grasped object,
set `maintain_source_grasp_command: true` in the `hand_over` skill options
to retain the configured grasp command until the receiver acquires the object.
If a hold already records a width-qualified command, that command takes
precedence. The option controls only rows without a recorded command, which
otherwise use the observed gripper position.
For a joint move scoped to an arm, set
`preserve_uncontrolled_joint_commands: true` in its `move_joints` options
to keep the preceding position command of joints outside the motion resource.
This keeps a gripper loaded while the arm moves. The arm still plans from its
measured joints. If the observation has no preceding command, the uncontrolled
joints hold their measured positions.

Placement affordances default to composing `object_target_pose` in their parent's
frame. Select `object_target_frame: world_axes` when a target should follow the
parent's measured position while its offset and orientation stay in world axes.
This distinction matters for left/right sorting after reference-object rotation.
World-axis targets fingerprint both their frame and declared pose; static
manifests and live registries retain the same identity.

For a container or support surface with a specific approach height, use the optional
`approach_clearance` in metres. It overrides `PlaceOptions.approach_lift_height`
only for that destination. The release pose and the profile's retreat settings
stay unchanged. Omit it to use the shared profile. For axial insertion over a
peg, pair the clearance with `approach_object_axis` (a signed local axis such
as `y` or `-y`). The compiler converts this outward normal through the measured
grip. Place resolves it in the live target frame and respects the height cap.

`object_relative_position` validators default to `reference_frame: world_axes`,
so reference rotation does not rotate their offset or per-axis tolerances.
Select `reference_frame: parent` to measure both in the live reference frame,
matching a target whose relative pose composes the complete parent transform.
The reference may be an articulation link; the observer reads its current
native link pose so acceptance follows a moving drawer floor after closure.
Static validation sends this reference with role `object`; a validation context
that declares `supports_link_references = True`, such as the integration
catalog, receives `object_or_link` instead.


## Named evaluation rules

Use `corner_containment_in_object` to check object-local points against a
region in another rigid object's measured frame. Asymmetric points can check
which face leads when placing an object at an oriented target.

For material-point deployments, `simulation.mpm_metrics` declares named
observations per material volume. Bind scalar rules to
`material_points/<uid>/<metric>` for a mass fraction in a region, slab
thickness, footprint overlap, material mass, cohesive fragment count or
passive joint travel. Rigid frame references in a region are physical UIDs.

### Segment acceptance contracts

Use an explicit segment when an outcome can be described and verified at a
meaningful boundary given its incoming state. For example, grasp and lift a
bottle as one subgoal. Keep a tightly coupled transport and tilt in one
segment when the intended outcome is a combined maneuver with no useful
intermediate acceptance boundary. A segment may contain one call or a
sequence of calls. It can depend on state produced by earlier segments.

An optional `contract` names incoming `prerequisites` and required or
diagnostic `outcomes`. The segment's `instruction` remains the language
label. For example, the transport segment can require
`{kind: held, ref: bottle}` before dispatch and name
`{kind: validator, ref: 0}` in its outcomes. The validator can refer to a
shared named condition. An incoming `condition` selects an instantaneous
exported rule and acquires its raw fields at the segment boundary. Use a
named temporal validator for observations acquired during the segment.

`held` and `released` read symbolic TaskState. Report their authority as
symbolic even when a task also records a measured lift or pose.
`call_effect` references a local sequential call index and declares
`assurance: projected|verified`. Verified references require a verifying
preset and effect monitor. `validator` and `post_policy` reuse existing
zero-based segment indices and cached results. An `unsupported` capability
reports unavailable evidence, and blocks acceptance when it is required.

Use `embodichain task-program inspect --strict-contracts` to require each segment to
have an instruction and contract. Contracts work with canonical and shorthand
segments; strict diagnostics retain the authored configuration paths. Combine
with `--explain` to inspect the normalized declaration and effective bindings.
This checks declaration structure,
bindings and supported authorities. The runtime checks measured truth at
the incoming or outgoing boundary. Segment reports and dataset fragments
retain the instruction, separate evidence statuses and the acceptance mask.
Programs that omit contracts keep the existing execution path.

### Shared rule components

Select the library in the runnable deployment.

```yaml
evaluation:
  component: task_program/evaluation.yaml
```

The selected component exports named roots of one rule graph.

```yaml
graph:
  roots: [near_support, hold_near_support]
  rules:
    near_support:
      kind: near_target
      bindings:
        position: rigid_objects/payload/pose
        target: rigid_objects/support_surface/pose
      params: {tolerance: 0.12}
    hold_near_support:
      kind: hold_for
      ref: near_support
      end: 3
      steps: 2

final_acceptance: [near_support]
```

Pose bindings supply XYZ translation in metres. Optional `axes` and
`inclusive` select coordinates and the threshold boundary. Typed bindings
resolve through the integration's scene and embodiment before execution.
Rigid-body velocities use `lin_vel` and `ang_vel`. Joint predicates select
`articulations/<entity>/qpos/<joint>`. Link-distance predicates use
`links/<entity>/position`. Corner containment uses
`rigid_objects/<entity>/frame` and `links/<entity>/frame` with declared
object-local corners and link-frame bounds. Command matching uses `qpos`
and `command` on the same `robot/<resource>/<endpoint>` binding.
The robot resolves the native joint order. The command channel records the
current controller target. `command_preset_match` instead takes one measured
`qpos` input and resolves `params.preset` through that endpoint's embodiment
command preset. Live assembly binds the Robot-resolved native joint names and
order into the compiled rule identity. Recorded and live descriptors must match
that order; an unresolved preset or foreign layout is unavailable. Standalone
compiled preset rules can declare `joint_names` alongside `positions`.
An embodiment can declare `skill_profile.evaluation_links`
as logical aliases to native robot links. Use `robot_links/<alias>/position`
for measured link distance. Trusted Python hosts can pass an
`evaluation_registry` when loading the deployment. YAML contains only
registered kind IDs and inert parameters.

`near_frame_target` compares a measured XYZ position with a target offset in
an observed object's frame. In a configured deployment its
`params.transport_target` can select the target ID of an existing
`move_held_object` lowerer. The rule then uses that lowerer's local offset
and checks that its reference binding names the same object.

The `lift` predicate can bind its `baseline` to
`rigid_objects/<entity>/segment_start_frame`. Segment execution captures that
pose before issuing the first action. Recorded evaluation reads the preceding
capture stored as a distinct raw channel on the first consumed control slot.
A missing segment-start capture yields unavailable evidence.

Boolean rules name child rules in `refs`. Temporal rules select one `ref`
and inclusive slot offsets `start` and `end`. `hold_for` requires
consecutive `steps`. Milestones name simultaneous `refs` and optional
predecessors in `after`.

```yaml
validators:
  - kind: condition
    ref: hold_near_support
```

Each segment occurrence starts at its first consumed control step. The window
includes post-policy steps within its bound. Missing or invalid observations
interrupt a hold. Rules that reference the same compiled temporal node with
the same evidence qualification share its history within the occurrence.
Validation traces retain each selected rule's identity, measurements,
thresholds, witness steps and acquisition revisions.

`final_acceptance` and `process_constraints` select instantaneous roots.
Program overrides keep these deployment-owned selections. The bridge checks
process constraints after consumed steps and routes rejected rows through its
existing safe hold. The rules and bindings participate in registration
identity. Roots sharing a normalized predicate and binding reuse its raw
measurement within each qualified frame and row cohort. A fresh capture or
separate evaluation scope measures its own inputs.

An ordered placement objective component can set `condition` to an exported
root over its object's position and velocities. The objective advances the rule
with each measured sample and keeps its result independent of termination and
persistence. The snapshot reports the configured rule's status and witness
separately from the raw measurement-validity flag. With trajectory recording
disabled, segment and process checks acquire only their active fields.
Final-only fields are sampled at final queries and sealing.

A binding of the form `fluids/<fluid UID>/<receiver UID>/received_volume`
uses the unique configured `get_fluid_volume_in_region` observation for
that pair. Use a separate observation for each bowl or bottle whose volume
contributes to acceptance. The observation supplies the region geometry and
radial profile used by the named rule. Set `radial_center_xy` to the local
axis of an off-centre bottle. Profile heights and both bounding corners
remain relative to the rigid body origin.

## Asset role requirements

An integration may declare optional `asset_requirements`; decoding validates its
closed role/relation contract without contacting providers. Offline asset
materialization owns selection and emits a new bound deployment before ordinary
compilation. See [asset generalization](../asset-generalization/asset-generalization.md)
for supported adaptations, provenance and integrity boundaries.

Embodiment grasp services may explicitly select search and ranking policy;
the fields and scoring semantics are owned by the
[GraspKit guide](../../../embodichain/toolkits/graspkit/README.md#ranking-preferences).
Omitted fields retain toolkit defaults and the prior integration fingerprint.
Declared ranking weights participate in service identity and do not change
opening eligibility or contact/effect evidence requirements.
