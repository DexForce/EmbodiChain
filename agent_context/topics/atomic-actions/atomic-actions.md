# Atomic Skills (`atomic_skills`)

## Scope

`embodichain.lab.sim.atomic_skills` owns typed goals, bindings, planning,
transport-neutral commands, execution, recovery, tracking and effect requests.
An Atomic Skill is an invocation/registration unit and may contain many phases.
Direct callers construct `SkillInvocation`; Task Program grounds and lowers
Semantic Calls to the same engine. Semantic declarations are not an execution
facade or a second registry.

## Ownership graph

```text
Direct invocation / grounded Semantic Call
  → AtomicSkillEngine: resolve, plan, compile or start
  → ExecutionSession: revisions, row-local state and recovery
  → ExecutionRunner: observe, schedule, dispatch, verify and stop
  → endpoint router, transports and clock
```

Planning never steps physics or treats command completion as physical evidence.
Hosts acquire versioned measurements; verification is the boundary that commits
or invalidates observed effects. Preserve required stop/hold boundaries on the
executed control grid instead of relying only on native planner timing.

`PickUp` projects a held-object relation for a rigid `GraspGoal`. Positive
`PickUpOptions.preload_steps` requires a fixed or explicit TCP paired with
`open`, `contact` and `grasp` joint commands. Keep each pose unchanged and
retain the final drive target for Place.

`ContactGraspGoal` requires a free task-state resource, shares the
approach/close/lift command assembly and declares
`EffectVerificationRequirement(kind="contact_grasp")`
without a rigid held-object update. Hosts supply physical evidence such as
material-point lift and tool-frame retention before accepting that boundary.
The routing host samples its material reference at the end of the `close`
phase, including `grasp_settle_steps`, before lifting. Native contact IK paths
use `MotionPolicy.interpolate_position_step` for lift sampling on the control
grid; joint limits can lengthen them. Numerical material-coordinate geometry
belongs to `compute/geometry/cable.py`.

`ContactPickUpGoal` and `ContactPlaceGoal` opt into a bounded observed path in
the same `PickUp`/`Place` invocation. `SkillPlan.continuation` carries an owned
cursor; `ExecutionSession` installs the next plan only after the host acknowledges
commands and physical checkpoints. The engine owns motion generation; the
episode-owned `ContactPhaseSource` resolves geometry and observations only.
Offline projection, external trajectory transforms, replay recovery and
invocation revisions are rejected for this path. Its phases share one timeout
and failure scope; `SkillPlan.segments` remain descriptive command ranges.

`ObservedJointTrajectory` opts into bounded joint-command chunks within one
`MoveJoints` invocation. The engine's planning services own the
registered trajectory source. It resolves each chunk after the preceding command is
acknowledged and supplies the original host cadence and velocity targets.

The opt-in `ObservedCartesianControl` uses that continuation boundary for
current-state full-joint feedback. Its source supplies geometry and availability;
Atomic planning owns control generation. See [execution](execution.md) for source
lifetime and control-cadence boundaries.

Row-local planning within a larger World must carry the same explicit
`context.env_ids` through FK/IK, root poses and diagnostics. HandOver applies this
to both source/destination arms, including its continuation and failed-waypoint
diagnostic routes. A one-row planning context does not implicitly select arena
zero or all arenas of the robot.

## Package map

| Concern | Source of truth |
|---|---|
| Core action and goal contracts | `atomic_skills/core.py`, `goals.py`, `affordance/interactions.py` |
| Affordance sampling values and deterministic branch selection | `affordance/sampling.py` |
| Articulation affordance geometry adapter | `affordance/articulation_geometry.py` |
| Invocation, binding, and policies | `invocation.py`, `bindings.py`, `policies.py`, `control.py` |
| Robot/task/scene state | `state.py`, `scene.py` |
| Runtime physical evidence | `evidence.py`, `scene.py`, `runner.py` |
| Plans and runtime commands | `plans.py`, `runtime_commands.py` |
| Session state machine | `execution.py` |
| Verification request/result values | `verification.py` |
| Runner and transports | `runner.py`, `transports.py`, `tracking.py` |
| Engine and built-in registration | `engine.py`, `primitives/`, `__init__.py` |
| Simulation ports | `sim_adapter.py` |
| Task Program semantic declarations | `embodichain/lab/task_program/semantics/` |
| Task Program lowering/execution | `embodichain/lab/task_program/compiler/`, `runtime/` |
| Gym lifecycle bridge | `embodichain/lab/gym/envs/task_program/bridge.py` |

## Read on demand

- [Planning and execution](execution.md): immutable requests, control grid,
  row-local recovery, guarded effects, command velocity and adoption lifecycle.
- [Affordance sampling](affordance-sampling.md): branch identity, geometry and
  physical feasibility limits.
- [Articulation geometry](articulation-geometry.md): link sampling and topology.
- [Real2Sim](../data-pipeline/real2sim.md): optional source motion, protected
  replay and evidence receipts.

## Semantic integration boundary

Task Program owns call catalogs, scene/profile/effect declarations and lowering.
Bindings expose explicit endpoints/resources/capabilities; names infer none.
Every policy preset selects effect authority: VERIFIED needs exact monitor maps
and measured evidence; PROJECTED forbids monitors and projects symbolic effects
after completion. Projected completion is not measured task success.

`SkillPlanningServices` resolves explicitly supplied hand calibration without
capturing on declaration. Consumers preserve pad/link order and use current
resolved commands, including overrides. Scene captures native geometry;
GraspKit owns geometric qualification; the opt-in query context closes isolated
resources on success, failure or cancellation. Undeclared calibration rejects
before capture. Observation scope and query lifetime remain explicit. See
[Robot capture](../robot-system/robot-system.md#sampled-hand-geometry).

`source_native_contact` retains explicit historical policy/provenance over the
same shared algorithms. It supplies no alternate skill implementation and does
not alter ordinary PickUp defaults. `GraspOpeningTarget` remains one value class
re-exported through the existing imports.

## Direct-simulation example

`embodichain run-example sim/atomic_skill --skill ...` selects a sample scene;
`run-atomic-skill` is a compatibility alias. The ordinary `examples/` tree ships
as data. Its `__main__.py` selects typed configuration, scene modules own
physical setup/calibration, and `host.py` owns compilation, expansion and output.
Core code imports no examples. See the
[example guide](../../../examples/sim/atomic_skill/README.md) for commands and
calibrated embodiments, and the
[switching walkthrough](../../../scripts/tutorials/atomic_skill/README.md).
The gallery and the source tutorials own separate entry points, scene
setup and playback. Both use the official robot extension's
[`_manipulation`](../../../extensions/src/embodichain/extensions/robots/_manipulation/)
for calibrated arms, TCPs, embodiment settings and contact geometry.
Keep tutorial imports independent of the installed demo catalog.

For `--gripper revo1`, `examples/sim/atomic_skill/revo1_gripper.py` owns the
mount, palm TCP and named hand commands. Before building the arm world,
`revo1.py` validates fresh samples or checks a supplied archive. Both stages
default to two-way Newton/DexUni with matching mimic constraints.
`--physics default` selects PhysX for both. On UR10 with Newton, Revo1
`pickup` uses the same mounted finger damping, joint armature and VBD
sticking threshold for all primitives, meshes and validated archives.
PickUp uses one verified row's
`fixed_object_to_eef` and joint commands. Place uses its measured held TCP
at the supported object height. The example compiles once and reports
`result.json` and `measured_task_success` after playback. The `pre_release`
report covers transport before the hand opens.

The shared Atomic plan adapter rebuilds trajectories, velocities and phase
metadata through Motion expansion. Built-in permissions can only narrow;
contact, hand, endpoint, callback and zero-time boundaries stay exact. Logical
variant identity is independent of physical slots; measured replanning remains
row-local. Execution clocks, settling and exports remain host-owned.
[Motion expansion](../motion-planning/trajectory-expansion.md) owns operators and
[Expansion Engine](../expansion-engine/expansion-engine.md) owns collection.

Model/source mesh frames, TCPs, gripper preload, mass scaling and contact options
are calibrated scene inputs. Preserve their selected owners and fingerprints;
never infer capabilities or general physical success from a sample name. The
host's sampled footprint/support checks remain finite measured acceptance,
separate from geometric proposal qualification.

For [validated grasps](affordance-sampling.md), `_grasp_selection.py` keeps
each row's TCP and tested hand target together through retries. An explicit
`grasp` override selects fixed-command labels. `HeldObjectState` carries the
selected PD target and robot joint IDs across skills. Use `held_grasp_qpos`
to restore it in binding order, preserving the skill's fallback on rows without
a target. `CoordinatedPlacement` keeps the support hand's target through release
and retreat. Contact-blocked jaw measurements supply observations and must not
replace a retained closing target.

## Reward templates

`AtomicSkill.reward_profiles()` discovers immutable named measured-potential
recipes independently of planning. The same skill identity can use those recipes
for standalone training or a Task Program objective. Missing default templates
reject explicit requests; trusted registration cannot overwrite an installed name.
Profiles inheriting the built-in potential require its complete role set;
custom `potential()` overrides may declare only the available roles they consume.
Gym owns binding and execution through the
[RewardManager composition contract](../manager-functor/manager-functor.md#composed-skill-rewards).
Reward configuration does not implement a learned-policy execution backend.

## Recommended change sites

Modify the package-map owner for the changed contract. Add skill goals,
registration and focused coverage with `/add-atomic-skill`; expose a semantic
instruction through `/add-semantic-call` and Task Program. Keep execution,
environment reset and task orchestration out of primitive planning.

## Focused validation

Use `tests/sim/atomic_skills/` for primitive/engine/session behavior;
`tests/lab/task_program/semantics/` for declarative integration; and Gym bridge
cases for actual `env.step()` consumption and cancellation. Public export changes
also run `python docs/scripts/check_api_docs.py`. Simulator qualification remains
separate from offline decode/planning coverage.
