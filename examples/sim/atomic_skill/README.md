# Atomic Skill example

The example lives in the ordinary `examples/sim/atomic_skill/` directory.
The generic launcher executes its `__main__.py`; no registration is needed.
`embodichain run-atomic-skill` remains an alias for
`embodichain run-example sim/atomic_skill`.

Run a fixed-scene reference with one environment, or request the total number
of executions including that reference:

```bash
embodichain run-example sim/atomic_skill --skill place
embodichain run-example sim/atomic_skill --skill place --variants 8
embodichain run-example sim/atomic_skill --skill place --variants 8 --expansion affordance
embodichain run-example sim/atomic_skill --skill place --variants 8 --expansion trajectory
```

The twelve scenes are `pickup`, `place`, `pour`, `press`, `slide`, `twist`,
`handover`, `move_joint`, `axis_align`, `open_door`, `move_held_object`, and
`push_object`. The default robot is `ur5` and the default planner is
`trapezoidal`. `move_joint` defaults to `--physics newton` (DexUni). The other
samples default to `--physics default`.
For sampled grasps, `--tcp-symmetry z_roll_180` (default) lets the planner select
either physically validated jaw orientation. `--tcp-symmetry none` selects only
validated original orientations. Both settings use the same label file.
Pickup, Place, MoveJoint, and Handover also accept `franka` and `ur10`; other
scenes currently require UR5. Unsupported selectors fail before simulation.

The standalone cube PickUp prepares physical labels for the mounted hand before
planning. The first run validates candidates on the cube mesh. Repeating the
same command reuses the labels. Add `--force_reannotate` to regenerate them.

```bash
python -m examples.sim.atomic_skill.pickup --robot ur5 --headless --renderer no-render
```

The HandOver can scene uses Robotiq 2F-140. The standalone horizontal-stick
variant selects two DH PGC-140-50 grippers, their short-pad TCPs and a 50 mm
grasp model. Run it with either planner:

```bash
embodichain run-example sim/atomic_skill/handover --is_horizontal --planner trapezoidal --headless --auto_play
embodichain run-example sim/atomic_skill/handover --is_horizontal --planner toppra --headless --auto_play
```

PGC uses a 25 mm inward command per finger. Its TCP rotates the grasp-frame
opening axis onto the hand's Y axis and places the grasp center at local
Z = 0.12 m, within the short finger pads. These are coupled to the selected
asset and grasp model; changing only the mounted mesh leaves the old grasp
geometry in use.

`--variants N` defaults to one and creates exactly N parallel environments.
Variant zero retains the reference. There is no collection loop or implicit
batching. `--expansion both` is the default for N > 1: each added execution uses
the factors supported by its sample, without creating a Cartesian product.
MoveJoint and PushObject support trajectory expansion only; explicitly selecting
`affordance` for either is an error. `--num-envs` remains a compatibility check
and must equal N; `--no-expansion` requires N = 1. The old fixed-bank
`--recipe-indices` selector has been removed.

## Standalone demonstrations

All Atomic Skill demonstrations live in this directory. The selector above
owns the twelve fixed scenes and their expansion/output host. Specialized
workflows also run directly through the generic example launcher:

| Example path after `embodichain run-example` | Demonstration |
| --- | --- |
| `sim/atomic_skill/move_end_effector` | Required multi-waypoint tool poses |
| `sim/atomic_skill/control_dt` | Compare explicit control periods |
| `sim/atomic_skill/pickup_rubiks_cube` | Grasp a locked articulation link |
| `sim/atomic_skill/move_held_object_cup` | Approach, pick up, and transport a paper cup |
| `sim/atomic_skill/assemble` | Place a can on a base object |
| `sim/atomic_skill/coordinated_pickment` | Two arms grasp and transport one shared object |
| `sim/atomic_skill/coordinated_placement` | Pick two objects and coordinate their placement |
| `sim/atomic_skill/moving_target_recovery` | Observed PickUp recovery after a target moves |
| `sim/atomic_skill/dynamic_obstacle_recovery` | cuRobo collision-world invalidation and replanning |

```bash
embodichain run-example sim/atomic_skill/coordinated_pickment --object plastic_tray --headless --auto_play
embodichain run-example sim/atomic_skill/coordinated_placement --headless --auto_play
embodichain run-example sim/atomic_skill/move_held_object_cup --headless --auto_play
```

The microwave example checks three grasps in the mounted handle's local
frame against the hinge path. Both angles are absolute and in radians.
The first command opens to 60 degrees by default. The second starts at
30 degrees and closes the door. Use `--sample_handle_grasps` to try the
antipodal sampler on a compatible fixture. Free-object labels can lack a
valid approach direction for this mounted handle.

Press accepts a dwell in seconds. For the dual UR5 plastic tray, the example
defaults to UR IK, 600 pickup samples and 60 gripper steps. After a physical
pickup, `--resume_held` uses the measured attachments to move through two
waypoints. Add `--release` to set down the tray and retract both hands.

```bash
python -m examples.sim.atomic_skill.open_door --headless --renderer no-render
python -m examples.sim.atomic_skill.open_door --initial_angle 0.5235987756 --open_angle 0 --headless --renderer no-render
python -m examples.sim.atomic_skill.press --rigid_object --dwell_duration 0.25 --headless --renderer no-render
python -m examples.sim.atomic_skill.coordinated_pickment --resume_held --headless --renderer no-render
python -m examples.sim.atomic_skill.coordinated_pickment --resume_held --release --headless --renderer no-render
```

Standalone demonstrations keep their own arguments; use their `--help` rather
than passing fixed-scene expansion options such as `--variants`. Their
`--auto_play` option skips prompts and records a native video. `--headless`
alone skips the viewer and prompts without enabling recording.

The two teaching scripts in `scripts/tutorials/atomic_skill/single_arm.py` and
`dual_arm.py` explain PickUp→Place and HandOver using the typed engine API.
They reuse this directory's physical setup and calibration. The tutorial
chapter at `docs/source/tutorial/atomic_skills.rst` walks through their code;
per-skill commands, additional scenes, recovery and shared helpers belong here.

## Fixed-scene expansion

Affordance sampling happens before planning. The CLI uses one upstream approach
direction per antipodal pair, so trajectory-only runs retain the same actual
reference grasp. Distinctness is checked on selected affordance geometry in its
reference frame, including comparisons with earlier non-reference variants. Trajectory expansion transforms
each Atomic SkillPlan before compilation and rebuilds its commands, velocities,
and phase metadata together. Both this host and Task Program use the shared
Atomic plan adapter and the production `motion.expansion` operators.

Non-reference trajectory variants alternate `joint_residual` and `via_points`,
with normalized scale 0.005 and deduplication tolerance 0.002. Each logical
variant has an independent seeded stream; physical row numbers do not seed it.
Only explicitly permitted free phases and moving, bound motion joints may
change. Contact paths, hand columns, phase endpoints, required intermediate
targets, stationary participants, and the original time grid remain exact.
Insufficient accepted candidates fail instead of repeating the reference.

Preparation participates in expansion. Place and Pour include PickUp;
MoveHeldObject includes a PickUp followed by object-pose transport. Pour's tilt,
dwell, and return remain protected, so its trajectory changes come from PickUp.
Handover only varies its empty-hand pickup approach and preserves the final
reach, held-object transport, receiving arm, hand transitions, and placement.
Slide executes a pull and then replans the push from each row's measured state.

Every environment uses the same sample's physical initial scene. Object pose,
size, asset, and scene-family generalization belong to benchmark hosts.

## Playback and outputs

```bash
embodichain run-example sim/atomic_skill --skill handover --variants 2 --save-video --headless
embodichain run-example sim/atomic_skill --skill place --variants 4 --viser --headless --keep-alive
```

Omitting `--headless` opens the native sample viewer. Replay starts automatically;
`--keep-alive` retains the final scene until Ctrl+C. `--real-time` adds wall-clock
pacing without changing the simulated clock. `--renderer no-render` is available
when video is disabled. Headless alone does not disable rendering. Video framing
includes all parallel environments. Recording cadence is reduced for long
trajectories to keep the entire replay within the existing 2 GB frame buffer;
the actual FPS is recorded in the replay JSON.

Outputs default to `/tmp/atomic-skill/<skill>`; `--output-dir` selects another
directory. Manifest schema 2 records the resolved configuration, actual factor
selection, and each replay's stages and per-variant provenance. Each replay has
JSON and trajectory `.pt` files, plus MP4 when `--save-video` is selected. Slide
writes separate pull and push replays.

The trajectory file contains executed `positions`, `velocities`, and `dt`, plus
`planned_positions`, `planned_dt`, `reference_positions`, `reference_dt`,
`env_ids`, stages, and explicit hold durations. Extra Newton contact settling
and final holds are included in the executed clock. Source zero-time joins
retain their command and callback indices and do not advance physics.

Status `executed` means planning, expansion, and simulation playback completed;
`measured_task_success` remains null. These demonstrations do not certify
physical success or produce datasets. Failures and interruptions persist their
reason and release simulation/recording resources.

## Fixture TCP calibration

TCP poses are maintained in `tcp_presets.py`, independently for each mounted
robot/gripper combination. The full 4x4 matrix maps the arm's configured end
link to the selected tool point. Translation is in meters in the end link's
local frame; the upper-left 3x3 block is rotation.

| Mounted fixture / tool point | Pose to edit | Existing local-Z offset |
| --- | --- | --- |
| UR5 + PGI, general point (Press/Twist/MoveJoint) | `UR5_PGI_TCP` | 0.17 m |
| UR5 + PGI, manipulation / generic dual helper | `UR5_PGI_GRASP_TCP` | 0.15 m |
| Franka + PGI, single-arm Pickup/Place/MoveJoint | `FRANKA_PGI_TCP` | 0.15 m |
| Franka + PGI, generic dual helper | `FRANKA_PGI_HANDOVER_TCP` | 0.165 m |
| UR5 + Robotiq 2F-140, Handover | `UR5_ROBOTIQ_2F_140_HANDOVER_TCP` | 0.21 m, with a 90-degree local-Z rotation |
| Franka + Robotiq 2F-140, Handover | `FRANKA_ROBOTIQ_2F_140_HANDOVER_TCP` | 0.21 m, with a 90-degree local-Z rotation |
| UR10 + Robotiq 2F-140 | `UR10_ROBOTIQ_2F_140_TCP` | 0.21 m, with its mounting rotation |
| UR5 + PGC-140-50, horizontal HandOver | `UR5_PGC_140_50_HANDOVER_TCP` | 0.12 m, with a 90-degree local-Z rotation |
| Franka + PGC-140-50, horizontal HandOver | `FRANKA_PGC_140_50_HANDOVER_TCP` | 0.12 m, with a 90-degree local-Z rotation |
| UR10 + PGC-140-50, horizontal HandOver | `UR10_PGC_140_50_HANDOVER_TCP` | 0.12 m, with a 90-degree local-Z rotation |

For `--skill place --robot franka`, edit `FRANKA_PGI_TCP`. This calibrates the
single-arm Franka/PGI tool without affecting UR5, Robotiq, or the separately
authored handover calibration. Each solver receives an independent matrix.
For `--skill handover --robot franka`, edit
`FRANKA_ROBOTIQ_2F_140_HANDOVER_TCP`; the corresponding UR5 calibration is
`UR5_ROBOTIQ_2F_140_HANDOVER_TCP`. Horizontal HandOver selects the corresponding
`*_PGC_140_50_HANDOVER_TCP` pose instead. The generic dual helper retains its
robot's default hand unless the scene explicitly selects a gripper.
The named tool points preserve the existing sample offsets; they are sample
calibrations, not measured guarantees for another physical fixture.

Sample scenes select named tool points instead of embedding a generic
`tcp_z`. Python helpers still accept explicit PGI `tcp_z` overrides, including
Franka; an override changes local Z while preserving the fixture's rotation
and lateral offsets. Robotiq and PGC keep their full mounting poses. TCP
calibration changes the FK/IK tool reference, not the gripper mesh or physical length.
