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
`push_object`. The default robot is `ur10` for `--gripper revo1` and `ur5`
otherwise. The default planner is `trapezoidal`.
The launcher and standalone samples default to Newton with
DexUni. Use `--physics default` to select the Default backend explicitly.

For standalone UR5 scenes with parallel jaws, use these sampling budgets.
PickUp, Place and Rubik's cube use 64 samples, the cup and Pour use 128,
assembly uses 160, HandOver uses 256, and OpenDoor uses 1600. The horizontal
HandOver on `--physics default` uses 10,000 to cover both ends of the stick.
Override these counts with `--n_sample`. A small candidate set can miss the
approach direction required by a handle or the receiving hand. Changing the
hand, its drives or the validation physics can trigger first-run grasp
labeling. Planning failures return a nonzero exit status.
For parallel jaws, `--tcp-symmetry z_roll_180` (default) lets the planner select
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

### Pick up a mesh with the Revo1 hand

Run from the project root with the `dex-grasp` extra and the official extensions.
The right Revo1 hand mounts on a UR10 by default. Pass `--robot ur5`
to use a UR5 with the same palm mount, hand commands and motion settings.
Both arms and the standalone validator use Newton with DexUni on CUDA.
Pass `--physics default` to run both stages on PhysX instead.
The example samples a fresh batch of palm poses and joint targets, validates the
batch and passes the first successful row in cost order to PickUp.
Use `place` to add transport by 12 cm, release and withdrawal.

```bash
embodichain run-example sim/atomic_skill --skill pickup --gripper revo1
embodichain run-example sim/atomic_skill --skill place --gripper revo1 --object cube --seed 19
embodichain run-example sim/atomic_skill --skill place --gripper revo1 --mesh target.obj --grasp-count 96
```

The built-in meshes are `cylinder` (upright, default), `box` and `cube`.
Supply custom meshes in metres with Z up. Add `--headless --renderer no-render`
to run without a viewer. A separate headless process runs the
[Revo1 sampler and validator](../../../scripts/tutorials/grasp/dexterous_grasp_generator.py)
before creating the arm world. By default it draws 96 pairs with preshapes
(`--grasp-count`) and tries three rotations over ±30° about each pair
(`--approach-samples`, `--approach-angle-deg`). Repeat `--approach-direction X Y Z`
to supply world directions in place of the side/top split. The open hand
must clear the object by 2 mm throughout the 8 cm approach
(`--pregrasp-clearance` in metres). After geometry and deduplication,
`--max-candidates` limits physical trials to 32 by default. Each run writes a fresh
`grasps-*` subdirectory under the output directory.

On UR10 with Newton, Revo1 `pickup` uses the same mounted finger damping,
joint inertia and VBD contact settings for every built-in object, custom
`--mesh` and validated `--grasps` archive. The hand-only validator, UR5,
PhysX and `place` keep their existing settings. Check `result.json` for
the measured lift and 1.2 s hold.

Only complete lift, disturbance and hold successes without hand-table
contact qualify. To reuse [validation results](../../../docs/source/tutorial/dexterous_grasp_generator.rst),
pass `--grasps path/to/validated.npz` with its sibling `trials.json` and
`candidates.npz` intact. An explicit `--candidate-id ID` must identify a
passing row. Missing evidence, mismatched commands or an empty success set
stop execution before the arm is created. A qualified grasp can still fail
during planning or physical execution.

Watch the [four-grasp comparison](../../../docs/source/_static/atomic_actions/revo1/coffee-cup.mp4)
or record new pickups of `CoffeeCup/cup.obj` at its original size. Run the
[video gallery](../../../scripts/tutorials/grasp/revo1_grasp_gallery.py)
from the project root. It uses the same `--physics` selection for validation
and playback. It records UR10 pickups at 2560 × 1440 by default
and opens a standalone HTML player. Set `--record-size WIDTH HEIGHT` to
change the capture resolution, or `--no-open` to skip the browser.
Use `--objects` to compare the built-in primitives.

```bash
python scripts/tutorials/grasp/revo1_grasp_gallery.py --poses 4
python scripts/tutorials/grasp/revo1_grasp_gallery.py --objects cylinder cube box --poses 3
```

Read [revo1.py](revo1.py) for the `engine.make_invocation("pick_up", ...)`
call. [revo1_gripper.py](revo1_gripper.py) configures the mount, palm TCP
and six active joints. Its `eef` profile takes `open`, `contact` and `grasp`
from the same row as `PickUpOptions.fixed_object_to_eef`. Place uses that
row's `measured_object_from_tcp` from the held grasp to plan release at
the supported object height. The validation rig and the mounted hand use
the same constraints on the passive URDF mimic joints. DexUni applies
two-way coupling and keeps contact history during transport.

The example compiles the complete motion before playback. Commands run
at 100 Hz with 20 DexUni or four PhysX substeps per command. The object is a free
rigid body. The example records contacts during playback and evaluates
the physical outcome after the motion. A missed lift, drop or unstable
placement no longer interrupts playback or causes a nonzero exit code.
Planning, simulation and input errors still stop the example.
Add `--save-video` with a renderer to record the motion at up to 50 fps.
For a detailed 16:9 view, use `--save-video --record-size 2048 1152`.

For trials that reach hand opening, `result.json` includes a `pre_release`
summary of opposing contact during transport, any unsupported contact loss,
and the object pose error and table gap immediately before opening.
Check `result.json` for physical success and `trajectory.npz` for measured
poses, joint targets and contacts. For Place, `checks.release_endpoint`
reports whether the object is on the table and clear of the hand when
opening ends. `checks.release` checks that condition throughout the later
settling period. The default directories are
`/tmp/atomic-skill/pickup` and `/tmp/atomic-skill/place`. Use `--output-dir`
to keep separate runs.

### Replay a Revo1 grasp from joint positions

Use the recorded UR10 + right Revo1 commands to check DexUni transport up to
release. Run from the checkout. Omit `--headless` for the native viewer.

```bash
python -m examples.sim.atomic_skill.revo1_qpos --headless
python -m examples.sim.atomic_skill.revo1_qpos --trajectory examples/sim/atomic_skill/assets/grasp134.npz --headless
```

These commands replay #155 and #134 with the [tuned profile](assets/revo1_cylinder_134_155.yaml)
loaded automatically. Only the two bundled paths select this profile. Other
recordings keep the original settings, even if they have the same filename.
A standalone physics YAML passed to `--config` replaces the automatic profile.
To compare with the
[original settings](assets/revo1_cylinder_original.yaml), run both grasps again.

```bash
A=examples/sim/atomic_skill/assets
for grasp in 134 155; do
    python -m examples.sim.atomic_skill.revo1_qpos --headless \
        --trajectory "$A/grasp$grasp.npz" --config "$A/revo1_cylinder_original.yaml"
done
```

The tuned profile adjusts active finger damping and joint inertia, adds inertia
to the four passive PIP joints and disables VBD's small-motion snap for
sticking dynamic pairs. It leaves the installed model's link masses, centers
of mass, collision geometry and drive effort limits unchanged. The values are
simulation settings for these recordings. A separate grasp lost contact
during transport.

To check both scenes before tuning, ask Codex to
`$tune-dexuni check Revo1 cylinder grasps 134 and 155 for collision gaps before tuning`
or run the check directly from the repository root.

```bash
S=.agents/skills/tune-dexuni/scripts
T=examples/sim/atomic_skill/tuning
A=examples/sim/atomic_skill/assets
D=$(mktemp -d)
python "$S/run_trials.py" --adapter "$T/revo1_trial.py" \
    --case "$A/grasp134.npz" --holdout "$A/grasp155.npz" \
    --preflight-only --output "$D/check"
```

Read `$D/check/preflight.md`. Gaps and small exterior COM offsets are warnings.
Resolve blocking findings before changing parameters. Both recordings
informed this profile. Use a new recording to check generalization.
See the [tuning guide](../../../.agents/skills/tune-dexuni/references/examples.md#revo1-cylinder-transport)
for candidate sweeps and repeat counts.

The default `assets/grasp155.npz` contains 547 commands from the upright
cylinder reproduction. To supply your own arm and finger positions, keep
the paired initial state (`q0` in `joint_names` order) and mesh in the archive.
Each row of `targets` is a position command in radians. For both recordings
the columns are UR10 Joint1–Joint6, then Revo1 thumb 1, thumb 2, index,
middle, ring and pinky. Read the exact names from
`joint_names[driven_joint_ids]`. Only these 12 joints receive commands. The
four PIP joints follow the URDF mimic constraints.

```python
import numpy as np

with np.load("examples/sim/atomic_skill/assets/grasp155.npz") as source:
    data = dict(source)
arm_qpos, finger_qpos = np.split(data["targets"], 2, axis=1)
# Substitute matching (N, 6) command arrays here.
data["targets"] = np.column_stack((arm_qpos, finger_qpos)).astype("f4")
np.savez_compressed("replay.npz", **data)
```

Pass `--trajectory replay.npz`. Each `steps` entry holds its command for that
many 10 ms ticks. The first carry command is index 288 for #155 and 299 for
#134. For a different recording, supply `carry` and matching `steps`, with one
tick per carry command. The example measures lift, contact and peak drift in
the moving palm frame. It does not run IK or issue a release.

The #134 recording uses an independent grasp on the same mesh. Its pre-warmup
arm position was reconstructed from the recorded pregrasp transform. Both
recordings retain the original command rows up to the start of release.
To inspect a tuning result, add `--config /path/to/best_config.yaml` from
`tune-dexuni`. The trial report contains a `verdict` and `overrides`. Replay
applies those overrides on top of the recording's automatic settings, just
as the trial did. An empty override keeps the baseline.

### Pick up a cube with the SO101 jaw

The UR5 example can mount the SO101 follower's gripper subtree. Its fixed
finger is part of `gripper_link` and its moving pad is on
`moving_jaw_so101_v1_link`. This scene uses a 25 mm, 20 g cube and checks
that its height is still more than 100 mm above its starting height after the
final hold. The replay records `cube_lift_m` per environment.

```bash
python -m examples.sim.atomic_skill --skill pickup --gripper so101 --headless --renderer no-render
python scripts/tools/gripper_open_length.py --gripper SO101Follower --open-length 0.025 --viser
```

The preview shows the nominal grasp and the corrected hand. The unloaded
`contact_qpos` sets the rotation, while `close_qpos` includes preload.
For a single pivot with a stationary pad the hand turns by half the finger
angle in the opposite direction about the contact point. The translation
tracks the pad midpoint and allows for the fixed finger's taper, assuming
the part is as deep as it is wide. Check the actual object with the validator.

For an uncorrected proposal use
`object_from_tcp @ tcp_pose_right_offset` to preview the final tool pose.
Pass the original proposal to `GraspValidator.validate` with `open_length`.
The validator applies the correction once. Stored `grasp_pose` rows already
include it. Set `poses_are_corrected=True` when replaying these rows.

### Inspect the parallel-jaw closing target

PickUp, AxisAlign, OpenDoor, Slide, HandOver and CoordinatedPickment use
the command physically tested for the selected grasp. Each hand closes to
the sampled **total** contact width minus 10% of its measured open gap,
clamped to the reachable stroke. The gap comes from the two inner collision
surfaces. Named FK maps the gap to positions in metres or radians, including
mimic joints. The object blocks the fingers before they reach this unloaded
target. Preload leaves a position error for the PD drive and does not specify
a contact force.

Use `--preload-ratio 0` for the unloaded contact position or
`--closing-mode fixed` for the configured grasp command. An explicit
per-invocation grasp override also selects fixed validation. Older pose files
need regeneration. The example prepares matching labels automatically and
keeps the old files separate. A held object keeps its tested command across
motion, pouring, placement and handoff until release.

Slide and OpenDoor validate the isolated handle with its own mass and
contact properties. The handle, plastic tray and AxisAlign cube examples use the
local up axis to sample stable placements and test downward approaches in
the validation scene. The live scene still checks the requested TCP direction.
If the log reports no eligible candidates before IK, check the validation
placements and approach directions even when the cache contains many grasps.

The upright AxisAlign example admits TCP approaches within 1° of vertical
to keep the cube from twisting as the pads close. The object has a separate
success criterion. Its local +X must align with world +Z within 0.1 rad
(5.73°) at the end of the motion and after settling, as in the motion
benchmark.

Run from the repository root in the simulation environment. CLI distances are
in metres and the Viser controls use millimetres.

The first width query prepares just the gripper and saves its physical
calibration in `~/.cache/embodichain_cache/gripper_opening/`. Later queries
reuse it without starting physics. Add `--measure` to check the target with
fresh FK and pad raycasts. The JSON field `residual_mm` is null when this
check is skipped. The interactive preview (`--viser`) also measures the
gap. Only `--test-block` and `--label-id` run a trial with an object.

```bash
python scripts/tools/gripper_open_length.py --gripper DHPGI14080 --open-length 0.050
python scripts/tools/gripper_open_length.py --gripper RobotiqArg2F140 --open-length 0.050 --measure
python scripts/tools/gripper_open_length.py --gripper RobotiqArg2F140 --open-length 0.050 --test-block --compare --viser --json /tmp/jaw.json
```

Keep one calibration for repeated or batched Python queries. Pass widths in
metres and use only rows marked valid. Columns follow `cal.joint_names`.

```python
import torch
from embodichain.lab.sim.utility.gripper_geometry import GripperOpeningCalibration

cal = GripperOpeningCalibration.from_gripper("RobotiqArg2F140")
close_qpos, target_gap, valid = cal.solve(torch.tensor([0.030, 0.050]), preload_ratio=0.1)
```

![Robotiq holds the test cube with both pads touching. Viser shows the commanded and measured joint angles.](assets/gripper_open_length.png)

Run the PickUp example with video recording to see the fingers close and
lift the cube. Use `--renderer no-render` and omit `--save-video` to export
the trajectory and grasp without rendering.

```bash
embodichain run-example sim/atomic_skill --skill pickup --robot ur5 \
  --headless --renderer fast-rt --save-video \
  --output-dir /tmp/pick --grasp-export-dir /tmp/hands
```

![The UR5 lifts the cube between the PGI fingers.](assets/pickup_action.png)

For the executed grasp, find `label_keys` and `label_ids` in the selected
row of `/tmp/pick/expansion_manifest.json`. Use the file-local label ID,
including the selected jaw orientation. The export references local assets
and the matching cache file. Supply one exported directory and one ID per hand.

```bash
python scripts/tools/gripper_open_length.py --hand-config "/tmp/hands/$KEY/hand.json" --label-id "$ID" --viser
```

The tool accepts a catalog `--variant` and `--physics default|newton`, or a
hand configuration with the same `gripper` description as the label job and
a `gripper_urdf` path. Override the replay inputs with `--labels` and
`--object-mesh` when using a separate matching label file. Full evidence
restores the recorded support pose. Compact labels use a newly settled
placement, so success can differ. Each replay runs a fresh validation trial.

Open the local Viser URL printed by the tool. The red line joins measured
collision-surface intersections. Blue, green and orange show open, contact
and target pads. Cyan follows the simulated fingers. Scrub the recording
or step through closure, lift, disturbance, hold and release. Turn off
**PD recording** to vary the width and preload in unloaded FK. Select
**Test preload** to rerun physics with the original object width and the
new preload. The JSON file keeps the original command-line trial. `--compare` repeats
the same pose with fixed closure and zero preload, reporting peak object
speed and lateral travel during closure and settling before lift.

### Dual-arm handover

To reproduce the gallery, run the upright can with the gallery sampling
budget. The first run validates grasps for both hands and can take several
minutes. Open the video and compare pickup, transfer and placement.

```bash
embodichain run-example sim/atomic_skill/handover --n_sample 256 --headless --auto_play --auto_play_video_path outputs/handover.mp4
```

The HandOver can scene uses Robotiq 2F-140. The standalone horizontal-stick
variant selects two DH PGC-140-50 grippers, their short-pad TCPs and a 50 mm
grasp model. The stick rests with its local +Z face on the table. Its
pickup accepts approaches within 25° of vertical so the oblique end grasps
remain eligible. The receiving hand releases 12 mm above the measured
resting height to limit rolling. Run it with either planner.

```bash
embodichain run-example sim/atomic_skill/handover --is_horizontal --planner trapezoidal --headless --auto_play
embodichain run-example sim/atomic_skill/handover --is_horizontal --planner toppra --headless --auto_play
```

The PGC fixed command is 25 mm inward per finger. Its TCP rotates the grasp-frame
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

## One task, multiple robots

The same two invocations move a cube using interchangeable motion and grasp
bindings. Use the measured task outcome and final placement error in the log.
The UR5 with Pika and the Panda use object-relative grasps calibrated for the
40 mm cube. Other combinations prepare grasp labels on the first run.
The independent source walkthroughs in
`scripts/tutorials/atomic_skill/` use the same calibrated robot presets.

```bash
embodichain run-example sim/atomic_skill/embodiment_switching --robot franka --n_sample 64 --headless --renderer no-render
embodichain run-example sim/atomic_skill/embodiment_switching --robot ur5 --n_sample 64 --headless --renderer no-render
embodichain run-example sim/atomic_skill/embodiment_switching --robot arx5 --headless --renderer no-render
```

Use `--task handover --robot cobotmagic` to exercise the two-role transfer.
See the [binding and calibration guide](https://dexforce.github.io/EmbodiChain/main/guides/atomic_skill_recipes.html)
for recorded trials and device-specific settings.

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

Standalone demonstrations keep their own arguments; use their `--help` rather
than passing fixed-scene expansion options such as `--variants`. Their
`--auto_play` option skips prompts and records a native video. `--headless`
alone skips the viewer and prompts without enabling recording.

The single-arm and dual-arm teaching scripts in `scripts/tutorials/atomic_skill/single_arm.py` and
`dual_arm.py` explain PickUp→Place and HandOver using the typed engine API.
They reuse this directory's physical setup and calibration. The
[Atomic Skills tutorial](https://dexforce.github.io/EmbodiChain/main/tutorial/atomic_skills.html)
introduces single-arm composition, and the
[Atomic Skill recipes guide](https://dexforce.github.io/EmbodiChain/main/guides/atomic_skill_recipes.html)
walks through dual-arm, embodiment-switching, and recovery patterns;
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
includes all parallel environments.

`--record-size WIDTH HEIGHT` sets the capture resolution in pixels, leaving the
viewer size unchanged. The default is 640 × 480. Use positive even dimensions,
preferably multiples of 16 to avoid resizing by the video encoder. Higher
resolutions and longer recordings may reduce the frame rate to keep the
complete replay within the 2 GiB RGB buffer. The replay JSON reports the
actual frame rate in `video_fps`.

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

Status `executed` means planning, expansion, and simulation playback completed.
SO101 PickUp sets `measured_task_success` from the retained cube height.
For Revo1, read `measured_task_success` in the manifest or `success` in
`result.json` to decide whether the physical task succeeded.
Other scenes leave `measured_task_success` null.
Failures and interruptions persist their reason and release simulation/recording
resources.

### Physical regression tests

Each measured scene starts with a fresh label directory.
The regular GPU cases use a smaller sampling budget for PickUp and the
upright can. Include the slow cases for full-budget can and stick handoffs.

```bash
python -m pytest --run-gpu -m gpu -q tests/examples/atomic_skill/test_grasp_outcomes.py
```

After the last replay, the tests advance physics for one more second without
issuing commands. Every 100 ms they check the measured object pose or joint
position. The drawer must stay closed and the door must stay open at 60°.
Held and handed-off objects must stay within 10 mm and 0.1 rad of their
end pose as well as meeting each task's target.

Slide lets the fingers load the handle before moving. The Default physics
fixture uses a stiffer arm to limit sag. The push uses a 0.25 rad/s joint
speed limit to allow time for the longer return after release. Its test
reads the drawer joint and checks both pads for positive handle impulses
at every translation waypoint. Handle validation uses the default VisACD
decomposition.

CoordinatedPickment angles the tray so both grippers can straddle the rim.
The test checks all four pads for tray contact at every waypoint from the
end of closing through the hold. It applies the motion benchmark's 10 mm
and 0.1 rad target tolerances from the final move waypoint through the hold
and settling period.
The handoff tests track the payload through each transfer and at the final target.

CoordinatedPlacement uses explicit grasps and VisACD decomposition for both
meshes. On the Default backend, two 5 ms physics substeps per 10 ms manager
step resolve contact as the fingers release the bread onto the pan.
The default approach height keeps the fingers
above the pan rim during transfer. The bread release target adds 7 mm to
the 6 mm floor clearance for the raised collision surface. After release, the
CPU and CUDA tests check that the left hand opens, the pan stays raised
and the bread stays flat relative to the pan. The final mesh check requires
the whole bread footprint to lie inside the pan and the minimum sampled
floor gap to be between 0 and 12 mm.

## Fixture TCP calibration

The [shared TCP presets](../../../extensions/src/embodichain/extensions/robots/_manipulation/tcp_presets.py)
define the parallel-jaw poses for each mounted robot/gripper combination.
The full 4x4 matrix maps the arm's configured end link to the selected tool
point. Translation is in meters in the end link's local frame. The upper-left
3x3 block is rotation.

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
