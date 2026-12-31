# PickUp replay

Use the checkout and the interpreter the user selected. The runnable example
is `examples/sim/atomic_skill/pickup.py`. Its selector is `pickup`, the invocation
is `pick_up`. The adapter supports UR5 with PGI (`default`) or SO101 and UR10 with
Robotiq (`--robot ur10 --gripper default`). Their geometry and drives differ.
Keep the requested fixture throughout a comparison.

The example adapters and preparation helper live in
`examples/sim/atomic_skill/tuning/`. Pass the matching adapter to the
skill's trial driver. For recorded joint targets, go directly to
[Revo1 cylinder transport](#revo1-cylinder-transport).

## Check the model first

Follow [collision review](collision.md) before recording or tuning. The
preparation helper checks the selected fixture before planning or modifying
the validator. Report warnings and continue. Blocking findings on any body,
including the arm or wrist, stop recording and tuning.

## Record the unmodified case

Use an existing matching output directory if available. Otherwise run from the
checkout with a fresh workspace. Select `default` for PGI or `so101` for the
example with an explicit post-hold lift check.

```bash
S=.agents/skills/tune-dexuni/scripts
T=examples/sim/atomic_skill/tuning
D=$(mktemp -d)
python "$T/prepare_pickup.py" --gripper so101 --output "$D/original"
```

The helper invokes the atomic launcher with `--skill pickup --robot ur5
--physics newton --headless --renderer no-render`. Omitting the Newton
selection in the original CLI would select Default. Inspect the manifest,
validated label count and planner outcome. A replay marked executed can still
have failed the physical check. Never rank an empty plan.

## When grasp validation fails

The standalone gripper validator has independent solver defaults in
`embodichain/lab/sim/utility/_gripper_setup.py`. The atomic host uses
`support._tutorial_physics_cfg` and the SO101 scene sets its own subdivision.
If the validator overflows its constraint buffer, crashes in the coupled path
or produces no physical labels, save that failure. Check device availability
and runtime diagnostics. To test the effect of matching solver configuration,
run in a **fresh process**.

```bash
python "$T/prepare_pickup.py" --gripper so101 --match-validator --output "$D/matched"
```

This option sets the isolated validator's DexUni solver options from the
replay profile, sets `mujoco_options.njmax=256` and uses the scene's substeps
before computing the cache key. See `validator.json`. This may change the
available labels. Treat it as a new reference and disclose it. It does not
certify identical internal dispatch for different scene contents. The
validator still runs the physical lift, disturbance and retention checks.
Avoid editing or deleting the shared grasp cache.

For a top-down task with too few approach-compatible labels, a separate
`--top-only` diagnostic restricts physical validation to the example's downward
approach and narrow angular spread. It preserves the lift and retention tests.
Both options use an isolated label directory. Record the sampling restriction
in the result. Never silently substitute a fixture or sampling policy.

## Freeze the search grasp and resample after selection

```bash
python "$S/run_trials.py" --adapter "$T/pickup_trial.py" \
    --case "$D/matched" --output "$D/tuning" \
    --repeats 2 --tolerance 0.00015 --candidate '{"num_substeps":24}' \
    --candidate '{"mujoco_options.iterations":32}'
```

For a separate UR10 + Robotiq diagnostic, run the following in a fresh directory.

```bash
python "$T/prepare_pickup.py" --robot ur10 --match-validator --top-only --output "$D/top"
python "$S/run_trials.py" --adapter "$T/pickup_trial.py" \
    --case "$D/top" --output "$D/check" \
    --repeats 2 --tolerance 0.00015 --candidate '{"num_substeps":32}'
```

Keep the recording, manifest and validation settings together. Before replay,
the adapter checks the stages, holds and batch rows in the local `.pt` file
against `expansion_manifest.json`. If they disagree, restore both files from
the same run. For each row it reads `affordance_samples.grasp`, reconstructs
the object-relative TCP pose and verifies the label, jaw side and closing target.
It checks the replayed positions, velocities and intervals against the recording
and hashes the command stream independently. A case ending in `#1` selects
the second row with its recorded batch clock. Use a complete executed row only.
A failed SO101 retention check can provide a diagnostic baseline if the
trajectory, grasp and terminal holds are complete and the solver did not overflow.

Once a candidate qualifies and any manual holdouts pass, the PickUp adapter
starts a new Atomic run with the selected settings, a new seed and
affordance-only expansion. It preserves the robot, validator policy, planner,
symmetry and closure options. It excludes
the labels and object-relative poses of **all** executed rows in the search
and manual holdout recordings, including rows that were never scored.
At least two distinct new grasps must remain. Each gets its own collision
preflight and paired baseline and candidate replays. Inspect `resample/run.log`,
`resample/recording/fresh_grasps.json`, `resample/holdouts.json`,
`fresh-preflight/preflight.md` and `regression.csv`. Missing evidence,
reused grasps, planning failure, failed retention or worse loss beyond the
declared tolerance block promotion. Keep diagnostic results separate from
the original task until its normal entry point passes.

Review `physical.json` for settled pose, joint order, drive readback, link mass
and inertia, and cube parameters. Subdivision can affect settling. Check that
differences in initial state are small relative to the observed effect.

The supported keys are listed in `effective_parameters.json`. These include
`num_substeps`, confirmed native MuJoCo options and uniform `arm` or `eef`
drive fields. Keep effort within measured hardware capability. Do not use a
simulator cap as evidence of the hardware rating.

The adapter records a frame at each 10 ms manager update, including holds.
In `trace.npz`, `close` indexes the end of the last gripper transition hold.
Loss is peak cube displacement in the moving wrist frame from that point
through the terminal hold, in metres. Read `height_pass` for the SO101 example's
strict final lift above 0.1 m. The tuning verdict also requires final
robot–cube contact. For PGI and Robotiq these are diagnostic criteria because
the host has no lift verdict. Report peak lift, final lift and rotation separately.
The solver report samples only the final native substep per update. Missing
contact impulses are NaN in the trace and null in summary metrics. Compare
normal load estimates across subdivisions only after dividing valid normal
impulse by `last_substep_dt`. Replay timing includes instrumentation.

`max_penetration_m` concerns robot–cube contacts. The separate
`peak_ground_overlap_m` uses the measured cube transform and all eight
corners relative to the default ground at z=0. The adapter conservatively
flags overlap exceeding one quarter of the cube edge as `severe_overlap`.
The adapter sets `success=false` and reports the failure even when `height_pass` is true.
Inspect smaller overlaps, contact timing, import warnings and drift before
applying any change. This diagnostic cutoff is specific to these examples.

## Revo1 cylinder transport

For `$tune-dexuni examples/sim/atomic_skill/revo1_qpos.py`, follow the
example's `_main` and `_configs` for the selected trajectory. Check whether
the path selects `assets/revo1_cylinder_134_155.yaml` automatically. Confirm
the adapter's baseline matches a normal launch without `--config`.

Use the saved arm and finger targets directly. Skip affordance validation and
resampling even when the file contains a grasp ID. The standalone example already
contains a validated grasp trajectory and a cylinder mesh. Keep the gripper,
table, hand mounting, effort limit, friction, 100 Hz clock and all commands
fixed. Run from the checkout with a fresh output directory.

```bash
S=.agents/skills/tune-dexuni/scripts
T=examples/sim/atomic_skill/tuning
A=examples/sim/atomic_skill/assets
D=$(mktemp -d)
python "$S/run_trials.py" --adapter "$T/revo1_trial.py" \
    --case "$A/grasp155.npz" --output "$D/transport" --repeats 5 \
    --holdout "$A/grasp134.npz" --tolerance 0.001 \
    --candidate '{"vbd_options.iterations":20}' \
    --candidate '{"eef.armature":0.0001}' \
    --candidate '{"pip.armature":0.00005}'
```

Require the prepared `coupled` path with two-way feedback. Read the effective
values for `num_substeps`, `vbd_options` (`iterations`,
`rigid_avbd_contact_alpha`, `friction_epsilon` and
`rigid_contact_stick_freeze_translation_eps` when readable), `coupling_options`
(`mass_scale`, `iterations`, `proxy_relaxation`) and uniform `eef` drives
(`stiffness`, `damping`, `armature`). The adapter verifies the fixed
`eef.max_effort` of 0.4 and excludes it from the tunable parameters.
Keep the four PIP followers passive.
Compare finger tracking during lift before attributing a loss to carry.
Inspect `trace.npz` for measured joint positions and the poses of the object
and `right_hand_base`. Use `joint_names` for the measured order and the
source's `joint_names[driven_joint_ids]` for the target order. Skip any
candidate that repeats the current scene values. Renaming a recording,
changing its label or storage type, reordering joints or renumbering mesh
vertices cannot turn the same replay into an independent holdout. Keep
`frozen_inputs.carry_tick` fixed, since moving the transport start changes
how slip is scored.
Only the bundled `grasp155.npz` has an implicit grasp ID of 155. If both supplied
recordings have informed the search, use another independent recording for
the holdout.

If preflight flags the original Revo1 palm or finger links, report each
gap and the source asset as described in [collision review](collision.md).
Checking only the combined hull misses this case. Gaps allow drive and solver
experiments. Check the palm again after a finger-only change.

After clearance, for finger chatter compare `links.json` with the actual cylinder mass and
the URDF inertial origins in link coordinates. A COM can be in an open slot
or cavity inside the link's convex hull. Check the transformed mesh pieces
and inertia before proposing any correction. In two-way coupling the VBD
proxy mass can differ from the imported link mass. Check the follower error
and measured finger motion during steady commands. Probe `pip.armature`
separately from `eef.armature` while leaving all follower drives passive.

When a slowly moving hand slips against a sticking object, compare the
per-substep displacement with the VBD translation and angular freeze
thresholds. Test a zero translation threshold to disable snapping for
dynamic pairs. Compare the lift peak and end height, drift from closure,
object rotation and contact locations through the transfer. Check settling
on the table again after changing the threshold.

If inertia reduces early drift but the grip still fails, compare damping
at the same inertia. For an ideal PD joint, `2 * sqrt(Kp * J)` is a
starting point for a damping probe. Effective inertia includes the mechanism
and motor. An assumed armature supplies only an estimate. Keep the effort cap
fixed, record the assumption and check for closing lag and hand motion relative
to the cylinder. Test the combination in fresh processes on an unused grasp.
Never infer hardware calibration from a simulation pass.

Use single runs only to explore. For noisy coupled grasps, repeat the same
commands in at least five fresh processes per setting for confirmation.
Inspect failure counts and the worst run. If another replay of the same
configuration fails, keep that evidence and withdraw the recommendation
even when an earlier batch passed. Keep the remaining unused grasps separate.

Measure lift relative to the end of warmup. At the last lift command require
over 50 mm of lift and robot contact. Require continued contact and less than
50 mm peak palm-relative drift across the entire carry. Loss is this peak
drift in metres. A dropped cylinder can touch the robot again when the arm
descends. Neither final contact alone nor a small drift at 0.6 s qualifies.
The last command precedes release, so placement quality is unmeasured.
Check `failure` first. A lift failure means that either lift height or
contact was missing at the lift boundary. Compare `peak_lift_m` and
`peak_lift_index` with `lift_m` to distinguish a failed pickup from a drop
during ascent. Later contact cannot repair it.
For a lost grip, inspect `first_missing_contact_s` relative to the first
carry command. In `trace.npz`, compare `candidate_contacts` with `contacts`
at the end of each command. Only robot–object rows with signed distance
at or below zero count as geometric contact. A positive `min_distance_m`
means all reported pairs are separated. A NaN means there was no pair.
`peak_penetration_m` records the deepest overlap at each sample, or zero
when none is reported. The same field in the metrics is the maximum over
the carry. For excessive drift with contact, inspect `peak_rotation_rad`
and the object track through descent. These distances cannot establish
fingertip force or continuous contact between samples.

After [task-specific writeback](trials.md#task-specific-writeback), verify
the default recording with `python -m examples.sim.atomic_skill.revo1_qpos`
when it was targeted. For another targeted recording, keep its
`--trajectory` argument. In both cases omit `--config` and verify the
effective drives, solver settings, lift, contact and drift through carry.
Keep unrelated trajectories unchanged. Passing `best_config.yaml` manually
only previews a candidate.

## Other examples

Trace setup through the selected sample and host. Use the actual physical
success condition, command mode, contact pair and phase boundaries. Adapt
the [trial interface](trials.md) with a scene-specific observer and readback
of the supported parameter set. Keep overrides local to the trial. The cube
observer cannot score a handover, release or placement.
