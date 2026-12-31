# Repeated Pick and Place

The catalog groups this task under `manipulation/pick_place`. Select
`ur5_rubiks_cube` for the Rubik’s cube asset. Its original
`show-task rubiks_cube_pick_place` lookup and Gym configuration still resolve.

The Task Program repeats cube transfers between two authored target poses. The
configuration directory separates the physical environment, robot deployments,
and expansion settings:

```text
envs/default.yaml       # Default physics scene
envs/newton.yaml        # Newton physics scene and solver settings
task.franka.yaml                # Franka Task Program deployment
task.ur5.yaml                   # UR5 deployment and expansion reference
expansion/repeated_pick_place.yaml
                                # task-facing expansion runtime and overrides
task_program/{program,integration}.yaml
```

The Franka and UR5 deployments use the same Task Program and select the backend through
one environment mapping. The launcher chooses the backend with `--physics`; the
selected environment file owns its `physics` and optional `physics_config`.
Requesting an unavailable backend fails before simulator construction. A task
with one `environment.component` uses `--physics` only to confirm that file's
backend.

The UR10 with the long-finger DH PGC-140-50-M uses the default
`trajectory_open_loop` policy to plan each pick and place at runtime with
inverse kinematics. The policy projects grasp and release effects. Check
the cube's simulated pose after each lift and release to confirm the transfer.
Both deployments reuse the original program and scenes. The DexUni deployment
also enables MuJoCo multi-point contacts during grasp validation so that the
cube rests on a face when generating candidates. For the loaded turn it
reduces the gains on Joint1 and Joint6, leaves the second finger passive
under the mimic constraint and adds rolling friction at the pads. Both
deployments use the full hemisphere of grasp candidates.

| Deployment | Robot component | Physics | Configuration |
|---|---|---|---|
| franka | franka_panda | default or newton | `task.franka.yaml` |
| ur5 | ur5_dh_pgi_140_80 | default or newton | `task.ur5.yaml` |
| ur10_dh_pgc_140_50_m | ur10_dh_pgc_140_50_m | default | `task.ur10_dh_pgc_140_50_m.yaml` |
| ur10_dh_pgc_140_50_m_dexuni | ur10_dh_pgc_140_50_m | newton (DexUni) | `task.ur10_dh_pgc_140_50_m.dexuni.yaml` |
| tianji_marvin | tianji_marvin | default | `task.tianji_marvin.yaml` |
| dexforce_w1_030_pika | dexforce_w1_030_pika | default | `task.dexforce_w1_030_pika.yaml` |
| dexforce_w1_030_pika_dexuni | dexforce_w1_030_pika_dexuni | newton (DexUni) | `task.dexforce_w1_030_pika.dexuni.yaml` |
| dexforce_w1_030_cobotmagic_v100 | dexforce_w1_030_cobotmagic_v100_tabletop | default | `task.dexforce_w1_030_cobotmagic_v100.yaml` |
| dexforce_w1_030_cobotmagic_v100_dexuni | dexforce_w1_030_cobotmagic_v100_tabletop_dexuni | newton (DexUni) | `task.dexforce_w1_030_cobotmagic_v100.dexuni.yaml` |
| so101_follower | so101_follower | default | `task.so101_follower.yaml` |
| so101_follower_dexuni | so101_follower | newton (DexUni) | `task.so101_follower.dexuni.yaml` |
| dual_franka_robotiq_arg2f_140 | dual_franka_robotiq_arg2f_140 | default | `task.dual_franka_robotiq_arg2f_140.yaml` |
| dual_ur10_robotiq_arg2f_140 | dual_ur10_robotiq_arg2f_140 | default | `task.dual_ur10_robotiq_arg2f_140.yaml` |
| dual_ur10_robotiq_arg2f_140_dexuni | dual_ur10_robotiq_arg2f_140 | newton (DexUni) | `task.dual_ur10_robotiq_arg2f_140.dexuni.yaml` |
| dual_ur10_robotiq_arg2f_140_gensim | dual_ur10_robotiq_arg2f_140_gensim | default | `task.dual_ur10_robotiq_arg2f_140_gensim.yaml` |
| dual_ur10_robotiq_arg2f_140_gensim_dexuni | dual_ur10_robotiq_arg2f_140_gensim | newton (DexUni) | `task.dual_ur10_robotiq_arg2f_140_gensim.dexuni.yaml` |
| dual_franka_robotiq_arg2f_140_gensim | dual_franka_robotiq_arg2f_140_gensim | default | `task.dual_franka_robotiq_arg2f_140_gensim.yaml` |

Inspect the available deployments:

```bash
embodichain show-task embodichain.extensions.tasks:repeated_pick_place
```

## Validated Franka pickup

Run the following from the repository root to save the Franka hand's grasp poses
for this cube and use them in the native simulator window.

```bash
task=embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
labels=outputs/grasp-labeling/franka_cube

python -m embodichain affordance label-grasps \
  --gym-config "$task" --output-dir "$labels"

python -m embodichain.lab.scripts.run_task \
  --gym_config "$task" --grasp-labels "$labels" \
  --no-headless --renderer fast-rt --max_episodes 1 --filter-dataset-saving
```

The labeling command finds the Franka hand and its cube target from the
program's PickUp calls. It writes one `<key>.pt` per distinct combination of
mounted hand, scaled object geometry, physical settings, hand commands and
final TCP. Repeated calls with the same key reuse one file.
Each file contains `grasp_pose[N, 4, 4]` in object coordinates and
`variant_pairs[G, 2]`, the label indices for the original and half-turn about
the calibrated TCP's local Z axis. A side that failed physical validation
has index `-1`. Labeling suppresses duplicates in either finger ordering and
prefers a complete pair when it covers the same successful sides.
The per-label `authored_mask` records which retained orientations represent
a successful original trial, including originals mapped to the second column.
Set `task_program.tcp_symmetry: none` in the deployment to plan with original
sides only. The default, `z_roll_180`, considers both sides of the same file.
Keep the keyed filename when moving the file. Regenerate older pose-only files
in a fresh output directory. Each selected label now supplies the tested
`close_qpos` for that grasp, including when expansion selects another branch.
The default target subtracts 10% of the measured maximum jaw gap from
`open_length` and clamps the result to the reachable stroke.
`--grasp-labels "$labels"` finds each required key in the output directory.
It also accepts individual files and multiple paths, including the shell
expansion `"$labels"/*.pt`. A missing key is reported during planning.

For the default cache location, use
`affordance precompute-grasp-cache --gym-config "$task"`
and omit `--grasp-labels` when running the task. This uses the full evidence
file in `~/.cache/embodichain/grasp_annotator_cache/validated/`.

For each placement, PickUp first filters the calibrated TCP +Z against the
requested approach direction. Franka uses a 5° cone around vertical to keep
the fingers clear of the cube during approach. UR5 retains the 20° default.
PickUp ranks grasps that pass
the geometry and clearance checks by contact-frame cost, preserving label order
for equal costs. It checks pre-grasp, grasp and lift in batches of up to 50 TCPs.
By default, groups with a reachable wrist roll nearer to the starting orientation
take priority over groups with only a far roll. Within each tier, geometric rank
determines the order. Within a pair, the nearer reachable side wins, with joint
travel breaking angular ties. Full trajectory planning and the optional approach
collision check can retry the other validated side in the same environment.

To keep grasp quality order and reduce wrist travel, set
`prefer_least_joint_motion_within_pair: true` in the `pick_up` skill options.
For each retained pair with two reachable, physically tested sides, this uses
weighted joint travel from the current posture through pre-grasp to grasp.
A single tested side keeps its pose. To also rank the first
`least_motion_candidates` reachable grasps by travel (default 32), set
`prefer_least_joint_motion: true`.

In `hand_over`, set `pickup_prefer_least_joint_motion_within_pair` for the
hand picking up the object and `receive_prefer_least_joint_motion_within_pair`
for the hand receiving it. Either hand can use joint travel independently.
When the source already holds the object, its attachment stays fixed.
`receive_prefer_least_joint_motion` also reranks the receiving hand's shortlist.
All these options reuse the same paired labels.

## SO101 grasp generation

Both SO101 deployments share `task_program/program.workbench.yaml` and
`task_program/execution_policy.so101.yaml`. Each deployment sets its placement
poses and validator thresholds in `task_program.program.overrides`.

The base faces along world +Y. Both cube stations lie straight ahead, 150 mm
and 254 mm from the base. This lets the five-axis arm pitch the wrist to
match the tilted grasp of the hinged jaw at either station. Keep the stations
on this line when moving the workbench. Default uses a 30 mm pre-grasp
distance to keep the fixed jaw clear during approach. DexUni uses 40 mm
and offsets the TCP by 1.5 mm along the grasp frame's +X axis before
physical validation. This gives the fixed jaw room to pass the cube.

The SO101 deployments use the integrated fixed and rotating fingers, with an
independent contact frame and the source `gripper_frame_link` TCP. GraspKit
generates antipodal candidates for the task's downward approach. The labeler
tests closure and retention before `PickUp` ranks the reachable poses. Run
both stages on CUDA.

```bash
task=extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.so101_follower.yaml
embodichain affordance precompute-grasp-cache --gym-config "$task"
embodichain run-task --gym-config "$task" --device cuda:0 --headless \
  --renderer no-render --filter-dataset-saving --disable-sensor --max_episodes 1
```

For DexUni, run the following from the repository root. The TCP adjustment
changes the cache key, so prepare new labels even if you previously generated
them for this cube. Validation uses the same 0.5 ms MuJoCo step as the task.

```bash
task=extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.so101_follower.dexuni.yaml
embodichain affordance precompute-grasp-cache --gym-config "$task"
embodichain run-task --gym-config "$task" --device cuda:0 --headless \
  --renderer no-render --filter-dataset-saving --disable-sensor --max_episodes 1
```

## Configured trajectory expansion

`task.ur5.yaml` references `expansion/repeated_pick_place.yaml` through its
`expansion.config` field. The expansion file contains the Task Program policy,
scene/affordance/trajectory/visual overrides, runtime recorder events, and the
collection target. The task config remains the only file that selects the
robot and environment.

Each of the three pickups (call indices 0, 2 and 4) can select a grasp branch
and a spatial trajectory variant. The joint-space operators can perturb the
approach and lift phases of the selected pickup.

The trajectory override declares both the joint-space amplitude
(`trajectory.spatial.joint_offset_scale`) and the deduplication tolerance
(`trajectory.spatial.dedup_tolerance`), both as fractions of each joint's
declared range. The tolerance has to stay below the amplitude: at or above it
every proposal counts as a copy of the reference trajectory, and each recipe
would keep the unmodified nominal motion instead of the requested variant.

Prepare the UR5 gripper's grasp labels once, then run the 64-recipe schedule.

```bash
task=embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.ur5.yaml
embodichain affordance precompute-grasp-cache --gym-config "$task"
embodichain run-task --gym-config "$task" \
  --device cpu --headless --seed 7 \
  --output-dir /tmp/repeated-pick-place/expansion \
  --dataset-dir /tmp/repeated-pick-place/datasets
```

`--expansion-profile` replaces the profile selected by the task expansion
file. Collection uses `target_episodes` as the final data count and `num_envs`
as batch capacity. The default sequential policy collects 64 rows in four
batches of sixteen. To check one episode with a trajectory variant on all
three pickups, append `--max_episodes 1 --expansion-recipe-indices 5`. To
compare two grasp branches with the same initial scene and requested trajectory
variants, use `--max_episodes 2 --expansion-recipe-indices 1 5`. Each pickup's
planner diagnostics in `meta/embodichain_episodes.jsonl` record the selected
world-frame TCP poses in `affordance_sample.grasp.selected_poses`. Select the
row matching the episode's `env_id` in the sample's `env_ids`. The legacy
`--expansion-candidate-indices` spelling remains accepted. Explicit recipe
selection requires the list length to equal `collection.target_episodes`.
The selected environment backend provides the same LeRobot recorder for
Default and Newton; the embodiment supplies the recorder's robot metadata.
The recorder writes structured data below `/tmp/repeated-pick-place/datasets`,
the Expansion manifest below `/tmp/repeated-pick-place/expansion`, and the
debug camera videos below `/tmp/repeated-pick-place/cameras`. Each path can be
overridden by its owning config or CLI option (`--dataset-dir` and
`--output-dir` cover the dataset and manifest); the camera path is owned by the
Expansion declaration. The recorder can be filtered for a dry run with
`--filter-dataset-saving`.

The Python showcase remains available for visual debugging and uses the same
`task.ur5.yaml` deployment and referenced expansion config. Both commands write
below the repository's `output/` directory unless `--output-dir` overrides it:

```bash
python examples/expansion/trajectory/repeated_pick_place_expansion_combined.py \
  --task-config embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.ur5.yaml

python examples/expansion/trajectory/repeated_pick_place_expansion_showcase.py \
  --task-config embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.ur5.yaml \
  --candidate-indices 0 16 32 48 --num_envs 16 --seed 7 \
  --device cpu --headless
```

The expansion runtime adds a reset event for the selected candidate and a
synchronous 4×4 camera grid for sixteen environments. Combined expansion with
visual variation requires the configured sensors; use `--disable-sensor` only
with a expansion override that disables visual capture.

The expansion manifest reports the collection boundary separately from the
recipe schedule. `target_episodes` and `committed_episodes` describe the final
dataset size; `batch_count` describes parallel execution; `attempts` includes
failed retries; and the prepare, commit, and discard reset counts describe
reset boundaries. These counters let a run be compared across different
`num_envs` values without treating a batch or a reset as an episode.

The task-local `catalog.yaml` names the robot deployments; the UR5 deployment
also owns its expansion capability.

## Tianji Marvin tabletop demo

The Marvin deployment uses `envs/tabletop.default.yaml`, a 750 mm tabletop and
a 50 mm cube. Its left arm makes three transfers between two tabletop targets;
the right arm retains its initial target. Both arms inherit the shared compact
ready pose from the Marvin embodiment. The tabletop program and Marvin
integration select verified Pick/Place effects, with stable-object checks and
a 40 mm final position tolerance after every placement. The 25 mm release
clearance has its own attachment/release hysteresis, so an open hand and the
measured drop onto the support are observed before retracting.

Run without creating a training dataset:

```bash
python -m embodichain run-task \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.tianji_marvin.yaml \
  --headless --viser --renderer hybrid --seed 0 --max_episodes 1 --filter-dataset-saving
```

Use `--no-headless` without `--viser` for the native simulation window. The
shared Marvin embodiment owns the gripper-frame and drive calibration. The
robot preset preserves source inertials. This embodiment explicitly supplies
simulation-calibrated mass/inertia overlays with an assumed 1000× scale of the
pinned URDF entries; its source units are not manufacturer-confirmed. The
simulation retains gravity and physical gripper contacts.

Sensor-enabled runs expose `cam_left_wrist` and `cam_right_wrist`, each with
640×360 RGB and aligned ideal depth. The robot preset owns their
D405-equivalent nominal optics and mesh-estimated mounts; these are simulation
defaults, not hardware calibration. Add `--disable-sensor` to skip acquisition.
Dataset recording remains controlled separately by `--filter-dataset-saving`.

## W1 and ARG2F-140 workcells

Select a deployment for the complete robot/tool/workcell combination. A matching
`dual_arm_parallel_gripper` contract identifies capabilities; it does not qualify
a different robot's base position, grasp offset or workspace.

- Both W1 V030/Pika deployments use the left arm and solve IK from the cube's
  current pose on each pickup. The top grasp is defined relative to the cube,
  so neither deployment needs a grasp cache. Both retain the native hand
  commands and 8 N drive limit. Each pickup must lift the cube at least 4 cm.
  Each placement must finish within 2 cm of its target and 15 degrees of upright.
  The DexUni deployment enables the mimic stabilizer so the second finger
  follows the first during closure. It adds 0.05 kg·m² of armature to the
  rotary arm joints only. The MuJoCo solver uses 32 substeps per 10 ms step
  and four physics steps per command, preserving the 25 Hz control rate.
- W1 V030 with CobotMagic V100 uses the same workbench, left-arm IK policy and
  three-round program as W1/Pika. Each V100 TCP lies at the fingertips,
  143 mm from the flange. The top grasp places the TCP 5 mm below the live
  cube center, leaving about 20 mm of table clearance. Each finger has a
  10 N effort limit. The Newton deployment uses the same armature and mimic
  settings as W1/Pika on MuJoCo. The separate V100 component for MPM tasks
  keeps its own control profile.
- `task.dual_franka_robotiq_arg2f_140.yaml` selects a worktable and fixed arm-base
  supports matching the frozen robot installation.
- `task.dual_ur10_robotiq_arg2f_140.yaml` places the base on 40 cm supports and
  starts with the elbow-up branch. This avoids the table intersections of the
  floor-level, elbow-down validation layout. No joint limit, drive gain or
  hand TCP is changed.
- `task.dual_ur10_robotiq_arg2f_140_gensim.yaml` uses the same workcell and
  expert path. `DualArmRobot` composes the registered `URRobot` UR10 arms and
  Robotiq 2F-140 grippers; the component retains GenSim zero friction/armature
  and the model's 150 mm grasp-search opening.
- `task.dual_franka_robotiq_arg2f_140_gensim.yaml` installs the GenSim Panda
  assembly over the workbench supports. `DualArmRobot` composes the registered
  `Franka` FR3 arms and Robotiq 2F-140 grippers. The component preserves the
  source's 0.741 rad seventh-joint pose; the arm preset supplies FEP IK and arm
  drive, and the gripper preset supplies the 200 mm TCP. Explicit hand geometry
  remains in the skill profile.

The ARG2F-140 deployments share a known-cube grasp selection and program,
with independent physical environments and robot placement. The object-frame
pose selects a center top grasp with surface clearance; it is not an extra
hand-frame conversion. All use a 25 Hz control clock and position/velocity
controller targets. On Default, the UR10 deployments split each 400 Hz simulation
step into two native steps for 800 Hz contact integration (32 per command).
This reduces cube displacement during closure with the V5 arm dynamics.
The Franka deployments retain 400 Hz contact integration.

For Newton, select `dual_ur10_robotiq_arg2f_140_dexuni` or
`dual_ur10_robotiq_arg2f_140_gensim_dexuni`. Both use DexUni with MuJoCo and
the same robot and program as their Default counterparts. The shared
`envs/dual_ur10_robotiq140.dexuni.yaml` enables torsional friction on the cube
and runs four 10 ms simulation steps per command with 32 MuJoCo substeps each.

`sequential_ik_verified.yaml` seeds each keyframe from its preceding solution and
retimes to the existing velocity/acceleration limits. This avoids the large
lateral FK bow of an independently seeded sparse joint-space approach. It does
not assert continuous Cartesian-line or swept-collision certification.

Run an expert and separately replay its stored controller actions when qualifying
a deployment. Keep the segment lift, placement and upright validators enabled.
