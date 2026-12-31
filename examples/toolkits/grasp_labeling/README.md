# Physically validated grasp labels

The example pairs the registered CobotMagic V100 gripper
with the registered `CoffeeCup/cup_translated.ply` mesh. The YAML sets the cup's
mass, friction, scale, collision mesh and support axis. The registered hand
supplies its TCP and open/close commands. The example overrides hand stiffness
(200) and maximum effort (30). Sampling, validation and pose NMS use their
defaults. Run from the repository root with the PhysX/CUDA environment active.
Both `label-grasps` and `affordance label-grasps` accept the same arguments.

```bash
python -m embodichain affordance label-grasps \
  --config examples/toolkits/grasp_labeling/cobotmagic_cup.yaml \
  --output outputs/grasp-labeling/cobotmagic_cup.pt
```

The compact file contains a dictionary of aligned CPU tensors. The
`grasp_pose` tensor has shape `[N, 4, 4]`. Each matrix gives the gripper TCP pose
in the object's frame, with translation in metres. To express a grasp in a
scene, left-multiply it by the object's current world pose.

```python
import torch

labels = torch.load("outputs/grasp-labeling/cobotmagic_cup.pt", weights_only=True)
object_from_tcp = labels["grasp_pose"]
contact_width = labels["open_length"]  # [N], metres
target_gap = labels["target_gap"]      # [N], unloaded pad gap in metres
close_qpos = labels["close_qpos"]      # [N, D], columns follow labels["joint_names"]
```

## How the hand closes

The default `closing_mode` is `open_length`. Each sampled width is the distance
between a pair of points on the object. The validator measures the opposing
collision surfaces of the two pads along the calibrated contact-frame X axis.
It maps the requested gap to the native joints using the hand's closing stroke,
including revolute links and mimic joints. The configured `max_opening_width`
remains a sampling limit.

For a hand with an 80 mm open gap and a 50 mm sampled width, the default
`preload_ratio` of 0.1 gives a 42 mm target gap. The controller keeps sending
the corresponding position target through lift and hold. Contact can prevent
the pads from reaching that gap. The resulting force depends on the drive
and contact settings. The preload ratio alone cannot guarantee a force.

Use `--preload-ratio` with a fraction in [0, 1] or set `preload_ratio` in the
standalone YAML. With `--closing-mode fixed` the validator uses the configured
`close_qpos` for all candidates. Fixed labels omit `target_gap`, `gap_range`,
`saturated`, `calibration_fingerprint` and `target_digest`. Both modes record
the tested native hand command per label, with prismatic joints in metres
and revolute joints in radians. Reuse that command directly when replaying a label.

The width-based mode skips candidates outside the physical opening range.
When only the preload would exceed travel, the command stops at the minimum
reachable gap and `saturated` marks that row. The label file keeps the original
contact distance and the tested command from the same NMS representative.
Before ranking, the planner verifies `target_digest` against the job key and
the ordered pose, width, gap and command rows. Regenerate older labels and
checkpoints in a fresh output directory.

## Sample a smaller set

For a quick end-to-end check, run a smaller budget in a separate output.

```bash
python -m embodichain affordance label-grasps \
  --config examples/toolkits/grasp_labeling/cobotmagic_cup.yaml \
  --stable-poses 3 --max-drops 12 --directions 4 --candidates-per-direction 4 --sample-count 2000 \
  --num-envs 4 --output outputs/grasp-labeling/cobotmagic_cup_quick.pt
```

The full example releases the cup 5 cm above the table. With
`sampling.support_up_axis: [0, 0, 1]` the cup's local +Z points toward its
rim. Initial rotations target upright, side-lying and inverted supports with
random tilt and yaw. The **settled** inclination determines the mode (within
45° of vertical for upright or inverted). For other objects, omit the axis to
sample uniform random rotations. Settled poses are then grouped by the table
normal in object coordinates and the centroid of the measured object/table contact
points, transformed into that same frame. The selection distributes the
budget across observed modes and regions, then favors distinct rotations within
them. A mode must settle in physics to enter the dataset.

The default budget keeps up to five placements at least 20° apart from 100
drops. From 64 upper-hemisphere viewpoints the hand travels toward the object.
Each placement and direction receives up to 100 candidates from 20,000 sampled
rays. The grasp contact-frame approach must be within 5° of its requested direction.

Drops use up to 100 arenas here. Validation packs candidates across directions
and placements into 2,400 arenas. Each row restores its own frozen object pose
and starts with open fingers. Only the final partial batch needs padding.
On a smaller GPU, add just `--num-envs 128` to the full command to run
at most 128 validations at once. The five-placement, 64-direction,
100-candidate-per-direction budget stays the same.

## Configure another mesh or hand

Pass `--mesh path/to/object.obj` and `--gripper-urdf path/to/hand.urdf` to
override the example assets. With a catalog model and no URDF override, the CLI
uses the model’s standalone hand, including its mesh paths and mount calibration. CLI paths resolve from the current directory.
YAML paths resolve relative to the YAML file or via the EmbodiChain data registry.
The `rigid` section uses `RigidObjectCfg` units and supports `body_scale`,
`attrs.mass_props`, `attrs.material_props` and `shape.collision`.

For another catalog hand, set `gripper.model`, supply its matching standalone
URDF, and update or omit the per-hand overrides. For an unregistered
parallel-jaw URDF, replace `model` with a `description` mapping containing
`model_id`, `root_link`, `collision_links`, `pad_links` (left and right),
`root_from_contact_frame`, `min_opening_width` and `max_opening_width`.
Set `root_from_tcp`, `open_qpos` and `close_qpos` alongside `description`.
Both commands must cover every moving hand joint, including mimic followers.
For width-based trials, the open-to-close direction defines the synchronized
stroke up to the first joint limit or pad contact.

Both output modes save frozen placements, candidate poses and trial outcomes
in a sibling `.checkpoints` directory. Add `--resume` to the same command after
an interruption or incomplete contact observations. To produce the other output
format after a run has completed, choose a new output path. Successful candidates
are sorted by generator cost and deduplicated across placements in the object frame
(3 mm, 5 degrees by default). A completed run with zero successes saves an empty
`[0, 4, 4]` grasp tensor.

## Validate a supplied TCP

`GraspValidator.validate` takes one object-from-TCP matrix per arena. All
translations are in metres. To replay a labeled grasp, save the evidence with
`--save-evidence` and use the recorded table placement for that TCP. A different hand
calibration, object scale, friction or mass changes the physical experiment.
This standalone example checks two top-down poses on a small block.

```python
import numpy as np
from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.lab.sim.affordance.grasp.grasp_validation import GraspValidator

block = RigidObjectCfg.from_dict({
    "uid": "block",
    "shape": {"shape_type": "Cube", "size": [0.065, 0.065, 0.12]},
    "init_pos": [0, 0, 0.061],
    "attrs": {
        "mass_props": {"mass": 0.015},
        "material_props": {"static_friction": 0.99, "dynamic_friction": 0.97},
    },
})
validator = GraspValidator(block, "FrankaPandaHand", num_envs=2, physics="default")
try:
    tcp = np.tile(np.diag([1., -1., -1., 1.]), (2, 1, 1))
    tcp[:, 2, 3] = 0.035
    tcp[1, 0, 3] = 0.15  # Deliberate miss.
    for result in validator.validate(tcp, open_length=[0.065, 0.065]):
        print(result["status"], result.get("failure_stage"), result.get("hold"))
finally:
    validator.close()
```

Calling `validate(tcp)` without widths retains the fixed-command behavior.
With widths, pass one distance in metres per arena. Use `validator.calibration`
to inspect the physical opening curve before running trials.
Set `headless=False` to watch arena 0. Use `restore_placement(T)` before
`validate` to replay one recorded table pose across all arenas, or pass a
tensor of shape `[num_envs, 4, 4]` for mixed placements. To acquire resting
poses yourself, initialize with `settle_on_init=False`, call `drop_objects`
with object-to-arena rotations, then restore its supported, settled results.
Passing `return_support_centers=True` also returns the object-frame centroids
of the contacts measured on the table at the end of each drop.

A trial approaches, closes, lifts 10 cm, optionally travels 3 cm out and back
along arena +X and +Y, and holds for three seconds. The target must clear the
table by at least 2 cm, maintain pad contact without table contact throughout
each scored window, and have both pads touching at the end of that window.
Set `physics="default"` for GPU PhysX or `physics="newton"` for DexUni.
For AlohaMini and SO101Follower, remove explicit `two_way` overrides from
older Newton hand files. These hands require `pure_mujoco`. Automatic
coupling lets the hand and rigid object share the MuJoCo solve.
The result identifies the first failed phase. Incomplete sensor observations
are retried on resume. A pass records a particular simulated trial. Retain the
measurements when comparing borderline grasps or different backends.

## Inspect validation evidence

To save placements and per-trial measurements, run the CLI
with `--save-evidence` and a separate output path.

```bash
python -m embodichain affordance label-grasps \
  --config examples/toolkits/grasp_labeling/cobotmagic_cup.yaml \
  --save-evidence --output outputs/grasp-labeling/cobotmagic_cup_evidence.pt
```

```python
import torch

labels = torch.load("outputs/grasp-labeling/cobotmagic_cup_evidence.pt", weights_only=True)
opening_m = labels["open_length"]                    # [N], antipodal contact-point distance
placement = labels["object_pose_index"]              # [N], placement of each retained grasp
arena_from_object = labels["object_pose"][placement]
arena_from_tcp = arena_from_object @ labels["grasp_pose"]
directions = labels["approach_direction_world"]      # [N, 3], inward unit vectors
```

During validation the hand starts at `open_qpos` and closes towards the
selected row of `close_qpos`. Each retained grasp passed in its indexed placement.
The evidence file records `physics`, `engine_version`, the mounted `root_from_tcp`,
`sampling`, and each placement's `support_mode`, `support_region`,
`support_normal_object` and measured `support_center_object`. Every completed
candidate has a row in `trials`, including failures and poses suppressed by NMS.
Use the trial's own TCP and placement when replaying a suppressed pose.

```python
t = labels["trials"]
k = 0  # First retained label in a nonempty result.
members = (t["label_index"] == k).nonzero().flatten()
rep = labels["representative_trial_index"][k]
tested_arena_tcp = labels["object_pose"][t["object_pose_index"][members]] @ t["poses"][members]
print(labels["quality_fields"], t["hold"][members], t["disturbance"][members])
print(t["widths"][rep], t["direction_index"][rep], t["candidate_index"][rep])
```

The quality columns are maximum gripper-relative COM slip (mm), maximum
gripper-relative object rotation (degrees), and fraction of samples with
bilateral pad contact. Values are relative to the start of each window.
An unreached or disabled window has NaN measurements. `failure_stages` decodes
the integer stage. An infeasible width is recorded as `opening` with
`arena_index == -1`. Failed trials have `label_index == -1`. Each passing trial
references its first greedy cost-ordered NMS representative. An NMS group can
contain trials from different placements. `arena_index` identifies the
physical row of the measurement. `run_stats.real_trials / run_stats.arena_slots`
measures validation-slot utilization for the current invocation, including retries
in that invocation. The CLI prints wall time through the final file write. The per-mode
`run_stats["support_coverage"]` counts placements, tested candidates, passes
and retained representatives.

## Use labels with a Task Program

Use `label-grasps --gym-config "$task" --output-dir "$labels"` to create
portable pose files for a deployment. The command discovers the mounted hand
and target used by each sampled-grasp call in the Task Program. The scaled
target mesh, physical settings, effective hand commands, closing policy and final TCP
determine the cache key. Calls with the same key share one file. Configure
`closing_mode` and `preload_ratio` on the deployment's grasp generator or in
its per-hand `grasp_pose_generator_overrides`. Generate fresh labels after
changing the policy. Earlier files with widths alone lack the tested commands.
For a task-bound cohort, labeling follows the program selected by
`expansion.trajectory.program`. When a `HandOver` with `release_at_target: false`
continues an existing hold, only the receiving hand needs a new grasp label.

Pass the output directory to `run-task --grasp-labels "$labels"`. At each
pick, the planner finds the matching key in that directory, transforms the
stored object-local TCPs using the object's current pose and checks reachability.
To select individual files, supply their paths or use `"$labels"/*.pt`.
The [Franka example](../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/README.md#validated-franka-pickup)
shows both commands. A standalone `--config` export with a freely chosen
filename has no deployment key.

### Record a grid of cached grasps

From the repository root, add `--record-video` to record the deployment's
grasps. The command reuses matching pose files in `"$labels"` and generates
any missing ones. All `.pt` files are ready for `run-task` before recording
starts. The videos are saved in `"$labels/videos"`.

```bash
task=embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
labels=outputs/grasp-labeling/franka_cube
python -m embodichain label-grasps --gym-config "$task" --output-dir "$labels" --record-video
```

For each gripper, target and cache key, the recorder keeps the first 64 cached
poses that match a requested task approach, in file order. It compares the
gripper axes and approach directions in the same frame. World-space directions
stay fixed. Slide and OpenDoor link-local directions rotate with the target
in each replay placement. The recorder replays each cached pose with its tested
closing command and the object in its settled placement. CoordinatedPickment
uses each hand's search directions, including the lateral and diagonal alternatives.

The preview first checks that the calibrated closing axis is within the
generator's angular tolerance of perpendicular to the requested approach.
It then applies the contact-frame +Z and TCP +Z limits used by the skill.
For AxisAlign, only the closing-axis check and any configured contact-frame cone
apply. For a PickUp without a signed approach cone, the preview uses the mounted
generator's `approach_deviation_angle` as its contact +Z cone. In the Franka
example this selects approaches within 30° of world down. Multiple calls sharing
a cache can contribute directions to the same video. If fewer than 64 poses
match, the remaining tiles stay black. The command reports pairs with zero matches.

The labeling command resolves the deployment and cache keys under NoRender.
Once all label files are available and the discovery world has closed,
a fresh Python process initializes FastRT. It reads the exact label paths
and uses the scaled target mesh, mounted hand URDF and physical settings
passed by the discovery process. Each pair runs one `GraspValidator`
batch. Each arena has its own
128 × 128 RGB camera. Every 40 ms of simulation time, the recorder tiles the
64 views in row-major order and streams a 1024 × 1024 frame to FFmpeg.

Repeated runs add a number to the filename. Use `ffplay` to play any printed
MP4. On Linux without a display, the recorder defaults SDL to `offscreen`.
An explicitly set `SDL_VIDEODRIVER` takes precedence. Recording requires
DexSim FastRT offscreen rendering with DLSS and FFmpeg with libx264.
The example below selects the Franka deployment and label directory shown
above. Pass `--gym-config` or `--output-dir` to override either default.

```bash
python examples/toolkits/grasp_labeling/record_video.py
```

Python callers can pass individual keyed files to
`embodichain.lab.sim.affordance.grasp.visualization.visualize_grasp_labels`.
Pass an empty label sequence to replay the built-in full-evidence cache using
each grasp's recorded object placement.

## Precompute the atomic-skill planning cache

To use the default cache, precompute the deployment's grasp labels from the
checkout before the first planning call. The command uses the same Task
Program calls and prints the paths of the full evidence files in
`~/.cache/embodichain/grasp_annotator_cache/validated/`.

```bash
python -m embodichain affordance precompute-grasp-cache \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
```

For a standalone host, resolve the invocation once, prepare its labels, and
pass the same request to the planner:

```python
from embodichain.lab.sim.atomic_skills import prepare_grasp_request

request = engine.resolve(invocation)
paths_by_hand = prepare_grasp_request(request, engine.grasp_pose_generators, context)
plan = engine.plan_request(request, context)
```

Both preparation paths use the same cache identity as planning. A cache miss
during planning reports the missing key and the preparation command. The
standalone CLI writes the dataset at `--output`. The Python `label_grasps()`
function defaults to the full evidence format, which the deployment cache also uses.

## Historical CobotMagic cup reference with fixed commands

One seed-0 run with the original fixed closing command on an RTX 5090 D v2, GPU PhysX,
DexSim 0.6.0, and four CPU math threads gave the following coverage. Each NMS
representative is counted under the placement of its tested TCP.

| Settled support | Placements | Tested TCPs | Passed physics | NMS representatives |
| --- | ---: | ---: | ---: | ---: |
| Upright | 2 | 8,909 | 8,632 | 6,890 |
| Side-lying | 2 | 7,048 | 6,926 | 5,695 |
| Inverted | 1 | 4,741 | 4,708 | 3,904 |
| Total | 5 | 20,698 | 20,266 | 16,489 |

All 100 drops settled. Nine batches of 2,400 validation arenas assigned
20,698 of 21,600 slots to real candidates (95.82%). The CLI took 146.38 s
from process start to exit (112.65 retained labels/s). Scene setup through
writing the final tensor took 127.35 s (129.48 retained labels/s).

A separate three-arena replay used the first retained placement of each cup
mode and its first passing, first failing and last passing TCP in trial order.
All nine restored transforms matched their recorded placements to within
4.8e-7 maximum absolute matrix-element error. Mixing placements while keeping
each TCP in its original arena reproduced all nine pass/fail outcomes and
failure stages. Repeating the grouped run also matched all nine. A second
mixed layout that reassigned arenas matched eight pass/fail outcomes and seven
failure stages. One previously passing TCP failed on lift, and one failed TCP
stopped during disturbance instead of lift. These numbers describe individual
physics observations for this backend and run.
