# Dexterous grasp generation and validation in GraspKit

A grasp pairs a tool center point (TCP) pose with a specific finger posture.
Given a closed object mesh, a hand URDF and a calibrated hand configuration,
GraspKit generates these pairs without starting a simulator. A separate
physics trial tests whether the hand can lift, shake and hold the object.
The UR10 + Revo1 example then uses one validated pair to pick up and place
a free object.

The key invariant is **one candidate ID per proposal within each object row**.
Keep that ID with the pose, joint commands, contacts and measurements through
ranking, batching, export and replay. A successful standalone trial establishes
retention under the tested conditions. Arm reachability, transport and release
need their own checks.

## 1. Run the complete example

Run in a configured `py312` workspace with CUDA, Newton/DexUni and the
robot extensions. The example samples and validates fresh candidates before
constructing the arm scene.

```bash
conda activate py312
embodichain run-example sim/atomic_skill --skill place --gripper revo1
```

The default input is an upright cylinder. Pass `--object cube`, `--object box`
or `--mesh PATH` to change the input geometry. The arm attempts to lift,
move 12 cm along world +Y, release, withdraw and observe the object for 1.2 s. Use
`--skill pickup` for a lift followed by a 1.2 s hold. Add
`--headless --renderer no-render` for an unattended run or `--save-video`
with a renderer for a 50 fps recording. Use `--output-dir` to separate runs.

[The skill sequence](../../examples/sim/atomic_skill/revo1.py) uses
[the gripper configuration](../../examples/sim/atomic_skill/revo1_gripper.py)
and [the mesh scene](../../examples/sim/atomic_skill/_revo1_scene.py).
Section 5 explains how they consume the validated row.

## 2. Generator contract

[DexterousGraspPoseGenerator](../../embodichain/toolkits/graspkit/dex_grasp/pose_generator.py)
is a separate, lazily loaded GraspKit service. It reuses
[AntipodalSampler](../../embodichain/toolkits/graspkit/pg_grasp/antipodal_sampler.py)
for object-local point pairs. The hand calibration determines the palm pose
and TCP offset. The parallel-jaw generator and its width-based validation API
remain unchanged.

The caller resolves the URDF and supplies the [hand and search configurations](../../embodichain/toolkits/graspkit/dex_grasp/config.py).
The generator validates both and builds the hand once. The `dex-grasp`
extra supplies the geometry dependencies. Geometry queries run on the CPU in
double precision and candidate tensors return on the object pose tensor's device.

```python
from embodichain.toolkits.graspkit.dex_grasp import (
    DexterousGraspPoseGenerator,
    DexterousGraspPoseGeneratorCfg,
)

generator = DexterousGraspPoseGenerator(
    hand_urdf=hand_urdf,
    hand_cfg=hand_cfg,
    algorithm_cfg=DexterousGraspPoseGeneratorCfg(
        hull_count=4,
        contact_tolerance_m=1e-6,
    ),
)
batches = generator.get_grasp_candidates(
    mesh_vertices=vertices,
    mesh_triangles=triangles,
    obj_poses=world_from_object,
    approach_direction=approach_world,
)
rows = batches[0]
target_qpos = generator.preload_targets(rows, ratio=0.1)
```

Supply finite object-local vertices `[V, 3]` in metres, integer triangle
indices `[F, 3]` defining a closed outward-oriented solid, rigid transforms
`[B, 4, 4]` and a world approach direction `[3]` or `[B, 3]`. To try several
directions per pair, pass `[1, K, 3]` (shared) or `[B, K, 3]`. Angles are in
radians. The optional `obj_longest_axis` and `is_positive_part` select a
projected half of the object for candidate queries.

| Method | Result |
|---|---|
| `prepare_mesh` | Cache the target and return local point pairs `[P, 2, 3]`. Queries also prepare the mesh on demand. |
| `get_grasp_candidates` | One `DexterousGraspCandidates` per object pose, with `K` ranked rows and diagnostic counts. A valid query can return zero rows. |
| `get_valid_grasp_poses` | Per object, return world TCPs `[K, 4, 4]`, first-contact joint positions `[K, D]` and costs `[K]`. Validity here is geometric. |
| `get_best_grasp_poses` | Return a success mask `[B]`, world TCPs `[B, 4, 4]` and joint positions `[B, D]`. Exclude failed rows with identity and zero placeholders before simulation. |

### Frames and row alignment

`A_from_B` maps coordinates in B into A. For every row,

```text
object_from_tcp = object_from_palm @ palm_from_tcp
poses           = world_from_object @ object_from_tcp
```

- `candidate_ids` holds the original proposal IDs. `preshape_id` identifies
  the starting template, `top_down` marks the top branch of a mixed search
  and `costs` orders candidates from lowest to highest.
- `pregrasp_qpos` and `qpos` hold the open and first-contact postures in
  `joint_names` order. `qpos_full` includes the mimic followers in
  `full_joint_names` order. Match commands and readings by joint name.
- `contact_mask` selects valid entries in `contact_points`, `contact_hand_points`,
  `contact_normals`, `contact_link_ids` and `contact_gaps`. Both nearest points
  are in the object frame. Normals point from the hand toward the object.
  Link IDs index `link_names`.

## 3. From point pairs to finger contacts

### Hand model

`DexterousHandCfg` defines the palm, TCP and contact frames, active joint order,
closing groups, preshapes, contact regions and self-collision exclusions.
Each group owns its drivers and all links they move. Joints sharing a driver
must stop together. Each template gives a starting value and signed closing
direction per active joint. A group scales its stroke by `travel`. Ungrouped
joints stay fixed during closure.

[HandFK](../../embodichain/compute/kinematics/hand.py) resolves URDF mimic
chains into `q_full = A @ q_active + b` and tightens driver limits to respect
the followers. It checks names, cycles and limits before evaluating link
transforms. The FK model expands all joints explicitly. The simulator uses
the original URDF couplings.

The [Revo1 right-hand preset](../../extensions/src/embodichain/extensions/robots/brainco/revo1/grasp.py)
places the TCP at `right_hand_base`. The [open-hand sampler](../../embodichain/toolkits/graspkit/dex_grasp/_preshape.py)
holds each flexion coordinate at the limit opposite its closing direction.
It sweeps one bounded zero-stroke coordinate, `RIGHT_HAND_THUMB2` for this
hand, on a grid of at least 181 values. It uses FK and the hand's existing
self-collision checks to select up to eight evenly spaced feasible samples by
default. The thumb base stays fixed through closure. Four PIP followers use
the multipliers and offsets in the URDF.

Each sampled posture retains the calibrated palm alignment. When the first
of two required groups consists of one tip and pad normals are available,
the sampler estimates an additional alignment from FK at 65 points on the
nominal closing arc. It pairs the first pad with the nearest one or two
opposing pads and estimates the closing axis from their separation and
inward normals. The projected gap closest to the mean of the hand's span
limits supplies a midpoint and frame. Degenerate frames are skipped. The
two alignments share a pregrasp qpos but have separate `preshape_id` values.
Both are evaluated against the object by the same contact solver. The hand
calibration and sampled postures are independent of object identity.

### Geometric search

1. **Prepare collision geometry.** The [hand loader](../../embodichain/compute/geometry/_hand_collision.py)
   applies collision origins and scales to meshes and supports boxes, cylinders
   and spheres. It preserves existing convex components in source order.
   CoACD decomposes the nonconvex portion of each mesh into four pieces by
   default. If it returns fewer, the loader bisects the largest pieces while
   preserving their union. The target retains its original triangle surface
   in a bounding volume hierarchy for distance and final contact queries.
2. **Seed the palm.** [Proposal generation](../../embodichain/toolkits/graspkit/dex_grasp/_proposals.py)
   combines the pair midpoint and axis with the approach direction or a side
   axis, rejects degenerate frames and samples calibrated rotations and offsets.
   The Revo1 tutorial splits the draws between side and top approaches or
   tries all explicit directions for each draw. It selects the upper half
   within 18 mm of the center. The calibrated hand pivots about the pair
   axis with one open posture per draw. The solver checks each orientation
   along the 8 cm approach, reserving 2 mm of open-hand object clearance
   and 2 mm above the support plane.
3. **Close each group to first contact.** With the palm fixed, the
   [contact solver](../../embodichain/compute/geometry/dexterous.py) advances
   `q_g = q_pre,g + α Δq_g`. Bounding boxes prune distance queries. For a gap
   `d` and displacement bound `L`, advance to `min(1, α + 0.9 d / L)`.
   The bound sums angular travel times downstream radii and linear travel.
   This reduces the risk of stepping through thin objects. Freeze each group
   at a positive gap within tolerance. Reject initial overlap, a blocked
   fingertip or exhausted search budget. A finger that reaches the end without
   contact stays at its pregrasp position and receives no preload.
4. **Recheck the whole hand.** Verify contacts against the original triangle
   surfaces and test the nearest points and normals in each tip's local frame.
   Each `required_tip_groups` entry must contain a contacting tip. Leaving this setting
   empty keeps the all-tip default. Revo1 requires the thumb and at
   least one other fingertip. Check self-collision
   and support clearance at 33 samples from open to contact by default.
   These checks are discrete. Housing exclusions apply only to hand self-collision.
5. **Rank and deduplicate.** Score approach alignment and normalized distance
   from the object center. Apply stable sorting and suppress a duplicate only
   when translation, rotation and joint positions are all close. Keep the
   lowest-cost rows up to `max_candidates`.

## 4. Standalone physics validation

[GraspValidator.for_dexterous_hand](../../embodichain/lab/sim/affordance/grasp/grasp_validation.py)
mounts the hand on a three-axis translation stage. Supply the dynamic object,
URDF, palm link, active joint names, frame calibrations, drive parameters and
two disjoint, nonempty groups of contact links. Revo1 uses the thumb against
the other four fingers. Contacts may move between links within a group.
Palm contact is recorded separately.

`validate_joint_targets` takes `object_from_tcp[N, 4, 4]`, three `[N, D]`
joint commands and their names. Each arena starts from a settled object
and an independently reset hand with expanded mimic values and zero velocity.
Only independent hand joints receive finger commands. A final partial batch
returns exactly the submitted rows.

| Value | Meaning |
|---|---|
| `pregrasp_qpos` | Starting posture during approach. |
| `contact_qpos` | Generator `qpos` at geometric first contact. |
| `target_qpos` | Drive target through lift, disturbance and hold. Add `ratio × preload_scale × signed full stroke` to contact and clamp at the closing endpoint. At ratio 0.1, nominal Revo1 increments are `[0.12, 0, 0.105, 0.03, 0, 0]` rad. |
| `measured_qpos` and `measured_qpos_full` | Actual active and full joint readings paired with simultaneous palm and object poses. Contact can prevent a joint from reaching its commanded target. |

The tutorial runs 620 steps at 100 Hz. Both closing segments use the quintic
smoothstep `10t³ − 15t⁴ + 6t⁵`.

| Phase | Steps | Motion and evidence |
|---|---:|---|
| Approach | 60 | Advance 8 cm along contact-frame +Z. Record early hand-object contact. |
| Close and settle | 32 + 8 + 20 | Move from open to contact, add preload, then hold the target. Record the closing contacts. |
| Lift | 80 | Move 10 cm along world +Z. At the endpoint require 2 cm or more object clearance, no support contact and at least one contacting group. |
| Disturbance | 4 × 30 | Move 3 cm along world +X and back, then +Y and back. Maintain the lift conditions throughout and require both groups at the endpoint. |
| Hold | 300 | Keep the stage still for 3 s under the same retention conditions as the disturbance. |

The validator checks both actor orders for hand-support contact every step.
Any such contact rejects the trial and records the first affected phase.
Missing or nonfinite observations yield `status="missing"`. Both backends
use measured positive impulses. Newton also accepts nonpositive contact
distances when impulses are unavailable. Early hand-object contact, slip
and relative rotation are diagnostics.

At the end of close, lift, disturbance and hold, the validator records
`inverse(world_from_object) @ world_from_palm` and applies `palm_from_tcp`
to obtain the measured TCP pose. This lets callers compare the commanded
grasp with the actual held grasp after the object has shifted.

### Generate, inspect and export

The [tutorial](../../scripts/tutorials/grasp/dexterous_grasp_generator.py)
uses a cylinder 44 mm in diameter and 140 mm tall by default. It also accepts
a 40 × 35 × 140 mm box, a 44 mm cube or `--mesh` in metres. The Viser viewer displays
candidate frames, contact points and normals, open-to-contact FK and measured
trajectories. Use `--geometry-only` to inspect candidates without physics.

```bash
python -m scripts.tutorials.grasp.dexterous_grasp_generator \
    --headless --object cylinder --count 96 --seed 19 --num-envs 24 \
    --out outputs/cylinder
python -m scripts.tutorials.grasp.dexterous_grasp_generator --replay outputs/cylinder
```

- `candidates.npz` contains the mesh, names, geometric candidates, commands
  and available replay traces keyed by original candidate ID.
- `trials.json` contains configuration, mesh and URDF provenance, seed,
  physics settings and per-candidate outcomes, including failures.
- `validated.npz` contains only rows with complete evidence and successful
  trials. It preserves the original commands alongside the end-of-hold
  `measured_object_from_palm`, `measured_object_from_tcp`, `measured_qpos`
  and `measured_qpos_full`. A physics run can produce an empty success set.
  Geometry-only runs omit this file.

## 5. From a validated row to arm motion

The example runs the headless generator and validator in a separate process
with a fresh output directory. The default budget is 96 pair and preshape
draws with three rotations each. At most 32 distinct ranked rows proceed
to physics by default (`--max-candidates`). The
`--grasp-count` and `--seed` options control sampling. The same rules apply
to every mesh. To replay a saved run, specify `--grasps` with its companion
candidate archive and trial records. The loader matches the selected palm
pose, pregrasp, contact, preload and hold measurement to the original
validation trial and checks the hand URDF and object mesh. It rejects missing
evidence, table contact or a failed lift, disturbance or hold. The first
passing row in cost order is selected unless `--candidate-id` names another
passing proposal. An empty set stops before the robot scene is built.

```bash
embodichain run-example sim/atomic_skill --skill place --gripper revo1 \
    --grasps outputs/cylinder/validated.npz \
    --headless --renderer no-render
```

1. **Bind the gripper.** The UR10 (optional UR5) mount and IK solver use the same flange-to-palm
   transform. The `arm` group moves the palm TCP. The `eef` command profile
   maps `open`, `contact` and `grasp` to the row's three commands by joint name.
   Mimic followers remain passive. The validation stage and mounted hand
   share Newton mimic constraints, or hard coupling on explicit PhysX runs.
2. **Pick up.** `GraspGoal` identifies the target. `PickUpOptions.fixed_object_to_eef`
   takes the commanded `object_from_tcp`. The arm approaches from 8 cm away,
   closes with `hand_interp_steps=40` and `preload_steps=8`, settles for 20
   steps and lifts 10 cm. The held state retains the preloaded driver target.
   The default `preload_steps=0` preserves single-stage closure for other profiles.
3. **Place and retreat.** The desired object pose and the archived
   `measured_object_from_tcp` determine the release TCP at the support
   height obtained from the mesh minimum. The pregrasp margin applies
   only to approach. The hand opens over 45 steps and settles for 20 steps,
   then withdraws 8 cm along palm −Z and rises 3 cm.
4. **Compile once and execute.** The example compiles the requested sequence
   before playback. Interpolated IK uses an acceleration limit to time the
   motion. Commands run at 100 Hz with 20 DexUni or four PhysX substeps. The scene
   records each elapsed step once, including at shared skill boundaries.

The object remains a free rigid body. After playback, the example scores
physical success separately from execution. It checks for a supported start,
complete observations, no robot-table contact and a lift of at least 6 cm
with both finger groups touching. PickUp checks retention for 1.2 s.
Place checks transport contact, then table support and hand separation at
the end of opening and during settling. Over the final 1.2 s, horizontal
error must stay below 10 mm, vertical error below 2 mm, tilt below 5° and
drift below 1 mm.
`result.json` reports the checks and separate transport measurements in
`pre_release` when the opening phase is reached. A failed physical check
sets `measured_task_success` to false without raising an execution error.
`trajectory.npz` records phases, targets,
measured joint and link states, object poses and contacts.

## 6. Regression coverage

Regression coverage includes [mimic FK](../../tests/compute/kinematics/test_hand.py),
[collision and group closure](../../tests/compute/geometry/test_dexterous.py),
[candidate alignment and ranking](../../tests/toolkits/test_dexterous_grasp_generator.py),
[batched trial outcomes](../../tests/sim/test_grasp_validation.py),
[atomic skill commands](../../tests/sim/atomic_skills/test_actions.py) and
[parallel-jaw compatibility](../../tests/toolkits/test_grasp_pose_generator.py).
