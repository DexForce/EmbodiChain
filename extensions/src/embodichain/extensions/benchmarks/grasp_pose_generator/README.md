# Physical grasp validation

Both `run` and `validate` use Newton with the DexUni solver by default
(`--physics newton`). Pass `--physics default` to select PhysX.
Run the examples from the repository root with the simulation dependencies and CUDA available.

```bash
d=extensions/src/embodichain/extensions/benchmarks/grasp_pose_generator
embodichain benchmark grasp-pose-generator validate --case "$d/block.yaml" --poses "$d/candidates.jsonl" --num-envs 3 --output outputs/benchmarks/grasp-validation
python -m embodichain benchmark grasp-pose-generator run --suite "$d/suite.yaml" --headless --resume --output outputs/benchmarks/grasp-desk-256
```

To benchmark the full downloaded DexTrove tabletop subset, pass the output
directory from the [subset downloader](../../../../../../scripts/tools/README.md).

```bash
python -m embodichain benchmark grasp-pose-generator run \
  --dextrove-root outputs/dextrove_subset --headless --resume \
  --workers 4 --candidate-limit 256 --num-envs 256 \
  --output outputs/benchmarks/grasp-dextrove-dexuni-256
```

Rerun the subset downloader without a download limit to synchronize an
existing `categories/` directory with the pinned list. It retains the cached
source packages. The runner discovers every downloaded UUID in `categories/`.
With `--dextrove-root`, DexUni preflight writes a USD overlay for each target
under `dextrove_visual/` in the output directory. The overlay references the
original asset and fixes connected parts at their authored pose as one
dynamic body. It does not require a Newton variant. Disconnected body groups
and unreadable visual geometry are excluded. Workers cook the visual mesh
with VisACD. If the decomposition exceeds 16 pieces, nearby hulls are grouped
and replaced by the convex hull of each group. This preserves all pieces
but can fill small gaps. PhysX still uses the asset's collision geometry.

The runner evaluates every eligible
object in its source orientation with the eight bundled grippers. This
example uses four workers. The headless default
is six. Each object–gripper pair uses 10,000 antipodal samples,
80 disturbance steps and 40 hold steps under the bundled protocol. By default,
the hand closes to a calibrated target for each generated contact width.
Use `--closing-mode fixed` to resume older fixed-command runs.
The output directory contains
`dextrove_inventory.json` with the category and eligibility of every UUID,
reasons for exclusions, and the planned case count. Success metrics cover
eligible placements. Add `--preflight-only` to check imports without simulating
settling or grasp trials. To resume a previous PhysX run in its original output directory,
add `--physics default` and keep its original pair-buffer setting
(for example, `--physx-found-lost-pairs-capacity 262144`).

### Resting height

The bundled suite and DexTrove runs require the highest point of the settled
target to be **strictly above 6 cm** from the table. Before antipodal sampling,
the worker transforms the scaled semantic vertices by the measured resting pose
and checks their maximum arena Z against `min_rest_height_m: 0.06`. This catches
objects that tip over after placement. The threshold participates in the
checkpoint key, so runs with a different height rule cannot reuse old trials.
The report records `rest_height_m` and any `exclusion_reason` in `case_inventory`.
Excluded cases contribute to `excluded_cases` and are omitted from scores.
Eligible cases with zero candidates still score zero. Custom suites can omit the
field or set it to zero to disable this check. External candidate files bypass it.

### Run cases and candidate arenas in parallel

Use `run --workers N` to evaluate up to N cases at once. Each worker owns a
separate simulation on the same GPU and takes the next object, gripper,
placement, seed and algorithm combination when ready. Headless runs default
to six workers. With 256 occupied arenas in each of six cases, up to 1,536
grasps can run at once. Windowed playback defaults to one worker.

```bash
python -m embodichain benchmark grasp-pose-generator run \
  --suite "$d/suite.yaml" --headless --workers 2 --num-envs 256 --resume \
  --output outputs/benchmarks/grasp-desk-256
```

Each active worker needs GPU and host memory for its own scene. Use
`--workers` to adjust the number of concurrent cases and `--num-envs` to
size each scene. You can change the worker count when resuming in the same
output directory. Keep one worker for native window playback.
Without `--resume`, an automatic retry can only reuse checkpoints written by
the current invocation. Use `--resume` to reuse compatible earlier runs.

For each gripper, object, placement, seed and algorithm, `--candidate-limit`
sets how many ranked poses to retain, and `--num-envs` sets how many to
simulate at once. Both default to 256 in an ordinary suite. The runner sizes
each scene to the smaller of the pending count and the arena limit, and
processes remaining ranks in subsequent batches. A case with zero candidates
completes with zero physical attempts. Visual checks use one pose and one
arena. `validate --poses FILE` processes every supplied rank.

With `--physics default`, the PhysX option `--physx-found-lost-pairs-capacity N`
reserves N broad-phase records per scene for pairs of shapes whose bounding
boxes start or stop overlapping in a simulation step. The arenas in a scene
share the buffer, and each concurrent worker allocates its own. The worker sets the
capacity before it creates either the candidate-generation or validation
World and checks the value reported by PhysX. With an explicit capacity,
the spawned suite workers use the project's GPU memory configuration with
that one value overridden. Without the option,
the first World in a fresh process starts with the engine's initial buffer
sizes.

In a controlled comparison on one RTX 5090 D v2, four headless workers
replayed 256 frozen poses each under the v9 protocol. Lowering the explicit
capacity from 33,554,432 to 262,144 records per scene reduced their combined
peak GPU memory from 14,808 to 10,756 MiB. Both runs took about 194 seconds
and scored 818 successes out of 1,024, with six individual outcomes differing.
To repeat the comparison, use the same frozen inputs and worker and arena
counts, set the capacity explicitly in both runs, and measure the simultaneous
GPU memory use across worker PIDs.

The following command tests up to 512 poses per case in a single worker
with a smaller pair buffer.

```bash
python -m embodichain benchmark grasp-pose-generator run \
  --suite "$d/suite.yaml" --physics default --headless --workers 1 \
  --candidate-limit 512 --num-envs 512 --physx-found-lost-pairs-capacity 262144 \
  --resume --output outputs/benchmarks/grasp-desk-512-tuned
```

For comparisons using the original 256 poses per case, keep the candidate
limit at 256 and use `--workers` to run several cases at once. Scenes with
more simultaneous overlaps can need a larger pair buffer. If PhysX reports
a broad-phase pair overflow, increase the capacity and rerun the affected
work. Checkpoints include the explicit capacity, candidate limit and arena
limit. Keep these settings and the inputs fixed when resuming a run.

To watch the suite execute grasps, use `run --no-headless`. The terminal
shows scene preparation and candidate generation. The window opens when
the first candidate is in its pre-grasp pose. A case with zero candidates
prints a message and skips playback. The camera starts on arena 0 and the
terminal shows the object, gripper, candidate rank and result. Each feasible candidate
gets one trial from approach through hold. Multiple arenas run different
candidate ranks in parallel. Use `--num-envs 1` to watch every candidate
in sequence.

```bash
python -m embodichain benchmark grasp-pose-generator run --suite "$d/suite.yaml" --no-headless --num-envs 3 --output outputs/benchmarks/grasp-desk-view
```

For a quick visual check of all eight hands, use the single-arena preset.

```bash
python -m embodichain benchmark grasp-pose-generator run --suite "$d/visual_check.yaml" --output outputs/benchmarks/grasp-visual-check
```

The preset references `suite.yaml` for hand calibration, object physics and
placement. Its `objects` mapping selects one model ID per category. Each of
the 32 hand/category pairs uses the first configured seed, method and placement.
The visual preset's `sample_count` sets a budget of 2,000 surface rays per
pair. The native window shows the top-ranked candidate's lift,
optional disturbance and 0.4 s hold. A pair with zero candidates skips playback and
counts as a failed check with the reason `no candidate`.
The terminal shows progress, and `report.md` lists each pair's outcome and
failure stage. Use `--headless` to run the same checks without a window.

To watch a completed case again, omit `--resume` and use a fresh output
directory. Use the default headless mode when comparing execution times.

Each invocation evaluates one backend. Use distinct output directories to
keep both aggregate reports.
Checkpoint identities include the backend and solver, so a resumed run
reuses results only from the matching physics configuration. PhysX uses a
stationary kinematic table for GPU contact actor identification. DexUni uses
`coupling="auto"` during both candidate generation and physical validation.
For compatible rigid scenes, DexUni selects `pure_mujoco` for the gripper
and target together. Each case records the observed backend in `solver_backends`
and the SDK's selection reason in `solver_ownership_reasons`, keyed by the stages
that actually ran (`generation` and `validation`). Suite reports include these
fields in `report.json`.
For a hand with self-collision disabled, its collision shapes share a
negative Newton collision group. This preserves finger–object and
finger–table collisions and avoids expanding the 48 shapes of the bundled
CobotMagicV100Gripper into 1,128 internal exclusion pairs. Each arena runs in
its own Newton world. A static analytical plane at Z=0 supports the target
while it settles. Its collision surface extends beyond the four-metre visual
table. This avoids the rocking seen with thin objects on convex box supports.
MuJoCo also uses multi-point contact detection during grasping.
If DexUni can only apply one-way forces between the hand and target, the case
reports an error and remains incomplete.

The outer physics step is 10 ms. The bundled hand calibrations live under
`grippers.<catalog ID>.dexuni` in `suite.yaml`. The visual preset and
single-case validation use the same defaults. Each case records its
calibration in the protocol and recomputes on resume when it changes.

Both physics backends use positive impulses for measured contact rows.
For geometry-only DexUni rows, a finite signed separation at or below zero
qualifies contact. Reports record the contact policy alongside the solver.

For DexUni, the benchmark combines the imported target's visual meshes in
the rigid body's frame and uses VisACD to build its physical collision
geometry. An explicit `semantic_shape` supplies the surface for a mesh target
when configured. The whole target shares a budget of **16 convex hulls**.
These hulls replace the USD collision shapes for both candidate generation
scenes and physical trials. A procedural primitive such as the example
block keeps its analytic shape. The resulting hulls share the target's contact settings.
For assets with per-collider overrides, the first enabled collider supplies
the surface properties. VisACD requires a CUDA/OptiX-enabled DexSim build. The
antipodal sampler's geometric screening is separate from this physical mesh.

Use the same YAML/JSONL inputs with the installed CLI. Each JSON line contains a
4×4 rigid transform `T_object_tcp` in metres, ordered best first. A case selects
a native parallel-jaw gripper by catalog ID and a target through an ordinary
dynamic RigidObjectCfg. The flat support surface is at arena Z=0. The stand
sets the requested wrist orientation at reset and executes the fixed-orientation
trajectory with three force-limited prismatic drives and native finger drives.
The single-case example uses two lateral misses and one centered grasp on
the 12 cm tall block. All three TCPs sit 3.5 cm above the block center to
allow the fingers to close with the palm clear of its top.

The suite crosses object instances, grippers, placements and seeds. The
bundled suite selects 15 SimReady models under `dataset_root` (3 books,
5 bottles, 3 bowls and 4 cups). Each category's `models` list limits discovery
to these IDs even in older archives. Omit it to include every package under
a category in a custom suite. Each object has one root
USD layer (`.usd`, `.usda` or `.usdc`) in `<category>/<object_id>/` with
its supporting files beside it. The loader also accepts the extracted
DexTrove layout at `<category>/<source_id>/<model>/simready_usd/`.
To select specific downloaded DexTrove categories in a custom suite, point
`dataset_root` to the downloaded `categories/` directory and list their names under
`objects`. Each UUID appears under one category.
Models with backend variants use the physics engine selected on the CLI.
The shared `rigid.attrs.mass_props.mass` setting in `suite.yaml` defaults to
0.015 kg. Adjust it for all categories or give one category its own rigid
settings. Inertia is recomputed for the configured mass.
Each category's `rotation_shift_deg` gives the initial object rotation about
the fixed arena X, Y and Z axes in degrees, applied in that order to the
source orientation. The book entry uses `[0, 90, 0]` to stand books on edge.
A nonzero rotation preserves the object's XY origin and places its lowest
collision point on the table before settling. Zero or omission uses
the configured source placement. A single-case YAML accepts the same field.
Custom suites can also supply explicit `objects` with `id`, `category`
and a dynamic `rigid` config. Optional named `placements` override top-level
rigid config fields.

`grippers` accepts a list of catalog IDs or a mapping from each ID to its
settings. The bundled suite evaluates the Franka FR3 hand, DH PGI-140-80,
Robotiq 2F-85 and 2F-140, CobotMagic V100, Pika, the left Tianji Marvin hand
and the SO101 follower jaw. This gives 120 object–hand pairs before resting
height exclusions. Omitted hand settings use the catalog defaults.

Set `gripper_root` to the directory containing
`<catalog_id>/<catalog_id>.urdf` and each hand's relative mesh and material
files. Both candidate generation and simulation load this standalone hand.
The URDF must match the configured catalog ID and variant. Omitting
`gripper_root` uses the catalog asset. The bundled suite and its visual
preset use `GraspBenchmark/objects_subset` and `GraspBenchmark/grippers`.
EmbodiChain resolves these registered paths in its data cache and downloads
the archive on first use. Both roots also accept absolute paths or existing
directories relative to the suite YAML. For single-case validation, set
`gripper_urdf` to the standalone URDF path in the case YAML.

- Set `use_catalog_urdf: true` on an individual hand to use its catalog asset
  even when the suite sets `gripper_root`. The SO101 entry uses the
  `SO101Follower` catalog model, which provides its jaw subtree and TCP.
  The other hands continue to use the standalone files in the archive.
- `variant` selects a catalog model for both candidate generation and physical
  execution. For `TianjiMarvinGripper`, specify `left` or `right`. Single-case
  validation accepts the same field alongside `gripper`.
- `root_from_tcp` is the 4×4 tool pose in the native hand root, with translation
  in metres. It defines the TCP used in saved candidates and external
  `T_object_tcp` inputs. The built-in generator uses the hand's catalog contact
  frame and expresses the resulting grasps in the selected TCP.
- `stiffness` is the nonnegative scalar position gain for the hand drives,
  in N/m for prismatic joints or N·m/rad for revolute joints. On PhysX the
  Robotiq 2F-85 drives `finger_joint` and its five followers track it through
  mimic constraints.
- `max_effort` sets the drive force limit (N for prismatic joints) or torque
  limit (N·m for revolute joints) on each active hand joint. Fingertip
  contact forces also depend on the linkage and contact location. The bundled
  suite sets the SO101 torque limit to 1.3 N·m on PhysX and 0.4 N·m on
  DexUni. The other hands use 30 in their native units before DexUni
  overrides. The translation stage uses
  its own drive limits. Changing either hand setting creates a distinct
  trial checkpoint. Single-case validation accepts both fields.
- `open_qpos` sets the joint positions used to sample the open-hand collision
  geometry and to reset and approach in simulation. `close_qpos` defines the
  closing direction and relative joint travel for calibration. It also sets
  the final target in fixed mode. Each map names every moving hand joint,
  including mimic followers, in metres for prismatic joints or radians for
  revolute joints. Omitting either map uses its catalog command. The bundled
  suite lists both maps for every hand, including the DH PGI-140-80's
  0.040 m inward travel per finger.

On PhysX (`--physics default`), both `run` and `validate` use hard coupling
for every gripper's URDF mimic joints. They set natural frequency and damping
ratio to zero and preserve each follower's multiplier and offset. Newton uses
its own mimic constraints.

#### Calibrating a hand for DexUni

Set the `dexuni` block under a hand in a suite, or next to `gripper` in a
single-case YAML. A custom suite or case inherits the packaged values for
that hand and can override individual fields. For example, the supplied
Tianji Marvin calibration is

```yaml
grippers:
  TianjiMarvinGripper:
    dexuni:
      damping: 20.0
      finger_mass_props: {mass_kg: 0.1, recompute_inertia: true}
      collision_link_mass_scale: 1000
      pad_solref: [0.005, 1.0]
      pad_condim: 4
      pad_mu_torsional: 0.01
```

The bundled suite sets each hand's DexUni joint damping to 0.1 times its
effective stiffness. DH uses 1,000 N/m and 100 N·s/m. The other prismatic
hands use 200 N/m and 20 N·s/m. Both Robotiq hands use 10 N·m/rad and
1 N·m·s/rad. These are explicit gains. If you change the stiffness in a
custom suite, set `dexuni.damping` separately to preserve the ratio.

All eight hands share a mass of **0.1 kg per pad link** in the bundled
suite. Newton derives each link's center of mass and inertia tensor from
its collision shapes at uniform density, scaled to the specified mass.
The gripper's `pad_links` select the two links. On Robotiq hands these are
the inner finger pads. The Marvin retains a separate scale correction for
its base (about 0.57 kg). Both Marvin variants use 32 solver substeps per 10 ms.

Both Robotiq hands use 16 substeps per 10 ms. Their DexUni settings limit
each driven joint to 0.4 N·m and use a stiffer pad response to prevent the
fingers from ejecting light targets during closure. The pad and joint settings
are independent for the 2F-85 and 2F-140.

Franka, DH, CobotMagic and Pika use 32 substeps with
`pad_solref=[-30000, -350]` to reduce sustained fingertip penetration.

SO101 uses 16 substeps per 10 ms, stiffness of 15 N·m/rad and damping of
1.5 N·m·s/rad. It shares the Robotiq torque limit and stiffer contact
response (`pad_solref=[-400000, -2000]`) for the light desktop objects.
Its fixed pad belongs to `gripper_link` and its moving pad to
`moving_jaw_so101_v1_link`. Both pad links receive the benchmark mass override.

Franka, DH, Pika, SO101 and Tianji Marvin use torsional friction on their active
finger-pad colliders. This helps resist rotation about the contact normal
when the load is concentrated near the centre of a pad. Both Robotiq hands
and CobotMagic retain their source contact dimensions and friction values.
The settings leave sliding friction, the palm and the target unchanged.
Set both fields below to `null` to restore the source contact model for a
custom suite or a standalone case. Changing the effective settings selects
a new checkpoint with `--resume`.

- `pad_condim` sets the MuJoCo contact dimension (1, 3, 4 or 6). The usual
  value 3 provides normal and tangential forces. Use 4 to add torsional
  friction or 6 to include rolling friction as well.
- `pad_mu_torsional` sets the nonnegative MuJoCo torsional friction
  coefficient in metres. It takes effect when the contact dimension is
  4 or 6. Multiple contact points alone do not enable this constraint.
- `collision_link_mass_scale` multiplies the positive source masses of hand
  links with enabled colliders. Use `1` to disable this scaling.
- `finger_mass_props` overrides the scale for each pad. Set `mass_kg` to a
  positive mass. `recompute_inertia` defaults to `true` and requires an active
  collider. Set it to `false` to scale the source tensor about its original
  center of mass when available. Set the entire block to `null` to disable
  this override and restore the previous hand-specific mass settings.
- `link_masses_kg` maps exact URDF link names to individual masses in kg.
  These values take precedence over both mass settings. Pads still follow
  the configured inertia policy. Other links scale their source inertia
  with mass when available. Use an empty mapping to clear inherited masses.
- `pad_solref` sets the MuJoCo contact response on the two pad links.
  Positive entries specify time constant in seconds and damping ratio.
  Negative entries use MuJoCo's direct stiffness and damping format.
  Use `null` to retain the source pad material.
- `solver_substeps` sets the number of integration steps per 10 ms. The
  common default is 32 for PhysX and DexUni. `stiffness`, `damping` and `max_effort` within
  `dexuni` override the hand drive settings for this solver. Damping is
  expressed in N·s/m for prismatic joints or N·m·s/rad for revolute joints.

`algorithms` maps method names to ranked JSONL filename templates, supporting
`{object}`, `{category}`, `{gripper}`, `{placement}` and `{seed}`. A null value runs the
built-in antipodal generator on the object's semantic mesh. In an ordinary
suite, each call samples 10,000 surface rays. Use an empty file
to record an algorithm's abstention. Missing files are input errors.
Omitting `placements` selects the default pose. An explicit `placements: {}`
is invalid because it would silently skip the object.

The suite-wide `collision_threshold` sets the open-gripper clearance in metres
for built-in antipodal candidates. The bundled suite and its visual preset use
0.005 m. A candidate is rejected if any hand surface sample has a signed
distance of 5 mm or less to the object's convex hulls, or lies less than 5 mm
above the inferred ground plane. Omitting the setting uses zero. Changing it
selects a new checkpoint for generated candidates. External JSONL poses go
directly to physical validation.

### Closing policy

`run` defaults to `--closing-mode open_length` for built-in antipodal candidates.
The validator uses the sampled contact distance (`opening_m`, in metres)
and the physical pad calibration to compute each joint target. The default
`--preload-ratio 0.1` subtracts 10% of the measured fully open gap from the
contact distance, bounded by the minimum reachable gap. Use a fraction in
[0, 1]. Zero requests contact without preload. External JSONL poses and
single-case `validate` retain the fixed hand command.

The built-in antipodal generator samples contact distances greater than
1 mm and below each hand's catalog maximum (32 mm for SO101). Physical
validation still uses the calibrated pad travel. With `--resume`, a change
to the effective sampling bounds selects a new checkpoint.
A case with no candidates contributes zero to Precision@10 and
Hit@10. It supplies no physical trials. For a one-sided hinge, the benchmark
rotates the hand opposite to half the unloaded finger angle at the sampled
contact and compensates for the pad displacement. Checkpoints store the
corrected TCP together with the preloaded command. Resume reuses both directly.

An infeasible width keeps its original rank and scores a failure at
`failure_stage="opening"`. It uses no validation arena and contributes no
contact, lift, disturbance or hold evidence. The report counts these ranks
in `flow.opening_rejected`.

### Trial sequence

After one simulated second, the validator checks the target pose every 0.1 s.
It takes a snapshot once every arena stays within 1 mm and 0.005 rad of its
starting pose for a 0.5 s window. A rocking target can settle for up to 5 s.
Each scene checkpoint stores the frozen candidates and measured starting pose.
Each candidate starts from the same settled target pose with cleared velocities.
The gripper approaches 8 cm in 60 physics steps and ramps the fingers from
open to closed over the next 40 steps. The suite-wide `close_wait_steps` then
holds the closed command at the grasp location before lifting. Each step is
0.01 s. The bundled suite sets 60 extra steps, giving the fingers 1.00 s from
the start of closing until lift. Set it to 0 for an immediate lift after the
ramp. Files that omit the key use 0. Single-case validation accepts the same
key in the case YAML. The lift travels 10 cm in 80 steps.

`enable_disturbance` controls the motion immediately after lift. It defaults
to `true` in suite and single-case YAML. The visual preset inherits the suite
value. With the fingers closed at lift height, the gripper moves 3 cm along
world +X, returns to the lift position, moves 3 cm along world +Y and returns
again. Each minimum-jerk leg takes 20 steps (0.20 s), for 80 steps (0.80 s)
of motion in one grasp. The gripper then holds still for 40 steps (0.40 s).
Setting `enable_disturbance: false`
starts the same hold immediately after lift.

### Reading the report

Protocol v10 uses the shorter disturbance and hold and the 10,000-ray
sampling budget for ordinary suites. At the same 3 cm amplitude, the shorter
leg raises the commanded peak acceleration from 1.92 to 4.33 m/s².
Each object-instance/gripper/placement/seed/method
case freezes its ranked poses before validation. A checkpoint includes the
protocol version, backend, asset fingerprints, settings and candidate/arena limits.
For generated poses, `--resume` also matches the closing mode and effective
preload ratio. Partial runs reuse the saved joint commands by rank. The
checkpoint key now includes the effective solver substep count on both
backends. Cases using the previous four-substep default run again. When
reusing an output directory across policies, select the current files by
`case_inventory[].trial_id_prefix` in `report.json`. The DexUni checkpoint
key includes the VisACD target collision policy and the coupling setting.
`--resume` re-evaluates cases previously tested with USD-authored collisions,
a 32-hull budget, `two_way` coupling or the earlier hand collision filters.

`report.md` ranks methods by **Precision@10**. Each case scores its successful
grasps in the first ten slots divided by ten. Missing candidate slots score zero.
**Hit@10** records whether any of those slots passes. Seeds and placements are
averaged within each object-instance/gripper pair, then pairs receive equal weight.
These scores are available overall, by gripper, by category and by gripper/category.
Rankings and bootstrap intervals use the same object, gripper, placement and
seed combinations for all methods. If any method excludes a combination, the
comparison skips it for every method. The report shows the shared case count
and each method's eligible and excluded counts. With no shared cases, scores
and intervals are unavailable and the methods remain listed.
A completed empty case scores zero. An incomplete case suppresses the affected
group's ranking scores. The all-rank pass rate pools successful and tested
candidates from each method's complete eligible cases. Returned top-ten
poses count the actual occupied slots across frozen cases.

The category tables pool **stage-specific counts** across hands for each method.
Each percentage shows its numerator and measured denominator.

| Stage | Numerator / denominator |
|---|---|
| Sampling yield | Cases producing at least one materialized antipodal pose / cases with generator diagnostics. |
| Collision yield (cases) | Cases with at least one collision-free pose / cases with generator diagnostics, including empty samples. |
| Collision pass rate (poses) | Poses passing the combined open-hand object/ground check / deduplicated poses actually checked, before ranking and truncation. |
| Bilateral contact at close | Both configured finger pads touching the target at the final pre-lift step / trials with valid close evidence. The target may still rest on the table. |
| Lift | Object at least 2 cm above the table with finger contact and no support / observed lifts. The conditional column restricts both counts to trials with bilateral contact at close. |
| Shake without drop | No loss of all pad contacts and no table contact during both X/Y round trips / observed trials that entered the disturbance. |
| Shake protocol pass | Pass the same window with continuous 2 cm clearance and bilateral end contact / observed trials that entered the disturbance. |
| Hold protocol pass | Pass the 0.4 s window with continuous clearance, retention and bilateral end contact / trials with an observed hold after entry. With disturbance disabled, the hold follows the lift directly. |
| Final pass after collision check | Successful generator poses / selected poses with collision evidence and a known outcome, including rejected openings. |

The report shows selected poses and recorded trials alongside the geometry
counts. An external ranked file bypasses generation and collision checks.
Disabled stages, unavailable evidence and zero denominators have no rate.
Trials with incomplete observations can still contribute evidence from a
measured stage. A retry replaces the record for that rank.

`report.json` also includes the protocol, case inventory, raw stage counts and
rates, and close contact counts for left only, right only, both and neither.
For complete cases it reports retention at the 0.4 s endpoint. The
0.5/1/3 s fields are null for this protocol. For entered disturbance/hold
windows, the report gives conditional retention, drops, and the
50th/95th percentiles of relative COM slip (mm) and rotation (degrees). With
at least two objects and complete scores, the report gives 95% object-bootstrap
intervals and, for multiple methods, paired differences. Timing by hand/category/
method covers case duration and worker RSS/Torch CUDA memory deltas (medians)
and maximum Torch peak memory. The report records the worker count and wall
time for the current invocation. Per-case timings can include GPU contention
between workers or come from checkpoints reused by `--resume`. Compare wall
times on the same suite using fresh output directories to measure throughput.

`trials/v10/<case-hash>.parquet` records one row per observed rank, including
identity, contact and lift evidence, outcome/failure stage, retention,
drop time/censoring, motion, bilateral contact fraction and peak acceleration.
`<case-hash>.json` stores frozen object-local TCP poses, candidate metadata
(including opening and cost for generated poses), measured starting placement,
generation counts, provenance and per-rank results. In `open_length` mode,
the checkpoint records the calibration fingerprint and `joint_names` for
nonempty cases. Each candidate's metadata stores `target_gap` in metres
and `close_qpos` in that joint order. Both are null for rejected widths.
Use a fresh output directory
when changing datasets or replacing referenced USD layers.
