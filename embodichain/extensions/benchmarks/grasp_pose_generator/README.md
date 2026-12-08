# Physical grasp validation

From the repository root, with the simulation dependencies and CUDA available:

```bash
d=embodichain/extensions/benchmarks/grasp_pose_generator
embodichain benchmark grasp-pose-generator validate --case "$d/block.yaml" --poses "$d/candidates.jsonl" --num-envs 3 --output outputs/benchmarks/grasp-validation
python -m embodichain benchmark grasp-pose-generator run --suite "$d/suite.yaml" --headless --resume --output outputs/benchmarks/grasp-desk-256
```

To benchmark the full downloaded DexTrove tabletop subset, pass the output
directory from the [subset downloader](../../../../scripts/tools/README.md).

```bash
python -m embodichain benchmark grasp-pose-generator run \
  --dextrove-root outputs/dextrove_subset --headless --resume \
  --output outputs/benchmarks/grasp-dextrove-256
```

The runner discovers every downloaded UUID in `categories/` and checks
whether the selected backend can import it as one rigid object with collision
geometry. It evaluates every eligible object in its source orientation with the
bundled seven grippers and desk physics settings. The output directory contains
`dextrove_inventory.json` with the category and eligibility of every UUID,
reasons for exclusions, and the planned case count. Success metrics cover
eligible objects. Add `--preflight-only` to write the inventory without starting
grasp trials.

### Run cases and candidate arenas in parallel

Use `run --workers N` to evaluate up to N cases at once. Each worker owns a
separate simulation on the same GPU and takes the next object, gripper,
placement, seed and algorithm combination when ready. The default is one
worker. Two workers with 256 arenas each can test up to 512 grasps at once
across two cases.

```bash
python -m embodichain benchmark grasp-pose-generator run \
  --suite "$d/suite.yaml" --headless --workers 2 --num-envs 256 --resume \
  --output outputs/benchmarks/grasp-desk-256
```

Each active worker needs GPU and host memory for its own scene. Use
`--workers` to adjust the number of concurrent cases and `--num-envs` to
size each scene. You can change the worker count when resuming in the same
output directory. Keep one worker for native window playback.

For each gripper, object, placement, seed and algorithm, `run` freezes up to
256 candidate poses in rank order. By default, a full set of 256 grasps runs in
one batch of 256 independent arenas. Each arena contains the same hand and
target and receives one candidate. If fewer candidates need testing, the
runner sizes the validation scene to the pending count. A case with zero
candidates completes with zero physical attempts.

Set `--num-envs N` to use a smaller validation batch on a GPU with less
memory. The candidate budget stays at 256 and the runner processes the
remaining ranks in subsequent batches. `validate --poses FILE` processes
every supplied rank. Use the same inputs, arena cap and output directory with
`--resume` to reuse completed trials.

To watch the suite execute grasps, use `run --no-headless`. The terminal
shows scene preparation and candidate generation. The window opens when
the first candidate is in its pre-grasp pose. A case with zero candidates
prints a message and skips playback. The camera starts on arena 0 and the
terminal shows the object, gripper, candidate rank and result. Each candidate
gets one trial from approach through hold. Multiple arenas run different
candidate ranks in parallel. Use `--num-envs 1` to watch every candidate
in sequence.

```bash
python -m embodichain benchmark grasp-pose-generator run --suite "$d/suite.yaml" --no-headless --num-envs 3 --output outputs/benchmarks/grasp-desk-view
```

For a quick visual check of all seven hands, use the single-arena preset.

```bash
python -m embodichain benchmark grasp-pose-generator run --suite "$d/visual_check.yaml" --output outputs/benchmarks/grasp-visual-check
```

The preset references `suite.yaml` for hand calibration, object physics and
placement. Its `objects` mapping selects one model ID per category. Each of
the 35 hand/category pairs uses the first configured seed, method and placement.
The antipodal generator samples 2,000 rays per pair; `sample_count` controls
this budget. The native window shows the top-ranked candidate's lift,
optional disturbance and three-second hold. A pair with zero candidates skips playback and
counts as a failed check with the reason `no candidate`.
The terminal shows progress, and `report.md` lists each pair's outcome and
failure stage. Use `--headless` to run the same checks without a window.

To watch a completed case again, omit `--resume` and use a fresh output
directory. Use the default headless mode when comparing execution times.

Both commands accept `--physics default` (the default GPU backend) and
`--physics newton` (Newton with the DexUni solver). Each invocation evaluates
one backend. Use distinct output directories to keep both aggregate reports.
Checkpoint identities include the backend and solver, so a resumed run
reuses results only from the matching physics configuration. Default uses a
stationary kinematic table for GPU contact actor identification. DexUni uses
two-way coupling. Both paths use positive impulses for measured contact rows.
For geometry-only DexUni rows, a finite signed separation at or below zero
qualifies contact. Reports record the contact policy alongside the solver.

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
bundled suite discovers the unpacked SimReady models for `book`, `bottle`,
`bowl`, `cup` and `spoon` under `dataset_root`. Each object has one root
USD layer (`.usd`, `.usda` or `.usdc`) in `<category>/<object_id>/` with
its supporting files beside it. The loader also accepts the extracted
DexTrove layout at `<category>/<source_id>/<model>/simready_usd/`.
To select specific downloaded DexTrove categories in a custom suite, point
`dataset_root` to the downloaded `categories/` directory and list their names under
`objects`. Each UUID appears under one category.
Models with backend variants use the physics engine selected on the CLI.
The shared `rigid.attrs.mass_props.mass` setting in `suite.yaml` defaults to
0.035 kg. Adjust it for all categories or give one category its own rigid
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
Robotiq 2F-85 and 2F-140, CobotMagic V100, Pika, and the left Tianji Marvin
hand. Each entry specifies its TCP, drive stiffness and maximum drive effort.
Omitted settings use the corresponding catalog defaults.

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
  suite sets `max_effort` to 30 for each hand. The translation stage uses
  its own drive limits. Changing either hand setting creates a distinct
  trial checkpoint. Single-case validation accepts both fields.
- `open_qpos` sets the joint positions used to sample the open-hand collision
  geometry and to reset and approach in simulation. `close_qpos` sets the
  targets for the closing motion. Each map names every moving hand joint,
  including mimic followers, in metres for prismatic joints or radians for
  revolute joints. Omitting either map uses its catalog command. The bundled
  suite lists both maps for every hand, including the DH PGI-140-80's
  0.040 m inward travel per finger.

On PhysX (`--physics default`), both `run` and `validate` use hard coupling
for every gripper's URDF mimic joints. They set natural frequency and damping
ratio to zero and preserve each follower's multiplier and offset. Newton uses
its own mimic constraints.

`algorithms` maps method names to ranked JSONL filename templates, supporting
`{object}`, `{category}`, `{gripper}`, `{placement}` and `{seed}`. A null value runs the
built-in antipodal generator on the object's semantic mesh. Use an empty file
to record an algorithm's abstention. Missing files are input errors.

The suite-wide `collision_threshold` sets the open-gripper clearance in metres
for built-in antipodal candidates. The bundled suite and its visual preset use
0.005 m. A candidate is rejected if any hand surface sample has a signed
distance of 5 mm or less to the object's convex hulls, or lies less than 5 mm
above the inferred ground plane. Omitting the setting uses zero. Changing it
selects a new checkpoint for generated candidates. External JSONL poses go
directly to physical validation.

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
again. Each minimum-jerk leg takes 0.30 s, for 1.20 s of motion in one grasp.
The gripper then holds still for 3 s. Setting `enable_disturbance: false`
starts the same hold immediately after lift.

### Reading the report

Protocol v9 records geometric filtering and same-frame contacts at the end of
the closing dwell. Each object-instance/gripper/placement/seed/method case
freezes its ranked poses before validation. A checkpoint includes the backend,
asset fingerprints, settings and candidate/arena limits. Matching v9 runs can
resume. A v8 checkpoint supports rescoring its saved ranks, but measuring
pre-collision candidates and pre-lift contacts requires running the new protocol.

`report.md` ranks methods by **Precision@10**. Each case scores its successful
grasps in the first ten slots divided by ten. Missing candidate slots score zero.
**Hit@10** records whether any of those slots passes. Seeds and placements are
averaged within each object-instance/gripper pair, then pairs receive equal weight.
These scores are available overall, by gripper, by category and by gripper/category.
A completed empty case scores zero. An incomplete case suppresses the affected
group's ranking scores. The all-rank pass rate pools successful and tested
candidates from complete cases. Returned top-ten poses count the actual occupied
slots across frozen cases.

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
| Hold protocol pass | Pass the 3 s window with continuous clearance, retention and bilateral end contact / trials with an observed hold after entry. With disturbance disabled, the hold follows the lift directly. |
| Final pass after collision check | Successful generator poses / selected, physically executed generator poses with collision evidence and a known final outcome. |

The report shows selected poses and recorded trials alongside the geometry
counts. An external ranked file bypasses generation and collision checks.
Disabled stages, unavailable evidence and zero denominators have no rate.
Trials with incomplete observations can still contribute evidence from a
measured stage. A retry replaces the record for that rank.

`report.json` also includes the protocol, case inventory, raw stage counts and
rates, and close contact counts for left only, right only, both and neither.
For complete cases it reports retention at 0.5/1/3 s across all trials and,
for entered disturbance/hold windows, conditional retention, drops, and the
50th/95th percentiles of relative COM slip (mm) and rotation (degrees). With
at least two objects and complete scores, the report gives 95% object-bootstrap
intervals and, for multiple methods, paired differences. Timing by hand/category/
method covers case duration and worker RSS/Torch CUDA memory deltas (medians)
and maximum Torch peak memory. The report records the worker count and wall
time for the current invocation. Per-case timings can include GPU contention
between workers or come from checkpoints reused by `--resume`. Compare wall
times on the same suite using fresh output directories to measure throughput.

`trials/v9/<case-hash>.parquet` records one row per observed rank, including
identity, contact and lift evidence, outcome/failure stage, retention,
drop time/censoring, motion, bilateral contact fraction and peak acceleration.
`<case-hash>.json` stores frozen object-local TCP poses, candidate metadata
(including opening and cost for generated poses), measured starting placement,
generation counts, provenance and per-rank results. Use a fresh output directory
when changing datasets or replacing referenced USD layers.
