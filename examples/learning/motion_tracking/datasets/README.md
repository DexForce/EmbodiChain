# Prepare a tracking dataset

All three robots use the same split definitions. Prepare a separate 50 Hz
archive for each morphology. A method preset chooses the learning recipe
independently of the data.

| Build option | Training clips | Evaluation |
| --- | ---: | --- |
| `--preset lafan1` | 40 | LAFAN1 regression on all 441,140 frames with the original 0.82 threshold |
| `--preset mixed` | 10,745 | 536 held-out motions across five domains |
| `--preset bones_seed` | 129,514 | Coverage of the training library, including mirrors |
| `--config path/to/my.yaml` | User-defined | Optional independent split |

The standard YAML files check each source's clip count, total frames and
SHA-256 of sorted clip names (one UTF-8 name per line, final newline included).
The manifest also records the actual float32 state digest. Names identify
the selection across robots. Differences in retargeting or reprocessing can
change the states. Use the same states for a paired algorithm comparison.

## Build and use a preset

Run from the EmbodiChain checkout. Use a new output directory for each
build. Set `EMBODICHAIN_DATA_ROOT` to the parent of the existing
[LAFAN1 archives](../README.md). These commands work with LAFAN1 alone.

```bash
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
data="$PWD/outputs/tracking-data"
src="$data/sources/g1"
mkdir -p "$src"
ln -s "$EMBODICHAIN_DATA_ROOT/LAFAN1G1" "$src/lafan"
tier=lafan1
python "$ex/prepare_mixture.py" --profile unitree/g1 --preset "$tier" \
  --root "$src" --output "$data/$tier/g1"
```

For `mixed` or `bones_seed`, prepare the corresponding sources below first.
Then set `tier` and repeat the last command. The output contains
`manifest.json`, `train/motion.npz` and, when requested, `heldout/motion.npz`.

```bash
robot=g1
method=blinkmimic   # supermimic, blinkmimic or xmimic_v2
bank="$data/$tier/$robot"
run="outputs/$tier-$robot-$method"
python "$ex/train.py" --env "$task/env.$robot.mujoco_warp.yaml" --agent "$method" \
  --corpus "$bank" --output "$run" --no-evaluate-final
python "$ex/evaluate.py" "$run/last.pt" --output "$run/in-library.json" --num-envs 128
if [ -f "$bank/heldout/motion.npz" ]; then
  python "$ex/evaluate.py" "$run/last.pt" --generalization "$bank" \
    --output "$run/heldout.json" --num-envs 128
fi
```

Use `--iterations 4 --num-envs 64` on training for a short wiring check.
The LAFAN1 preset preserves archive bytes, clip names, reset probabilities
and scoring anchors. Omitting `--corpus` still runs the original deployment.
The other presets use the [corpus sampling controls](../README.md#train-and-score-separately).
The evaluator batches all clips, defaulting to at most 512 parallel environments.
For large banks, run evaluation after training exits to release GPU memory.
The full 47,334,592-frame G1 bank alone occupies about 12.5 GiB of device
memory in float32. Allow additional space for physics, replay and learning.
Limit trajectory exports to selected clips. Use all clips for coverage.

## BONES-SEED sources

Keep data local and follow the [BONES-SEED terms](https://huggingface.co/datasets/bones-studio/seed)
and each source's usage and attribution requirements. No motion files or
credentials are included in this repository. Use an authorized Hugging Face
account with `hf auth login`. Download the same G1 archive once for both
presets. Allow space for the 23.5 GB archive, temporary arrays, the prepared
sources and the final banks.

```bash
raw="$data/raw"
mkdir -p "$data/manifests"
hf download bones-studio/seed --type dataset --revision 2f59b2077b9da34dd4e43618e705c7cb962c9a66 \
  --local-dir "$raw" g1.tar.gz metadata/seed_metadata_v004.parquet LICENSE.md README.md
echo "52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a  $raw/g1.tar.gz" | sha256sum -c -
```

For `bones_seed`, use the [MimicNow paper selection](https://github.com/wangyenjen/MimicNow/blob/5b88138e0ceebb16f29b692da0d216090c216c86/tools/README.md).
The importer checks the SHA-256 of the sorted 142,220-entry v004 catalog
before resolving the published zero-based indices. PartyMimic's 130,026-clip
terrain selection is a separate experiment.

```bash
list="$data/manifests/bones_seed_paper_129514_indices.txt"
curl -fsSL https://raw.githubusercontent.com/wangyenjen/MimicNow/5b88138e0ceebb16f29b692da0d216090c216c86/configs/bones_seed_paper_129514_indices.txt -o "$list"
python "$ex/prepare_mixture.py" --profile unitree/g1 --root "$raw" \
  --bones-list "$list" --workers 3 --output "$src/bones_seed"
```

For a custom subset, pass a text file containing one archive path per
line, such as `g1/csv/210531/jump_and_land_heavy_001__A001.csv`.
The importer reads only selected CSV payloads, maps joints by header,
converts centimetres and degrees to metres and radians, interprets the
root as extrinsic XYZ and resamples each 120 Hz clip independently.
It writes one uncompressed archive in sorted path order.

## Mixed training and transfer evaluation

Use [PartyMimic](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9)
at the indicated commit. Keep its [third-party notices](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/THIRD_PARTY_NOTICES.md).
Set `PARTY` to its absolute checkout path. The KungfuAthlete and XtremeMotion
preparation steps run in PartyMimic's own environment. Follow its setup
instructions for `uv` and the Hugging Face CLI. EmbodiChain training and
evaluation import neither external trainer.

```bash
python "$ex/prepare_mixture.py" --profile unitree/g1 --root "$raw" \
  --bones-list "$PARTY/manifests/bones_seed_div10k.txt" --output "$src/bones_10k"
(cd "$PARTY" && bash tools/data/build_library.sh kungfu xtreme)
pack() { python "$ex/prepare_mixture.py" --profile unitree/g1 "$@"; }
pack --root "$PARTY/assets/motions/kneel_crawl/g1" --party-glob '*.npz' --output "$src/kneel_crawl"
pack --root "$PARTY/data/motions/g1/xtreme" --party-glob '*.npz' --output "$src/xtreme"
qa="$PARTY/data/raw/kungfu/qa.json"
pack --root "$PARTY/data/motions/g1/kungfu" --party-glob '*.npz' --kungfu-qa "$qa" --output "$src/kungfu"
pack --root "$PARTY/data/testsets/extreme_g1" --benchmark --kungfu-qa "$qa" --output "$src/extreme"
```

The five training sources are LAFAN1 (40), the published BONES-SEED diversity
selection (10,000), KungfuAthlete (635), kneeling and crawling (56) and
XtremeMotion (14). The 308 held-out Extreme clips come from separate
KungfuAthlete source videos. The two `groups.json` files bind cuts to videos.

Download the four frozen [MotionDecode benchmark splits](https://github.com/EGalahad/sim2real/blob/main/scripts/tracking_experiment/manifests/motiondecode.json)
for evaluation only. Keep their source licenses. The benchmark importer
reads ordered `motion-list.txt`, validates checksums where provided and
uses each manifest's timestep and joint order.

```bash
while read -r domain revision; do
  dir="$raw/motiondecode/$domain"
  hf download "elijahgalahad/any4hdmi-g1-motiondecode-$domain" --type dataset \
    --revision "$revision" --local-dir "$dir"
  pack --root "$dir" --benchmark --output "$src/$domain"
done <<'SPLITS'
locomotion 800e020a854af562e69056ca41bf2e6a6c2fb620
manipulation 2764a2361b60226900c2942285a7d06040b1f51d
dance f4df763cf0ab4ddf7b8cf16750214a61d6cdb7a2
ground e234795cb78b9042ccb0a0c6fcfb4f6860136074
SPLITS
tier=mixed
python "$ex/prepare_mixture.py" --profile unitree/g1 --preset "$tier" --root "$src" --output "$data/$tier/g1"
```

Report completion, coverage and root and body RMSE separately on locomotion
(80), manipulation (48), dance (40), ground (60) and Extreme (308). These
are EmbodiChain scores on the published selection, using the task's physics
and termination rules. Keep the held-out set out of model selection.

## Retarget motion

Run `retarget.py` after the selection and recording-group checks. It accepts
the result of any of the three presets or a custom corpus. It also accepts a
directory with a single `motion.npz` (ordered joint names, 50 Hz, float32
XYZ/XYZW/joints, world root velocities, lengths, starts and names). The
source and destination profiles can be any ordered pair of `unitree/g1`,
`dexforce/h1` and `roboparty/rp1`. The source URDF comes from the robot
profile. Prepare the G1 assets with `prepare_lafan1.py` before using G1.

```bash
ex=examples/learning/motion_tracking
data="$PWD/outputs/tracking-data"
tier=mixed  # or lafan1, bones_seed, or a custom corpus folder
python "$ex/retarget.py" --source-profile unitree/g1 --target-profile roboparty/rp1 \
  --source "$data/$tier/g1" --output "$data/$tier/rp1" --device cuda:0 \
  --batch-frames 1024 --cache "$data/cache"

# Reuse G1 checks across targets. Use four workers if memory permits.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$ex/retarget.py" \
  --source-profile unitree/g1 --target-profile dexforce/h1 \
  --source "$data/$tier/g1" --output "$data/$tier/h1" --device cuda:0 \
  --batch-frames 1024 --workers 4 --cache "$data/cache"

# A non-G1 source. For a paired benchmark, convert each target directly
# from the same original source to avoid accumulating approximation error.
python "$ex/retarget.py" --source-profile roboparty/rp1 --target-profile dexforce/h1 \
  --source "$data/$tier/rp1" --output "$data/$tier/h1-from-rp1"
```

`--workers` defaults to 1. With more workers the parent queues whole clips
by length (file bytes for BVH), adding estimated repair work for cached
source contacts. The next free process takes the next clip. Each spawned
process holds a private solver on the **same** device. Reduce workers first
if device memory is tight. Use an `if __name__ == "__main__":` guard for
multi-process Python callers. Jobs share staged input files and publish
in the original order. Use a fresh output directory even on cache hits.

The new corpus reuses clip IDs, order, lengths, recording groups and split
membership. Use the output directory with `--corpus` and its held-out split
with `--generalization`. Keep the original LAFAN1 archives and trained
checkpoints together. Newly fitted references have their own content identity.
For sources already supplied on each robot, `prepare_mixture.py --selection`
can still reuse a selected corpus without fitting it again.

### Human motion

Use an authorized BVH recording. The [example mapping](lafan_bvh.yaml)
matches the LAFAN1 hierarchy. Change its joint names, signed right-handed
world axes and meters per input unit for other recordings. The importer
requires one root, three rotation channels per joint (degrees, declared
intrinsic order), optional leading XYZ position channels and both toes.
Root translation channels are absolute. Non-root translations add to the
joint offset. It interpolates local rotations before FK, estimates a floor
from the lowest ankle or toe, and uses shoulder and hip directions to
recover heading. Clip a representative ground interval into the recording
when it consists entirely of aerial motion.

```bash
python "$ex/retarget.py" --bvh-map "$ex/datasets/lafan_bvh.yaml" \
  --source /path/to/recordings --target-profile unitree/g1 \
  --output "$data/sources/g1/human" --cache "$data/cache"
```

A single BVH or a directory of `*.bvh` files produces a raw source named by
file stems. Add `human: {path: human/motion.npz}` to the training sources of
a custom recipe. Provide recording groups for multiple cuts of one take.

### Calibration, verification and recovery

Supply a robot preset with a local URDF, an ordered `tracking.yaml` and
an adjacent `retargeting.yaml`. Map the 14 semantic frames in the example
profiles to distinct URDF links. The floating link represents pelvis or
chest. Align the zero pose in X-forward, Z-up coordinates. Signed
`seeds` map common axes to local scalar joints, with a leading minus
for reversed direction. Unmapped joints start at rest. Provide drive speed
limits or a positive `speed_limit` in radians/s. Ankle links use spherical
or cylindrical collision pads. H1 uses the tracking profile's sphere
conversion and tip-to-tip capsule lengths. Validate a new asset with
a neutral stance, turning, jumping and floor contact before building a bank.

The following calibration fields belong to the **target** rig.

| Field | Meaning |
|---|---|
| `ik_weights` | Optional `[position, rotation]` weights by semantic part, e.g. `pelvis` or `chest`. One limb entry applies on both sides. BVH limb directions still omit intermediate joint rotations. |
| `hip_anchor_weight` | Blend the measured support ankle (0) and bilateral hip midpoint (1) **after** collision repair. The supplied rigs start at the hip anchor. |
| `support_radius` | Positive soft limit in meters for the additional horizontal adjustment from that anchor (0.008 for the supplied rigs). Reduce it to prioritize the hip path over foot stability. |
| `leg_adjustment` | Maximum stance-leg shortening in meters. The correction uses measured hip height error after scaling by neutral leg reach and aligning the actual pads. Zero disables shortening but keeps support correction. |
| `foot_gap`, `max_abduction` | Desired inner sole gap in meters and hip opening proposal limit in radians. Set both to zero to disable this candidate. Positive values require signed `left_hip_roll` and `right_hip_roll` seeds. |

Each worker reuses its Newton workspace. Both fitting passes replay the
same 12-iteration CUDA graph for each block of independent frames. `--batch-frames` bounds the IK batch.
The converter warms the batched quaternion transform during setup. Keep
the device, precision and batch size fixed when comparing cached outputs.
Robot targets combine 90% scaled hip-relative landmarks with 10% mapped
segment geometry. BVH uses the target segment lengths. The 50 Hz filter,
joint rates and velocity estimates restart at every clip boundary.

The first fit estimates the height of the hip midpoint and the actual
sole geometry. The second changes ankle goals so the legs can shorten
when the hips are too high. A normal term reduces each planted sole gap
even when the foot is sliding. A separate banded solve for each foot
penalizes the horizontal velocity of its contact point, including foot roll.
Source motion and clearance control the weight. Release the goal during
flight. These are soft kinematic targets inspired by
[FRAX support planning](https://github.com/Roboparty/human-humanoid-tools/blob/b2b6569eae18099a13412ceaa3569b5bff0b531e/hhtools/retarget/frax_backend/support.py).
After the second fit, a damped point-Jacobian step corrects remaining
sole motion in parallel on the IK device. Each ankle can use only movable
joints below the feet's common ancestor. The URDF supplies each joint axis
and type, so shared waist coordinates and the root stay fixed in this step.
At 50 Hz, a sole up to 18 mm from the plane gets full height weight, which
fades to zero at 45 mm. Vertical travel reduces the weight on both sides of
a step. A low foot can slide without losing normal support. The two legs
share height correction when one is nearly straight. Joint and rate limits
apply again before projection.

Projection checks the stance fit for up to 16 passes. If a swept sample
still fails, include both enclosing frames, pad each side by 40 frames
and merge overlapping windows. Retry the nominal fit locally with a
ten-frame transition into the surrounding poses, then the local stance
fit if needed. Each attempt has a 130-pass budget. Keep two frames fixed
at each interior seam and recheck the window for speed, ground and self
contacts. A failed window stops publication. No clip-wide restart is
scheduled for an isolated contact.

The [HHT lateral foot rule](https://github.com/Roboparty/human-humanoid-tools/blob/b2b6569eae18099a13412ceaa3569b5bff0b531e/hhtools/robot/foot_geometry.py)
inspired the opening candidate. This implementation projects collision
pads and ankles onto the moving pelvis lateral axis. A narrow gap alone
does not invalidate a crossover or a seated pose. Only a measured contact
between the two hip roll subtrees enables opening in a local time window.
The initial opening limits extra lift to the larger of 20 mm or the local
peak self penetration. The CPU solver projects ground and self contacts
together. If an initial shoulder escape leads to excessive extra lift,
it compares the resulting window with smaller and zero first-roll
proposals. If neither passes, the nominal pose can be retried with
blended boundaries. If that still fails, try the midpoint between the
nominal and already feasible joints at the original root height. Shoulder trials are limited to 32 passes each. Reject
excessive joint changes even if the peak lift improves. Where other body parts support the robot during a deep ground
conflict, a second proposal shares the correction across the contact
Jacobian, a tilt of at most five degrees around the hips and a vertical
shift. It keeps the feasible original unless a complete window with fixed
seams improves the cost of lift, articulation, landmark drift and acceleration.
The solver checks joint rates and three interpolated poses per 20 ms
interval. Residual self penetration above 0.1 mm fails conversion.

A lift above 20 mm can leave a supporting sole in the air. Where the
source still signals support, gather those windows with 40 frames of
context on both sides. Eight local iterations alternate hip-centered
tilt and leg IK with updates to the ground and self-contact constraints.
The leg Jacobians run on the same device and use the same batch limit as
the initial fit. The solver aims for a **soft** upper gap of 2 mm after
the predicted lift. Tangential correction tracks the same sole material
point across each interval. Separate windows have independent time filters.
The hard projection rechecks joint speeds, ground and self contacts at
the window seams and over the 200 Hz sweep. Keep the previous feasible
window if repair fails or requires more than 35 mm of further root lift.

The final FK identifies the lowest sphere or cylinder pads on each foot.
During heel-to-toe transitions it tracks the same material point across
one interval, even when a different pad becomes the lowest. A banded
solve balances horizontal stance motion, anchor deviation and acceleration.
Subtract a Gaussian-smoothed component (five-frame standard deviation at
50 Hz) so that slow travel follows the hip anchor. The additional shift
starts at zero and stays within `support_radius`.
Low source speed and low clearance at both ends of an interval increase
the weight. An airborne foot contributes no contact penalty. This offline
step assumes level ground and does not require contact forces.

Inspect these products beside `motion.npz` in each split.

* `quality.json` records peak input penetration and counts of frames
  deeper than 1 cm for ground and self contacts under the source robot
  geometry at 50 Hz. BVH has no robot collision shapes, so only its foot
  excursion below the estimated plane is available. The input is never
  lifted to improve its score.
* `quality.json` also reports the per-split `cache` totals. `solves` counts
  newly fitted clips, `source_hits` is the subset reusing robot geometry
  checks, and `clip_hits` counts completed outputs reused without fitting.
  `residual_windows` counts merged conflict windows. `residual_frames`
  counts 50 Hz frames sent to local contact retries, including padding
  and repeat attempts. Both are zero if the main sweep succeeds.
* `support_windows` counts the separate support refinement windows.
  `support_frames` counts their 50 Hz frames including padding once.
  `support_accepted` counts the proposals retained after hard projection.
  Inspect the difference between the two window counts for rejected repairs.
* Per-clip results include the main projection pass count, opening frames,
  escape trials and improvements, peak non-foot repair tilt in radians, and the maximum
  extra horizontal shift in meters. `support_speed_m_s` uses the solver's
  soft weights. Ignore this field when `support_weight` is zero.
* `corrections.npz` has the same digest and frame order as the archive.
  Slice `floor_lift_m` and `max_joint_correction_rad` with the archive's
  `starts` and `lengths` to find large changes from the filtered,
  foot-aligned poses.

The benchmark recomputes FK and geometry. It scores target ankle motion
on fixed source intervals below 120 mm with less than 2 mm of motion in
20 ms. Slip tracks the same material point on the lowest pads over each
interval, in mm/s. Both speed averages include hovering samples. Coverage requires the
lowest pad to be within 10 mm of the floor at both ends of an interval.
For recovery clips, compare all `fallAndGetUp` rows using the same source
intervals. Weight speed and coverage by the number of matching foot
intervals and hip errors by the number of frames.
Always read the speeds together with near-ground coverage. Rolling
can move an ankle without sliding, and a hovering foot can be stationary.
Review peak hip height errors for recovery and combat clips as well as
mean body error. Sampled geometry cannot establish dynamic feasibility.

Choose a fresh output. An invalid clip fails the build with its name.
An empty `--cache` pays for source checks and target conversion. Changing
only the target can reuse 50 Hz source checks keyed by pose content,
source configuration, collision assets and check version. BVH skips the
robot audit. Repeating the full request with a fresh output reuses the
completed clips, including the 200 Hz projection result. A complete hit
still reads and validates the input, reassembles the archive and writes
diagnostics. Keep the device and IK batch size fixed. The conversion
cache version has changed. Earlier conversions will be recomputed. Keep
the cache local to a trusted workspace. Scratch space includes decompressed
source and destination states for the active split plus the final archive.
Parallel jobs also need space for the staged per-clip results.
Training uses only the published corpus.

To measure a small source bank, run the following from the checkout.
Additional `--candidate` directories must have the same target joints and
identical ordered clip names and frame counts.

```bash
python -m scripts.benchmark.robotics.motion_retargeting \
  --source "$data/sources/g1/xtreme" --source-profile unitree/g1 \
  --target-profile dexforce/h1 --output retarget-benchmark.md
python -m scripts.benchmark.robotics.motion_retargeting \
  --source /path/to/recordings --bvh-map "$ex/datasets/lafan_bvh.yaml" \
  --target-profile unitree/g1 --output human-benchmark.md
```

For a full regression, run the 40-clip G1 archive through both targets.
Use the earlier converted target archive as a paired candidate. For
scoring only, pass `--repeats 0` and one or more `--candidate` directories.
Keep the same target URDF, frame map and clip origins for every result.

```bash
for robot in dexforce/h1 roboparty/rp1; do
  python -m scripts.benchmark.robotics.motion_retargeting \
    --source "$EMBODICHAIN_DATA_ROOT/LAFAN1G1" --source-profile unitree/g1 \
    --target-profile "$robot" --candidate "before/${robot##*/}" \
    --repeats 1 --per-clip --output "${robot##*/}-lafan1.md"
done
```

Check all six `fallAndGetUp` clips, especially zero-based frames 6458 of
`fallAndGetUp1_subject1` and 331 of `fallAndGetUp2_subject2`. Inspect
frame 6004 of `fallAndGetUp1_subject4` for rolling contact, frame 11522 of
`fightAndSports1_subject4` for an arm escape affecting the hips, and `sprint1_subject4` for
wrist clearance. Check frame 9741 of `run1_subject5` for an exaggerated
lift after a brief leg crossing, and 6425 of `dance2_subject3` for a
wrist touching the hip. Use `--per-clip` to locate new peaks. The regression
tests use local assets and can run with
`python -m pytest --run-gpu -m gpu tests/data_pipeline/test_retargeting.py`.

By default the benchmark times three full single-process conversions after
one warm-up. The timer includes model construction and archive writing.
Use `--workers` to change concurrency. The benchmark times uncached
conversions. To compare cache modes separately, use the shell's `time`
on the first two commands above with a new cache, then repeat the second
command with a different output path. Report the `cache` counts with
each time. When comparing per-clip throughput across tools, report the worker count,
warm-up, input format and timed stages alongside the results.
The benchmark recomputes
FK from the output archive with MuJoCo. For each frame, compare the twelve
bilateral landmarks relative to the hip midpoint, scaling the source by
the neutral hip-to-ankle reach ratio. Travel compares horizontal hip
displacement from the start of each clip. Absolute XY retains the initial
world-space offset. Z compares absolute world
hip heights without subtracting the initial offset. Chest angle uses the original
world heading. For BVH the source is the decoded human skeleton before
fitting. These geometric errors measure different quantities from the
solver residuals in `quality.json` and the policy tracking scores.

## Custom data

For custom data, copy [custom.yaml](custom.yaml) and edit `train` and the
optional `heldout` section. Use `--config my.yaml` in place of `--preset`.
Each `path` is relative to the robot's source root. Each value names a
MotionLibrary archive with XYZW root orientation and world velocities.
See the [small reproducible example](../README.md#custom-datasets) for
source groups, diversity filtering, cross-robot selection and evaluation.
