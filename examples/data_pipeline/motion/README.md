# Build and retarget motion datasets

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

## Prepare LAFAN1

```bash
embodichain run-example data_pipeline/motion/prepare_lafan1.py
```

The entry downloads the fixed public source revision and prepares
`$EMBODICHAIN_DATA_ROOT/LAFAN1G1/`:

| Output | Contents |
|---|---|
| `motion.npz` | 40 clips, 441,140 frames, 29 joints, 50 Hz, XYZW root quaternions and world-frame velocities |
| `preparation.json` | Source revision, clip/frame/joint counts and preparation parameters |
| `SOURCES.md`, `sources/retargeting/` | Source URLs, revision and upstream notices |

The data sources are:

- Original motion capture: [Ubisoft La Forge LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), under [CC BY-NC-ND 4.0](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt).
- G1 retargeting project: [Unitree Robotics LAFAN1 Retargeting Dataset](https://www.modelscope.cn/datasets/unitreerobotics/LAFAN1_Retargeting_Dataset).
- Download mirror: [lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/ce1572906efe6157840e8474d5a0d7aa87481e74), fixed at revision `ce1572906efe6157840e8474d5a0d7aa87481e74`.

Preparation resamples the supplied 30 Hz joint trajectories to 50 Hz on the local
machine and retains their source notices. Pass `--source DIR` to read
`DIR/g1/*.csv` offline or `--cache-dir DIR` to choose a download cache.

Geometry is resolved independently. Training, replay and IK use the registered
`UnitreeG1Motion` asset from [Unitree's G1 description](https://github.com/unitreerobotics/unitree_ros/tree/adb48c7910ef8404ca34a07df95fc3acbb09f318/robots/g1_description).
The asset includes the 29-DoF URDF, its 35 referenced meshes and the upstream
BSD 3-Clause license. To populate the cache before going offline, run
`embodichain data download --name UnitreeG1Motion`. For a local installation,
place the URDF and `meshes/` under `$EMBODICHAIN_DATA_ROOT/UnitreeG1Motion/`.
Packing CSV files requires only the ordered joint names.

## Build and use a preset

Run from the EmbodiChain checkout. Use a new output directory for each
build. Set `EMBODICHAIN_DATA_ROOT` to the parent of the existing
[LAFAN1 archives](#prepare-lafan1). These commands work with LAFAN1 alone.

```bash
ex=examples/data_pipeline/motion
tracking=examples/learning/motion_tracking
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

For inputs named `motion.npz`, the builder also copies any `SOURCES.md`,
`preparation.json` and upstream notices in `sources/retargeting/` from the
archive directory. It stores the preparation record as `sources/preparation.json`.
Retargeting preserves these paths relative to the following directories.

- For a single training source without a held-out split, use the corpus root.
  For example, `lafan1` keeps the source revision in `sources/preparation.json`.
- For multiple sources or a held-out split, use `sources/<split>/<source>/`.
  For example, `mixed` keeps the LAFAN1 notices in
  `sources/train/lafan/sources/retargeting/`.

```bash
robot=g1
method=blinkmimic   # supermimic, blinkmimic or xmimic_v2
bank="$data/$tier/$robot"
run="outputs/$tier-$robot-$method"
python "$tracking/train.py" --env "$task/env.$robot.mujoco_warp.yaml" --agent "$method" \
  --corpus "$bank" --output "$run" --no-evaluate-final
python "$tracking/evaluate.py" "$run/last.pt" --output "$run/in-library.json" --num-envs 128
if [ -f "$bank/heldout/motion.npz" ]; then
  python "$tracking/evaluate.py" "$run/last.pt" --generalization "$bank" \
    --output "$run/heldout.json" --num-envs 128
fi
```

Use `--iterations 4 --num-envs 64` on training for a short wiring check.
The LAFAN1 preset preserves archive bytes, clip names, reset probabilities
and scoring anchors. Omitting `--corpus` still runs the original deployment.
The other presets use the [corpus sampling controls](#sampling-and-evaluation).
The evaluator batches all clips, defaulting to at most 512 parallel environments.
For large banks, run evaluation after training exits to release GPU memory.
For an unfiltered single source, the builder validates disk-backed arrays in blocks and copies the original NPZ unchanged. Allow space for both the final file and uncompressed staging arrays. During training, the full 47,334,592-frame G1 bank alone occupies about 12.5 GiB of device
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
hf download bones-studio/seed g1.tar.gz metadata/seed_metadata_v004.parquet LICENSE.md README.md \
  --repo-type dataset --revision 2f59b2077b9da34dd4e43618e705c7cb962c9a66 \
  --local-dir "$raw"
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
It writes one uncompressed archive in sorted path order. Its `groups.json` pairs each v004 `_M` mirror with the original recording.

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
KungfuAthlete source videos. Pass `--kungfu-qa` on both sides to bind cuts to
the same original video.

Keep each generated `groups.json` alongside its `motion.npz`. Mixed reads
`bones_10k/groups.json` so a BONES-SEED take and its `_M` mirror share a
recording ID, just as in the standalone preset. Both can remain in training.
The builder rejects a recording shared across training and held-out splits
before diversity selection. If the file is missing, rerun the `--bones-list`
step in a fresh directory before building Mixed.

Download the four frozen [MotionDecode benchmark splits](https://github.com/EGalahad/sim2real/blob/main/scripts/tracking_experiment/manifests/motiondecode.json)
for evaluation only. Keep their source licenses. The benchmark importer
reads ordered `motion-list.txt`, validates checksums where provided and
uses each manifest's timestep and joint order.

```bash
while read -r domain revision; do
  dir="$raw/motiondecode/$domain"
  hf download "elijahgalahad/any4hdmi-g1-motiondecode-$domain" --repo-type dataset \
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

## Custom data

Copy [custom.yaml](datasets/custom.yaml). Each named source specifies a 50 Hz XYZW
`motion.npz` relative to `--root` in the input profile's joint order.
The example combines LAFAN1 with 24 of 32 kneeling clips and holds out
24 crawling clips. Use the variables from [setup](#build-and-use-a-preset)
and the PartyMimic checkout [above](#mixed-training-and-transfer-evaluation).
Only the bundled kneeling and crawling files are needed for this example.

```bash
raw="$PARTY/assets/motions/kneel_crawl/g1"
tier=custom
python "$ex/prepare_mixture.py" --profile unitree/g1 --root "$raw" --party-glob '*膝*.npz' --output "$src/kneel"
python "$ex/prepare_mixture.py" --profile unitree/g1 --root "$raw" --party-glob '*爬行*.npz' --output "$src/crawl"
python "$ex/prepare_mixture.py" --profile unitree/g1 --root "$src" \
  --config "$ex/datasets/custom.yaml" --output "$data/$tier/g1"
```

- `--party-glob` expects pelvis-first `body_pos_w`, WXYZ `body_quat_w`,
  `joint_pos` and `fps`. Each recording is resampled independently.
- Only training sources accept `limit` and `clusters`. The builder selects
  whole clips for diversity using overlapping one-second windows of height,
  tilt, travel speed, yaw rate and joint speed. Repeated motion contributes
  less to the score. Use `--selection DIR` to reuse a selection on an
  independently prepared robot archive.
- Set `groups: takes.json` to map every clip name to a recording ID when
  cuts, views or mirrors share a take. Without a mapping, each exact clip name
  identifies one recording. The Party importer groups trailing `_p<number>`,
  `_M` and `_mirror` suffixes in its sidecar. Shared recordings
  and identical poses across splits fail validation before selection.
- Omit `heldout` for training only. One unfiltered training source keeps
  the original names. Other builds prefix names with the source key.

## Sampling and evaluation

Set `workflow.corpus` relative to the training YAML file, or `--corpus`
relative to the working directory. The corpus manifest carries the defaults.
Rebuild earlier draft manifests in a new output directory. Regenerate missing
`groups.json` files with the corresponding source importer. Start a new run
for the updated corpus. Earlier checkpoints lack the candidate and held-out
identities required for paired evaluation and resume.

The following top-level fields in the **dataset** recipe are also the
defaults when omitted. Use `sampling: {}` for ordinary time-based resets.
Only choose `evaluation: deployment` if the deployed scoring anchors
refer to this exact library. The LAFAN1 recipe uses those two settings.
Held-out evaluation always uses full clips without deployment anchors.

```yaml
sampling: {clusters: 24, failure_fraction: 0.3}
evaluation: full_clip
```

With these defaults, the uniform share balances up to 24 motion clusters.
With failure history, 30% of resets sample the bin before a recent physical
termination within the same clip. Timeouts and clip ends do not count as
failures. Set `clusters` or `failure_fraction` to zero under
`workflow.task_options.sampler` to disable either mechanism independently.

Before allocating sampling buffers the sampler checks the number of
clip-local bins. If this exceeds the 16,777,216-category limit, increase
`bin_seconds` or split the corpus. At 50 Hz, a 0.06 s bin fits the full
BONES-SEED selection while a 0.04 s bin exceeds the limit.

Choose checkpoints on training data. Before scoring a corpus checkpoint,
the default evaluator matches the loaded states and ordered names to the
saved training split. Use an explicit motion path or clip selection to run
a separate diagnostic. `--generalization` checks the corpus
digest saved in the checkpoint, including candidate pools, selected splits,
source labels and recording groups. You can move the corpus as a unit.

Before starting the simulator, the evaluator reads both `train/motion.npz`
and `heldout/motion.npz`. It checks the 50 Hz layout, clip order and float32
state digests using the checkpoint's joint order. Missing files or changed
states stop evaluation even with an unchanged manifest. Splits are checked
one at a time. Set `TMPDIR` to a writable directory with room for the larger
split's uncompressed `qpos` and `qvel` arrays.

Scoring starts at frame zero of each held-out clip and runs until completion
or termination. Read coverage and completion alongside root and body RMSE
in `generalization.by_source`. Errors include only the observed prefix.

## Packed motion format

Each archive contains `names`, `lengths`, scalar `fps`, `qpos` and `qvel`.
For `N` total frames and `J` ordered joints, store positions as
`[N, 7 + J]` (world XYZ, XYZW, joints) and velocities as `[N, 6 + J]`
(world linear, world angular, joints). Use finite float32 states at 50 Hz,
nonzero quaternions and at least two frames per clip. Writers include
`starts`, `joint_names` and `quaternion_order`. When omitted, readers infer
consecutive starts from lengths and take joint order and XYZW from the
declared profile. Supplied metadata must agree. Both array memory orders
are accepted. Split comparisons treat opposite quaternion signs as the same
rotation. Checkpoints still verify the exact float32 state digest.

Inspect a split using the same public API as training. Set `corpus_dir` to the
prepared robot directory and `joint_names` to the ordered deployment joints.

```python
from pathlib import Path
from embodichain.data_pipeline.datasets.motion import MotionCorpus, MotionLibrary

corpus = MotionCorpus(Path(corpus_dir))
split = corpus.train
motions = MotionLibrary.from_npz(split.path, joint_names, quaternion_order="xyzw")
split.verify(motions.content_digest, motions.names)
print(motions.num_clips, motions.num_frames, corpus.sampling, corpus.evaluation)
print(corpus.digest, split.names[0], split.sources[0], split.groups[0])
```

`build_corpus` returns a validated `MotionCorpus`. Its `splits()` iterator yields
`(name, split)` pairs in train then held-out order. A converted corpus uses
the same protocol. `MotionCorpus.write_retargeted` checks the complete ordered
layout, preserves source groups and candidate identities, and rejects overlap
between converted poses before the staged output is published.

## Retarget motion

Run the converter once per target after selecting clips. Any ordered pair
of `unitree/g1`, `dexforce/h1` and `roboparty/rp1` is valid. Provide a
prepared corpus or a directory with [`motion.npz`](#packed-motion-format).
Use a new output directory for each build.

```bash
for profile in dexforce/h1 roboparty/rp1; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python "$ex/retarget.py" \
    --source-profile unitree/g1 --source "$data/$tier/g1" \
    --target-profile "$profile" --output "$data/$tier/${profile#*/}" \
    --device cuda:0 --workers 4 --cache "$data/cache"
done
```

The converter and benchmark resolve both robots through their own profiles.
Use `--source-urdf PATH` or `--target-urdf PATH` for local geometry.
A motion directory only supplies trajectories and provenance.
Keep the selected model's links, joint order and calibration consistent.

Each worker owns a solver on the same GPU. Reduce `--workers` (default 1)
or `--batch-frames` (default 1024) if memory is tight. Guard multi-process
Python entry points with `if __name__ == "__main__":`. The cache reuses
source checks across robots and completed clips for identical conversions.
Allow space for the staged split, per-clip cache and final archive.

Clip order, durations, recording IDs and splits are preserved. New poses
have a new content digest. Keep the original archive with its checkpoint.
Read the target root and joint order from `retargeting.json` for a single
archive or `manifest.json` under `retargeting` for a corpus. The converter
preserves [source records](#build-and-use-a-preset) separately from target
metadata. The offline pipeline schedules whole clips and only creates `RetargetSolver`
when a clip needs fitting. The solver owns FK, target mapping, GPU IK,
support recovery and contact projection.

### Human motion

Use an authorized BVH recording. The [example mapping](datasets/lafan_bvh.yaml)
matches the LAFAN1 hierarchy. Change its joint names, signed right-handed
world axes and meters per input unit for other recordings. The importer
requires one root, three rotation channels per joint (degrees, declared
intrinsic order), optional leading XYZ position channels and both toes.
Root translation channels are absolute. Non-root translations add to the
joint offset. It interpolates local rotations before FK, estimates a floor
from the lowest ankle or toe, and uses shoulder and hip directions to
recover heading. The second percentile of the lowest foot height defines
one floor for the clip. All landmarks, support corrections and benchmark
measurements share this origin. Calibration is fixed at job creation.
If a BVH changes between scheduling and decoding, restart the conversion. Clip a representative ground interval into the recording
when it consists entirely of aerial motion.

```bash
python "$ex/retarget.py" --bvh-map "$ex/datasets/lafan_bvh.yaml" \
  --source /path/to/recordings --target-profile unitree/g1 \
  --output "$data/sources/g1/human" --cache "$data/cache"
```

A single BVH or a directory of `*.bvh` files produces a raw source named by
file stems. Add `human: {path: human/motion.npz}` to the training sources of
a custom recipe. Provide recording groups for multiple cuts of one take.

### Add a robot

Place the robot files under `extensions/src/embodichain/extensions/robots/<vendor>/<model>/`.

| File | Contents | Required for |
|---|---|---|
| `motion.yaml` | Robot ID, floating root, URDF (`replay_asset`), ordered `joint_names`, `rest`, optional `max_velocity` and foot pads | Packing, retargeting and training |
| `retargeting.yaml` | Semantic frames, signed seeds, fitting weights and constraints | Offline retargeting |
| `tracking.yaml` | Tracking links, torso, action scales, drives and optional reflection | Motion Tracking |

Use an explicit ordered joint list for a new model. An existing locomotion
profile can supply joint order and rates, as for G1. The offline tools work
without a task, checkpoint, tracking weights or scoring configuration.
The public `embodichain.extensions.robots.motion` API provides
`load_motion_profile(key)`, `load_retarget_rig(key, asset=...)` and
`load_tracking_profile(key)`. Select a default archive in a task deployment
with `env.extensions.motion_tracking.motion_path`. See the
[training guide](../../learning/motion_tracking/README.md).
Python callers can construct `embodichain.compute.motion.RetargetRig`
directly and pass it to `embodichain.data_pipeline.retargeting.retarget`.

Map the 14 semantic frames in the example
profiles to distinct URDF links. The floating link represents pelvis or
chest. Align the zero pose in X-forward, Z-up coordinates. Signed
`seeds` map common axes to local scalar joints, with a leading minus
for reversed direction. Unmapped joints start at rest. Provide drive speed
limits or a positive `speed_limit` in radians/s. Ankle links use spherical
or cylindrical collision pads. H1 uses the shared motion profile's sphere
conversion and tip-to-tip capsule lengths. Validate a new asset with
a neutral stance, turning, jumping and floor contact before building a bank.

The following calibration fields belong to the **target** rig.

| Field | Meaning |
|---|---|
| `ik_weights` | Optional `[position, rotation]` weights by semantic part, e.g. `pelvis` or `chest`. One limb entry applies on both sides. BVH limb directions still omit intermediate joint rotations. |
| `support_radius` | Maximum horizontal stance adjustment from the hip anchor in meters (default 0.008). |
| `leg_adjustment` | Maximum stance-leg shortening in meters. The correction uses measured hip height error after scaling by neutral leg reach and aligning the actual pads. Zero disables shortening but keeps support correction. |
| `foot_gap`, `max_abduction` | Desired inner sole gap in meters and hip opening proposal limit in radians. Set both to zero to disable this candidate. Positive values require signed `left_hip_roll` and `right_hip_roll` seeds. |

### Check a conversion

The two batched Newton IK passes fit the pose and refine support.
The solver uses [lateral foot separation](https://github.com/Roboparty/human-humanoid-tools/blob/b2b6569eae18099a13412ceaa3569b5bff0b531e/hhtools/robot/foot_geometry.py)
only for collisions between legs. It treats [ground support and tangential motion](https://github.com/Roboparty/human-humanoid-tools/blob/b2b6569eae18099a13412ceaa3569b5bff0b531e/hhtools/retarget/frax_backend/support.py)
separately. Contact repair rechecks joint speeds and swept geometry at
200 Hz. An unresolved collision prevents publication.

- `quality.json` records source geometry, clip errors and cache counts
  (`solves`, `source_hits`, `clip_hits`). `residual_windows` and
  `residual_frames` count local contact retries. Compare `support_accepted`
  with `support_windows` to find rejected support refinements. A rejected
  proposal retains the previous feasible window.
- `corrections.npz` records `floor_lift_m` and `max_joint_correction_rad`.
  Check its content digest and use the motion archive's starts and lengths.
- For paired scoring, pass a target archive directory with the same ordered
  clip names and lengths. Use `--repeats 0` for scoring alone. A positive
  repeat count times uncached conversions after one warmup.

```bash
python -m scripts.benchmark.robotics.motion_retargeting \
  --source "$data/$tier/g1/train" --source-profile unitree/g1 \
  --target-profile roboparty/rp1 --candidate "$data/$tier/rp1/train" \
  --per-clip --repeats 0 --output rp1.md
```

Scoring processes whole clips in batches. Set `TMPDIR` to a writable
filesystem with room for the unpacked source and candidate states plus
104 bytes per frame for the exact global percentiles. Chest rotation is
measured relative to each rig's zero pose.

Interpret slip and coverage together. The benchmark follows one sole point
over each 20 ms interval where the source ankle starts below 120 mm and
moves less than 2 mm. Coverage requires the target sole to stay within
10 mm of ground at both ends. Horizontal travel starts at the first frame.
Hip height and absolute XY retain the world origin. For difficult motions
check peak height errors as well as means.

### Isolate the effect of contact repair

Use a small matched selection. The ablation holds the source and four
outputs in memory. Run the external backend separately and export its
50 Hz target states as `motion.npz` in target joint order, with world
XYZ, XYZW quaternions and the same clip names and frame counts as the
source. Each BVH name is its filename stem. The benchmark uses those
names to pair clips even when the external archive is reordered.

```bash
python -m scripts.benchmark.robotics.motion_retargeting_ablation \
  --source "$g1_selection" --source-profile unitree/g1 \
  --target-profile roboparty/rp1 --candidate "$hhtools_rp1" \
  --output results/g1-rp1

python -m scripts.benchmark.robotics.motion_retargeting_ablation \
  --source "$soma_bvh" --bvh-map "$soma_mapping" \
  --target-profile unitree/g1 --candidate "$soma_g1" \
  --output results/soma-g1
```

Choose a fresh output directory. Each stage writes `motion.npz` when
at least one clip succeeds.

| Stage | What is scored |
|---|---|
| `embodi_initial` | Both whole-body IK passes, including filtered joints, rate limits and sole-height alignment, before the contact correction shared below. |
| `embodi_full` | The standard solver result, including local retries from the first IK pass. |
| `external_initial` | The supplied poses, including any processing already applied by the external backend. |
| `external_repaired` | The supplied poses after local-frame conversion, joint bounds and rates, sole-height alignment and shared contact repair. Retries use this external fit alone. |

Both repaired stages use source-derived goals, the same target geometry,
differential foot IK, swept collision checks, local support recovery and
horizontal stabilization. The external branch skips both whole-body IK
passes and their joint smoothing. Treat initial poses as diagnostic data.

`report.md` uses the same independent scorer as `--candidate`. Compare
the **common** rows on clips that succeeded in all four stages. **Available**
rows pool all successes of one stage when its selection differs. Check
`failures.json` for missing, mismatched or infeasible clips before comparing
quality. The stage times include first calls and exclude source preparation,
archive I/O and external conversion. Measure end-to-end throughput separately
with the regular benchmark and the external converter on the same hardware.
