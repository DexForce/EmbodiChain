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

## Other robots and custom data

The shared input is a prepared G1 library plus its URDF. For LAFAN1,
`prepare_lafan1.py` resamples the published G1 retargets. The BONES-SEED
importer and the other G1 sources supply their own G1 joint trajectories.
These tools do not estimate a human skeleton from video.

| Target | Offline solver | Checks and corrections |
| --- | --- | --- |
| [DexForce H1](../../../../extensions/src/embodichain/extensions/robots/dexforce/h1/retargeting/) | Map the pelvis to the torso, reverse the waist chain and fit both arms and legs by IK | Joint limits and rates, floor clearance and swept self-collisions at 200 Hz |
| [RoboParty RP1](../../../../extensions/src/embodichain/extensions/robots/roboparty/rp1/retargeting.py) | Align shared axes, scale by sole reach and fit both ankle poses with damped IK | Joint and speed limits, source sole clearance and root height |

RP1 has no full-body swept collision pass. For a new robot, supply a
matching retargeter or an already retargeted archive. The learning methods
share one loader and sampler.

Use the target robot's joint order, assets and dynamics for each retarget.
Keep all original names, lengths and recording IDs. A failed IK or collision
check invalidates the build. Never drop hard clips from one robot's evaluation.
Run this after building the corresponding G1 preset.

```bash
profile=dexforce/h1              # or roboparty/rp1
robot=${profile#*/}
target="$data/sources/$robot"
mkdir -p "$target"
ln -s "$EMBODICHAIN_DATA_ROOT/LAFAN1${robot^^}" "$target/lafan"
case "$tier" in
  lafan1) parts=() ;;
  mixed) parts=(bones_10k kungfu kneel_crawl xtreme locomotion manipulation dance ground extreme) ;;
  bones_seed) parts=(bones_seed) ;;
esac
for part in "${parts[@]}"; do
  if [ ! -e "$src/$part/robot" ]; then ln -s "$src/lafan/robot" "$src/$part/robot"; fi
  python "$ex/retarget_$robot.py" --source "$src/$part" --output "$target/$part" --batch-frames 500000 || break
done
python "$ex/prepare_mixture.py" --profile "$profile" --root "$target" --preset "$tier" \
  --selection "$data/$tier/g1" --output "$data/$tier/$robot"
```

`--batch-frames` keeps every clip intact, including a single clip longer than
the budget. It stages the source and target arrays on disk and publishes
`motion.npz` and any `groups.json` only after all batches pass. Omit it for
the original single-pass converters and H1 auxiliary outputs. The H1
converter retries swept collision projection on the least penetrating
candidate when all ordinary profiles fail. The same penetration, floor and
joint-rate checks apply to this retry.

For custom data, copy [custom.yaml](custom.yaml) and edit `train` and the
optional `heldout` section. Use `--config my.yaml` in place of `--preset`.
Each `path` is relative to the robot's source root. Each value names a
MotionLibrary archive with XYZW root orientation and world velocities.
See the [small reproducible example](../README.md#custom-datasets) for
source groups, diversity filtering, cross-robot selection and evaluation.
