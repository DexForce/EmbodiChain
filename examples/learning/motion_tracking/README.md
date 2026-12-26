# Motion tracking on Unitree G1, DexForce H1 and RoboParty RP1

Train a 29-joint Unitree G1, a 31-joint DexForce H1 or a 28-joint RoboParty RP1 to track motion
references at 50 Hz. Choose a [dataset](#choose-a-dataset) independently of the robot and method. The training loop fits a Robot World Model (RWM) to
measured transitions and uses APG Actor-Critic to update a policy through
differentiable model rollouts.

See [the comparison procedure](#compare-g1-h1-and-rp1) for paired timing and scoring.
Start with runtime installation and motion preparation below. Then
[train from scratch](#train-from-scratch) or
try the published [G1 world model](#download-and-evaluate-the-pretrained-model) or
[DexForce H1 ONNX actor](#try-the-pretrained-dexforce-h1-policy).
Use the same shell and asset cache for each step. The installed
`embodichain run-example` entry supports data and outputs outside the source
checkout.

## Install the runtime

From the repository root, install EmbodiChain and its bundled tasks and models
in a Python 3.11 environment on Linux.

```bash
uv venv --python 3.11 .venv-g1
uv pip install --python .venv-g1/bin/python --torch-backend cu128 \
  'torch>=2.10,<2.11' 'torchvision>=0.25,<0.26'
uv pip install --python .venv-g1/bin/python \
  --index http://pyp.open3dv.site:2345/simple/ \
  --index-strategy unsafe-best-match --allow-insecure-host pyp.open3dv.site '.[learning]' ./extensions
uv pip check --python .venv-g1/bin/python
source .venv-g1/bin/activate
embodichain run-example learning/motion_tracking/train.py --help
```

Installing EmbodiChain selects its simulator dependency. The native runtime
requires a compatible CUDA driver. Record the source revision and installed
simulator build with run results.

The Python 3.11 dependency profile uses PyTorch 2.10, TorchVision 0.25 and
TorchCodec 0.10. The first install command selects CUDA 12.8 wheels for Torch and
TorchVision. The complete training recipe was run on a single NVIDIA RTX PRO
5000 with 72 GiB of memory. The functional recipe uses smaller networks, batches
and replay storage.

TorchCodec requires FFmpeg shared libraries, and the simulator requires EGL/OpenGL
runtime libraries. On Ubuntu, install them with
`sudo apt install ffmpeg libegl1 libgl1 libglu1-mesa libopengl0 libsm6 libvulkan1`. Conda also provides FFmpeg through
`conda install -c conda-forge ffmpeg`. FastRT replay uses an NVIDIA GPU.

Create a workspace and select its asset cache:

```bash
mkdir -p g1-workspace
cd g1-workspace
export EMBODICHAIN_DATA_ROOT="$PWD/data"
```

Keep this environment variable set for data preparation, evaluation, training and
replay. Without it, assets use `~/.cache/embodichain_data`.

## Prepare the motion data

```bash
embodichain run-example learning/motion_tracking/prepare_lafan1.py
```

The entry downloads the fixed public source revision and prepares
`$EMBODICHAIN_DATA_ROOT/LAFAN1G1/`:

| Output | Contents |
|---|---|
| `motion.npz` | 40 clips, 441,140 frames, 29 joints, 50 Hz, XYZW root quaternions and world-frame velocities |
| `robot/` | G1 URDF, meshes and robot-local notices |
| `preparation.json` | Source revision, clip/frame/joint counts and preparation parameters |
| `SOURCES.md`, `sources/retargeting/` | Source URLs, revision and upstream notices |

The data sources are:

- Original motion capture: [Ubisoft La Forge LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), under [CC BY-NC-ND 4.0](https://github.com/ubisoft/ubisoft-laforge-animation-dataset/blob/master/license.txt).
- G1 retargeting project: [Unitree Robotics LAFAN1 Retargeting Dataset](https://www.modelscope.cn/datasets/unitreerobotics/LAFAN1_Retargeting_Dataset).
- Download mirror: [lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/tree/ce1572906efe6157840e8474d5a0d7aa87481e74), fixed at revision `ce1572906efe6157840e8474d5a0d7aa87481e74`.

Preparation resamples the supplied 30 Hz joint trajectories to 50 Hz on the local
machine and retains their source notices. The robot description retains its
upstream BSD 3-Clause notice. `--source` accepts an existing source directory;
`--cache-dir` selects a Hugging Face download cache.

## Choose a dataset

| Option in `prepare_mixture.py` | Train | Evaluation |
| --- | ---: | --- |
| [`--preset lafan1`](datasets/lafan1.yaml) | 40 LAFAN1 clips | Original regression and time to 0.82 |
| [`--preset mixed`](datasets/mixed.yaml) | 10,745 clips from five sources | 228 MotionDecode and 308 Extreme clips held out |
| [`--preset bones_seed`](datasets/bones_seed.yaml) | 129,514 BONES-SEED clips including mirrors | In-library coverage |
| [`--config my.yaml`](datasets/custom.yaml) | Configurable sources and diversity limits | Optional held-out domains |

See the [dataset preparation guide](datasets/README.md) for pinned downloads,
format conversion, retargeting and training commands. Use the same dataset
directory for all methods on one robot. Train with `--corpus DIR`. Evaluate
the training library by default or use `--generalization DIR` for a paired
held-out split. Keep the default deployment for LAFAN1 if you do not need
a manifest.

## Custom datasets

Copy [custom.yaml](datasets/custom.yaml) to define your own split. The example combines LAFAN1 with
24 diverse clips from 32 kneeling candidates. All 24 crawling clips
(14 source takes) are reserved for generalization. This small split tests an
unseen motion family. The [PartyMimic project](https://roboparty.github.io/PartyMimic/)
reports a separate 536-clip benchmark.

### Prepare the sources

Start with the prepared LAFAN1 archives for each robot you plan to run.
Set `EMBODICHAIN_DATA_ROOT` to their parent. Set `PARTY` to a local
[PartyMimic checkout](https://github.com/Roboparty/PartyMimic/tree/b8836053acb2f096477b896dd5231e498f073aa9)
at that revision. Only its 56 G1 motion files are needed. Keep the
[upstream notices](https://github.com/Roboparty/PartyMimic/blob/b8836053acb2f096477b896dd5231e498f073aa9/THIRD_PARTY_NOTICES.md)
with source data. No external trainer or additional Python package is required.

Run from the checkout root with a new output directory. The adapter reads
pelvis-first `body_pos_w`, WXYZ `body_quat_w`, `joint_pos` and `fps`.
Use input columns in the indicated profile's joint order. Each clip is
resampled independently at 50 Hz with world-frame velocities.

```bash
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
root="$PWD/outputs/mixed-data"
src="$root/sources"
raw="$PARTY/assets/motions/kneel_crawl/g1"
mkdir -p "$src/g1"
ln -s "$EMBODICHAIN_DATA_ROOT/LAFAN1G1" "$src/g1/lafan"
python "$ex/prepare_mixture.py" --profile unitree/g1 --root "$raw" --party-glob '*膝*.npz' --output "$src/g1/kneel"
python "$ex/prepare_mixture.py" --profile unitree/g1 --root "$raw" --party-glob '*爬行*.npz' --output "$src/g1/crawl"
python "$ex/prepare_mixture.py" --profile unitree/g1 --root "$src/g1" --config "$ex/datasets/custom.yaml" --output "$root/g1"
```

For H1 and RP1, reuse the existing converters and the G1 selection.
The source directories need the G1 robot model for the converters.
The split, take IDs, clip names, order and frame counts must match across
robots. Each robot gets its own state digest.

```bash
for part in kneel crawl; do
  ln -s "$src/g1/lafan/robot" "$src/g1/$part/robot"
done
for profile in dexforce/h1 roboparty/rp1; do
  robot=${profile#*/}
  mkdir -p "$src/$robot"
  ln -s "$EMBODICHAIN_DATA_ROOT/LAFAN1${robot^^}" "$src/$robot/lafan"
  for part in kneel crawl; do
    python "$ex/retarget_$robot.py" --source "$src/g1/$part" --output "$src/$robot/$part"
  done
  python "$ex/prepare_mixture.py" --profile "$profile" --root "$src/$robot" \
    --config "$ex/datasets/custom.yaml" --selection "$root/g1" --output "$root/$robot"
done
```

### Add datasets and control sampling

Each source in `train` or `heldout` names a 50 Hz XYZW MotionLibrary
archive relative to `--root`. Keep its joint order identical to the profile.
For an additional source, add e.g. `dance: {path: dance/motion.npz, groups: dance/takes.json}`.
Use a JSON object mapping every clip name to a global source recording ID
when different cuts, mirrors or views share a video. Without this file,
the builder derives IDs by stripping trailing `_p<number>`, `_M` and
`_mirror` suffixes. Other aliases require explicit IDs. Split checks reject
shared recordings and identical poses across the pools before selection.

On a training source, `limit` selects whole clips by marginal motion-cluster
coverage per unit of duration. `clusters` sets the offline cluster count.
One-second windows overlap by half a second. Their features summarize root
height, tilt, horizontal speed, yaw rate and joint speed. A diminishing
gain favors new types over repeated examples. The held-out data never fit
clusters. Save `manifest.json` alongside the archives. Omit the entire
`heldout` section for training-only libraries. Supplying `--generalization`
for such a library raises an error. A single unfiltered training-only source
keeps its original names. Other builds prefix names with the source key.

### Train and score separately

```bash
robot=g1                         # also h1 or rp1
agent=blinkmimic                 # also supermimic or xmimic_v2
out="outputs/mixed-$robot-$agent"
python "$ex/train.py" --env "$task/env.$robot.mujoco_warp.yaml" --agent "$agent" \
  --corpus "$root/$robot" --output "$out" --no-evaluate-final
python "$ex/evaluate.py" "$out/last.pt" --generalization "$root/$robot" \
  --num-envs 24 --output "$out/heldout.json"
```

For a wiring check add `--num-envs 64 --iterations 4` to training.
For a controlled comparison repeat the full run with each robot and preset,
keeping data selection, environment count and seed fixed. Use the held-out
report only after checkpoint choice. It scores every clip from frame zero
through completion or physical termination. It validates both archive
identities and reports completion, coverage, normalized return and mean
per-clip root and body position RMSE in metres by source. Early failures
contribute their observed prefix. Read coverage together with RMSE.

In a training YAML use `workflow.corpus` with the same directory. For mixed,
BONES-SEED and custom datasets the default reset distribution reserves 30% for the time bin
before a recent termination and uses the usual return mixture for the
remainder. The uniform part of that mixture balances 24 occupied motion
clusters at most. A trial ending by timeout or reaching the clip end does
not count as a fall. Without failure history the full budget uses the base
mixture. To ablate one mechanism, set either
`workflow.task_options.sampler.clusters: 0` or
`workflow.task_options.sampler.failure_fraction: 0.0` in nested YAML.
These controls are independent of world-model replay window sampling.

Omit the corpus to rerun LAFAN1 with its original reset probabilities,
`score_lafan1.yaml` and deployment-specific evaluation settings. Keep its
0.82 time-to-threshold series separate from generalization scores.

## Retarget the G1 library to DexForce H1

After preparing G1, install the matching official extensions and run the
converter in the same environment. It builds the floating H1 with MuJoCo Warp once
on a CUDA-capable machine. The numerical work runs on CPU, one clip at a time
per process. No trained policy, binary model cache or custom compiler is
required. The converter uses the 31-joint H1 geometry with spherical soles
and self-collision. Use the same foot model when consuming the result.

```bash
# Quick check in a separate directory
embodichain run-example learning/motion_tracking/retarget_h1.py \
    --clips dance1_subject1 --workers 1 --output ./h1-check

# Convert all prepared clips, keeping the original names and order
embodichain run-example learning/motion_tracking/retarget_h1.py \
    --source "$EMBODICHAIN_DATA_ROOT/LAFAN1G1" \
    --output "$EMBODICHAIN_DATA_ROOT/LAFAN1H1" --workers 4
```

Use a new or empty output directory. The source must contain the 50 Hz XYZW
`motion.npz` and the matching `robot/g1_29dof_rev_1_0.urdf` from
`prepare_lafan1.py`. By default the H1 comes from the robot catalog. Use
`--h1-urdf` for a local copy of the same prepared H1 asset with its adjacent
`glb/` directory. Keep the source notices with the data and check the upstream
terms before sharing any derived motion.

The CLI delegates to
`embodichain.extensions.robots.dexforce.h1.retargeting.retarget_g1_library`.
The Python API accepts the same source and output directories, optional clip
names and H1 URDF, and a worker count. Use `workers=1` for an in-process call
or protect the entry point with `if __name__ == "__main__"` for multiple workers.
Import `signed_turn_windows` from `embodichain.data_pipeline.datasets.motion` to score a single 50 Hz
MuJoCo clip in WXYZ order.

The converter maps the G1 pelvis to the H1 torso across the reversed waist
chain. It fits limb endpoints, bend positions and orientations with joint
limits, then corrects self-contact and sole height. It ranks whole-clip
candidates using ankle and wrist errors and stance slip. Every candidate
must clear the floor, stay within the 20 rad/s joint rate limit and have
at most 0.1 mm of self-penetration. Geometry checks include three interpolated
poses between each pair of control frames. If a clip has no feasible candidate,
the command reports the clip and stops before publishing the library.

| Output | Contents |
|---|---|
| `motion.npz` | H1 MotionLibrary with 38 position columns (XYZ, XYZW, joints) and 37 velocity columns (world linear, world angular, joints) |
| `sim_states.npy` | 75-column MuJoCo state cache with WXYZ quaternion, world linear velocity and local angular velocity |
| `library.json` | Clip boundaries, joint order, frame rate, content digest and file hashes |
| `quality.json` | Per-clip candidate profile, collision depth, ground clearance, peak speed and tracking errors |
| `turns.json` | Non-overlapping upright turn windows with clip-local start/end frames and signed degrees |

The full prepared dataset has 40 clips and 441,140 frames. Velocities are
recomputed within each clip. Geometric acceptance does not guarantee dynamic
balance. The H1 workflow uses the converted archive. G1 commands keep the
original G1 library.

### Environment and physical state

All robots use `MotionTrackingRL-v1`, a single Gym environment with a floating
base. The solver integrates four 5 ms substeps per 50 Hz command. Both Newton
solver choices use the same action manager, episode reset, pre-reset transition,
replay sampler, learned dynamics rollout and evaluation code. The shared
`MotionTrackingModelRL` environment predicts motion while the actor is updated.
Gradients flow through that model. The last reference frame earns its reward
with zero continuation. A shorter rollout within the clip can still bootstrap.
The simulator rejects a measurement if any substep overflows a solver buffer
or returns a nonfinite active contact. Other environments continue normally.

| Robot | Newton + MuJoCo Warp (default) | Newton + DexUni | Joints |
| --- | --- | --- | ---: |
| Unitree G1 | `env.g1.mujoco_warp.yaml` | `env.g1.dexuni.yaml` | 29 |
| DexForce H1 | `env.h1.mujoco_warp.yaml` | `env.h1.dexuni.yaml` | 31 |
| RoboParty RP1 | `env.rp1.mujoco_warp.yaml` | `env.rp1.dexuni.yaml` | 28 |

## Train RoboParty RP1

Prepare G1 first, then run `python examples/learning/motion_tracking/retarget_rp1.py`.
The converter prepares `LAFAN1RP1/motion.npz` for `RoboPartyRP1/rp1.urdf`.
Select either RP1 deployment from the table above.

## Shared training and evaluation CLI

Run from the source checkout. A small smoke test on any prepared robot checks
physical collection, model fitting, policy updates, snapshot loading and replay.

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.65
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
CONFIGS="$task/agents"
embodichain show-task motion_tracking
python "$ex/train.py" --env "$task/env.rp1.mujoco_warp.yaml" --agent xmimic_v2 \
  --num-envs 64 --iterations 10 --no-evaluate-final --output outputs/check
python "$ex/evaluate.py" outputs/check/last.pt --max-steps 32 \
  --output outputs/check/evaluation.json --trajectories outputs/check/trajectory.npz
```

`train.py --iterations` counts physical collections. `embodichain train-rl --updates`
counts policy updates. Both targets are absolute. Bind `--gym-config` to a template
whose `trainer.gym_config` is null. Use `--config` alone for a bound recipe.
Set `--num-envs` to override physical parallelism and cap the learning batch.
Use a fresh output folder per run. Parallel jobs need separate devices.

The PPO smoke test uses the same deployment and clip scoring. It saves a
native Gym run under `outputs/`. The saved Gym configuration includes
the scoring rules and anchor frames, even when the deployment references a
relative scoring file. Resolve scoring files from the file that declares `env`
and anchor banks from the file that declares `anchors`. A symlink keeps the
name and directory selected by the caller. Pass the run directory to the evaluator.

```bash
embodichain train-rl --config "$CONFIGS/ppo.yaml" --gym-config "$task/env.h1.mujoco_warp.yaml"
run=$(ls -dt outputs/motion_tracking_ppo_* | head -1)
python "$ex/evaluate_ppo.py" "$run" --max-steps 32
```

### Select a preset or override its settings

Save the following recipe as `run.yaml`. Run it with either
`embodichain train-rl --config run.yaml --output outputs/example` or
`python "$ex/train.py" --config run.yaml --output outputs/example`.

```yaml
trainer:
  gym_config: embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.h1.mujoco_warp.yaml
  num_envs: 128
workflow:
  preset: blinkmimic
  learning_batch: 128
  seed: 0
  collections: 200
  snapshot_every: 100
  checkpoint_every: 100
```

Task settings come from the expanded deployment. A single owner, either the
physical component or the deployment, supplies `env`. The robot profile owns
the reference archive and control calibration. Set `workflow.motion_path`
or `--motion-path` for an alternate matching archive. The actor and critic live under `policy.cfg` and their base optimizers
under `algorithm.cfg`.

### Ablate one learning component

Start from a preset and change just the selected component. For example,
save this as `run.yaml` to remove the actor projection and retain the
50% mirrored world-model windows in XMimic v2.

```yaml
trainer:
  gym_config: null
workflow:
  preset: xmimic_v2
  method:
    symmetry:
      tie_actor: false
```

The three runnable examples are in `$task/ablations`. From the checkout
root, with G1 data prepared, run a short check of each example.

```bash
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
for name in supermimic_ema xmimic_v2_untied blinkmimic_actor_muon; do
  embodichain train-rl --config "$task/ablations/$name.yaml" \
    --gym-config "$task/env.g1.mujoco_warp.yaml" --output "outputs/$name" \
    --num-envs 32 --updates 2 --eval-cap 16
done
```

| Recipe | Change from the named preset | Kept fixed |
| --- | --- | --- |
| `supermimic_ema` | Average the actor and its buffers with decay 0.995 | Kinematic model, Adam betas (0.9, 0.999) for dynamics, collection-based decay |
| `xmimic_v2_untied` | Disable actor projection and mirrored actor statistics | Mirrored windows and tilted-reference sampling |
| `blinkmimic_actor_muon` | Use Adam for the complete world model | Muon on interior encoder and decoder weights, policy-update decay |

Use `workflow.preset` to select defaults in a new YAML file. The resolved
`configs/train.json` stores the name as `workflow.source_preset` and includes
the full policy, algorithm and workflow. Reusing this file reads the saved
settings directly. Editing the label alone leaves the deployment unchanged.
Supplying both fields is an error.

Priority and mirror fractions each reserve `round(workflow.wm_batch * fraction)`
windows. Increase `wm_batch` if a positive fraction rounds to zero. For
example, a priority fraction of 0.25 needs at least three windows per batch.

### Pair the random draws

Set `workflow.paired_ablation: true` **in both runs** when changing model
widths, model kind or window sampling. The default is false so the three
official recipes preserve their published initialization and draw order.
With pairing enabled, world-model initialization has its own CPU random stream.
Policy rollout starts and exploration noise use separate device generators.
The same seed then gives identical initial policy parameters for the same
policy architecture and identical start draws on the same measured replay.
Learned trajectories and valid replay rows can diverge after updates.

For example, compare priority and uniform windows while keeping the
XMimic v2 actor, augmentation and update schedule fixed.

```bash
for kind in tilted_reference uniform; do
  cat > "paired-$kind.yaml" <<EOF
trainer:
  gym_config: null
workflow:
  preset: xmimic_v2
  seed: 0
  paired_ablation: true
  method:
    sampling:
      kind: $kind
EOF
  embodichain train-rl --config "paired-$kind.yaml" \
    --gym-config "$task/env.g1.mujoco_warp.yaml" --output "outputs/paired-$kind" \
    --num-envs 32 --updates 2 --eval-cap 16
done
```

Check that the two `configs/train.json` files differ only in
`workflow.method.sampling`. Remove the three short-run flags for the full
schedule. See the
[resolved learning fields](../../../docs/source/overview/rl/model_based.md#motion-recipe-components).

## Try the pretrained DexForce H1 policy

The [H1 v1 bundle](https://huggingface.co/DexForceAI/embodichain_model/tree/91fc38ab46030238eeb8762d38b3f3aac618ae18/policies/dexforce-h1-motion-rwm-dexuni)
contains the seed-0 actor, critic and normalization statistics at 10,000
policy updates, plus an ONNX actor. It is for inference only. The reference
motions and robot assets are acquired separately. First [prepare the local
H1 library](#retarget-the-g1-library-to-dexforce-h1). Keep the same
`EMBODICHAIN_DATA_ROOT` across commands.

Run the registered PyTorch policy in a closed loop on a GPU. The catalog
selects the physical deployment and the actor's measured-position input.

```bash
embodichain eval-policy --pretrained dexforce-h1-motion-rwm-dexuni --control-steps 250
```

For checkpoints from [H1 training](#train-and-evaluate-dexforce-h1), use
`evaluate.py` with the saved deployment. To check the published ONNX
actor offline on a CPU, run the following commands.

```bash
embodichain run-example learning/motion_tracking/download_pretrained.py \
    --robot h1 --revision 91fc38ab46030238eeb8762d38b3f3aac618ae18 --output models/h1
python -m pip install onnxruntime
ONNX=$(python -c 'import json; print(json.load(open("models/h1/download.json"))["onnx"])')
python examples/learning/motion_tracking/h1_onnx.py "$ONNX" \
    --library "$EMBODICHAIN_DATA_ROOT/LAFAN1H1" --clip dance1_subject1 --steps 24
```

The example feeds reference states as observations and carries the policy's
memory between steps. It checks the interface only. In closed loop, supply
measured observations and the next ten reference frames, clamped to the
current clip. The ONNX graph takes a `reference` tensor of shape
`[batch, 10, 75]` instead of an embedded motion table. Its PD targets include
feedforward and residual scaling and may exceed mechanical limits. Use them
only in simulation.

## Actor observations for G1, H1 and RP1

New runs set `env.extensions.motion_tracking.reference_displacement: true`.
For each future frame the actor receives the displacement from the current
reference root to the future reference root, in the current reference frame.
It still compares the future reference orientation with the robot orientation.
The default actor needs no measured robot XYZ. Each of the ten targets keeps its
three displacement values.

| Policy | History | Preview | Total inputs |
| --- | ---: | ---: | ---: |
| G1 SuperMimic and PPO | 930 | 730 | 1,660 |
| G1 BlinkMimic and XMimic v2 | 990 | 730 | 1,720 |
| H1 SuperMimic and PPO | 990 | 770 | 1,760 |
| H1 BlinkMimic and XMimic v2 | 1,050 | 770 | 1,820 |
| RP1 SuperMimic and PPO | 900 | 710 | 1,610 |
| RP1 BlinkMimic and XMimic v2 | 960 | 710 | 1,670 |

The extra 60 values in the compact presets’ history describe relative reference
orientation over ten frames.
The critic receives the future position relative to the robot. World-model
training, rewards and evaluation continue to use the full state.

The evaluator reads the observation mode saved during training. The two compact
presets select the EMA actor from `latest.pt` after the first successful
policy update. Set `workflow.method.ema.evaluation: live` to score the live actor.
Numbered snapshots and `last.pt` store that actor directly. The published
G1 SuperMimic and H1 policies require robot position. Matching tensor sizes alone cannot
identify the mode.

For all three robots, set `future_offsets` and `align_body_velocity_heading`
under `env.extensions.motion_tracking.task`. By default, the actor previews steps 1–10 and body
velocity rewards use world coordinates. For a 0.9 s preview at 50 Hz, use
`future_offsets: [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]`. Use
`align_body_velocity_heading: true` to rotate reference body velocities
by the heading difference. Neither option changes next-frame PD control.
Keep these settings fixed on resume.

The shared evaluator reports horizontal and vertical root RMSE,
horizontal error at 30, 60 and 120 seconds, and relative displacement
RMSE at lags of 0.5, 2 and 5 seconds. Check each metric's count before
comparing runs. See the [drift metric definitions](../../../docs/source/overview/rl/model_based.md#measuring-drift).

## Train and evaluate DexForce H1

Use `env.h1.mujoco_warp.yaml` or `env.h1.dexuni.yaml`. Each H1 foot has ten
5 mm contact spheres. Their centers, head shape and drive calibration are in
`robots/dexforce/h1/tracking.yaml`. Keep the 1 mm ground rest offset with
these pads on both solvers. The shared scorer always records the task return
in `normalized_return` for each clip and its macro average in `metrics.reward`.
H1 adds `contact_return`, foot slip, head clearance, signed turns and challenge
windows through `evaluation.h1.yaml`. These diagnostics and the optional
qualification gate do not affect checkpoint ranking or the 0.82 threshold.

```bash
embodichain train-rl --config "$CONFIGS/supermimic.yaml" \
  --gym-config "$task/env.h1.mujoco_warp.yaml" --output outputs/h1-full
embodichain eval-policy outputs/h1-full --checkpoint latest
```

## Train from scratch

| Method | Physical collections | Policy updates | Model updates | Imagined starts |
| --- | ---: | ---: | ---: | ---: |
| SuperMimic | 60,000 | 24,000 | 240,000 | 4,096 |
| BlinkMimic | 60,000 | 24,000 | 120,000 | 2,048 |
| XMimic v2 | 60,000 | 18,000 | 90,000 | 2,048 |

All methods use 4,096 environments, 64 prefill collections and a 32-step
imagined horizon. SuperMimic uses the baseline APG actor-critic and learned
kinematic dynamics. The compact methods use structured dynamics, signed
reflection, hidden-layer Muon, Adam and an averaged actor. Under `workflow.execution`,
`replay_cuda_graph`, `optimizer_cuda_graph` and `fit_cuda_graph` control
replay, eligible updates and fitting independently. Inspect `result.json`
for observed capture and fallback reasons. A stage marked `not_run` has
not executed in the current process, even if its graph was enabled.

### Compact tracking

#### BlinkMimic

```bash
embodichain train-rl --config "$CONFIGS/blinkmimic.yaml" --gym-config "$task/env.g1.mujoco_warp.yaml" --output outputs/g1-blinkmimic
```

The [BlinkMimic](https://github.com/fuyichen0725/blinkmimic/tree/d264658d6c9ce61fb52f9f0f8985a369f3ccc409)
preset uses LayerNorm, uniform sampling of intact windows and 0.995 actor EMA.
It schedules 24,000 policy updates and 120,000 world-model updates. EC's
adaptive reset sampler replaces the upstream probe process. See [license](blinkmimic.LICENSE).

#### XMimic v2

```bash
embodichain train-rl --config "$CONFIGS/xmimic_v2.yaml" --gym-config "$task/env.g1.mujoco_warp.yaml" --output outputs/g1-xmimic
```

The [XMimic v2](https://github.com/nico-bohlinger/xmimic/tree/7f99ee2f5bc3be6ccacb0b573639f4e1a5f98df5)
preset uses RMS normalization, a shorter encoder and sagittal weight ties.
The actor normalizers pool mirrored moments. A quarter of the dynamics batch
prefers windows with a tilted reference within the next second, bounded by
clip ends. It schedules 18,000 policy updates and 90,000 world-model updates.
Adaptive physical resets follow the EC sampler. See [license](xmimic-v2.LICENSE).

### Compare G1, H1 and RP1

Use the same solver suffix for each run in a comparison. The catalog uses
MuJoCo Warp for `g1`, `h1` and `rp1`. Select `g1_dexuni`, `h1_dexuni` or
`rp1_dexuni` for the second solver. Both use `physics: newton`. Replace `mujoco_warp`
with `dexuni` to test the second solver. Save start and end timestamps
outside the output directory. Warmup and compilation are part of wall time.

```bash
set -eu
mkdir -p outputs
for robot in g1 h1 rp1; do
  for method in xmimic_v2 blinkmimic supermimic; do
    run=outputs/$robot-$method
    test ! -e "$run"
    date -Is > "$run.time"
    python "$ex/train.py" --env "$task/env.$robot.mujoco_warp.yaml" \
      --agent "$method" --no-evaluate-final --output "$run"
    date -Is >> "$run.time"
  done
done
```

#### Check training throughput

For a short comparison, add `--iterations 400` to the training command above
and leave the two batch sizes and model horizon unchanged. The first 100
collections include compilation and CUDA Graph warmup. For each solver,
keep the per-method settings, seed and clip order fixed. Compare the median
of three 100-collection windows. Do not mix different solver runs in one curve. Use the online
records from one invocation for a steady-state estimate. A 100-collection
window includes a whole number of scheduled policy and model updates for
all three presets.

```bash
python - "$run/metrics.jsonl" <<'PYTHON'
import json, statistics, sys

with open(sys.argv[1]) as log:
    rows = [json.loads(line) for line in log]
online = {r["iteration"]: r for r in rows if r["phase"] == "online"}
windows = [online[i] for i in range(100, 401, 100)]
assert len({r["invocation_started_at"] for r in windows}) == 1
ms = [10 * (b["training_s"] - a["training_s"]) for a, b in zip(windows, windows[1:])]
print("median ms/collection", statistics.median(ms))
print("invalid transitions", windows[-1]["invalid_transitions"])
PYTHON
```

Record elapsed wall time separately, including initialization, compilation
and file writes. Use the same GPU, solver, motion library, randomization
and update schedule across revisions. Check `result.json` for optimizer
step counts and peak allocated PyTorch memory. A short run only checks
execution and throughput. Use the full schedule to compare convergence.

#### Checkpoint requirements

Use `last.pt` for the final actor and `latest.pt` to resume. An evaluation with
`metrics.invalid > 0` keeps its JSON report and the latest checkpoint. Only
valid evaluations can publish or replace `best.pt`. Both compact methods
save numbered policies every 500 collections. SuperMimic leaves periodic saving
disabled by default. For a SuperMimic curve, use a bound recipe with
`workflow.preset: supermimic` and `workflow.snapshot_every: 500`.
Schema 8 records the resolved components and optimizer parameter names.
Execution settings may change on resume. Use the producing revision to
evaluate or resume schema 7 artifacts. They lack the explicit component settings.

#### Add a tracking deployment

See the [deployment checklist](../../../extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/README.md#add-a-deployment).
An explicit profile can declare joint arrays directly. The shared task infers
actor and critic dimensions from the ordered joints and the selected preview.
Choose `prefill_steps` at least as large as both `task.history_steps` and
`wm_horizon`. Mirroring needs explicit `mirror_pairs` and `negated_joints`.
An asymmetric profile can omit them for SuperMimic, PPO or an untied
method with mirroring disabled.

#### Score the checkpoints

Run the following block after training. Append `--final-only` to the Python
command to replay just the final policy. With `--timing`, this mode reads
only the final snapshot timestamp and reports wall time. A time to threshold
requires the full grid. You can omit `--timing` when evaluating
copied weights that have lost their original modification times.

```bash
for robot in g1 h1 rp1; do
  for method in xmimic_v2 blinkmimic; do
    run=outputs/$robot-$method
    python examples/learning/motion_tracking/score_checkpoints.py "$robot" "$run" \
      --timing "$run.time" --output "$run-eval"
  done
done
```

The full pass writes `curve.csv` and `curve.json`. The default
[`score_lafan1.yaml`](score_lafan1.yaml) specifies the dataset size, threshold
and inclusive ranges of collection numbers with their stride and repetition
count. Use `--protocol path/to/comparison.yaml` to select a different dataset
or grid. The default grid samples every 500
steps through 15,000, every 1,000 through 30,000 and every 2,500 through
60,000. The first 19 points use eight runs per clip, the remaining 38 use
four. Full evaluation is expensive. Completed reports are cached by snapshot
digest. The scorer verifies the recorded collection number against each
filename and checks the motion content, clip order, physical calibration,
anchor trials and scoring protocol across every step and repetition. It
stops before writing a mixed curve. Start a new evaluation directory after changing the evaluator,
physics runtime or library.

- Each clip starts at frame zero. Untracked frames contribute zero to the
  full-clip return. Average per-clip RMSE across all clips and repetitions.
  Root position uses world coordinates. All body positions are aligned in XY
  and heading. H1 also reports joint and root rotation errors, foot slip,
  turn success over 95 signed turns per run and head contact frame counts.
- The first sampled mean return at or above 0.82 determines time to threshold.
  Use unrounded returns and the original checkpoint write times. Steady-state
  throughput divides 59,500 × 4,096 by elapsed seconds between the 500 and
  60,000 snapshots. Scoring time is excluded.
- The original G1 comparison used a separate batched MuJoCo Warp evaluator
  with seed 10000, FP32 inference, 19 checkpoints per batch and four replicas
  of each clip. An additional batch covered the first 19 points. H1 used
  batched scoring for the intermediate points and four fresh physical scenes
  for the final checkpoint.
  This example runs the shared evaluator in isolated processes.
  Record the backend, runtime versions and batch layout with results. Independent
  training runs and different simulator batch layouts can change numerical
  trajectories, particularly accumulated root drift. Compare within each robot.

### Run the two-clip check

```bash
embodichain train-rl --config "$CONFIGS/model_based.yaml" \
  --gym-config "$task/env.g1.mujoco_warp.yaml" --output outputs/functional
```

### Train on all 40 clips

```bash
python "$ex/train.py" --env "$task/env.g1.mujoco_warp.yaml" --agent supermimic \
  --seed 0 --output outputs/full-seed0
```

## Evaluate a trained run

### Evaluate the policy in simulation

Re-evaluate the saved policy and record a trajectory archive for replay.

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/evaluate.py \
  outputs/full-seed0/last.pt \
  --output outputs/full-seed0/policy-evaluation.json \
  --trajectories outputs/full-seed0/trajectory.npz
```

Ordinary evaluation uses `--mode quality`. Each clip starts at its first frame
with nominal physical parameters and deterministic FP32 policy actions, and runs
to reference completion or physical failure. Normalized return divides cumulative
reward by the full reference length times the maximum step reward. The macro score
weights clips equally. Six tracking RMSE values cover usable successor frames,
including the terminal frame. Body pose errors align reference heading and
horizontal root position. Root pose uses world coordinates. Body velocities
use world coordinates unless heading alignment is enabled.
`measured_steps` gives each error's denominator. Use `--num-envs` to score clips in smaller batches. Short evaluations record
`full_horizon: false`. `--mode physics-regression` enables deterministic Warp
execution for physical regression checks.

### Check world-model predictions

Use a training checkpoint with saved world model weights. Select a new output
directory for each evaluation.

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/evaluate_world_model.py \
  outputs/full-seed0/latest.pt \
  --control policy --num-envs 80 --collect-steps 128 --batch-size 128 \
  --horizons 1 8 16 32 --seed 10042 \
  --output outputs/full-seed0/world-model-eval
```

Read `outputs/full-seed0/world-model-eval/result.json` for the per-horizon
prediction metrics. The evaluator loads the selected policy and world
model at their saved precision. It creates a fresh replay buffer without
constructing optimizers, a training sampler or an imagined environment.
Set `--collect-steps` to at least 64 and cover the longest requested
horizon. For example, `--collect-steps 64 --horizons 1 8` also works with
a checkpoint trained on longer windows. Increase collection if too few
complete episodes contribute windows.

The evaluator collects fresh physical episodes, samples windows within each
episode, and supplies measured actions to open-loop model rollouts. It reports
state errors, reward errors and termination disagreement at each horizon, alongside
a state-hold predictor using the same windows. `--control reference` samples
reference-PD transitions. The output records the selected motion data, hardware,
software, sample counts and checks that model weights and normalization statistics
remain unchanged. These measurements cover fresh trajectories from the training
motion library.

## Resume training

```bash
embodichain train-rl --config "$CONFIGS/model_based.yaml" --gym-config "$task/env.g1.mujoco_warp.yaml" --updates 40 --output outputs/recovery
embodichain train-rl --config outputs/recovery/configs/train.json --run outputs/recovery --resume latest --updates 80
```

The trainer restores the networks, optimizers, schedule, normalization,
sampler and random streams, then refills measured replay. An interrupted
run can therefore diverge from an uninterrupted trajectory.
Keep the learning settings and pairing mode fixed. Resume preserves the
original run label. The recipe digest treats Adam betas written as `0` and
`0.0` alike and ignores the start and length of a constant actor multiplier
with `final_fraction: 1`. Resume and evaluation reject a checkpoint whose
learning settings disagree with its recorded identity.

Execution settings under `workflow.execution` may change. Check `result.json`
for per-stage graph capture and fallback reasons. `torch.compile requested`
records a request without certifying kernel generation. A global compiler
disable reports eager execution for the uncaptured loss. Configure physical
collection overrides in the deployment. Nested `workflow.task_options`
supply missing defaults and preserve each explicit deployment field.
Both policy and frozen world-model evaluation use the selected actor
and its normalization buffers. An unhealthy update stops the CLI before
the next checkpoint. Resume from the last healthy boundary.

## Download and evaluate the pretrained model

The downloader defaults to G1. Download its published seed-0 inference bundle:

```bash
embodichain run-example learning/motion_tracking/download_pretrained.py \
  --revision e08d6548315be2b24a401e93dcb6434a614ea49f \
  --output models/g1-motion
MODEL=$(python -c 'import json; print(json.load(open("models/g1-motion/download.json"))["checkpoint"])')
```

The [model bundle](https://huggingface.co/DexForceAI/embodichain_model/tree/main/neural_dynamics/motion_tracking/g1/v1)
contains actor, critic and world-model weights, normalization statistics, portable
configuration and evaluation results. The download record stores its immutable
revision and checkpoint path. Checkpoint loading uses `weights_only=True`.

To run the published actor with its registered deployment, use
`embodichain playground run g1-supermimic --headless --control-steps 250`.
Use the downloaded dynamics weights for the fixed-world-model workflow below.
For policy evaluation and replay, use a self-contained snapshot from
[the current training run](#evaluate-the-policy-in-simulation).

### Train through the published world model

Use the downloaded bundle as the world-model checkpoint.

```bash
CONFIGS=embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/agents
CUDA_VISIBLE_DEVICES=0 embodichain train-rl \
  --config "$CONFIGS/model_based_fixed_wm.yaml" --gym-config "$task/env.g1.mujoco_warp.yaml" --wm-checkpoint "$MODEL" \
  --output outputs/fixed-world-model
```

This configuration updates the actor and critic while holding the world-model
weights and statistics fixed. The model architecture and robot must match the
selected checkpoint.

## Render the recorded policy with FastRT

All deployments write the robot profile and first reference frame into the trajectory.
The first frame is the reset pose at time zero. A usable terminal successor is
recorded exactly once. Re-record trajectories missing this metadata.
Use the trajectory archive from [policy evaluation](#evaluate-the-policy-in-simulation).

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/replay.py \
  outputs/full-seed0/trajectory.npz \
  --clips walk1_subject1 --seconds 10 \
  --output outputs/full-seed0/replay.mp4
```

Replay displays the recorded policy states with a scene robot, a green reference
robot marker with scene lighting, red policy tracking points and green reference
tracking points. The trajectory archive stores both states and their matched
reference, joint names and tracked-link names.
Playback writes the recorded root and joint states through the robot API and
synchronizes rendering without advancing physics. The opaque reference robot uses
scene lighting; tracking points and floor traces use the overlay layer. On Linux
without a display, the entry selects SDL offscreen
initialization; an explicitly configured SDL video driver is preserved.

The same archive can produce a labelled multi-clip video:

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/replay.py \
  outputs/full-seed0/trajectory.npz \
  --clips walk1_subject1,dance1_subject1 --seconds 10 \
  --output outputs/full-seed0/playlist.mp4
```

`--resolution 1920 1080`, `--spp 8` and `--denoising dlss` control rendering.
The playlist concatenates independently evaluated clips; each segment shows its
clip name, reference time and the next clip countdown. The upper-left World XY
panel uses fixed bounds for each recorded clip and occupies 300 × 350 pixels at
1080p. The panel and ground traces show three seconds of executed motion and two
seconds of future reference in world coordinates. The green robot and reference
tracking points align heading and horizontal root position for body-pose comparison.
The panel reports world root XY error and aligned tracked-link RMS position error
in centimetres.

## Additional run records

| Output | Contents |
|---|---|
| `configs/train.json` | Resolved recipe and seed |
| `metrics.jsonl` | Phase, update counts, WM/APG metrics, physical reward and failures, timing and resource samples |
| `environment-*.json` | Dataset selection, hardware, imported package versions, precision and source checkout |

Timing records identify their process invocation. `apg` includes actor rollout and
critic work; its subtimings are components of that total. Torch allocator peaks and
sampled native process GPU allocation describe separate memory measurements.
`optimizer_steps` records minimum and maximum Adam step counters across parameters.
