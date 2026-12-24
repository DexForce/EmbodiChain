# Motion tracking on Unitree G1, DexForce H1 and RoboParty RP1

Train a 29-joint Unitree G1, a 31-joint DexForce H1 or a 28-joint RoboParty RP1 to track 40 LAFAN1
clips at 50 Hz. The training loop fits a Robot World Model (RWM) to
measured transitions and uses APG Actor-Critic to update a policy through
differentiable model rollouts.

See [the G1 and H1 comparison](#reproduce-the-g1-and-h1-comparison) for the four compact presets.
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

## Retarget the G1 library to DexForce H1

After preparing G1, install the matching official extensions and run the
converter in the same environment. It builds the floating H1 with DexUni once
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

`MotionTrackingEnv` owns the Gym lifecycle for every robot. It resolves a
`TrackingOptions` configuration and robot profile, loads the motion library,
creates the shared tracking task and exports observations and pre-reset transitions.
With `state_layout: scene`, Gym managers advance the simulator. With
`state_layout: packed`, a `PackedState` object holds the forward dynamics buffers
and per-row cursors. Both layouts use the same trainer, policy dimensions derived
from the task, and physical tracking metrics.

## Train RoboParty RP1

Use the standard 28-joint RP1 with the pinned `RoboPartyRP1/rp1.urdf`.
After preparing LAFAN1G1, run these commands from the repository root.
Use an empty output directory for each method. The three jobs run sequentially on one GPU.

```bash
export CUDA_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.65
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
python "$ex/retarget_rp1.py"
for recipe in xmimic_v2 blinkmimic model_based_full; do
  out="outputs/rp1-$recipe"
  if [ "$recipe" = model_based_full ]; then
    python "$ex/train.py" --config "$task/agents/model_based_full.rp1.yaml" --output "$out"
  else
    python "$ex/train.py" --env "$task/env.rp1.newton.yaml" --agent "$recipe" --output "$out"
  fi
  python "$ex/evaluate.py" "$out/last.pt" --output "$out/eval.json" --trajectories "$out/trajectory.npz"
done
```

`retarget_rp1.py` creates `LAFAN1RP1/motion.npz` and refuses to overwrite it.
The converter matches joint axes and limits, drops the unavailable waist pitch,
fits ankle poses with damped inverse kinematics and limits adjacent joint
increments to 99.9% of each URDF velocity bound at 50 Hz. It then sets root
height from sole clearance and differentiates each clip separately.
These are kinematic references derived from G1. The drive gains are simulation
settings. The conversion does not validate hardware operation or self-contact.

All three runs use the same scene, motion archive, seed 0, 4,096 worlds and
60,000 physical collections following 64 prefill steps. `model_based_full`
selects SuperMimic. Its 128-wide latent, mixed absolute/residual control and
model update budget match G1. The two compact methods use the same presets
as G1. The three actors use reference displacement and no measured XY feedback.
For a short functional check, add `--iterations 30 --num-envs 128` to training
and `--max-steps 150` to evaluation. Only an uncapped evaluation measures
full-clip tracking. Each robot needs its own weights.

## Shared training and evaluation CLI

For BlinkMimic and XMimic v2, choose the physical environment with
`--env` and the algorithm with `--agent`. All deployments use the same scripts. Scene deployments also accept `--agent supermimic`.
The [full comparison](#reproduce-the-g1-and-h1-comparison) lists the data,
runtime versions, training budgets and scoring commands.

```bash
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
deployment="$task/env.g1.newton.yaml"  # or env.h1.dexuni.yaml
agent=xmimic_v2                       # or blinkmimic
out=outputs/tracking-check
python "$ex/train.py" --env "$deployment" --agent "$agent" --iterations 100 --output "$out"
python "$ex/train.py" --env "$deployment" --agent "$agent" --iterations 200 --output "$out" --resume "$out/latest.pt"
python "$ex/evaluate.py" "$out/last.pt" --output "$out/eval/evaluation.json" \
  --max-steps 150 --trajectories "$out/eval/trajectory.npz"
```

The step budget is absolute and excludes the 64 prefill collections. Choose a
multiple of ten to land on an update boundary for both presets. A diagnostic
cap of 150 means 150 control steps per clip. Remove `--max-steps` for complete
scoring. The evaluator reads the deployment and observation contract from the
checkpoint. Keep the reference library and robot assets available.
Use the same deployment and algorithm when resuming a run.

### Select a preset or override its settings

`embodichain show-task motion_tracking` lists the G1, H1 and RP1 deployments and their
agents in `motion_tracking/agents/`. The two compact agent templates leave
`trainer.gym_config` unbound. Supply `--gym-config` with the chosen deployment.
A recipe that already names a deployment rejects this flag. The following command
uses the same trainer as `--env env.g1.newton.yaml --agent xmimic_v2`.

```bash
embodichain train-rl --config "$task/agents/xmimic_v2.yaml" --gym-config "$task/env.g1.newton.yaml" --output outputs/g1-xmimic-check --updates 30
```

To run a smaller test, copy a template, set its `gym_config`, keep the `preset`
and model names, and edit the following settings. Save this example as
`small.yaml` and run `python "$ex/train.py" --config small.yaml --output outputs/small`.

```yaml
trainer:
  gym_config: embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.h1.dexuni.yaml
  num_envs: 128
policy:
  name: motion_tracking
algorithm:
  name: apg_actor_critic
workflow:
  preset: blinkmimic
  collections: 100
  snapshot_every: 50
  learning_batch: 64
  seed: 7
```

`trainer.num_envs` counts physical worlds. `workflow.learning_batch` counts
imagined rollout starts. The packed layout caps starts at the number of physical
worlds. A YAML selector with 128 worlds and the default 2,048 starts therefore
records 128 in `configs/train.json`. The scene layout can draw a larger batch
from replay. For small tests, `--num-envs` caps the batch in either layout.

Set `workflow.action_adjoint_max_norm` to a finite nonnegative value to limit
the L2 norm of each environment's action gradient. Zero disables this limit.
The packaged scene recipes use zero and packed recipes use 0.1. Both accept
explicit overrides. This bound is independent of optimizer gradient clipping.

`collections` and `snapshot_every` count physical control steps per world.
`--iterations` sets an absolute collection target within that budget.
`train-rl --updates` counts policy updates. For packed deployments, choose collection and snapshot intervals
that end on whole policy updates. Nested `policy.cfg` and `algorithm.cfg`
overrides preserve unspecified defaults. Unknown preset keys are rejected.
Use `--clips name1 name2` for training and `--clips name1,name2` for
`evaluate.py`. Omit the evaluation selection to use the saved clips.

### Baseline recipes

These commands use the installed extensions after preparing the corresponding motions.

```bash
TRACK=embodichain/extensions/tasks/configs/tasks/locomotion/tracking
embodichain train-rl --config "$TRACK/motion_tracking/agents/model_based_full.g1.yaml" --output outputs/g1
embodichain train-rl --config "$TRACK/motion_tracking/agents/model_based_full.h1.yaml" --output outputs/h1
```

To check a recipe, add `--num-envs 16 --updates 1 --eval-cap 32` to the chosen
command, using an empty directory. Use G1's `model_based.g1.yaml` for the smaller
two-clip networks. Resume and evaluate the H1 example as follows.

```bash
embodichain train-rl --config outputs/h1/configs/train.json --resume latest \
    --run outputs/h1 --updates 2 --eval-cap 32
embodichain eval-policy outputs/h1 --checkpoint best --control-steps 31
```

The cap includes frame zero. Omit both the training cap and the evaluation
step limit for complete-clip results. Each run writes `run-manifest.json`,
`configs/train.json`, `metrics.jsonl`, `result.json` and `latest.pt`. Only
`latest.pt` restores a run. `last.pt` and, after evaluation, `best.pt` store
the actor and critic. Use the `online` rows' `update`, `physical_steps`,
`imagined_steps` and `wm_updates` to compare budgets. On both layouts, `iteration` counts physical collections
and `update` counts completed policy updates. One log row may cover multiple
collections on packed deployments. The `collections_this_step` field records
that count. Replay refill during a scene resume contributes to physical
transitions and leaves the collection budget unchanged.

Both G1 scenes default to `update_data_interval: 1`. Use the same interval
on resume. Interval zero requires complete-world state resets.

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
| H1 RWM, BlinkMimic and XMimic v2 | 990 | 770 | 1,760 |
| RP1 SuperMimic | 900 | 710 | 1,610 |
| RP1 BlinkMimic and XMimic v2 | 960 | 710 | 1,670 |

The extra 60 values in the compact G1 and RP1 history describe relative reference
orientation over ten frames.
The critic receives the future position relative to the robot. World-model
training, rewards and evaluation continue to use the full state.

The evaluator reads the observation mode saved during training. For compact
runs, it selects the EMA actor from `latest.pt` after the first policy update.
Numbered snapshots and `last.pt` store that actor directly. The published
G1 SuperMimic and H1 policies require robot position. Matching tensor sizes alone cannot
identify the mode.

Both robots accept `future_offsets` and `align_body_velocity_heading` in the
same Gym options. By default, the actor previews steps 1–10 and body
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

The H1 workflow uses the packed `MotionTrackingRL-v1` deployment and the local
`LAFAN1H1/motion.npz` produced above. The official extensions include all
31 drive gains, rotor inertias, rest angles, action scales and joint mappings.
No external calibration files or ONNX policies are needed.
Inspect the baseline with `embodichain show-task motion_tracking`.

The simulator advances at 200 Hz. Each 50 Hz control is held for four physics
steps. For every joint the target is the next reference angle plus its scale
times the residual clipped to ±16. The actor receives ten 99-value observation
frames followed by ten 77-value goal frames. The critic receives 1,031
privileged features. Goal indices stop at each clip end. Physical samples use
the calibrated DexUni model and an independent MuJoCo Warp data buffer.
The simulator runs forward only. Gradients pass through the learned model.

| Recipe | Update | Physical collection |
|---|---|---|
| `model_based_full` | Ten eight-step RWM fits, then a 32-step policy rollout through the frozen model | 64 vector steps of prefill, then 0.4 policy updates per collection step |

The compact [H1 presets](#reproduce-the-g1-and-h1-comparison) use separate
training and scoring passes. The `model_based_full` recipe uses one GPU, 4,096
parallel environments, seed 0 and a budget of 10,000 policy updates. The RWM
baseline collects 25,000 vector steps plus 64 prefill steps and performs 100,000
world-model updates. Use separate
output directories. The common entry point logs actual
physical and imagined transitions, model updates, losses and timing to
`metrics.jsonl`. Update timing excludes setup, prefill, evaluation and saves.
The allocator high-water mark excludes non-PyTorch GPU allocations.

Use the [shared training commands](#baseline-recipes) with `outputs/h1`.
Reserve space for the replay ring and a second copy during atomic saves.

Adaptive start sampling uses 50% uniform, 40% current
low-return and 10% historical low-return bins. The 51 bundled anchor offsets
are used only for evaluation and apply to matching clip names and lengths.
Each anchor has nine local tests, with eight required to pass.

```bash
embodichain run-example learning/motion_tracking/evaluate.py \
    outputs/h1/best.pt --output outputs/h1-eval/evaluation.json \
    --trajectories outputs/h1-eval/trajectory.npz
embodichain run-example learning/motion_tracking/replay.py \
    outputs/h1-eval/trajectory.npz --output outputs/h1-motion.mp4 \
    --clips dance1_subject1,walk1_subject1 --seconds 5
```

The JSON report includes per-clip metrics. The optional trajectory records
states at 50 Hz, including frame zero. To limit a diagnostic to five seconds,
add `--max-steps 250` to the evaluator.

Each rollout starts at frame zero and stops on its first failure. Pose errors
use usable successors from frame one through the terminal frame. A failure on
the final frame has full coverage and counts as a failed clip. Both the H1 and G1-style returns are normalized against the
entire clip, so the omitted suffix contributes zero. The H1 score additionally
accounts for angular velocity, joint tracking, head clearance and action
magnitude. The G1-style score uses the task's six tracking terms and two
regularizers. Scores refer to H1 dynamics even when using G1-style weights.

The deployment selects the score under `env.extensions.motion_evaluation`.
Omit the block or use `{protocol: task}` to report task reward without a
qualification gate. The packed H1 deployment selects `protocol: contact`
and supplies its dataset counts, thresholds and optional challenge anchors.
This requires calibrated head geometry and feet. The evaluator reads the
protocol from the saved deployment. To score a different library, adjust
`clips` and `turns` in a copy of the deployment before training and remove
any unrelated anchor list. Relative anchor paths resolve from the deployment
file. A JSON entry such as `{"spin": {"length": 300, "frames": [150]}}`
selects frame 150 of the 300-frame clip named `spin`. Name and length must
match. Anchor frames are zero-based integers. Each must have at least 95
preceding frames and 100 following frames within that clip. The loader
rejects invalid windows before simulation.

The packaged H1 protocol requires completing all clips in a 40-clip library and
passing all 95 turn windows (signed yaw error below 90 degrees), finite transitions, zero head penetration frames,
H1 return at least 0.75, mean joint RMSE at most 0.15 rad, root position
RMSE at most 0.20 m on average and 0.50 m per clip, mean root rotation RMSE
at most 10 degrees and mean near-ground foot slip at most 0.12 m/s.
Non-finite state, action or contact data abort the evaluation. Reports from
`--eval-cap` during training or `--max-steps` during evaluation cannot qualify.
Independent replays of one training seed do not measure generalization.

<a name="train-and-resume"></a>

## Train from scratch

Start with the functional recipe to check collection, RWM fitting, policy
updates, and evaluation. The three recipes differ in data and batch size.

| Configuration | Purpose | Clips | Environments | Collection iterations | WM updates per actor update |
|---|---|---:|---:|---:|---:|
| `model_based.g1.yaml` | Functional run | 2 | 128 | 200 | 2 |
| `model_based_development.g1.yaml` | Development training | 4 | 512 | 2,000 | 10 |
| `model_based_full.g1.yaml` | Complete training | 40 | 4,096 | 60,000 | 10 |

Set the recipe directory in the workspace created above. The installed task
package resolves these paths.

```bash
CONFIGS=embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/agents
```

### Compact G1 tracking

The shared APG trainer optimizes a
32-dimensional goal encoder and a residual decoder. The task adds next-frame
reference targets to **all** joints. The history stores the previous residual.
For each of ten frames the default actor reads 93 proprioception and previous
action channels plus the six components of the current relative reference
orientation. Estimate attitude with consistent heading alignment. The 730
preview channels use reference displacements and robot-relative orientations
as in the other G1 recipes. Only the critic uses measured position by default.
Enabling `env.extensions.motion_tracking.xy_feedback` in the deployment requires horizontal localization
and changes history width from 990 to 1,010. Train a new actor for that layout.

Each world draws its torso COM offset at initialization. Friction and encoder
bias still change on reset. Complete replay windows are selected before the
large tensor gathers. Half of the batch is mirrored. The model uses 133
inputs and three 1,024-wide hidden layers to predict velocity increments and
pose corrections to four-substep drift. The critic and reward retain FK.
The shared CUDA graph captures supervised loss and gradients. Native Torch
Muon updates interior matrices and Adam updates the remaining weights.

The [comparison protocol](#reproduce-the-g1-and-h1-comparison) covers
snapshot intervals, recovery and budgets. Actor optimizer settings apply to
Adam on biases and input/output weights. The supported keyword arguments are
`betas`, `eps`, `weight_decay` and `fused`. Interior matrices use Muon.
Disabling fused Adam selects eager optimizer updates.

#### BlinkMimic

```bash
embodichain train-rl --config "$CONFIGS/blinkmimic.yaml" --gym-config "${CONFIGS%/agents}/env.g1.newton.yaml" --output outputs/g1-blinkmimic
```

The [BlinkMimic](https://github.com/fuyichen0725/blinkmimic/tree/d264658d6c9ce61fb52f9f0f8985a369f3ccc409)
preset uses LayerNorm, uniform sampling of intact windows and 0.995 actor EMA.
It schedules 24,000 policy updates and 120,000 world-model updates. EC's
adaptive reset sampler replaces the upstream probe process. See [license](blinkmimic.LICENSE).

#### XMimic v2

```bash
embodichain train-rl --config "$CONFIGS/xmimic_v2.yaml" --gym-config "${CONFIGS%/agents}/env.g1.newton.yaml" --output outputs/g1-xmimic
```

The [XMimic v2](https://github.com/nico-bohlinger/xmimic/tree/7f99ee2f5bc3be6ccacb0b573639f4e1a5f98df5)
preset uses RMS normalization, a shorter encoder and sagittal weight ties.
The actor normalizers pool mirrored moments. A quarter of the dynamics batch
prefers windows with a tilted reference within the next second, bounded by
clip ends. It schedules 18,000 policy updates and 90,000 world-model updates.
Adaptive physical resets follow the EC sampler. See [license](xmimic-v2.LICENSE).

### Reproduce the G1 and H1 comparison

Run from the repository root. Install both editable packages so the H1 robot
and the task entry points are registered. The reference runs used Linux,
Python 3.12, PyTorch 2.11.0+cu128, TorchVision 0.26.0, DexSim 0.7.0, Newton 1.8.0,
Warp 1.17.0 and MuJoCo Warp 3.17.0. Use the same package index as above.
The four combinations share the native PyTorch workflow. No additional training
repository is required.

```bash
uv venv --python 3.12 .venv-tracking
source .venv-tracking/bin/activate
uv pip install --torch-backend cu128 torch==2.11.0 torchvision==0.26.0
uv pip install --index http://pyp.open3dv.site:2345/simple/ \
  --index-strategy unsafe-best-match --allow-insecure-host pyp.open3dv.site \
  -e '.[learning]' -e ./extensions
uv pip check
```

Prepare both libraries with `prepare_lafan1.py` and `retarget_h1.py` as
described above. Keep the same `EMBODICHAIN_DATA_ROOT` for training and evaluation.
Each archive should contain the same 40 clip names and 441,140 frames at 50 Hz.
The reference H1 training asset is byte-identical to
`tests/fixtures/kinematics/dexforce_h1.urdf`. This physics-only URDF has no
visual meshes and needs no sibling `glb/` directory. For a clean headless data root, place it at
`DexforceH1/h1.urdf` **before** retargeting and training. Keep the full
catalog asset and its `glb/` directory for rendering and tests of visual
geometry. Use separate roots to preserve the originals.

```bash
# Run from the checkout with the new headless data root already selected.
mkdir -p "${EMBODICHAIN_DATA_ROOT:?}/DexforceH1"
test -e "$EMBODICHAIN_DATA_ROOT/DexforceH1/h1.urdf" || \
  cp tests/fixtures/kinematics/dexforce_h1.urdf "$EMBODICHAIN_DATA_ROOT/DexforceH1/h1.urdf"
```

Check the motion, joint order and asset versions before comparing machines.

The following SHA-256 digests identify the exact reference files. Repackaging
an archive or changing mesh paths in a URDF can change the digest. For rebuilt
assets, also compare the frame counts, joint order and calibration.

| File under `EMBODICHAIN_DATA_ROOT` | Reference SHA-256 |
|---|---|
| `LAFAN1G1/motion.npz` | `26055b807f131f947ed96a1c71e224b3f4c82d4cd866462d0e499d11634fb15e` |
| `LAFAN1G1/robot/g1_29dof_rev_1_0.urdf` | `824ce02c2c1e489aa8dece47a10fe02d1872289c0e6d01ba51abd291e66b7b2c` |
| `LAFAN1H1/motion.npz` | `8b427eb2a36d0cc0739761f51cdc100b7342ab7a0397469893afd7ff271d7810` |
| `DexforceH1/h1.urdf` | `d0a4aaa543806b2d2dc9a0000d8302ae73faea7f5c93c554d4a788b39aea3e0a` |

| Preset | Policy updates per collection | Policy updates | Model updates | H1 policy updates per snapshot | Actor EMA |
|---|---:|---:|---:|---:|---:|
| XMimic v2 | 0.3 | 18,000 | 90,000 | 150 | 0.990 |
| BlinkMimic | 0.4 | 24,000 | 120,000 | 200 | 0.995 |

The budget is **60,000 physical collection steps** per run, with seed 0,
4,096 environments and a separate 64-step prefill. Including prefill, the
physical counter ends at 246,022,144 transitions. Both presets set
`workflow.collections` to 60,000 and `workflow.snapshot_every` to 500.
Both use a 2,048-start, 32-step
imagination batch, BF16 network arithmetic and FP32 physical state.

On G1, Newton uses MuJoCo Warp. On H1, the calibrated DexUni environment
uses forward-only MuJoCo Warp. The H1 model receives no randomization
context. H1 mirrors the 31 mapped joints and uses 1,760 input channels,
including the reference-relative preview. Both robots use the next-frame
joint reference plus a residual, without measured root position or XY error
in the actor. Only G1 randomizes the torso COM at initialization.

The following commands run one job at a time on an idle GPU. Use a new output
directory for each run. The two ISO timestamps include process startup,
compilation, prefill and checkpoint writes.

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=disable
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True TORCHINDUCTOR_COMPILE_THREADS=6
examples=examples/learning/motion_tracking
configs=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking
mkdir -p outputs
for pair in g1.newton h1.dexuni; do
  robot=${pair%.*}
  for method in xmimic_v2 blinkmimic; do
    run=outputs/$robot-$method
    test ! -e "$run"
    date -Is > "$run.time"
    python "$examples/train.py" --env "$configs/motion_tracking/env.$pair.yaml" \
      --agent "$method" --output "$run"
    date -Is >> "$run.time"
  done
done
```

Both compact presets save a numbered policy every 500 collections.
Full recovery checkpoints are written every 500 collections on scene and every
5,000 on packed, as well as at the target and before scheduled evaluation. Use `policy-060000.pt` or
`last.pt` for final evaluation. These snapshots include the averaged actor
and normalization buffers. `latest.pt` holds live training state and EMA for
resume. Add `--resume "$run/latest.pt"` to either training command. Packed
checkpoints restore the replay ring. Managed scenes refill it. Use
uninterrupted runs for timing. The run's `configs/train.json` contains the expanded
recipe. Keep `seed` and training switches under `workflow`. Both full and
compact recipes reject unknown top-level keys. The environment supplies
policy widths from the actual joint order, history and preview length.

Three workflow options govern learning independently of the simulator.
`policy_first` builds the policy before the world model, which affects
seeded initialization. `zero_critic_output` zeros the final critic weight
matrix. `group_by_policy_update` groups physical collections until a
policy update. For grouped runs, set collection targets and save intervals
to multiples of the update period. The shipped H1 recipes enable all three.
G1 disables them. Preserve these settings for reproducible training.

In a copy, disable `mimic_cuda_graph` to isolate the captured window
sampler, optimizer steps and packed rollout. `wm_cuda_graph` controls the
world-model loss and backward graph separately. Pass a complete recipe with
`--config` in place of the pair of selectors.

When capturing a packed rollout, the learner caches reference link states if
the library fits within `8 × learning_batch × horizon` frames. This bounds both
setup work and storage for small runs. Larger libraries use per-step forward
kinematics. The cache uses the same batch shape as a single transition,
including the last partial block, to preserve FP32 rotation rounding.
It stores 18 float32 values per frame and link (about 1 GiB for the full H1
library) and is rebuilt on resume. It never enters the checkpoint.

#### Checkpoint requirements

Each schema 5 evaluation records the training run ID, method, seed and recipe
digest. The scorer rejects mixed runs even when their physics and clips match.
Resuming keeps the run ID and requires the same `eval_cap` so ranked scores
retain their meaning. A full compact checkpoint with missing EMA parameters
or normalization buffers fails evaluation.

Use a snapshot with the saved configuration, resolved physical deployment,
identity and policy. A local checkpoint binds both layouts to the actual
drive settings, joint targets, scales and link conventions. Changing the
calibration under an existing profile name invalidates that checkpoint. Evaluation can reopen a custom deployment after its original
YAML file is removed. The motion library and referenced robot files must still be available. Both layouts validate the actor, critic and action dimensions
against the constructed environment. Training also checks the schedule and
optimizer state before resuming. Keep the same physical settings and reference
library. The loader does not infer missing observation settings or translate
older training state. Use the producing revision for those artifacts.

#### Add a tracking deployment

1. Prepare a free-base robot asset and a 50 Hz reference library with matching
   ordered joints, root convention and link names. Add `tracking.yaml` under
   `extensions/src/embodichain/extensions/robots/<vendor>/<model>/`. Specify
   `robot`, `root`, `torso`, `tracked_links`, the motion path, mirror pairs and
   joints whose signs change under reflection. Set `replay_asset` to the URDF asset ID
   used to render this profile, or pass `--asset` when replaying. Unpaired joints keep their index.
   Both members of a pair need the same sign and scale. Their rest angles
   must agree after applying that sign. In either layout, list the joints whose
   controls start at the rest angle in `absolute_joints`. Other joints start
   at the next reference angle. Setting `full_reference_residual: true` under
   `env.extensions.motion_tracking` uses the reference for every joint.
   These control settings preserve the original motion targets for scoring.
2. Use the existing locomotion profile for joint order and drives, as in
   `unitree/g1`. Alternatively supply ordered `joint_names`, `rest` and `scale`
   arrays and per-joint drive maps directly. The H1 profile reuses its existing
   calibrated foot geometry and drive provider. A new contact model can require
   a robot-owned geometry adapter. Keep that code with the robot.
3. Add a deployment YAML beside these examples, with `id: MotionTrackingRL-v1`,
   a robot asset, one physics backend and
   `env.extensions.motion_tracking.profile: <vendor>/<model>`. Select `scene`
   for Gym-managed state or `packed` for a compatible forward-only DexUni
   articulation. Use the corresponding example for solver settings, reset
   rules and observation options. Register the file in `catalog.yaml` for
   discovery. The shared `blinkmimic.yaml` and `xmimic_v2.yaml` templates are
   available automatically. For a scene with the same ground and solver as
   G1 and RP1, reuse the physical `env.yaml` via `environment.component`.
   Keep `env` in exactly one file. Declare root properties and material
   friction under `robot`. Packed deployments require stiffness, damping
   and armature tables. Contact scoring requires spherical pads on every foot
   and calibrated head geometry. Use task scoring for other geometries. The policy
   and critic widths follow the constructed task. The solver integrations per
   control step equal `sim_steps_per_control` times `num_substeps`.
4. Run a short training, resume and capped evaluation with each algorithm.
   Check joint order, contact geometry, mirroring and the actor's observation
   convention before a full run. New deployments using either supported
   layout share the existing Python entry points and both algorithm files.

#### Score the checkpoints

Run the following block after training. Append `--final-only` to the Python
command to replay just the final policy. You can omit `--timing` when evaluating
copied weights that have lost their original modification times.

```bash
for robot in g1 h1; do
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
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/train.py \
  --config "$CONFIGS/model_based.g1.yaml" --output outputs/functional
```

Check `outputs/functional/result.json` for `counters.iterations: 200`,
`counters.model_updates: 210`, and `counters.policy_updates: 80`.
`outputs/functional/evaluation-200.json` records the two evaluated clips.
Use `invalid_transitions` in `result.json` and the `apg/skipped_update` and
`apg/critic_skipped_updates` entries in `metrics.jsonl` to inspect the run.

### Train on all 40 clips

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/train.py \
  --config "$CONFIGS/model_based_full.g1.yaml" --seed 0 --output outputs/full-seed0
```

The full recipe collects one vector step per iteration with 4,096 physical
environments. It schedules 240,000 world-model updates and 24,000 policy updates,
with a 32-step model rollout for each policy update. The first calls include
compilation and CUDA graph preparation.

## Evaluate a trained run

The full recipe evaluates the final policy automatically. In
`outputs/full-seed0/result.json`, check `counters.iterations` for 60,000.
In `outputs/full-seed0/evaluation-60000.json`, check for 40 entries in `clips`
and `full_horizon: true`. The horizon field describes the evaluation budget.
Use `failures`, per-clip `tracking_rmse`, and `macro_normalized_return` to
assess how the policy tracked the motions.

| Checkpoint | Use |
| --- | --- |
| `outputs/full-seed0/policy-060000.pt` | Closed-loop policy evaluation in simulation. |
| `outputs/full-seed0/latest.pt` | World-model prediction evaluation and training recovery. Contains model weights and the full learning state. |

### Evaluate the policy in simulation

Re-evaluate the saved policy and record a trajectory archive for replay.

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/evaluate.py \
  outputs/full-seed0/policy-060000.pt \
  --output outputs/full-seed0/policy-evaluation.json \
  --trajectories outputs/full-seed0/trajectory.npz
```

Ordinary evaluation uses `--mode quality`. Each clip starts at its first frame
with nominal physical parameters and deterministic FP32 policy actions, and runs
to reference completion or physical failure. Normalized return divides cumulative
reward by the full reference length times the maximum step reward; the macro score
weights clips equally. Six tracking RMSE values cover usable successor frames,
including the terminal frame. Body pose errors align reference heading and
horizontal root position. Root pose uses world coordinates. Body velocities
use world coordinates unless heading alignment is enabled.
`measured_steps` gives each error's denominator. Short evaluations record
`full_horizon: false`. `--mode physics-regression` enables deterministic Warp
execution for physical regression checks.

### Check world-model predictions

Use a scene training checkpoint with the saved RWM weights and recorded policy actions. Select a new output
directory for each evaluation.

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/evaluate_world_model.py \
  outputs/full-seed0/latest.pt \
  --control policy --num-envs 80 --collect-steps 128 --batch-size 128 \
  --horizons 1 8 16 32 --seed 10042 \
  --output outputs/full-seed0/world-model-eval
```

Read `outputs/full-seed0/world-model-eval/result.json` for the per-horizon
prediction metrics.

The evaluator collects fresh physical episodes, samples windows within each
episode, and supplies measured actions to open-loop model rollouts. It reports
state errors, reward errors and termination disagreement at each horizon, alongside
a state-hold predictor using the same windows. `--control reference` samples
reference-PD transitions. The output records the selected motion data, hardware,
software, sample counts and checks that model weights and normalization statistics
remain unchanged. These measurements cover fresh trajectories from the training
motion library.

## Resume training

To try recovery, stop at 100 collections in a fresh directory and resume to
the configured budget of 200. Both commands use absolute targets.

```bash
python examples/learning/motion_tracking/train.py \
  --config "$CONFIGS/model_based.g1.yaml" --iterations 100 --output outputs/recovery
python examples/learning/motion_tracking/train.py \
  --config outputs/recovery/configs/train.json --output outputs/recovery \
  --iterations 200 --resume outputs/recovery/latest.pt
```

`latest.pt` restores networks, normalizers, optimizers, schedule counters, random
state and adaptive start-sampling statistics. Recovery constructs a physical scene
and refills replay before continuing.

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
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/train.py \
  --config "$CONFIGS/model_based_fixed_wm.g1.yaml" --wm-checkpoint "$MODEL" \
  --output outputs/fixed-world-model
```

This configuration updates the actor and critic while holding the world-model
weights and statistics fixed. The model architecture and robot must match the
selected checkpoint.

## Render the recorded policy with FastRT

Both layouts write the robot profile and first reference frame into the trajectory.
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

## Implementation details

| Component | Responsibility |
|---|---|
| `MotionLibrary` | Reference queries, clip boundaries and adaptive start sampling |
| `MotionTrackingRL-v1` | Robot/control mapping, physical reset and measured transitions |
| Shared tracking task | Observations, future goals, rewards and termination from tensor states |
| `KinematicWorldModel` | Kinematic features, normalized state increments and integration |
| `RobotWorldModelObjective` and `SupervisedLearner` | Eight-step measured windows and WM optimization |
| Model environment | Replay starts, history, reference progress and differentiable stepping |
| Motion-tracking policy | Goal encoder, action decoder and scalar critic |
| APG Actor-Critic | Differentiable rollout, actor objective, lambda-return targets and critic regression |
| Online schedule and the shared motion workflow | Collection/update order, normalization cadence, records and recovery |

The full G1 SuperMimic model has 9,166,918 WM parameters, 9,214,877 actor parameters and 291,585
critic parameters. The actor encodes 730 goal features into a 128-dimensional latent,
then combines it with 930 history features to produce 29 actions. Its encoder and
decoder use hidden widths 2048/1024/512/256. The critic maps 1,009 privileged features
through 256/128 hidden units to one value.

Replay stores detached physical transitions. WM fitting differentiates through
eight predicted steps. During the actor's 32-step rollout, WM and critic parameters
and normalization statistics are fixed, while derivatives through actions, states,
rewards, continuation and terminal value remain connected. Actor backward finishes
before critic normalization changes. Critic inputs and lambda-return targets are
detached for value regression. This recipe uses APG pathwise gradients; `ppo.g1.yaml`
provides the separate PPO task recipe.

Control uses unclamped PD position targets with physical joint and effort limits.
The legs use absolute setpoints and the upper body uses reference residuals.
The actor uses the [shared reference preview](#actor-observations-for-g1-h1-and-rp1).
Adaptive sampling caps individual difficult-bin probabilities.

### Training configuration

The model-based recipes share `MotionTraining`. The physical YAML declares
`MotionTrackingRL-v1` and chooses a robot profile and state layout. The policy
and critic widths derive from the constructed task. Any explicit widths must match.

| Setting | Meaning |
| --- | --- |
| `trainer.gym_config` | Physical deployment for both collection and evaluation |
| `trainer.num_envs` | Parallel physical worlds |
| `workflow.learning_batch` and `workflow.horizon` | Imagined starts and steps per rollout |
| `workflow.collections` and `workflow.updates_per_collect` | Physical budget after prefill and policy updates per collection |
| `workflow.wm_batches` | Dynamics updates per policy update |
| `workflow.snapshot_every` and `workflow.checkpoint_every` | Intervals for numbered policies and complete training checkpoints, in collections |
| `workflow.eval_every` and `workflow.evaluate_final` | Periodic scoring interval in collections and final scoring switch |
| `policy.name` and `algorithm.name` | `motion_tracking` and `apg_actor_critic` |

The trainer expands compact selectors in `configs/train.json`. The `methods`
section of `presets.yaml` defines the compact methods offered by `--agent`.
Each entry specifies its networks, normalization, optimizer settings, actor
symmetry, window sampling and learning schedule. The baseline recipes specify
their own settings. Deployment options
take precedence over the layout defaults in `presets.yaml`. A command-line motion
archive or clip selection takes precedence over the deployment. The
`environment-*.json` records contain the resolved scene and execution settings.
Resume checks the task, motion contents, order, schedule and optimizer state.
Evaluation uses the saved deployment with noise and training randomization disabled.
The actor uses the same history and goal convention it learned.

The managed scene backend injects the live world model, task, motion library
and replay start provider into `MotionTrackingModelRL`. The packed backend
uses a differentiable rollout over the same replay API. Both freeze the
dynamics model while propagating gradients from rewards to the actor.

### Transition replay and training schedule

The synchronous G1 loop collects a vector step from the simulator and writes
the measured transitions to device-resident `TransitionReplay`.
`OnlineModelBasedSchedule` runs collection, model-only warmup, and model and
policy updates at the configured ratios. It owns progress and fractional update
credit; learner callbacks own optimizer steps and complete backward passes before
returning. Replay supplies training windows for RWM and starting states and
histories for APG rollouts.

The from-scratch recipes prefill replay with 64 vector steps. The two-clip and
development recipes warm up RWM for 50 and 500 updates respectively. The full
recipe starts joint training after prefill. Its `updates_per_collect: 0.4` setting schedules two
policy updates per five collection steps. Check `optimizer_steps` in
`result.json` for the recorded counts, including critic updates.

Each append copies detached states, controls and pre-reset successors. Sampled
tensors own their storage.
`terminated` and `truncated` close an episode after its final stored transition.
Windows repeat the final transition beyond that boundary with `valid=False`.
Oldest-first history repeats the earliest state within the episode;
`history_valid` identifies padding, and `history_complete` distinguishes real
reset padding from history lost to ring overwrite. G1 start sampling accepts reset
padding and rejects overwritten or unusable history. Model fitting selects complete,
usable windows before computing its loss.

Replay `action` is the normalized joint setpoint after reference blending.
Only `evaluate_world_model.py` records `policy_action` for diagnostics. With
resting position `q0`, action scale `s` and encoder bias `b`, the physical target is
`q0 + s * action - b`. Context records friction, encoder bias and COM offset;
frame and previous action retain reference progress and observation history.
The supplied G1 configurations use a 0.02 s control period (50 Hz), checked against
the task and motion library. Imagined clip suffixes expose `valid` and `next_valid`
separately from differentiable continuation probabilities.
