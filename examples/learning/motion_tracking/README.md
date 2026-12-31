# Motion tracking on Unitree G1, DexForce H1 and RoboParty RP1

Train a 29-joint Unitree G1, a 31-joint DexForce H1 or a 28-joint RoboParty RP1 to track motion
references at 50 Hz. Choose a [dataset](#choose-a-dataset) independently of the robot and method. The training loop fits a Robot World Model (RWM) to
measured transitions and uses APG Actor-Critic to update a policy through
differentiable model rollouts.

For new BlinkMimic training use [BlinkMimic 2](#blinkmimic-2) through the
`blinkmimic` agent. For new XMimic training start with [XMimic v6](#xmimic-v6). Choose the short
LAFAN1 schedule for a single robot or the [large-library schedule](curricula.md#run-xmimic-v6)
for a prepared corpus. Use [XMimic v2](#xmimic-v2) for regression and for
existing v2 checkpoints. The v6 actor has a different input and decoder.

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

Run the examples from the repository root and select a writable asset cache.

```bash
export EMBODICHAIN_DATA_ROOT="$PWD/g1-workspace/data"
mkdir -p "$EMBODICHAIN_DATA_ROOT"
```

Keep this environment variable set for data preparation, evaluation, training and
replay. Without it, assets use `~/.cache/embodichain_data`.

## Prepare the motion data

Run these once before offline G1 training. The first command caches the robot
and the second builds the 50 Hz archive from motion CSVs. For other datasets
use the [data preparation guide](../../data_pipeline/motion/README.md#prepare-lafan1).

```bash
embodichain data download --name UnitreeG1Motion
embodichain run-example data_pipeline/motion/prepare_lafan1.py
```

## Choose a dataset

Use the default LAFAN1 deployment for regression. For larger banks or a
held-out split, follow the [dataset guide](../../data_pipeline/motion/README.md) to prepare
`lafan1`, `mixed`, `bones_seed` or a [custom recipe](../../data_pipeline/motion/README.md#custom-data).
Pass the prepared robot directory to `train.py --corpus`. Use the same
directory with `evaluate.py --generalization` to score its held-out clips.
A relative `workflow.corpus` in a recipe resolves from that YAML file.
Build new manifests from the prepared archives when changing the dataset
[settings](../../data_pipeline/motion/README.md#sampling-and-evaluation).

## Retarget motion

Use the same offline tool between any two of `unitree/g1`, `dexforce/h1`
and `roboparty/rp1`. The examples below prepare the default deployment
archives from G1. Preserve existing regression data by choosing fresh
output directories. Changing the reference trajectory changes its digest
even if the name and duration stay the same.

```bash
for profile in dexforce/h1 roboparty/rp1; do
  robot=${profile#*/}
  embodichain run-example data_pipeline/motion/retarget.py \
    --source-profile unitree/g1 --target-profile "$profile" \
    --source "$EMBODICHAIN_DATA_ROOT/LAFAN1G1" \
    --output "$EMBODICHAIN_DATA_ROOT/LAFAN1${robot^^}" --device cuda:0
done
```

For human motion supply a BVH file or directory and a [skeleton
map](../../data_pipeline/motion/datasets/lafan_bvh.yaml). See [source formats, reverse conversions,
quality checks and adding another robot](../../data_pipeline/motion/README.md#retarget-motion).
The offline Newton IK step is separate from the training physics choice.
Training and evaluation load the same `motion.npz` without IK.

## Environment and physical state

All robots use `MotionTrackingRL-v1`, a single Gym environment with a floating
base. The solver integrates four 5 ms substeps per 50 Hz command. Both Newton
solver choices use the same action manager, episode reset, pre-reset transition,
replay sampler, learned dynamics rollout and evaluation code. The shared
`MotionTrackingModelRL` environment predicts motion while the actor is updated.
Gradients flow through that model. The last reference frame earns its reward
with zero continuation. A shorter rollout within the clip can still bootstrap.
The simulator rejects a measurement if any substep overflows a solver buffer
or returns a nonfinite active contact. Other environments continue normally.
Check `invalid_transitions` in the run summary. If MuJoCo Warp reports
`nefc overflow`, use a [larger constraint buffer](curricula.md#increase-the-constraint-buffer)
in a fresh deployment.

| Robot | Newton + MuJoCo Warp (default) | Newton + DexUni | Joints |
| --- | --- | --- | ---: |
| Unitree G1 | `env.g1.mujoco_warp.yaml` | `env.g1.dexuni.yaml` | 29 |
| DexForce H1 | `env.h1.mujoco_warp.yaml` | `env.h1.dexuni.yaml` | 31 |
| RoboParty RP1 | `env.rp1.mujoco_warp.yaml` | `env.rp1.dexuni.yaml` | 28 |

## Shared training and evaluation CLI

After [preparing RP1](#retarget-motion), train XMimic v2 for ten collections,
resume to twenty, then score the exported actor. To use G1 or H1 instead,
change the deployment passed to `train.py --env`.

```bash
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.65
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
CONFIGS="$task/agents"
embodichain show-task motion_tracking
out=outputs/check
python "$ex/train.py" --env "$task/env.rp1.mujoco_warp.yaml" --agent xmimic_v2 \
  --num-envs 64 --iterations 10 --no-evaluate-final --output "$out"
python "$ex/train.py" --config "$out/configs/train.json" --resume "$out/latest.pt" \
  --iterations 20 --output "$out"
python "$ex/evaluate.py" "$out/last.pt" --max-steps 32 \
  --output "$out/evaluation.json" --trajectories "$out/trajectory.npz"
```

Check `result.json` after resuming. XMimic v2 should report `iteration: 20`,
`update: 6` and `wm_updates: 30`. The 32-step score only checks execution.
`train.py --iterations` counts online vector collections, excluding replay
prefill. `embodichain train-rl --updates` counts policy updates. Both targets
are absolute. Bind `--gym-config` to a template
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

### Python entry points

Use `train` and `preset_names` from
`embodichain.extensions.tasks.locomotion.tracking.workflow`. The workflow
creates a `TrackingSession` that collects pre-reset transitions, selects
replay windows and applies the preset's symmetry and evaluation rules.
BlinkMimic 2 uses the live policy for practice and its exponential moving
average (EMA) for physical exams. Call `tracking.evaluation.runner.evaluate` or
`tracking.evaluation.prediction.evaluate_world_model` independently of training.

For another task, reuse `TransitionReplay` and `OnlineModelBasedLoop` from
`embodichain.learning.dynamics`. The SDK schedules model fitting before each
policy update. Its supervised learner and RL trainer own their optimizer
states. The model extension supplies
`embodichain.extensions.models.dynamics.rwm.RWMFitter` for the RWM loss,
normalization and optional CUDA graph fitting.

The shared scheduler reports `model/` and `policy/` metrics by default.
Tracking selects `wm/` and `apg/` to keep run logs comparable. The method
binds its optimizers once, including a critic only when present. Both eager
and captured sampling select the same usable windows before reflection.
Only committed actor steps update the average.

### Select a preset or override its settings

Save the following recipe as `run.yaml`. Run it with either
`embodichain train-rl --config run.yaml --output outputs/example` or
`python "$ex/train.py" --config run.yaml --output outputs/example`.

```yaml
trainer:
  gym_config: extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.h1.mujoco_warp.yaml
  num_envs: 128
workflow:
  preset: blinkmimic
  learning_batch: 128
  seed: 0
  collections: 200
  snapshot_every: 100
  checkpoint_every: 100
```

This example stops after 80 policy updates, well before exams start.
Task settings come from the expanded deployment. A single owner, either the
physical component or the deployment, supplies `env`. The deployment selects the
default archive with `env.extensions.motion_tracking.motion_path`. The
robot profile supplies control calibration. Set `workflow.motion_path`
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
| `blinkmimic_actor_muon` | Disable Muon for the world model, leaving Adam on all its weights | BlinkMimic 2 actor Muon, staged schedule, exams and deployment stream |

Use `workflow.preset` to select defaults in a new YAML file. The resolved
`configs/train.json` stores the name as `workflow.source_preset` and includes
the full policy, algorithm and workflow. Reusing this file reads the saved
settings directly. Editing the label alone leaves the deployment unchanged.
Supplying both fields is an error.

Priority and mirror fractions each reserve `round(workflow.wm_batch * fraction)`
windows. Increase `wm_batch` if a positive fraction rounds to zero. For
example, a priority fraction of 0.25 needs at least three windows per batch.
Historical replay can replace only non-priority slots and the two quotas
must fit in the same batch. Apply mirror augmentation after mixing.

### Pair the random draws

Set `workflow.paired_ablation: true` **in both runs** when changing model
widths, model kind or window sampling. The default is false. Use the same
flag on both sides of any paired comparison.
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

## Try the pretrained RoboParty RP1 policy

[Retarget the G1 motions](#retarget-motion) to `roboparty/rp1` to create
`$EMBODICHAIN_DATA_ROOT/LAFAN1RP1/motion.npz`. Then run

```bash
embodichain playground run rp1-xmimic-v2 --headless
```

Playground downloads the 28-joint XMimic v2 checkpoint and scores all 40
local clips with Newton and MuJoCo Warp. Add `--control-steps 250` for a
short check. For training, select either [RP1 deployment](#environment-and-physical-state).

## Try the pretrained DexForce H1 policy

The [H1 v1 bundle](https://huggingface.co/DexForceAI/embodichain_model/tree/91fc38ab46030238eeb8762d38b3f3aac618ae18/policies/dexforce-h1-motion-rwm-dexuni)
contains the seed-0 actor, critic and normalization statistics at 10,000
policy updates, plus an ONNX actor. It is for inference only. The reference
motions and robot assets are acquired separately. First [prepare the local
H1 library](#retarget-motion). Keep the same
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

The default actor has ten history frames and ten reference targets.
For a robot with J joints, each history frame contains J joint positions,
J velocities, three gyro and three gravity components, and J previous control
values. The compact methods add six values for relative reference orientation.
Each target has 15 root features and 2J joint features. All supplied training
presets use reference displacement without measured robot XYZ.

| Policy | History | Preview | Total inputs |
| --- | ---: | ---: | ---: |
| G1 SuperMimic and PPO | 930 | 730 | 1,660 |
| G1 BlinkMimic 2 and XMimic v2 | 990 | 730 | 1,720 |
| H1 SuperMimic and PPO | 990 | 770 | 1,760 |
| H1 BlinkMimic 2 and XMimic v2 | 1,050 | 770 | 1,820 |
| RP1 SuperMimic and PPO | 900 | 710 | 1,610 |
| RP1 BlinkMimic 2 and XMimic v2 | 960 | 710 | 1,670 |

For XMimic v6, append 16 local features per movable link to the compact
input. The resulting G1, H1 and RP1 widths are 2,184, 2,316 and 2,118.
The first three preview frames also feed the decoder directly, reusing
existing columns. The added features compare local link positions, velocities,
relative heights and floor proximity from encoder/IMU history with the first
reference target. Measured base XYZ is unavailable to this path. The critic
may use the root error during training.

Equal input widths do not imply interchangeable policies. BlinkMimic 2
and XMimic v6 store the previous normalized PD setpoint in history and use
the current reference yaw to express preview displacement and orientation.
Both critics see root position error during training. BlinkMimic 2 also
adds joint and body tracking errors to its critic. SuperMimic and XMimic
v2 use the previous policy action. Their previews
use reference-relative displacement and compare orientation with the robot.
The published G1 SuperMimic and H1 actors require position measurements.
Use the observation settings saved with each checkpoint.

When scoring `latest.pt`, XMimic v2 and v6 select EMA after the first
successful actor update. BlinkMimic 2 averages the most recent five EMA
snapshots available at 500-policy-update intervals, using the latest
normalization. Before the first snapshot it uses EMA when available.
Pass `--actor live` or `--actor ema` to select individual actors on a full
checkpoint. Numbered policies and `last.pt` store the selected actor directly.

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
5 mm contact spheres. `robots/dexforce/h1/motion.yaml` defines their centers.
The adjacent `tracking.yaml` provides head shape and drive calibration. Keep the 1 mm ground rest offset with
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

| Method | Online collections | Policy updates | Model updates | Imagined starts per update |
| --- | ---: | ---: | ---: | ---: |
| SuperMimic | 60,000 | 24,000 | 240,000 | 4,096 |
| BlinkMimic 2 | 16,250 | 6,500 | 32,500 | 2,048 |
| XMimic v2 | 60,000 | 18,000 | 90,000 | 2,048 |

These three presets use 4,096 environments, 64 prefill collections and a
32-step imagined horizon. BlinkMimic 2 also collects 1,000 steps to refill
replay when exams begin. Both types of refill count toward wall time and
physical interactions. Neither earns optimizer credit. SuperMimic uses
kinematic dynamics. The other two rows use structured dynamics, mirrored
model training windows, hidden-layer Muon, Adam and an averaged actor.
Under `workflow.execution`,
`replay_cuda_graph`, `optimizer_cuda_graph` and `fit_cuda_graph` control
replay, eligible updates and fitting independently. Inspect `result.json`
for observed capture and fallback reasons. A stage marked `not_run` has
not executed in the current process, even if its graph was enabled.

### Compact tracking

#### BlinkMimic 2

```bash
embodichain train-rl --config "$CONFIGS/blinkmimic.yaml" --gym-config "$task/env.g1.mujoco_warp.yaml" --output outputs/g1-blinkmimic
```

The single `blinkmimic` preset adapts [BlinkMimic 2](https://github.com/jyl681/blinkmimic2/tree/c6a3f27a78e8e068a597aa44548e9a5c5d44a16d).
It fits LayerNorm dynamics on eight-step windows, starts physical exams at
2,000 policy updates and adds noise-free model starts at 3,000. The extra
foot-contact reward applies only to imagined training. See the
[stages and ablations](curricula.md#full-clip-exams) for the sampling rules
and [license](blinkmimic.LICENSE) for the earlier BlinkMimic components.
Use a historical run's expanded recipe to resume its original settings.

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

#### XMimic v6

The [single-GPU method](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)
uses the existing tracking task, APG trainer and physical evaluator. For the
40 LAFAN1 clips, run from the checkout root after preparing the robot assets.

```bash
ex=examples/learning/motion_tracking
out=outputs/g1-v6-lafan1
python "$ex/train.py" --config "$ex/xmimic_v6_lafan1.yaml" --seed 0 --output "$out"
python "$ex/evaluate.py" "$out/last.pt" --start-gap 0 --output "$out/physical.json"
```

For H1 or RP1 change only `trainer.gym_config` to the corresponding deployment.
The [large-library agent](curricula.md#run-xmimic-v6) enables full self-contact,
initial leg separation and event sampling. Both recipes collect 32 prefill steps,
use 4,096 physical environments, and fit four batches of 1,024 eight-step
windows per update. Compare update counts separately from the physical step
count accepted by `--iterations`.

| Recipe | Online collections | Actor updates | WM updates | Change after | Imagination length × batch |
| --- | ---: | ---: | ---: | ---: | --- |
| LAFAN1 | 1,981 | 600 | 2,400 | 200 updates | 32 × 1,024 → 64 × 1,024 |
| Large library | 3,796 | 1,150 | 4,600 | 650 updates | 32 × 2,048 → 64 × 1,024 |

This is an EmbodiChain implementation of the learning components. It uses
robot-configured movable link origins in place of G1-specific sample points,
physical clearance primitives, and rolling rechecks. The actor preconditions
the first matrix of each network. Upstream uses a different simulation and
kernel stack. Its published timing and success rates do not carry over.
See the [component and evaluation notes](curricula.md#run-xmimic-v6)
and [XMimic license](xmimic-v2.LICENSE).

### Train with a motion curriculum

Use `blinkmimic` or `xmimic_v6` with a prepared training corpus. The
[setup, ablations and comparison protocol](curricula.md) cover training
budgets, scoring the frozen world model against physical failures, the
actor selected for export and restrictions on resuming a run.

### Compare G1, H1 and RP1

The commands below use each preset's own training budget. Compare
equal online counts and elapsed time separately. For equal physical
interaction budgets, include prefill and the exam refill from each run's
`physical_steps`. The action-rate penalty can differ between residual
actions and normalized setpoints. Include physical tracking errors and
completion rates alongside normalized returns. A run shorter than 5,000 BlinkMimic 2 collections
measures only the initial practice stage.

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

| Checkpoint | Use |
| --- | --- |
| `latest.pt` | [Resume training](#resume-training), score the policy or [test frozen predictions](#check-world-model-predictions) |
| `last.pt`, `policy-*.pt`, `best.pt` | Score or replay the selected actor and its normalization buffers |

Training saves `latest.pt` and the run manifest before evaluating an update.
A report with `metrics.invalid > 0` remains available for diagnosis.
Only a valid improvement replaces `best.pt`. XMimic v2 and BlinkMimic 2
export a policy every 500 online collections and at the end of the run.
This export interval is independent of the BlinkMimic 2 averaging
interval of 500 policy updates. For a SuperMimic curve, set
`workflow.snapshot_every: 500` in a bound SuperMimic recipe. Use the producing
revision for schema 7 artifacts, which lack explicit component settings.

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
cat > outputs/score-blink.yaml <<'YAML'
ranges:
  - [500, 9500, 500, 8]
  - [10000, 16000, 500, 4]
  - [16250, 16250, 1, 4]
clips: 40
frames: 441140
threshold: 0.82
YAML
for robot in g1 h1 rp1; do
  for method in xmimic_v2 blinkmimic; do
    protocol="$ex/score_lafan1.yaml"
    if [ "$method" = blinkmimic ]; then protocol=outputs/score-blink.yaml; fi
    run=outputs/$robot-$method
    python examples/learning/motion_tracking/score_checkpoints.py "$robot" "$run" \
      --protocol "$protocol" --timing "$run.time" --output "$run-eval"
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
four. The shorter grid above ends at the actual BlinkMimic 2 final export,
`policy-016250.pt`. To compare the same checkpoints, restrict both grids
to their shared collection numbers. Full evaluation is expensive. Completed reports are cached by snapshot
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
  Use unrounded returns and the original checkpoint write times. The timing summary
  divides the difference in online collection counts times the world count
  by elapsed seconds between the first and last snapshots. This includes
  training-time screening and refill overhead. Offline scoring is excluded.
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
remain unchanged.

Default policy and frozen prediction checks verify the
loaded training states and clip order. Passing `--motion-path` requests a
separate diagnostic. Use `evaluate.py --generalization` for the paired
held-out split.

## Resume training

```bash
embodichain train-rl --config "$CONFIGS/model_based.yaml" --gym-config "$task/env.g1.mujoco_warp.yaml" --updates 40 --output outputs/recovery
embodichain train-rl --config outputs/recovery/configs/train.json --run outputs/recovery --resume latest --updates 80
```

Set a target above the saved count and within the recipe budget. The loader
checks the training purpose, learning settings, deployment, corpus, ordered
optimizer groups and update counts before loading component state. Existing
schema 8 runs keep their run ID and support the original HiddenMuon type.
Keep the method, pairing mode, control settings and learning-rate schedule fixed.
SuperMimic and XMimic v2 retain the schema 8 schedule and resolved motion
paths. For historical BlinkMimic runs, load the self-contained checkpoint
for evaluation. Use its matching `configs/train.json` and `latest.pt` for
resume. Selecting `blinkmimic` in a fresh recipe always starts BlinkMimic 2.

Early schema 8 files from #1468 (`bb6464765`) can be evaluated directly with
`last.pt` or `latest.pt`. To resume, use the saved `configs/train.json` and
`latest.pt` as above. Keep the original motion archive available. The reader
recovers a missing deployment path from the saved task and restores the
pre-corpus sampler with clustering and failure sampling disabled. For G1,
prepare `UnitreeG1Motion` as described above. The reader recognizes the old
G1 URDF location and still checks physical declarations, motion content,
clip order and joint order. Loading leaves the original file unchanged.

For a rollback to a corpus-aware schema 8 reader such as `a840db82a`, keep
the same corpus location, deployment and recipe. Use a separate output
directory and verify the restored policy and model update counts before
extending a run. Readers from #1468 predate corpus support.

Checkpoint format follows the active components. XMimic v6 and BlinkMimic 2
use schema 9 for training evidence, actor starts or policy history. A timed
schedule, archived replay windows or lagged collection also require schema 9.
An existing schema 9 run can resume with its original bound recipe. A fixed
run that uses none of these extensions writes schema 8 on its next save.
Never edit the schema number to transfer a run. See
[course recovery](curricula.md#resume-a-curriculum) for the publication rules.

The trainer restores the networks, normalization, optimizers, sampler, random
streams, schedule credit and optional EMA. It resets the simulator and refills
measured replay without earning update credit or repeating completed warmup.
Replay contents and CUDA graphs stay local to the process. A resumed trajectory
may diverge from an uninterrupted run.

If a prepared corpus moves, add `--corpus /new/path/to/g1` to the
`train.py --config ... --resume ...` command. The manifest, candidate pool,
selected clips and any held-out split must retain the same identity. This
path override applies to a corpus. An explicit `--motion-path` is a separate
archive selection.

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
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
CONFIGS="$task/agents"
CUDA_VISIBLE_DEVICES=0 embodichain train-rl \
  --config "$CONFIGS/model_based_fixed_wm.yaml" --gym-config "$task/env.g1.mujoco_warp.yaml" --wm-checkpoint "$MODEL" \
  --output outputs/fixed-world-model
```

`--wm-checkpoint` initializes dynamics for a new run. Match the robot and
model architecture. The fixed recipe skips model warmup and fitting. Model
weights and statistics stay fixed while actor gradients pass through predicted
states and actions. To continue training, pass the full checkpoint to
`--resume` and omit `--wm-checkpoint`.

Check `generalization.wm_source_digests` when scoring a held-out split.
Checkpoints and snapshots retain fitting sources across imports and resumes.
A frozen run adds no fitting source. The evaluator rejects an exact match
between a source and the held-out archive. If
`generalization.wm_provenance_complete` is false, check the unknown sources
before claiming an independent result. This includes older tracking runs
that omitted source digests, even if their last resume command did not
specify an initialization checkpoint. An explicit empty list from a fresh
online run records that no other model was imported.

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
