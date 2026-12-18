# SuperMimic on Unitree G1

This guide trains a 29-joint G1 to track 40 LAFAN1 clips at 50 Hz with MuJoCo
Warp (`env.newton.yaml`). The training loop fits a Robot World Model (RWM) to
measured transitions and uses APG Actor-Critic to update a policy through
differentiable model rollouts.

Start with runtime installation and motion preparation below. Then
[train from scratch](#train-from-scratch) or
[evaluate the published checkpoint](#download-and-evaluate-the-pretrained-model).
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
  --index-strategy unsafe-best-match --allow-insecure-host pyp.open3dv.site .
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

<a name="train-and-resume"></a>

## Train from scratch

Start with the functional recipe to check collection, RWM fitting, policy
updates, and evaluation. The three recipes differ in data and batch size.

| Configuration | Purpose | Clips | Environments | Collection iterations | WM updates per actor update |
|---|---|---:|---:|---:|---:|
| `model_based.yaml` | Functional run | 2 | 128 | 200 | 2 |
| `model_based_development.yaml` | Development training | 4 | 512 | 2,000 | 10 |
| `model_based_full.yaml` | Complete training | 40 | 4,096 | 60,000 | 10 |

Set the recipe directory in the workspace created above. The installed task
package resolves these paths.

```bash
CONFIGS=embodichain/extensions/tasks/configs/tasks/locomotion/tracking/g1_motion/agents
```

### Run the two-clip check

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/train.py \
  --config "$CONFIGS/model_based.yaml" --output outputs/functional
```

Check `outputs/functional/result.json` for `counters.iterations: 200`,
`counters.model_updates: 210`, and `counters.policy_updates: 80`.
`outputs/functional/evaluation-200.json` records the two evaluated clips.
Use `invalid_transitions` in `result.json` and the `apg/skipped_update` and
`apg/critic_skipped_updates` entries in `metrics.jsonl` to inspect the run.

### Train on all 40 clips

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/train.py \
  --config "$CONFIGS/model_based_full.yaml" --seed 0 --output outputs/full-seed0
```

The full recipe collects one vector step per iteration with 4,096 physical
environments. It schedules 240,000 world-model updates and 24,000 policy updates,
with a 32-step model rollout for each policy update. The first calls include
compilation and CUDA graph preparation.


## Train with XMimic v2 on Newton

Pass `--learner xmimic-v2` to replace the model, actor, critic and optimizer
loop for this run. Omitting the option keeps the existing APG workflow.
The new route starts from random weights and requires one CUDA GPU.
Tested with Python 3.12, Torch 2.11, Newton 1.8 and MuJoCo Warp 3.17.

Use XMimic at `7f99ee2f5bc3be6ccacb0b573639f4e1a5f98df5` with JAX and
jaxlib 0.7.2, the 0.7.2 CUDA 12 plugin and mujoco-mjx 3.17.0.
Build the CUDA kernels with its `native/build_xmk.sh` for your GPU.
Set `XMIMIC_ROOT` to that checkout. Put this directory on the Python path.
Keep JAX and PyTorch on the same GPU. The example reserves a fraction of
0.48 for XLA by default. A compatible JAX installation can be kept in a
second environment and appended to `sys.path` after the EC dependencies.

Prepare the full data as above. Point `G1_CSV` at the original G1 CSV files
for the same archive. The collector checks the clip order, lengths, joint
order, joint trajectories, control scale and the first commanded joint targets.
Set `workflow.collection_env` in a copy of the full recipe to a Newton G1
environment with `physics_config.solver_cfg.update_data_interval` set to
`1` for state synchronization. Set `FULL_RECIPE` to that copy.

```bash
export PYTHONPATH="$PWD:$PWD/extensions/src:$XMIMIC_ROOT:$PYTHONPATH"
CUDA_VISIBLE_DEVICES=0 python examples/learning/motion_tracking/train.py \
  --config "$FULL_RECIPE" --learner xmimic-v2 --motion-dir "$G1_CSV" \
  --seed 0 --iterations 60000 --output outputs/g1-xmimic-v2
```

The workflow supplies the seed, parallelism, collection budget, physical
environment and task options. The learner uses its own optimization preset
saved in `args.json`. The default APG, evaluation and save settings in the
input YAML are inactive for this route. Newton owns collection, randomization,
termination and adaptive starts, replacing the upstream simulator and reset
probes. The policy already predicts the full normalized setpoint. The
collector disables the second reference offset, retains the encoder bias
correction and records terminal successors before reset. Its replay history
starts afresh at episode boundaries.

The best1 learner uses JAX with DLPack transfers, a mirror-tied actor, a
structured RMS-normalized model, a quarter of the model windows biased
toward tilted poses or recent failures, and EMA 0.99. Three optimizer
iterations collect 3, 3 and 4 steps. Use a multiple of 10 collection steps.
A full run gives 18,000 policy and 90,000 model updates. The branch saves
`ckpt_018000.npz` and earlier EMA policies every 150 updates. To convert
with XMimic's `tools/xmimic_to_blink.py`, construct `Policy` with the
observation width in `args["obs_dim"]` in place of `obs_dim(J)` and retain
the stored action check. Adapt rollout observations as described below.

Both the 64-step replay prefill and online steps count toward `sim_steps`
in `train_log.csv`. The exported checkpoints contain the actor and running
statistics for separate evaluation. This mode does not support resuming or
loading a fitted world model. The APG commands below use their own format.

### Horizontal feedback and initialization

The Newton integration uses a separate seeded stream to sample a torso COM
offset once per environment during simulator initialization. With domain
randomization enabled, resets still resample floor friction and encoder bias.
The default APG workflow retains its original reset behavior.

By default, the actor needs no measured root position. Each of its ten
history frames contains 93 proprioceptive features and six features for the
current reference orientation relative to the robot. The 730-value goal
describes the next ten reference frames, with displacements measured from
the current reference root in its heading frame. The robot still needs an
orientation estimate aligned to the reference. Training rewards, the
critic and evaluation can use the full simulation state.

For systems with localization, enable `--xy-feedback` or set
`workflow.xy_feedback: true`. The CLI takes precedence, including
`--no-xy-feedback` when reusing a recipe. For these actors, append the
current reference minus robot XY in metres, rotated into the robot's
heading frame, to every history frame before normalization. Use
`horizontal_error` from `_newton_stream.py`. The same layout is used in
collection, replay and imagined rollouts. Fill history with the first
observation on reset.

Use the exported actor metadata to select the input layout. A null
`args.xy_feedback` means 99 features per frame. The marker
`robot_heading_v1` means 101. Older actors without a marker use 99
features. Changing the flag for inference alone cannot convert the weights.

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
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/evaluate_online.py \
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
horizontal root position; root pose and body velocity errors use world coordinates.
`measured_steps` gives each error's denominator. Short evaluations record
`full_horizon: false`. `--mode physics-regression` enables deterministic Warp
execution for physical regression checks.

### Check world-model predictions

Use the training checkpoint with the saved RWM weights. Select a new output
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

Continue the two-clip run to a total of 220 collection iterations:

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/train.py \
  --config "$CONFIGS/model_based.yaml" --output outputs/functional \
  --iterations 220 --resume outputs/functional/latest.pt
```

`latest.pt` restores networks, normalizers, optimizers, schedule counters, random
state and adaptive start-sampling statistics. Recovery constructs a physical scene
and refills replay before continuing.

## Download and evaluate the pretrained model

Download the published seed-0 inference bundle:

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

Evaluate ten seconds of walking and save the states needed for replay:

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/evaluate_online.py "$MODEL" \
  --clips walk1_subject1 --max-steps 500 \
  --output outputs/pretrained-walk/evaluation.json \
  --trajectories outputs/pretrained-walk/trajectory.npz
```

For the complete 40-clip evaluation, omit `--clips` and `--max-steps`:

```bash
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/evaluate_online.py "$MODEL" \
  --output outputs/pretrained-full40/evaluation.json \
  --trajectories outputs/pretrained-full40/trajectory.npz
```

The bundle also contains RWM weights. To check its open-loop predictions, use
`"$MODEL"` as the checkpoint in [Check world-model predictions](#check-world-model-predictions)
and select a separate output directory.

### Train through the published world model

Use the downloaded bundle as the world-model checkpoint.

```bash
CONFIGS=embodichain/extensions/tasks/configs/tasks/locomotion/tracking/g1_motion/agents
CUDA_VISIBLE_DEVICES=0 embodichain run-example learning/motion_tracking/train.py \
  --config "$CONFIGS/model_based_fixed_wm.yaml" --wm-checkpoint "$MODEL" \
  --output outputs/fixed-world-model
```

This configuration updates the actor and critic while holding the world-model
weights and statistics fixed. The model architecture and robot must match the
selected checkpoint.

## Render the recorded policy with FastRT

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

For published weights, use the trajectory archive from
[the published-checkpoint evaluation](#download-and-evaluate-the-pretrained-model).

## Additional run records

| Output | Contents |
|---|---|
| `config.yaml` | Resolved recipe and seed |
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
| `UnitreeG1MotionRL-v1` | Robot/control mapping, physical reset and measured transitions |
| Shared tracking task | Observations, future goals, rewards and termination from tensor states |
| `KinematicWorldModel` | Kinematic features, normalized state increments and integration |
| `RobotWorldModelObjective` and `SupervisedLearner` | Eight-step measured windows and WM optimization |
| Model environment | Replay starts, history, reference progress and differentiable stepping |
| Motion-tracking policy | Goal encoder, action decoder and scalar critic |
| APG Actor-Critic | Differentiable rollout, actor objective, lambda-return targets and critic regression |
| Online schedule and `train.py` | Collection/update order, normalization cadence, records and recovery |

The full model has 9,166,918 WM parameters, 9,214,877 actor parameters and 291,585
critic parameters. The actor encodes 730 goal features into a 128-dimensional latent,
then combines it with 930 history features to produce 29 actions. Its encoder and
decoder use hidden widths 2048/1024/512/256. The critic maps 1,009 privileged features
through 256/128 hidden units to one value.

Replay stores detached physical transitions. WM fitting differentiates through
eight predicted steps. During the actor's 32-step rollout, WM and critic parameters
and normalization statistics are fixed, while derivatives through actions, states,
rewards, continuation and terminal value remain connected. Actor backward finishes
before critic normalization changes. Critic inputs and lambda-return targets are
detached for value regression. This recipe uses APG pathwise gradients; `ppo.yaml`
provides the separate PPO task recipe.

Control uses unclamped PD position targets with physical joint and effort limits.
The legs use absolute setpoints; the upper body uses reference residuals. The
policy receives robot-relative root position and orientation goals, and adaptive
sampling caps individual difficult-bin probabilities.

### Training configuration

`MotionTraining` is the G1/SuperMimic composition entry point. Its recipe
configures the following supported components:

| Selection | Supported component |
| --- | --- |
| `workflow.collection_env` / `workflow.evaluation_env` | `UnitreeG1MotionRL-v1` task configurations |
| `trainer.learning_env.name` | `MotionTrackingModelRL` |
| `policy.name` | `motion_tracking` goal-conditioned actor and scalar critic |
| `algorithm.name` | `apg_actor_critic`, with separate actor and critic optimizers |
| Model and fitting objective | `KinematicWorldModel` and `RobotWorldModelObjective` |
| Replay | `TransitionReplay` with frame, previous action, policy action and usability fields |

The entry validates the named selections before constructing the physical
environment. Policy dimensions derive from the G1 task and world-model features;
explicit dimensions must match. It constructs the WM optimizer and manages the
learning rates and recovery of all three optimizers. Alternative model families
or algorithms require a corresponding composition entry and resource adapters.
The reusable interfaces are the environment protocols and registries,
`DifferentiableTrainer.update_once()`, `SupervisedLearner`, and
`OnlineModelBasedSchedule` in `embodichain.learning.dynamics.schedule`.

The workflow injects its live WM, motion library, task and replay-start provider
into the registered model environment. The model is frozen throughout each
policy update, while gradients propagate through its predicted states to the actor.

When collection and evaluation resolve to the same environment file, evaluation
uses the resolved collection motion settings, including workflow and CLI overrides.
For a separate evaluation file, explicit motion-tracking settings take precedence;
omitted settings inherit collection defaults, except `clips`. An omitted `clips`
field or explicit `clips: null` evaluates all clips in the selected motion archive.
The resolved evaluation configuration is saved in the checkpoint.

`workflow` also owns measured batch size, replay, WM fitting, update ratio and run
budget. `trainer.num_envs` is the imagined rollout batch size. The saved
`config.yaml` contains the complete resolved recipe. The `environment-*.json`
records describe the execution environment. The loader normalizes flat recipe
fields in older checkpoints. Before restoring learning state, it compares the
selected motion clips' positions, velocities, layout, timing and joint order
against the recorded identity. Start a new run for a changed motion archive or
an older checkpoint without this identity.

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
recipe starts joint training after prefill. Its `utd: 0.4` setting schedules two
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

Replay `action` is the normalized joint setpoint after reference blending;
`policy_action` is the executed policy control including collection noise. With
resting position `q0`, action scale `s` and encoder bias `b`, the physical target is
`q0 + s * action - b`. Context records friction, encoder bias and COM offset;
frame and previous action retain reference progress and observation history.
The supplied G1 configurations use a 0.02 s control period (50 Hz), checked against
the task and motion library. Imagined clip suffixes expose `valid` and `next_valid`
separately from differentiable continuation probabilities.
