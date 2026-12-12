# Newton Neural

The `newton_neural` Newton solver runs upstream state-increment models. The
existing `nerd` entry point continues to serve the published EmbodiChain
exports and functional rollouts.

[Experiment results and downloadable data](RESULTS.md)

## Setup

Use the EmbodiChain Python 3.12 CUDA profile and refresh the editable package's
entry points. Install the tested upstream revision in the same environment.

```bash
python -m pip install -e . --no-deps
python -m pip install --no-deps \
  'newton-neural @ git+https://github.com/newton-physics/newton-neural.git@4aaba296492df4fa3a1b642c034be7d7b5ea685b'
```

Selection belongs to the runnable Gym or physical environment config. The
example below uses a 20 ms checkpoint, one solver substep, one physics step per
control interval, and the optional upstream CUDA graph.

```yaml
physics: newton
physics_config:
  physics_dt: 0.02
  num_substeps: 1
  use_cuda_graph: false
  collision_cfg:
    reduce_contacts: false
    broad_phase: explicit
  solver_cfg:
    solver_type: newton_neural
    options:
      checkpoint: /absolute/path/to/model.pt
      precision: tf32
      compile: true
      use_cuda_graph: true
env:
  sim_steps_per_control: 1
```

`checkpoint` is required. `articulation` defaults to `*`, matching exactly one
robot per arena. The default precision is `fp32`. Compile and CUDA graph are
off by default. A checkpoint that reads detected contacts requires an external
collision pipeline. The standalone solver supports the selected robot and
static scenery. Match its control fields, physical parameters and timestep
when preparing the scene.

## Cartpole and Ant

Record, fit and audit a model from the repository root. Replace `cartpole`
with `ant` for the contact-conditioned reference profile. The recorder uses
the pinned reference assets, generalized effort bounds and Featherstone
settings. Training normalizes only the training worlds. Validation and test
worlds contain separate episodes.

```bash
out=outputs/newton_neural/cartpole
embodichain run-example learning/newton_neural record --robot cartpole --output "$out"
embodichain run-example learning/newton_neural train --output "$out"
embodichain run-example learning/newton_neural audit --output "$out"
```

For a comparison with the published EmbodiChain weights, prepare the export
using the [native NeRD quickstart](../nerd/DEPLOYMENT.md) and pass its directory
to `audit --legacy-checkpoint`. The audit reports held-out window errors and
live native rollouts under identical initial states and effort sequences. An
incompatible legacy physics signature is recorded in the audit alongside the
upstream and reference trajectories' comparison. Use
`audit --optimized` to check TF32 and upstream CUDA graph replay on CUDA.

## ANYmal-C PPO comparison

Generate the DexUni experiment configuration. The two experiments run at
50 Hz with shared observations, target positions and ground-contact rewards.
The torque penalty is disabled in both training environments. The official
DexUni configuration evaluates the resulting policies with its usual reward.
The experimental PPO configs disable episode-context snapshots in rollout info.
The benchmark records how many rollout frames and rows ended their episode.

```bash
out=outputs/newton_neural/anymal_c
embodichain run-example learning/newton_neural ppo-config --output "$out/configs"
python -m scripts.benchmark.rl.locomotion_ppo --backend newton \
  --config "$out/configs/ppo.dexuni.yaml" --seed 42 --warmup 3 --updates 497 \
  --output "$out/dexuni-4096-seed42"
embodichain run-example learning/newton_neural record --robot anymal_c --output "$out/dynamics" \
  --teacher-config "$out/configs/ppo.dexuni.yaml" \
  --teacher-policy "$out/dexuni-4096-seed42/model.pt"
embodichain run-example learning/newton_neural coverage --output "$out/dynamics"
embodichain run-example learning/newton_neural train --output "$out/dynamics"
embodichain run-example learning/newton_neural audit --output "$out/dynamics" --optimized
embodichain run-example learning/newton_neural ppo-config --output "$out/configs" \
  --checkpoint "$out/dynamics/model.pt" --optimized
embodichain run-example learning/newton_neural qualify-anymal \
  --reference-config "$out/configs/ppo.dexuni.yaml" \
  --neural-config "$out/configs/ppo.newton_neural.yaml" \
  --teacher-policy "$out/dexuni-4096-seed42/model.pt" \
  --output "$out/qualification.json"
```

The coverage report describes measured velocity and the foot links in the
model's contact input. Its action limits default to the 1st and 99th percentiles
of executed targets from the training worlds. Generate another config pair with
`--action-bounds "$out/dynamics/coverage.json"` on both `ppo-config` calls to
measure the effect of restricting the same model's actions. The qualifier
checks identical initial states and applied joint targets, includes live
contacts in both solver rollouts and evaluates the frozen teacher on both.
Both the replay and the frozen-policy evaluation use a 10% tracking-error
margin and a five-percentage-point failure-rate margin. The report also shows
state and foot-contact differences at 1, 16, 32, and 64 frames.
Use the same limits during official evaluation and training for a bounded pair.

To increase startup coverage, set `record --restart-perturbed-every N` to
restart only the perturbed rows every N frames. The remaining rows continue
their regular episodes. Use `record --restart-every N` to collect more restarts
from both the clean teacher and the perturbed rows.
`train --episode-start-fraction 0.25` samples roughly one quarter of training
windows from episode starts. `coverage --lower-quantile 0.001` calibrates a
wider action range if the teacher needs more of its tails.

For accumulated base-velocity drift, fine-tune a fitted ANYmal-C checkpoint
against the same recording. Each rollout feeds predicted states back into the
model and recomputes contacts from those states. It uses recorded joint targets
and scores body-frame planar velocity and yaw rate alongside the normal state
loss. Episode starts use empty history. Ongoing windows warm the model's
history on recorded frames. `finetune.json` records the before/after errors
and selected update using live-contact rollouts in held-out worlds, with a
validation horizon of twice the training horizon and a minimum of 32 steps.
Set `--validation-steps` to use a fixed horizon that fits the recorded episodes.
Use `--episode-start-fraction` to adjust startup sampling and `--yaw-loss-weight`
to scale the body-frame yaw-rate loss.
`--yaw-response-weight` adds supervision from two DexUni steps initialized
with opposite 0.08 rad/s yaw-rate disturbances. They use the same pose and
joint targets. The resulting change in next-frame yaw rate supervises the
model's response to a disturbance. `--yaw-label-weight` also fits the mean
next-frame yaw rate from those two DexUni steps. Use `--state-label-weight`
to also fit the full state transitions at the visited states. Validation uses
at least 64 rollout steps when any of these DexUni losses is enabled.

```bash
embodichain run-example learning/newton_neural finetune-anymal \
  --recording "$out/dynamics" --checkpoint "$out/dynamics/model.pt" \
  --output "$out/dynamics-finetuned"
```

Generate a config with `dynamics-finetuned/model.pt` and use `qualify-anymal`
to check the same replay and policy-evaluation margins.

### Qualify on actions from trained PPO policies

Freeze a 64-step action tape from a PPO policy in its old neural scene. Keep
that policy out of dynamics recording. For the other training seeds,
`record-ppo-dynamics` labels the complete joint targets in DexUni and records
short branches from model-visited states and from before reference failures.
It retains the terminal state and a short continuation after a fall.

```bash
transfer="$out/ppo-transfer"
embodichain run-example learning/newton_neural capture-ppo-replay \
  --neural-config "$out/neural-4096-seed44/ppo.yaml" \
  --policy "$out/neural-4096-seed44/model.pt" --seed 144 \
  --output "$transfer/held-out.pt"
embodichain run-example learning/newton_neural record-ppo-dynamics \
  --reference-config "$out/configs/ppo.dexuni.yaml" \
  --source-config "$out/neural-4096-seed42/ppo.yaml" \
  --policy "$out/neural-4096-seed"{42,43}/model.pt \
  --checkpoint "$out/dynamics-finetuned/model.pt" --output "$transfer/recording"
embodichain run-example learning/newton_neural finetune-anymal \
  --recording "$out/dynamics" --ppo-recording "$transfer/recording" \
  --checkpoint "$out/dynamics-finetuned/model.pt" \
  --output "$transfer/fitted"
```

Mixed fine-tuning interleaves demonstration and PPO windows and reports
validation errors for each. It saves `model.pt` using both validation sets and
`ppo-model.pt` using PPO validation alone. `--one-step-updates` fits the
additional transitions before autoregressive fine-tuning. For FlashNeRD,
`--expand-state-normalization` can widen the base-velocity and gravity feature
ranges using PPO training worlds. `--preserve-checkpoint` adds supervision from
the frozen model on the demonstration windows. `--ppo-base-pose-weight`
emphasizes base height and tilt during PPO rollouts near ground contact.
`--joint-updates` combines both batches in each optimizer update, with
`--ppo-update-fraction` setting the PPO loss weight for that mode.

Generate a fresh PPO config pair for the new checkpoint. Pass
`--ppo-replay "$transfer/held-out.pt"` to `qualify-anymal` along with the two
configs and the mature teacher. The existing teacher replay and cross-evaluation
must pass. Each PPO tape also checks the original initial state and applied
targets, keeps the 10% tracking margin, and requires the two failure rates to
agree within five percentage points in either direction. Use the same action
bounds when capturing and qualifying a tape.

Use a qualified pair for the full experiment. For a bounded comparison, train
the DexUni reference with the chosen bounds as well.

```bash
python -m scripts.benchmark.rl.locomotion_ppo --backend newton_neural \
  --config "$out/configs/ppo.newton_neural.yaml" --seed 42 --warmup 3 --updates 497 \
  --output "$out/neural-4096-seed42"
```

Repeat the paired training runs with seeds `43` and `44`. Use `--envs 64`
and `--envs 1024` with shorter budgets for scaling data. Add `--profile` to a
separate diagnostic run to write synchronized `ground_contact_query` and
physics timings. The throughput runs include the query's cost.

Evaluate each of the six run directories with `eval-ppo --output RUN`. The
default evaluates 256 balanced episodes at a shared seed. It averages speed
tracking over the complete episode and reports the fraction of episodes ending
in task failure. Use `eval-policy` with the original Gym config for standard
headless or viewer inspection.

```bash
embodichain run-example learning/newton_neural compare --output "$out/comparison.json" \
  --dexuni "$out/dexuni-4096-seed"{42,43,44} \
  --neural "$out/neural-4096-seed"{42,43,44}
```

The comparison checks the matched benchmark and evaluation protocol. Promotion
requires at least 1.2× median end-to-end PPO throughput, at most 10% more linear
and yaw tracking error, and at most five percentage points more failures in
official DexUni. Use the paired DexUni YAML to run the experiment with reference
physics.
