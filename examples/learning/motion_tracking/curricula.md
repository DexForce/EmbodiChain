# Training on a motion library

[Install the runtime](README.md#install-the-runtime) and
[build a corpus](../../data_pipeline/motion/README.md#build-and-use-a-preset)
for the selected robot. Run these commands from the checkout root.
Set `bank` to the directory containing the manifest and training split.
The example uses the [BONES-SEED selection](../../data_pipeline/motion/README.md#bones-seed-sources)
with 129,514 clips including mirrors. Use `mixed` for paired held-out evaluation.

```bash
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
robot=g1
bank="$PWD/outputs/tracking-data/bones_seed/$robot"
env="$task/env.$robot.mujoco_warp.yaml"
```

Use a fresh output directory per run. Both large-library recipes use 4,096
physical worlds, self-collision and a 1 cm leg clearance target at reset.
The reference stays unchanged. To check setup on a small corpus, add
`--num-envs 32 --iterations 8`. This checks only the initial stage.

## Run BlinkMimic 2

```bash
out=outputs/$robot-blinkmimic
python "$ex/train.py" --env "$env" --agent blinkmimic --corpus "$bank" \
  --seed 0 --no-evaluate-final --output "$out"
```

### Full-clip exams

| Completed policy updates | Collection and learning |
| --- | --- |
| 0–1,999 | The live actor practices up to 500 steps per episode. When available, recent failures receive 30% of starts. |
| 2,000–2,999 | Refill replay once, start physical exams and predict difficult clips. Add an imagined failure cost of three times the predicted failure probability. |
| 3,000–6,500 | Continue exams, reduce the critic to one epoch and draw up to 25% of imagined starts from a noise-free model rollout. |

Physical exams start at frame zero with the exponential moving average
(EMA) actor and retain training randomization. The first model screen
predicts up to 300 steps on each training clip. Every 500 policy updates it
revisits clips with risk at least 0.3 and rotates through one eighth of the
rest. Depending on predicted failures, exams occupy 50–90% of worlds.
Practice targets failures using measured evidence first. Measured actor
starts target a 90:10 exam-to-practice ratio. Each transition keeps the role
it had before reset. Only starts with complete usable history qualify. If
one role has no candidates, the other supplies the entire batch. Set
`workflow.method.starts.exam_share: 0` to sample without a role preference
while keeping physical exams enabled.

A practice return is normalized by the discounted reward available at
reset. A scheduled cutoff shortens that interval. An early fall still
loses the remaining reward. Full exams feed their own evidence table.

The noise-free stream uses 8,192 persistent model worlds. Its states feed
only policy learning. The stance bonus also applies only in imagination.
The exported policy averages up to five EMA snapshots spaced 500 policy
updates apart and uses the latest normalization.

## Run XMimic v6

```bash
out=outputs/$robot-xmimic-v6
python "$ex/train.py" --env "$env" --agent xmimic_v6 --corpus "$bank" \
  --seed 0 --no-evaluate-final --output "$out"
```

The large-library recipe reserves 30% of starts for risk events and 15%
for rare postures. Missing categories fall back to the corpus sampler.
At update 650 the imagined rollout changes from 2,048 starts × 32 steps
to 1,024 × 64. The training override `--num-envs` caps both batches.
Any deployment stream checks the remaining frames against the horizon
in force for that update. From update 850 the EMA actor rechecks risky clips as
worlds reset. Measured failures and near misses receive a share of the
risk budget. These rolling checks can be incomplete at the final update.
Use full physical evaluation for the final score.

The [short LAFAN1 recipe](README.md#xmimic-v6) switches at 200 updates
and disables event sampling, delayed review, self-collision and initial
leg separation. Use that schedule for the 40-clip regression.

## Physical evaluation

Run after either training command. The evaluator loads the saved deployment
and scores the selected actor in FP32 from frame zero without training noise.

```bash
python "$ex/evaluate.py" "$out/last.pt" --output "$out/physical.json"
```

Compare `metrics.complete`, `coverage`, `reward`, `root_xy_rmse_m` and
per-clip `tracking_rmse.body_pos` together. The unplayed suffix earns zero
return. Report `metrics.invalid` separately. The foot slip proxy averages
horizontal foot-link speed at heights up to 60 mm. The self-contact proxy
counts usable frames with overlapping profile capsules. Both use geometry
and return null when observations are unavailable.

For a run trained with a paired corpus, reserve its held-out clips for the
final check. The report includes results by source.

```bash
python "$ex/evaluate.py" "$out/last.pt" --generalization "$bank" \
  --output "$out/heldout.json"
```

### Check the model screen

Use the same full checkpoint for both reports. A policy export lacks the
dynamics. If training is still running, first copy `latest.pt` to a stable
path. Keep the manifest and archive available at their saved locations.

```bash
ckpt="$out/latest.pt"
python "$ex/evaluate.py" "$ckpt" --output "$out/validation.json"
python "$ex/screen.py" "$ckpt" --physical "$out/validation.json" \
  --fraction 0.15 --output "$out/screen.json"
```

Offline screening scores windows of 500 steps with up to 100 preceding
context steps. Use `--segment 0` for uninterrupted predictions. Match
`--actor live|ema` and `--start-gap` in both commands if overriding defaults.
The report compares predicted and uniform rankings at the same budget
for clips and recording groups. Pass `--historical` an earlier validation
report from the same run to add failure history. Localization uses the
first predicted threshold crossing, falling back to peak risk. The
comparison excludes invalid physics outcomes from precision and recall.

## Compare runs

Keep the seed, corpus digest, robot, physics, start gap and scoring protocol
fixed. Record `update`, `wm_updates`, `physical_steps` and `invalid_transitions`
from `result.json`. Include prefill and exam refill in interaction counts.
For an equal-time snapshot, profile a fresh run from the saved recipe.
This XMimic v6 example uses a 90-second comparison point and continues
to 1,150 policy updates. Choose a time and update count for your baseline.

```bash
python -m scripts.benchmark.learning.motion_tracking --config "$out/configs/train.json" \
  --corpus "$bank" --warmup 70 --repeats 100 --updates 1150 \
  --snapshot-seconds 90 --output "$out-profile"
```

The profiler starts its clock at prefill. It saves `timed.pt` at the first
update at or past the requested time, then `last.pt` at the final update.
Check `timed_policy` in `profile.json` for the actual elapsed time and update
count. A null value means the run finished before the requested time.
Evaluate both exports on the same physical protocol.

To [ablate one component](README.md#ablate-one-learning-component), save this
recipe at the checkout root as `recipe.yaml`. Run the control without the
`method` block. Keep `paired_ablation` enabled for both and train past 3,000
updates to exercise the deployment stream.

```yaml
trainer:
  gym_config: extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.g1.mujoco_warp.yaml
workflow:
  preset: blinkmimic
  paired_ablation: true
  method:
    starts: {deployment_share: 0.0}
```

```bash
python "$ex/train.py" --config recipe.yaml --corpus "$bank" --seed 0 \
  --no-evaluate-final --output outputs/g1-no-stream
```

For a BlinkMimic 2 reset ablation, replace the `method` block with **one**
of these overrides. Keep the same corpus and all other settings.

| Trial | Change under `workflow.task_options` | Still active |
| --- | --- | --- |
| No return weighting | `adaptive_sampling: false` | Failure positions and the uniform or cluster-balanced base |
| No failure quota | `sampler: {failure_fraction: 0.0}` | Current and historical return weighting |
| No actuator clipping | `physical_setpoint_clip: 0.0` | Setpoint history and exam roles |

The actuator limit belongs to the physical deployment and also applies
during evaluation. Use the same limit in any direct comparison.
The two reset switches apply to ordinary random starts and exam practice.
XMimic v6 review uses its own risk, rare-pose and recheck shares.

For XMimic v6, set `workflow.preset: xmimic_v6` and remove the `method`
block. To disable rechecks only, set `review_start` and `review_share` to
zero under `workflow.task_options.curriculum`. Compare the effective
settings in `configs/train.json`.

## Resume a curriculum

Use a full checkpoint and its original bound recipe. For a run stopped at
100 online collections, continue to an absolute target of 200.

```bash
python "$ex/train.py" --config "$out/configs/train.json" --resume "$out/latest.pt" \
  --iterations 200 --output "$out"
```

Schema 9 persists curriculum evidence, deployment stream state and actor
history when enabled. The initial seed determines the screen rotation.
A resumed run keeps its saved rotation, including checkpoints written with
an earlier seed convention. The simulator resets and refills measured replay
without earning update credit. See [resume requirements](README.md#resume-training).

### Increase the constraint buffer

If MuJoCo Warp reports `nefc overflow`, increase
`physics_config.solver_cfg.njmax` in a copy of the environment component
and bind a fresh deployment to it. For example, try 640 rows in place of
500 for RP1. Check both training and evaluation invalid counts. Changing
the physical configuration requires a fresh run.
