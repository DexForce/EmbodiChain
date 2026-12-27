# Measuring a motion curriculum

Use the same training split, physical deployment, control rate, seed and
evaluation policy for each ablation. Keep the existing three presets as
controls. [Build a corpus](../../data_pipeline/motion/README.md) before timing.
The learning process may read only the training split. Reserve the 536 Mixed
holdouts for a final generalization check after selecting the recipe.

## Run a curriculum

These are EmbodiChain adaptations of [MimicNow](https://github.com/wangyenjen/MimicNow/tree/5b88138e0ceebb16f29b692da0d216090c216c86)
and [BlinkMimic 2](https://github.com/jyl681/blinkmimic2/tree/c6a3f27a78e8e068a597aa44548e9a5c5d44a16d).
They share the same environment, controls, observation layout and measured-data
learner with the existing workflows. They add no runtime dependencies.
Choose `g1`, `h1` or `rp1` and supply a prepared corpus for that robot.

```bash
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
robot=g1
bank=outputs/mixed/$robot
method=mimicnow
out=outputs/$robot-$method
python "$ex/train.py" --env "$task/env.$robot.mujoco_warp.yaml" --agent "$method"   --corpus "$bank" --output "$out" --seed 0 --max-wall-seconds 900
python "$ex/evaluate.py" "$out/latest.pt" --output "$out/physical.json"
python "$ex/screen.py" "$out/latest.pt" --physical "$out/physical.json"   --fraction 0.15 --output "$out/screen.json"
```

Use a fresh output directory for each run. For a smoke test use a small
archive and add `--num-envs 32 --iterations 8 --no-evaluate-final`.
The first screen in the default recipes comes much later. Use `--segment 0`
to measure full-length model drift. Otherwise, each window scores 500 steps
with up to 100 steps of preceding context. A failure during that context
also counts. Compare the **same full checkpoint** in both commands.
A policy-only export lacks the dynamics needed by the screen. Use
`--historical` with an earlier whole-clip physics report from the same run.
Keep the training manifest and archive accessible at their saved paths.
The held-out set is only for `evaluate.py --generalization "$bank"` after selection.

`--max-wall-seconds` is a soft limit. The CLI includes imports and construction,
checks the clock after each collection and saves a complete training boundary
even if startup consumes the budget. `result.json` reports `wall_seconds_to_export`,
`budget_overrun_seconds`, `physical_steps`, the policy update count `update`
and `phase_seconds.screen`. Flag overruns and compare snapshots exported
within budget. Final physical evaluation runs after export. Intermediate
evaluations and writes count against the budget. A resumed invocation has its
own clock. Give `--resume "$out/latest.pt"` with the same recipe, data and
output directory and a higher absolute collection target. Training restores the
practice posterior, random streams, bounded starting states, historical windows
and actor averaging state, then resets simulation and refills recent replay.
Full training checkpoints are tied to the recipe and implementation revision.

## What changes during training

| Setting | `mimicnow` | `blinkmimic_v2` |
| --- | --- | --- |
| Default budget | 60,000 collections, 24,000 actor updates | 16,250 collections, 6,500 actor updates |
| Physical starts | 60% difficult review, 20% reverse practice, 20% base when candidates exist | Start exams after 2,000 policy updates. The target share grows from 50% to 90% by 4,500 as rows reset |
| Model fitting | Kinematic model, 0.625 integration coefficient, normalized body loss, 15% older windows | Structured dynamics, mirrored windows and hidden-layer Muon |
| Imagined starts | 25% per-motion memory and 10% risk-weighted memory | 90% exam and 10% practice among real starts after 2,000 updates. From 3,000, reserve 25% of all starts for clean predictions |
| Actor | Reflection averaging, SOAP, differentiable capsule gaps, twin critics | Predicted failure cost of 3 after 2,000 updates. One critic epoch from 3,000 |
| Evaluation actor | EMA with approximately 150-update half-life | Mean of the most recent five snapshots at 100-update intervals, live actor until the first snapshot |

Both recipes enable physical self-collision, a 1 cm initial leg clearance
target and compact training references. Joint limits can prevent the full
correction. Reference root positions remain FP32. The other reference columns
use FP16 storage, with FP32 reads and unchanged source archives. Evaluation
loads FP32 references. The actor has no measured horizontal root position
input. Costs apply to the actor alone. The critic and physical report use
the underlying tracking reward. Body and leg clearances use profile-specific
capsules. Calibrate them against physical geometry before using a new robot.
The upstream G1 distance network, hardware-specific kernels and reference
repository training stack are outside this adaptation.

MimicNow counts motions with real falls or near misses. At 95% and 82% of
the peak count, the state clock starts screening and tapers the learning-rate
boost, respectively. It samples this count every 50 policy updates and uses
an 80% fallback on the configured training budget or the invocation wall limit.
An early collection checkpoint leaves the configured schedule intact. Screens repeat every 500 policy updates.
EmbodiChain measures phases in actor updates so a paused run can resume on
another GPU. Clip weights for memory use predicted risk. The physical sampler
uses the corpus cluster prior when present. Empty banks retain fresh replay
starts. One predicted start per clip is sampled uniformly among candidates
with a full rollout remaining, falling back to shorter candidates when needed.
Only physical paths descended from frame zero can certify passage of
a segment. Screen evidence expires separately and cannot count as a pass.
Only verified same-source, same-group, equal-length `_M` pairs share evidence.

## Isolate a change

Start with `blinkmimic` and keep the same physical options in every arm.
Place this recipe in the checkout root, then pass `--config recipe.yaml`
instead of `--env` and `--agent`. Keep the archive and physics fixed when
ablating learning components.

```yaml
trainer:
  gym_config: extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking/env.g1.mujoco_warp.yaml
workflow:
  preset: blinkmimic
  paired_ablation: true
  task_options:
    enable_self_collision: true
    start_gap: 0.01
    curriculum: {kind: review}
  method:
    screen: {first: 500, every: 500}
    actor_cost: {leg_weight: 1.0, body_weight: 0.1}
```

Remove `actor_cost` for practice only. Remove `curriculum` and `screen`
for clearance only. Remove all three for the matched baseline.
Separately set `method.archive.share` for the world model, or
`method.starts.memory_share` for the actor. To measure raw starts,
pass `--start-gap 0` to both scoring commands. The underlying simulator
deployment stays fixed. Keep `blinkmimic` separate from `blinkmimic_v2`
in results. Neither new preset has an established paper-level coverage score.

## Comparisons

| Experiment | Population | What to record |
| --- | --- | --- |
| Regression | 40 LAFAN1 clips | Time and physical collections to the first measured 0.82 normalized return, and quality at 60,000 collections |
| Screening | 10,745 Mixed training clips | Physical failure recall at a fixed candidate budget, false alarms, localization error and screening cost |
| Transfer | 536 unseen Mixed clips | Macro return, coverage, failures by source and worst-percentile return |
| Coverage | 129,514 BONES-SEED clips including mirrors | Full-clip failures after 900 seconds and at equal measured transition counts |

The BONES-SEED selection follows [MimicNow](https://github.com/wangyenjen/MimicNow).
[BlinkMimic 2](https://github.com/jyl681/blinkmimic2) reports on a different
129,491-clip selection. Compare policies on one fixed manifest and record
results on the original selections separately.

Measure wall time from process launch through policy export. Report one-off
cache warmup, preparation and final physical evaluation separately. Count
prefill and refill in physical transition totals. Also report model updates
and actor updates. A vectorized collection and an actor update are different
units. Record cold start, throughput, peak GPU memory and screening time.

## Screening before feedback

Score an early, intermediate and late checkpoint on the training split
without updating the learner. Rank each clip by the largest normalized
termination margin and its peak body error. Compare the chosen clips with
physical failures of the same policy. For each hit, compare the first physical
failure with both the peak-risk frame (`peak_mae_frames`) and the practice
frame (`localization_mae_frames`). Practice targets the earliest predicted
threshold crossing across all windows, including run-up, or falls back to
the highest-risk frame when no prediction crosses the threshold.
Include uniform and historical-failure rankings at the same budget.
If there are no failures, recall is undefined. If the candidate budget
is smaller than the number of failures, report the attainable recall ceiling.

For late checkpoints the initial engineering targets are 90% recall within
15% of the clips and a screening pass below 20% of the corresponding
full-library physics time. Check these on each deployment before relying
on screening to allocate practice.

## Physical evaluation

Run from frame zero with deterministic FP32 inference and no randomization.
Failures are height error above 0.25 m or an absolute difference above 0.8 in
the vertical rotation element Rzz. Report unusable simulator transitions
separately. A time limit is not a completed clip. Give the unplayed suffix
zero return. Report root and aligned body error, drift, foot slip and
self-contact alongside completion. The worst 1% metric averages the lowest
`ceil(clip_count/100)` normalized returns. The simulator provides no pre-reset
contact forces to the scorer. `foot_slip_proxy_mps` averages horizontal
foot-link speed at or below 60 mm. `self_contact_proxy_rate` counts usable
successors with an overlap of configured capsules. Both are geometric
estimates, with null values when no measurement is available.

Keep the historical regression deployments intact. For a self-contact
comparison, use the same collision geometry, enabled pairs and initial
pose rule for all methods. Report raw initial states separately from
feasible starts. A correction changes only the starting robot pose and
must preserve the reference archive.

Compare baseline, curriculum alone, clearance alone and both together.
Start with a single seed to check wiring, then run at least three seeds
for comparisons. Report individual failures and repeat physical scores
before interpreting a difference of a few clips. Training-set coverage
does not establish unseen-motion generalization.
