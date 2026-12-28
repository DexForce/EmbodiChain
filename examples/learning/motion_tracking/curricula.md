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
python "$ex/train.py" --env "$task/env.$robot.mujoco_warp.yaml" --agent "$method"  --corpus "$bank" --output "$out" --seed 0
python "$ex/evaluate.py" "$out/latest.pt" --output "$out/physical.json"
python "$ex/screen.py" "$out/latest.pt" --physical "$out/physical.json" --fraction 0.15 --output "$out/screen.json"
```

This runs the full recipe with 4,096 physical worlds. For a comparison at
equal interaction counts, set `workflow.checkpoint_every: 1250` in both
recipes and preserve a copy of each full checkpoint at 16,250 collections.
MimicNow then continues to 60,000. The 64 prefill steps count toward
physical transitions in both runs. For BONES-SEED timed runs add
`--max-wall-seconds 900` to the training command.

Use a fresh output directory for each run. For a smoke test use a small
archive and add `--num-envs 32 --iterations 8 --no-evaluate-final`.
The first screen in the default recipes comes much later. Use `--segment 0`
to measure full-length model drift. Otherwise, each window scores 500 steps
with up to 100 steps of preceding context. A failure during that context
also counts. Compare the **same full checkpoint** in both commands.
A policy-only export lacks the dynamics needed by the screen. Use
`--historical` with an earlier whole-clip physics report from the same run.
Keep the training manifest and archive accessible at their saved paths. Each
scorer hashes the same open file used for loading. Use an immutable copy
if training might replace `latest.pt` between commands. A nonzero initial
gap also requires identical capsule geometry. All simulated joint starts
respect the physical limits. The reference remains unchanged.
The held-out set is only for `evaluate.py --generalization "$bank"` after selection.

`--max-wall-seconds` is a soft limit. The CLI includes imports and construction,
reserves time for a last collection and policy export, and saves a complete training boundary
even if startup consumes the budget. `result.json` reports `wall_seconds_to_export`,
`budget_overrun_seconds`, `physical_steps`, the policy update count `update`
and `phase_seconds.screen`. Flag overruns and compare snapshots exported
within budget. The clock stops at the committed `last.pt` policy. The final
resume file `latest.pt` and final physical evaluation can finish later. Intermediate
evaluations and writes count against the budget. A resumed invocation has its
own clock. Give `--resume "$out/latest.pt"` with the same recipe, data and
output directory and a higher absolute collection target. Training restores the
practice posterior, random streams, bounded starting states, historical windows
and actor averaging state, then resets simulation and refills recent replay.
To resume a previous run, pass `--config "$out/configs/train.json"` to keep
the original learning settings. Omitted opt-in controls and explicit off
values have the same effect. Changing a control, the model batch schedule
or the averaging clock requires a new run.

## Timed BONES-SEED comparison

Use [the G1 configuration](mimicnow_bones_seed.yaml) for a matched workload.
The controls below assume a complete G1 training corpus with the same clip
order, boundaries and mirror pairs as the baseline. Check the content digest
and total frames too. A matching number of motions alone is insufficient.
The upstream 50 Hz store at `5b88138` has 129,514 motions and 47,333,530
frames. The independently resampled EC manifest has 1,062 extra frames.
For a direct comparison convert the same upstream states to EC's XYZW archive,
retain the upstream lengths and names, and use that frame count in a copy of
the manifest before building the corpus. Record the conversion error. Compare
in-library completion and the mean fraction survived per clip from frame zero.
Keep each implementation's rewards separate because the action priors differ.

```bash
ex=examples/learning/motion_tracking
cfg=$ex/mimicnow_bones_seed.yaml
bank=outputs/bones_seed/g1
out=outputs/bones-seed-900
python -m scripts.benchmark.learning.motion_tracking --config "$cfg" --corpus "$bank" \
  --warmup 70 --repeats 100 --fixed-fit-schedule --output "$out-profile"
python "$ex/train.py" --config "$cfg" --corpus "$bank" --seed 0 \
  --max-wall-seconds 900 --no-evaluate-final --output "$out"
python "$ex/evaluate.py" "$out/last.pt" --num-envs 4096 --output "$out/physical.json"
```

The training process starts from fresh weights with warm kernel caches.
Use separate output directories and report the cold run independently.
The profiling command records CUDA events only in the measurement window.
Read `profile.json` for synchronized wall time, stage samples in milliseconds
and actual execution paths. Each collection advances 4,096 worlds. Every
five collections fund two learning cycles. The first 250 cycles fit the model
alone while collection continues. In the 900-second recipe, the fit budget
changes from ten batches to four at cycle 1,500 or 540 elapsed seconds,
whichever comes first. Upstream uses the cycle trigger alone.
`--fixed-fit-schedule` removes the time trigger for profiling.
The profile skips 70 actor updates after model warmup and
measures the next 100, with 250 collections, 1,000 fits of 2,048 eight-step
windows and 100 actor updates of 1,024 starts over 32 steps. The policy time
includes imagination, backward, optimizer, critic and bookkeeping. Its
components overlap with that total. Use the synchronized window for throughput.

This recipe selects structured root and joint inputs, layer normalization
and SiLU. It keeps the three 2,048-wide hidden layers, the integration
coefficient and body-position loss. For a pure execution ablation, keep the
model and schedule fixed. Toggle `workflow.execution.policy_cuda_graph` for
the complete rollout, actor backward and critic minibatches. Set
`compile_mode: null` with that flag. The other independent controls are
`fit_cuda_graph`, `replay_cuda_graph` and `optimizer_cuda_graph`. Actor
starts, gradient checks and SOAP basis refresh remain outside replay.
The critic normalizer uses measured active rows before shuffling. For
row-independent heads, the last short batches use zero-weight padding for
replay. Empty batches never advance Adam.
The standard recipe uses BF16 network operations and FP32 state arithmetic.
FP8 is excluded. On devices without native FP8 GEMM, operand rounding can
measure local errors only. It cannot establish FP8 speed or training quality.

### Isolating speed and tracking quality

Keep the corpus, deployment, seed and warmup window constant. Record the
loaded DexSim build hash, Newton and MuJoCo Warp versions and GPU model.
Upstream uses its own simulator stack.

* Under `workflow.execution`, `compile_fit: true` compiles the prediction and
  loss separately. It needs `fit_cuda_graph: true`. The outer graph owns
  backward and storage. The integration horizon stays intact.
* `actor_geometry: step` scores each transition. For structured dynamics with
  `compile_mode: null`, `batched` combines geometry, reward, termination
  and critic features across the horizon. `compiled` also compiles that region.
  Actor inputs and predicted states remain recurrent. Per-step callbacks or
  early stopping require stepwise collection.
* `workflow.wm_staged_batches: 3` samples three of the scheduled batches from
  the committed replay before appending the latest collection. Compare
  `workflow.execution.overlap_collection` on and off at this same setting.
  The GPU worker reads the previous ring while physics writes a separate
  transition. The main thread waits before overwriting any row. The actor
  stays live. Use zero staged batches and disable overlap to restore the
  original sample eligibility. The worker stays off during graph warmup and
  on CPU. `collection_fit_overlap_ms` includes stream waits. Compare wall time.
* `workflow.wm_switch_seconds` and `wm_switch_cycle` can each be disabled with
  zero. Both select `wm_batches_after_switch`. The training screen checks
  every configured window and retains failure frames. Offline screening
  additionally reports body errors. Record screen counts and time separately.
* The timed recipe copies live weights for 300 seconds, then applies EMA
  with a half-life of about 150 successful updates. Use
  `workflow.method.ema.start_seconds: 0` for immediate averaging or a positive
  `half_life_seconds` to replace update-based decay with elapsed time.
  Both clocks count startup and resume from stored elapsed time,
  excluding downtime. The per-invocation export budget is separate.

Fix the selection rule before training. `last.pt` contains one exported policy.
To compare alternatives from one unchanged `latest.pt`, run

```bash
for actor in live ema; do
  python "$ex/evaluate.py" "$out/latest.pt" --actor "$actor" --num-envs 4096 \
    --output "$out/physical-$actor.json"
done
```

`screen.py` accepts the same option. Match checkpoint digest and `actor_source`
across reports. Measure `root_xy_rmse_m` after each physics step, including the
terminal sample and excluding the initial pose. Compute the root mean square of
horizontal distance per clip, then average clips equally. Report completion and
coverage. Pair the same frame prefixes if survival differs.

### Algorithm ablations

Add one override at a time and start from fresh weights. All five algorithmic
changes are off in the timed recipe. The block shows their combined use.

```yaml
workflow:
  task_options:
    task:
      velocity_feedforward: 0.25
      setpoint_history: true
      critic_root_error: true
  method:
    adjoint_clip: 3.0
algorithm:
  cfg:
    actor_spike_scale: 2.0
    actor_spike_window: 200
```

The feedforward term adds `rho * Kd / Kp * qd_ref` in joint position units
to the next reference using the selected robot's drives. Setpoint history
uses the normalized total command for history and rate cost, including in
model rollouts and restored curriculum starts. The critic can receive the
current root displacement in the robot frame. Actor observability is unchanged.
Adjoint clipping bounds the combined per-sample norm of incoming state,
history and previous-action gradients relative to the batch median.
The optimizer scales unusually large actor updates after ordinary clipping
using the median of the preceding window of unclipped norms.

## What changes during training

| Setting | `mimicnow` | `blinkmimic_v2` |
| --- | --- | --- |
| Default budget | 60,000 collections, 24,000 actor updates | 16,250 collections, 6,500 actor updates |
| Physical starts | 60% difficult review, 20% reverse practice and 20% base when candidates exist. Ordinary episodes have a 1,000-step limit | Start exams after 2,000 policy updates. At each screen, 50 or more predicted failures set the target to 50% and zero sets it to 90%. Intermediate targets round to 10 percentage points |
| Model fitting | Kinematic model, 0.625 integration coefficient, normalized body loss, 15% older windows | Structured dynamics, mirrored windows and hidden-layer Muon |
| Imagined starts | 25% memory balanced by training source when labels exist and 10% risk-weighted memory | 90% exam and 10% practice among real starts after 2,000 updates. From 3,000, reserve 25% of all starts for clean predictions |
| Actor | 1,024 starts, reflection averaging, SOAP, differentiable capsule gaps, twin critics with two epochs | 2,048 starts, base rate 0.00064 and predicted failure cost of 3 after 2,000 updates. One critic epoch from 3,000 |
| Evaluation actor | EMA with approximately 150-update half-life and current normalization | Mean of the last five EMA snapshots at 500-update intervals. Keep the last normalization statistics. Use EMA until the first snapshot |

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
another GPU. Resume restores the original update fallback even if a new
absolute collection target is used. The wall limit belongs to each invocation.
To disable screening in the MimicNow preset set `screen.every: 0` and
`starts.priority_share: 0`. The adaptive learning rate can still use real
practice. Set `world_model.semi_implicit: null` to remove the integration term.
For periodic screening independent of physical milestones set
`screen.trigger: periodic`. The physical sampler
uses the corpus cluster prior when present. Empty banks retain fresh replay
starts. One predicted start per clip is sampled uniformly among candidates
with a full rollout remaining, falling back to shorter candidates when needed.
Memory and measured exam banks also prefer starts with a full horizon.
Only occupied rows are serialized. The bank allocates its payload at
first use. Stochastic rounding preserves small-batch shares in expectation.
Only physical paths descended from frame zero can certify passage of
a segment. Screen evidence expires separately and cannot count as a pass.
Local success promotes a target to practice from the beginning. A clean
frame-zero crossing retires it. A later fall or a fresh warning reopens it.
Only verified same-source, same-group, equal-length `_M` pairs share evidence.

### Critic targets

MimicNow and BlinkMimic 2 enable `workflow.method.bound_critic`.
It caps the actor bootstrap, the successor values used in lambda returns and
the final critic targets at the maximum step reward divided by `1 - gamma`.
For the default weights this gives `0.1 / (1 - 0.99) = 10`. The critic
regression uses raw predictions so overestimates still receive a gradient.
The bound is independent of exam sampling and the actor failure cost. Set
`bound_critic: false` to ablate it. Custom tasks using this bound require
nonnegative tracking weights and nonpositive action and joint penalties.

### Full-clip exams

The second BlinkMimic preset uses the EMA actor for exams and predictions.
Select live or EMA weights independently with `task_options.curriculum.actor`,
`method.screen.actor` and `method.snapshots.source`. Each active EMA path
requires `method.ema.enabled`. The exam sampler targets 60% near the failure
boundary, 20% by observed failure rate and 20% uniform. Empty sources spill
into the next one. Measured and predicted margins lose precision with age.
A real pass clears a predicted failure for practice. For remaining failures,
sample a clip uniformly and a frame from 50 frames before failure to the
last frame with a successor. The exam share changes at row resets. Set
`curriculum.exam_risk_ramp: false` for an update-based ramp without a screen.
Also set `starts.deployment_share: 0` when disabling predicted starts.

The one-time COM draw reserves the maximum exam rows with nominal COM from
initialization. Practice in those rows also uses nominal COM. In review mode,
a restored state inherits the destination world's fixed COM when
`randomize_com_once` is enabled. Friction, encoder bias, previous action and
observation history come from the recorded state.

### Scope of the adaptations

The presets retain EC controls, replay, critic and update schedule. MimicNow
uses the shared residual action without reference velocity feed-forward.
The standard `--agent mimicnow` configuration uses five dynamics fits per
policy update throughout. Both training recipes omit dedicated local-search
worlds. The policy optimizer transports diagonal variances when
its basis rotates. BlinkMimic 2 obtains nominal starts from periodic full-clip
predictions. Its training exams disable action noise and change assignments
at reset without refilling the entire replay buffer. Both use the same
physical evaluation protocol. Measure these recipes separately from any
upstream reproduction.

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
    bound_critic: true
    screen: {first: 500, every: 500}
    actor_cost: {leg_weight: 1.0, body_weight: 0.1}
```

Keep `bound_critic` fixed across all four arms to isolate the effects of
practice and clearance. Remove `actor_cost` for practice only. Remove `curriculum` and `screen`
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
