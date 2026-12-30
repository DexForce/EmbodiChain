# Measuring a motion curriculum

Use the same training split, physical deployment, control rate, seed and
evaluation policy for each ablation. Keep the same controls throughout
the comparison. [Build a corpus](../../data_pipeline/motion/README.md) before timing.
The learning process may read only the training split. Reserve the 536 Mixed
holdouts for a final generalization check after selecting the recipe.

## Run MimicNow or BlinkMimic 2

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

## Run XMimic v6

Use `xmimic_v6` for large training sets such as BONES-SEED. Choose the matching
robot profile and corpus. Compare `last.pt` on the same physical protocol
and clip order for every preset.

```bash
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
robot=g1
bank=outputs/bones_seed/$robot
out=outputs/$robot-xmimic-v6
python "$ex/train.py" --env "$task/env.$robot.mujoco_warp.yaml" --agent xmimic_v6 \
  --corpus "$bank" --seed 0 --output "$out"
python "$ex/evaluate.py" "$out/last.pt" --num-envs 4096 --output "$out/physical.json"
```

The large-set recipe uses 32 prefill steps and 3,796 online collections.
The imagination horizon increases from 32 to 64 at 650 actor updates.
For a short G1 run use the [LAFAN1 recipe](xmimic_v6_lafan1.yaml) with
`--config "$ex/xmimic_v6_lafan1.yaml"` in place of `--env` and `--agent`.
Point `--corpus` at the LAFAN1 corpus. That schedule disables the event index
and delayed review, uses a 125-step episode limit and switches horizon at
200 updates. Use a different output directory.

### Increase the constraint buffer

A physical interval with a solver overflow is excluded from replay. For example,
an RP1 LAFAN1 run can exceed the 500 constraint rows per environment during
training. To try 640 rows on a new run, expand the selected
deployment into its own file. This keeps the solver, contact model, timestep
and robot settings intact. A resume must use the same physical configuration
as its original run.

```bash
python - <<'PYTHON'
from pathlib import Path
import yaml
from embodichain.lab.gym.utils.composition import resolve_gym_components

ex = Path("examples/learning/motion_tracking")
root = Path("extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking")
source = root / "env.rp1.mujoco_warp.yaml"
gym = resolve_gym_components(yaml.safe_load(source.read_text()), base_dir=root.resolve()).config
gym["physics_config"]["solver_cfg"]["njmax"] = 640
dst = Path("outputs/rp1-640")
dst.mkdir(parents=True, exist_ok=False)
(dst / "env.yaml").write_text(yaml.safe_dump(gym))
recipe = yaml.safe_load((ex / "xmimic_v6_lafan1.yaml").read_text())
recipe["trainer"]["gym_config"] = "env.yaml"
(dst / "train.yaml").write_text(yaml.safe_dump(recipe))
PYTHON
python examples/learning/motion_tracking/train.py --config outputs/rp1-640/train.yaml \
  --output outputs/rp1-640/run
```

Check the new run's `invalid_transitions` count and the evaluator's
`metrics.invalid` separately. The number of rows required depends on the contacts.

### Isolate a learning component

Copy the short recipe or create a recipe binding a deployment to the large
agent. Change one row at a time. Each key is relative to `workflow.method`
unless the table gives a full path. Check the expanded file in
`configs/train.json` and compare the same seed, update count, library and
physical scoring settings. A change in the learning recipe needs a fresh run.

| Experiment | Override |
| --- | --- |
| Drop the near-frame shortcut | `policy.cfg.near_frames: 0` |
| Drop the local body input | `workflow.task_options.task.actor_body_errors: false` |
| Scalar critic | `policy.cfg.critic_bins: 0` |
| Untie a single network | Set one of `symmetry.tie_actor`, `tie_critic` or `tie_world_model` to false. |
| Heading-frame dynamics | `world_model.body_frame: false` |
| Remove local FK and PD features from the model | `world_model.contact_features: false` |
| Unweighted squared model error | `world_model.huber_delta: 0`, `world_model.loss_decay: 1` |
| Disable activation preconditioning | `muon.precondition: 0` |
| Use the baseline Muon rule | `muon.normuon: false`, `muon.precondition: 0` |
| Fixed imagination | Set `workflow.horizon_switch`, `workflow.late_batch` and `workflow.late_horizon` to zero. |
| No event sampling or delayed review | Under `workflow.task_options.curriculum`, set `risk_share`, `rare_share`, `review_start` and `review_share` to zero. |

For a separate test of late rewards set `algorithm.cfg.reward_gamma: 1.02`.
It changes the actor's immediate-reward weights, leaving the terminal bootstrap,
entropy and critic discount at `gamma`. To also sum the return without
dividing by the horizon set `algorithm.cfg.normalize_return: false`. Compare
these changes separately. Tracking uses complete rollouts. Checkpointed
reverse segments cannot infer an independent reward discount from their prefix.

Two optional gradient limits apply at separate points in each imagined
transition. The recurrent limit rescales the state, history and previous
action together. The action limit sees the combined gradient from the model,
history and costs. Both XMimic v6 recipes use the upstream RMS settings.

```yaml
workflow:
  method:
    adjoint_clip: 2.0
    adjoint_clip_mode: rms
    action_adjoint_rms_clip: 3.0
```

Each factor multiplies the batch RMS of per-row gradient norms. This keeps
active rows trainable when over half of a batch has reached the end of its
motion. To reproduce the initial integration, set `adjoint_clip_mode: median`,
`adjoint_clip: 3.0` and `action_adjoint_rms_clip: 0.0`. Set either
factor to zero to disable that limit. The relative action limit and
`workflow.action_adjoint_max_norm` are mutually exclusive. A separate ablation
with `workflow.task_options.task.critic_tracking_errors: true` supplies relative
orientation, joint and tracked-link errors to the critic alone.

The 32-bin critic integrates a truncated Gaussian in each value bin and
optimizes cross entropy. Policy updates use the expectation of the resulting
distribution. The discount and the task reward bound set its support.
The NorMuon option uses three Polar Express iterations and equalizes output
row RMS. Input moments come from differentiable live-actor passes only.
Checkpointed moments and the accepted-update counter drive preconditioning and
EMA after resume. `latest.pt` resumes training, while `last.pt` is for
evaluation. A v2 actor has a different input and decoder shape. Load its
original recipe for regression or resume.

Use `workflow.execution.actor_geometry: step` for a reference computation.
With `batched`, the actor and world model share a batched local FK call while
retaining separate measured and clean states. The reference geometry is
computed once per window. CUDA graphs are rebuilt at a horizon change. Check
`result.json` for actual capture status and `metrics.jsonl` for cumulative
phase times. For steady-state timing subtract two records after warmup on
the same side of a shape change and divide by the difference in `update`.
Report time to policy export separately and record the cache state.

For comparisons across policies, check full clip completion first. An early
fall shortens the interval used for position RMSE. Also report errors on
clips all policies completed. A policy that stores residual actions and one
that stores normalized joint targets incur different action-rate costs. Use
the same target deltas for reward comparisons or compare physical errors and
completion directly.

### Physical starts and rechecks

The controls below live in `workflow.task_options.curriculum` with
`kind: review`, `reverse_share: 0` and `carry_slots: 0`.

| Option | Large-set default | Behavior |
| --- | --- | --- |
| `train_steps` | 150 | Limit ordinary practice to three seconds at 50 Hz. |
| `risk_share` | 0.30 | Draw a risk category and an interval, then start 1.5 to 2.9 seconds before the selected frame, clipped to the motion start. |
| `rare_share` | 0.15 | Pick a rare posture group and a clip, then sample a lead of up to 2.9 seconds. |
| `velocity_share` | 0.25 | Perturb initial root linear, angular and joint velocities together, with uniform component bounds of 0.96 m/s, 1.92 rad/s and 2.4 rad/s. |
| `review_start` | 850 | Begin rolling rechecks and targeted review after this many completed actor updates. |
| `review_share` | 0.10 | Use part of the risk quota to revisit measured failures and near misses once evidence is available. |
| `actor` | `ema` | Use the current averaged policy for recheck rows. Use `live` to share the collector policy. EMA requires `method.ema.enabled` and excludes `lagged_actor`. |

The index processes training clips in blocks at approximately 10 Hz, using
the robot profile's leg and body capsules. It detects flight, abrupt changes
in root height, sustained single-foot support, body contact, low root height,
rapid turning and deep penetration in the first frame. Pose groups combine
32 gravity directions in the root frame with four height bins. Each clip
contributes its longest visit per group. A rare group occurs in at least
eight clips and at most 4% of the split. Missing categories return their
quota to the base sampler, which respects the corpus prior.

After `review_start`, ordinary risk draws assign each risky clip once from
frame zero. A recheck ends on failure, at clip end or about a second after
the last risky moment. Rows keep their training physics randomization
and omit extra reset, observation and action noise. The review pool ranks
actual failures ahead of near misses above 80% of the termination margin.
The `risk_starts` counter includes `recheck_starts`. These count assigned
starts, so they cannot measure completion. Resume restores the assignment
cursor and evidence, then starts fresh physical episodes.

For a short test of the transition, set `review_start: 2` in a copy of the
large-set recipe. To isolate geometric starts set both `review_share` and
`review_start` to zero. Set `risk_share`, `rare_share` and `velocity_share`
independently to zero to remove each component. Hold the horizon, update
budget and data order fixed across comparisons.

### Differences from upstream

The [upstream XMimic implementation](https://github.com/nico-bohlinger/xmimic/tree/63858b80f0a8e9a988a6a5afd7a9fd75ddf196bb)
runs a separate physical pass with a frozen averaged policy and resumes
from those averaged weights. EmbodiChain interleaves rechecks with training
as rows reset, keeps updating the moving average and continues the live
optimizer trajectory. Long clips can still be in progress at the budget
boundary. Risk detection uses profile capsules and the measured review
pool uses the shared failure margin. The implementation omits the upstream
fast-arm and body-error quotas and their dedicated offset rollouts.
Always report full-clip physical evaluation separately from training evidence.

## Resume a curriculum

After a short first run with a larger configured budget, use the bound
recipe and full training checkpoint. For example, continue a run stopped
at 100 physical collections to a total of 200.

```bash
run=outputs/g1-mimicnow
python examples/learning/motion_tracking/train.py --config "$run/configs/train.json" \
  --resume "$run/latest.pt" --iterations 200 --output "$run"
```

The schedule restores update credit, model-only cycles and any switch that
has already happened. The timed switch and EMA use cumulative elapsed training
time, including setup and excluding time between invocations. An optional
`--max-wall-seconds` applies only to the current invocation. Confirm the
restored counters in `result.json`. The simulator starts fresh and refills the
short-term ring without consuming update credit.

Schema 9 saves the enabled course, occupied start rows, window archive,
practice milestones and selected actor history. A lagged run drains measured
rows before a full checkpoint. If a boundary interrupts a frozen group,
the checkpoint retains its actor, normalization and remaining row count.
The live actor refills replay first. Only subsequent online collections spend
the frozen remainder. Earlier schema 9 checkpoints without this state restart
collection with live weights. Neither file format serializes CUDA graphs.

Use the training split for practice and model screening. Compare policies on
the same validation protocol. Reserve the paired `--generalization` split
for final evaluation. It cannot supply training starts, screening labels or
checkpoint rankings.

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

# Independent equal-work run for an upstream hand-in at cycle 2,533.
python - "$cfg" "$out-equal.yaml" <<'PYTHON'
import sys
from pathlib import Path
import yaml
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
flow = cfg["workflow"]
flow["collections"] = 6333
flow["wm_switch_seconds"] = 0
flow["method"]["ema"]["start_seconds"] = 0
Path(sys.argv[2]).write_text(yaml.safe_dump(cfg))
PYTHON
python "$ex/train.py" --config "$out-equal.yaml" --corpus "$bank" --seed 0 \
  --no-evaluate-final --output "$out-equal"
python "$ex/evaluate.py" "$out-equal/last.pt" --num-envs 4096 --output "$out-equal/physical.json"
```

The training process starts from fresh weights with warm kernel caches.
Use separate output directories and report the cold run independently.
The profiling command records CUDA events only in the measurement window.
Read `profile.json` for synchronized wall time, stage samples in milliseconds
and actual execution paths. Each collection advances 4,096 worlds. Every
five collections fund two learning cycles. The first 250 cycles fit the model
alone while collection continues. The fit budget changes from ten batches
to four after 1,500 cycles. The timed example and upstream use the same
cycle trigger. Adding `workflow.wm_switch_seconds: 540` restores the earlier
time cap, which changes the amount of training on slower devices.
`--fixed-fit-schedule` removes the time trigger for profiling.
The profile skips 70 actor updates after model warmup and
measures the next 100, with 250 collections, 1,000 fits of 2,048 eight-step
windows and 100 actor updates of 1,024 starts over 32 steps. The policy time
includes imagination, backward, optimizer, critic and bookkeeping. Its
components overlap with that total. Use the synchronized window for throughput.

For an upstream log with `C` completed cycles above 1,500, use
`ceil(C / 0.4)` physical collections. Check `result.json` before comparing.
At 6,333 collections expect 2,283 actor steps, 19,132 model steps and
18,264 critic steps. Check both ends of each `optimizer_steps` range,
`invalid_transitions`, the exported actor and the time to export. A wall
budget can terminate a run early and also sets the adaptive schedule's
fallback time. For equal work set the collection count in the recipe.
A CLI limit alone leaves the original schedule horizon in place. Use the same
update-based EMA clock and check `practice.t0`, `t1`, `fallback` and
`last_screen` in both runs. The two frameworks round physical collection credit in
different orders and can differ by one vector step. Record that difference.
Use fresh seeds in separate directories for repeated trials.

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
  `device_fit_gate` requires fused Adam and graph fitting. After the first
  cycle it checks full windows, loss and clipped-gradient inputs on device.
  An invalid batch blocks itself and all later steps in that cycle. The host
  checks the result before policy learning. `workflow.task_options.masked_reset`
  pads the read-only calculation of up to 256 reset observations. Physics
  writes, noise and curriculum sampling use only the actual reset indices.
* `actor_geometry: step` scores each transition. For structured dynamics with
  `compile_mode: null`, `batched` combines geometry, reward, termination
  and critic features across the horizon. `compiled` also compiles that region.
  `fused` also compiles the recurrent policy and prediction on interior
  steps. The first and last steps retain their own input and adjoint rules.
  The outer graph replays the complete gradient computation. Action-gradient
  hooks use the regular per-step path. Inspect `execution.actor_step` and
  `execution.actor_backward` separately.
* `workflow.lagged_actor: true` freezes parameters and normalization together
  before learning cycle i. From the end of warmup, the snapshot supplies the
  next cycle's FP32 actions. A separate generator supplies exploration noise.
  New transitions stay outside replay until learning completes. They are
  published in physical order, with the original pre-reset successor.
  The first 16 policy updates after startup or restore create no new frozen
  groups while CUDA graphs warm up. Full checkpoints, curriculum evidence updates,
  evaluations and the last 15 seconds
  of a timed run stop prefetch. Remaining rows use the same frozen actor on
  demand. Policy-only snapshots do not interrupt prefetch.
  Set `workflow.execution.overlap_collection: false` to measure serial execution
  with the same policy lag. Compare live collection separately by disabling
  both switches. The lagged mode requires an online non-exam deployment,
  `compile_mode: null`, zero staged batches and 0.125–1 update per collection.
  The profiler counts publication as `collection` and physical lookahead as
  `prefetch`. A final drain cycle runs outside the measured window.
  `collection_fit_overlap_ms` and `collection_policy_overlap_ms` include waits.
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

The standalone preset leaves these controls off. The timed example combines
the five earlier controls below with the optional changes described next.
To isolate the new learning components retain the following settings,
remove the additional options and re-enable one at a time from fresh weights.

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

* `workflow.task_options.task.reference_heading_preview` expresses future
  positions and orientations in the current reference yaw frame. It requires
  reference displacement. The actor preview uses neither measured XY nor
  measured yaw. The critic shares it when given explicit root error. Otherwise
  its preview keeps displacement relative to the measured state.
  With `critic_tracking_errors`, only the critic gains joint differences,
  aligned body position errors and a six-dimensional relative orientation.
  The optional critic root difference uses the heading frame in this mode.
* `algorithm.cfg.critic_target_tau: 0.005` averages the critic weights after
  each accepted critic minibatch. The detached lambda targets use this copy
  with live normalization. The actor gradient uses the live critic. A zero
  coefficient disables the copy. Training checkpoints preserve the weights.
* `workflow.method.starts.backward_share` and `lateral_share` reserve disjoint
  portions of the real actor batch, alongside memory, priority and exam
  shares. The direction uses net reference travel over a complete rollout,
  projected on the initial horizontal heading. Backward is beyond 135 degrees,
  lateral is 45–135 degrees. The default minimum speed is 0.4 m/s.
  A missing direction keeps the original draw. Each substitution copies the
  whole measured row including history, previous action and context. It does
  not change the world-model training distribution by inserting predictions.
  The timed example requests 5% backward and 2.5% lateral starts. These
  are quotas for substitutions. The initial sample can already include both
  directions and matching candidates can be drawn more than once.
  Use `workflow.paired_ablation: true` in both arms to keep independent
  direction draws from shifting memory and priority draws.
* `workflow.method.actor_cost.progress_weight` scales a bounded penalty in
  units of maximum step reward. For every complete `progress_steps` window,
  project the predicted displacement error on the reference travel axis.
  Divide by the duration and `progress_speed_scale` in m/s, square, then
  apply `1 - exp(-x)`. Very short reference chords attenuate the axis.
  Static targets incur zero cost. A zero weight removes this term. The
  example uses a 0.03 weight over 16 steps with a 0.25 m/s scale.

For a directional test, fix the clip list before training. In BONES-SEED
use the first five seconds of neutral and stylized walks. Keep the same
start, direction labels and motion order for all policies. Project each
actual XY displacement onto its reference chord. Report summed projections
divided by summed chord lengths, mean signed and absolute errors, and the
number of complete windows in each group. Use the intersection for paired
comparisons and keep early failures in the full-library completion report.
Use a separate held-out split to measure generalization.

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
