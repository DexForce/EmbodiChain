# Measuring a motion curriculum

Use the same training split, physical deployment, control rate, seed and
evaluation policy for each ablation. Keep the same controls throughout
the comparison. [Build a corpus](../../data_pipeline/motion/README.md) before timing.
The learning process may read only the training split. Reserve the 536 Mixed
holdouts for a final generalization check after selecting the recipe.

## Run BlinkMimic 2

The [BlinkMimic 2](https://github.com/jyl681/blinkmimic2/tree/c6a3f27a78e8e068a597aa44548e9a5c5d44a16d)
adaptation uses the shared tracking environment and measured-data learner.
Choose `g1`, `h1` or `rp1` and supply a prepared corpus for that robot.
Use `blinkmimic` for all new BlinkMimic 2 runs. Earlier BlinkMimic policies
keep their original inputs and learning recipe in the saved run. For a
G1 BONES-SEED run, replace the example bank with the matching corpus root.

```bash
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
robot=g1
bank=outputs/mixed/$robot
method=blinkmimic
out=outputs/$robot-$method
python "$ex/train.py" --env "$task/env.$robot.mujoco_warp.yaml" --agent "$method" --corpus "$bank" --output "$out" --seed 0
python "$ex/evaluate.py" "$out/latest.pt" --output "$out/physical.json"
python "$ex/screen.py" "$out/latest.pt" --physical "$out/physical.json" --fraction 0.15 --output "$out/screen.json"
```

The default run schedules 16,250 online collections, 6,500 policy updates
and 32,500 model fits. It also collects 64 initial steps and refills the
1,000-step replay ring once at the first exam. Across 4,096 worlds that is
70,918,144 physical transitions for an uninterrupted run. Report actual
counts from `result.json` for timed or resumed runs. Model-only screening
and the deployment stream consume compute time without adding physical steps.

Use a fresh output directory for each run. For a smoke test use a small
archive and add `--num-envs 32 --iterations 8 --no-evaluate-final`.
This checks the initial practice stage. The first online screen at 2,000
actor updates scores up to 300 steps per training clip. For offline screening,
use `--segment 0` to measure full-length model drift. Otherwise, each window scores 500 steps
with up to 100 steps of preceding context. A failure during that context
also counts. Compare the **same full checkpoint** in both commands.
A policy-only export lacks the dynamics needed by the screen. Use
`--historical` with an earlier whole-clip physics report from the same run.
Keep the training manifest and archive accessible at their saved paths. Each
scorer hashes the same open file used for loading. Use an immutable copy
if training might replace `latest.pt` between commands. A nonzero initial
gap also requires identical capsule geometry. Physical resets enforce
joint limits. Online model pre-exams and the deployment stream start
directly on the unperturbed reference.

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
run=outputs/g1-blinkmimic
python examples/learning/motion_tracking/train.py --config "$run/configs/train.json" \
  --resume "$run/latest.pt" --iterations 200 --output "$run"
```

The schedule restores update credit, model-only cycles and any switch that
has already happened. The timed switch and EMA use cumulative elapsed training
time, including setup and excluding time between invocations. An optional
`--max-wall-seconds` applies only to the current invocation. Confirm the
restored counters in `result.json`. The simulator starts fresh and refills the
short-term ring without consuming update credit.

Schema 9 saves the enabled course, exam evidence and rotation, occupied
start rows, persistent deployment states and their random stream, optional
window archive, practice milestones and selected actor history. The simulator
and its recent measured transitions are rebuilt. Use the original expanded
`configs/train.json` and full checkpoint for a historical BlinkMimic run.
A fresh `blinkmimic` preset changes those learning settings. A legacy
fixed recipe can still use schema 8. Do not rename a preset or edit the
schema number to migrate a checkpoint.

A lagged run drains measured rows before a full checkpoint. If a boundary
interrupts a frozen group,
the checkpoint retains its actor, normalization and remaining row count.
The live actor refills replay first. Only subsequent online collections spend
the frozen remainder. Earlier schema 9 checkpoints without this state restart
collection with live weights. Neither file format serializes CUDA graphs.

Use the training split for practice and model screening. Compare policies on
the same validation protocol. Reserve the paired `--generalization` split
for final evaluation. It cannot supply training starts, screening labels or
checkpoint rankings.

## Timed BONES-SEED comparison

Use the same G1 motion frames, clip boundaries, order and mirror pairs for
each implementation. Check the content digest and frame count. The
[prepared corpus](../../data_pipeline/motion/README.md#bones-seed-sources)
has 129,514 clips. Record the exact 50 Hz frame count and content digest, since
resampling and boundary rounding can change the count. Separate the timed run from
profiling. The profiler starts a fresh run from the saved configuration.

```bash
ex=examples/learning/motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
bank=outputs/bones_seed/g1
out=outputs/g1-xmimic-v6-timed
python "$ex/train.py" --env "$task/env.g1.mujoco_warp.yaml" --agent xmimic_v6 \
  --corpus "$bank" --seed 0 --max-wall-seconds 900 --no-evaluate-final --output "$out"
python "$ex/evaluate.py" "$out/last.pt" --num-envs 4096 --output "$out/physical.json"
python -m scripts.benchmark.learning.motion_tracking --config "$out/configs/train.json" \
  --corpus "$bank" --warmup 70 --repeats 100 --output "$out-profile"
```

Use `profile.json` for synchronized wall time, CUDA event samples in
milliseconds and the actual execution paths. The window above measures
100 policy updates after 70 warmup updates. Each actor update uses 2,048
starts of 32 steps and four model fits of 1,024 eight-step windows each.
For the 64-step phase, repeat with `--warmup 700` and a fresh output
directory. This phase uses 1,024 starts per actor update. Avoid windows
that span the graph rebuild at update 650 or the start of rechecks at 850.
The policy total includes imagination, backward, optimizer and critic.
Use synchronized wall time for throughput. Report cold startup separately.

For equal work, omit the wall limit. Check `result.json` for 3,796 online
collections, 1,150 actor updates, 4,600 model fits and any invalid transitions
or skipped steps. Include the 32 physical prefill steps in interaction counts.
Report in-library completion and the mean fraction survived per clip from
frame zero. Compare policies with different action priors using physical errors.

### Comparing equal time and equal updates

To score two policies from one training trajectory, pass the reference
training time to the profiler. This example uses a 102.403482 s reference
clock. Replace that value with the reference run on the comparison device.

```bash
run=outputs/g1-v6-seed-0
python -m scripts.benchmark.learning.motion_tracking --config "$out/configs/train.json" \
  --corpus "$bank" --seed 0 --warmup 700 --repeats 100 --updates 1150 \
  --snapshot-seconds 102.403482 --output "$run"
for policy in timed last; do
  python "$ex/evaluate.py" "$run/$policy.pt" --num-envs 4096 \
    --output "$run/$policy-physical.json"
done
```

The profiler starts this clock immediately before prefill and includes
online logging. It writes `timed.pt` at the first completed policy update at
or past the requested duration. Inspect `profile.json` → `timed_policy`
for the actual seconds, update count, sample counts and snapshot write
duration. A null result means the run ended before reaching the duration.
The run continues through `--updates` and writes `last.pt`. Keep snapshot
I/O outside the measured profile window. The training CLI's
`--max-wall-seconds` includes startup and export, so its budget has a
different origin. Repeat each comparison with the same seeds and start
the physical scorer from frame zero on the same library.

In `profile.json`, `physics`, `reset`, `transition` and `policy_observation`
are nested in collection. `leg_project` is part of reset. Sum the raw
samples per stage and divide by the policy update count for per-update
latency. A stage mean is time per call. Avoid adding nested times twice.

### Isolating speed and tracking quality

Keep the corpus, deployment, seed and warmup window constant. Record the
loaded DexSim build hash, Newton and MuJoCo Warp versions and GPU model.
Upstream uses its own simulator stack.

* Under `workflow.execution`, `compile_fit: true` compiles the prediction and
  loss separately. It needs `fit_cuda_graph: true`. The outer graph owns
  backward and storage. The integration horizon stays intact.
  `device_fit_gate` requires structured dynamics, fused Adam and graph fitting.
  It cannot be combined with world-model Muon or staged fits. After the first
  cycle it checks full windows, loss and clipped-gradient inputs on device.
  An invalid batch blocks itself and all later steps in that cycle. The host
  checks the result before policy learning. `workflow.task_options.masked_reset`
  pads the read-only calculation of up to 256 reset observations. Physics
  writes, noise and curriculum sampling use only the actual reset indices.
  On CUDA, masked reset also captures the fixed-size transition, including
  reference lookups. The actor refresh uses the exact row count for 1–64
  changed worlds and for a full refresh. Other counts run eagerly. Leg
  projection captures the same small distance batches and corrections for
  1–8 rows. Projection stops at the last level needed by the leg capsules.
  The two finite-difference probes keep the original level widths and run
  separately. These graphs add construction time and are rebuilt
  after restore. Compare startup and steady-state time separately.
  Measured replay can skip copying the privileged Gym observations. Public
  Gym steps still provide the pre-reset observations, rewards and diagnostics.
  A live link callback uses eager transition arithmetic.
* The environment and kinematic model request fused FP32 Warp propagation
  on supported CUDA batches. Eligible revolute trees use link levels derived
  from the URDF. The generic Torch path handles unsupported shapes, prismatic
  joints, compilation and higher derivatives. For very large batches, a short
  matrix-product tail can use a different reduction order. The implementation
  sends the affected samples through Torch and preserves their gradients.
  CUDA gradient accumulation follows Torch's indexed additions, including
  subnormal handling at scatter boundaries. Deterministic-algorithm mode
  uses Torch. Recheck joint, velocity and root gradients after a change of
  GPU architecture or math libraries, including near-zero loss gradients.
* The structured body-frame model uses FP32 Warp kernels for eligible
  two-dimensional CUDA batches of 1,024–65,535 rows. These fuse the drift,
  rotation exponential, state integration and their first derivatives.
  The drive model also packs contact and torque features in one pass.
  The training session opts into these kernels inside
  `model.first_order_updates()`. Keep higher-order calls outside that scope
  so Torch differentiates the entire integration graph. Network autocast
  settings and optimizer frequency stay unchanged. A first call inside graph
  capture without prior eager initialization uses Torch.
* With body errors and heading previews, batched imagination builds the
  reference ground features for interior steps together. Noise still enters
  once per decision. History and dynamics calculate their own setpoints
  even when both use the executed action. This preserves the accumulation
  order of their separate action gradients.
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
  Disable EMA rechecks before using it with XMimic v6.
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
* A time-based EMA can delay averaging with `workflow.method.ema.start_seconds`
  or use `half_life_seconds`. Set `ramp_updates`, `final_decay` and `warmup`
  to zero before switching from the XMimic v6 update schedule. Elapsed time
  includes startup and excludes downtime between invocations.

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

Change one setting at a time from fresh weights. In XMimic v6 the feedforward
term adds `rho * Kd / Kp * qd_ref` in joint position units to the next
reference using the selected robot's drives. Setpoint history uses the
normalized total command for history and rate cost, including in model
rollouts. The critic receives root displacement. The actor has no measured
horizontal position input.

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
  portions of the measured actor batch alongside memory and priority
  substitutions. Exam weighting applies to the initial replay draw.
  The direction uses net reference travel over a complete rollout,
  projected on the initial horizontal heading. Backward is beyond 135 degrees,
  lateral is 45–135 degrees. The default minimum speed is 0.4 m/s.
  A missing direction keeps the original draw. Each substitution copies the
  whole measured row including history, previous action and context. It does
  not change the world-model training distribution by inserting predictions.
  These are quotas for substitutions. The initial sample can already include both
  directions and matching candidates can be drawn more than once.
  Use `workflow.paired_ablation: true` in both arms to keep independent
  direction draws from shifting memory and priority draws.
* `workflow.method.actor_cost.progress_weight` scales a bounded penalty in
  units of maximum step reward. For every complete `progress_steps` window,
  project the predicted displacement error on the reference travel axis.
  Divide by the duration and `progress_speed_scale` in m/s, square, then
  apply `1 - exp(-x)`. Very short reference chords attenuate the axis.
  Static targets incur zero cost. A zero weight removes this term.

For a directional test, fix the clip list before training. In BONES-SEED
use the first five seconds of neutral and stylized walks. Keep the same
start, direction labels and motion order for all policies. Project each
actual XY displacement onto its reference chord. Report summed projections
divided by summed chord lengths, mean signed and absolute errors, and the
number of complete windows in each group. Use the intersection for paired
comparisons and keep early failures in the full-library completion report.
Use a separate held-out split to measure generalization.

## What changes during training

| Setting | `xmimic_v6` (large library) | `blinkmimic` |
| --- | --- | --- |
| Default budget | 3,796 collections, 1,150 actor updates | 16,250 collections, 6,500 actor updates |
| Physical starts | Risk events and rare postures, then rolling rechecks from 850 updates | Exams from 2,000 updates. The target share ranges from 50% for at least 50 predicted failures to 90% for none |
| Model fitting | Structured local dynamics, contact features and NorMuon | Structured dynamics, LayerNorm, 50% mirrored windows and hidden-layer Muon |
| Imagined starts | Measured transitions, 2,048 starts for 32 steps then 1,024 starts for 64 steps | Target 90% exam and 10% practice among measured draws after 2,000 updates. At 3,000 reserve up to 25% for the separate deployment stream |
| Actor and critic | Reflection-tied networks, capsule clearance costs and a 32-bin critic | 2,048 starts and a predicted failure cost of 3 from 2,000 updates. One critic epoch from 3,000 |
| Evaluation actor | EMA with update-based decay | Mean of up to five recent EMA snapshots at 500-update intervals with the latest normalization. Use EMA until the first snapshot |

Both recipes enable physical self-collision and a 1 cm initial leg clearance
target. Joint limits can prevent the full correction. The large-library
XMimic v6 preset keeps reference root positions in FP32 and stores the other
columns in FP16 with FP32 reads. BlinkMimic 2 uses FP32 references by
default. Neither actor receives measured root position. Evaluation uses FP32
references and the same physical tracking return. Body and leg clearances
use profile-specific capsules.

### Critic targets and imagined contact

Both recipes enable `workflow.method.bound_critic`. The maximum imagined
step reward divided by `1 - gamma` caps the actor bootstrap, successor
values for lambda returns and final critic targets. At gamma 0.99, XMimic
v6 uses a bound of 10 with its 32-bin critic. BlinkMimic 2 uses 11 with
its scalar critic. The scalar fit retains gradients on overestimates.
Disabling the bound leaves any histogram support unchanged.

BlinkMimic 2 adds `workflow.task_options.task.imagined_contact_weight: 0.25`
to imagined training for both actor and critic. Reference stance requires
each foot to be less than 1.5 cm above its clip's fifth-percentile height
and moving horizontally below 0.5 m/s. The labels are cached at startup.
Predicted contact uses a sigmoid centered at `imagined_contact_height`
(default 0.045 m) with a 0.005 m scale. Each foot earns up to one unit
for matching the label and another for remaining still during stance,
using `exp(-horizontal_speed² / 0.3²)`. Average across feet and multiply
by the weight and 0.02 s control interval. The maximum bonus is 0.01 per
step. The physical metric retains its original 0.1 maximum.

### Full-clip exams

The phase counter tracks policy updates. At 0.4 updates per online
collection, 2,000 and 3,000 updates correspond to 5,000 and 7,500 online
collections. The schedule follows the [upstream training recipe](https://github.com/jyl681/blinkmimic2/blob/c6a3f27a78e8e068a597aa44548e9a5c5d44a16d/src/blinkmimic2/train.py).
EmbodiChain uses its own replay, physical solver, motion profiles and
evaluation protocol. Report timings and coverage from the actual run.

| Completed policy updates | Physical collection and learning |
| --- | --- |
| 0–1,999 | The live actor practices up to 500 steps per episode. The sampler reserves 30% for recent failures when available. The critic trains for five epochs. |
| 2,000–2,999 | Start full-clip exams, pre-exams and targeted practice. Refill replay once. A cost of three times predicted failure probability applies to the actor inside the imagined horizon only. |
| 3,000–6,500 | Keep the exams, use one critic epoch and add the separate noise-free deployment stream. The default run ends at 6,500 updates. |

The cosine uses the absolute policy-update counter. Its decay endpoint
changes from 250,000 to 5,757 at update 2,000 and to 6,200 at update 3,000.
The floor changes from 3% to 30% at update 2,000. The EMA decay is 0.995.
Every 500 policy updates the learner retains a successful EMA snapshot.
At the default endpoint the trailing window covers updates 4,500 through
6,500 if none was skipped. The exported actor averages their weights and
uses the latest normalization.

**Physical exams.** The EMA actor starts at the first frame and runs to
failure or clip end. Exam worlds retain training noise and domain
randomization. Each world draws friction and torso COM once. Encoder bias
can change on reset. The physical normalized PD setpoint is clipped to
±20. From the exam transition, practice resets in mid-clip initialize the
previous command to hold the perturbed joints. Clip heads start at zero.

**Pre-exams.** Starting at update 2,000, the EMA actor runs in the world
model every 500 updates for up to 300 steps per selected clip. The first
screen visits all training clips. Later screens revisit clips whose
estimated risk is at least 0.3 and rotate through one eighth of the rest.
The learner combines measured and predicted margins with less weight on
older evidence. It keeps the latest prediction for unvisited clips. A
tight wall deadline can skip a screen.

**Allocation.** Physical exams occupy a contiguous block at the end of the
physical batch, covering 50% to 90% of the worlds.
The share moves in ten-point increments from 50% at 50 or more predicted
failures to 90% at zero. A role change resets the affected worlds and
cuts their replay episodes. Only the first exam transition refills the
full buffer. Exam draws target 60% near the failure boundary, 20% by
training failure rate and 20% uniform. Weighted draws exclude active
assignments and duplicates. An unavailable source spills to the next.

**Practice and imagined starts.** Remaining worlds choose uniformly among
failing clips when available, then sample from one second before failure
through the last frame with a successor. Physical evidence takes precedence
over predictions. A physical pass clears the predicted failure. For policy
training the measured replay draw weights exam and practice worlds 90:10,
falling back to uniform weights if either group is empty.

**Deployment stream.** At 3,000 updates a separate set of 8,192 persistent
model worlds begins playing clips from frame zero with nominal context and
the EMA actor. It draws clips inversely to duration, advances twice per
update after 300 initial two-step advances, and resets on failure or clip
end. Up to 512 of the 2,048 policy starts come from this stream. A sampled
state with fewer than 32 steps remaining is skipped, preserving the
original measured start.
These states never enter model fitting or physical replay.

## Isolate a change

Copy the following recipe to the checkout root. Run both arms with the same
`--corpus`, seed, physical deployment and budget. Use distinct output folders.
For the control, keep `paired_ablation: true` and omit the `method` block.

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
python "$ex/train.py" --config recipe.yaml --corpus "$bank" --seed 0 --output outputs/g1-no-stream
```

This removes only the deployment stream. Train beyond 3,000 updates to
exercise that difference. For other ablations, change one row at a time.
Paths below are relative to `workflow`. Omitting an override inherits its
preset value.

| Change | Override |
| --- | --- |
| Fit all dynamics weights with Adam | `method.muon.world_model: false`, as in `ablations/blinkmimic_actor_muon.yaml` |
| Disable stance matching | `task_options.task.imagined_contact_weight: 0.0` |
| Disable the imagined failure cost | `method.actor_cost.failure_weight: 0.0` |
| Keep normal replay across the first exam transition | `task_options.curriculum.refill_on_exam: false` |
| Sample measured actor starts without exam weighting | `method.starts.exam_share: 0.0` |
| Remove periodic predictions while keeping physical exams | `method.screen.every: 0`, `method.screen.prefix_steps: 0`, `method.screen.near_threshold: 0.0` and `task_options.curriculum.exam_risk_ramp: false` |

The final row uses an update-based share ramp. Choose the same ramp in
the control to isolate screening. The deployment stream runs independently.
Compare full-clip outcomes separately from the prefix predictions.

## Comparisons

| Experiment | Population | What to record |
| --- | --- | --- |
| Regression | 40 LAFAN1 clips | Time and physical collections to the first measured 0.82 normalized return, plus quality at a shared budget and each preset endpoint |
| Screening | 10,745 Mixed training clips | Physical failure recall at a fixed candidate budget, false alarms, localization error and screening cost |
| Transfer | 536 unseen Mixed clips | Macro return, coverage, failures by source and worst-percentile return |
| Coverage | 129,514 BONES-SEED clips including mirrors | Full-clip failures after 900 seconds and at equal measured transition counts |

The [BONES-SEED selection](../../data_pipeline/motion/README.md#bones-seed-sources) includes mirrors.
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
