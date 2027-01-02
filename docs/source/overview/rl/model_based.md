# Differentiable and Model-Based RL with APG

Analytic Policy Gradients (APG) and APG Actor-Critic differentiate task return
through a rollout so policy updates capture how an action influences later
states, actions, and rewards. EmbodiChain exposes one training interface
({class}`~embodichain.learning.rl.env.DifferentiableEnvProtocol`,
{class}`~embodichain.learning.rl.collector.DifferentiableCollector`, and
{class}`~embodichain.learning.rl.differentiable_trainer.DifferentiableTrainer`) across simulator-backed
differentiable Gym tasks and lightweight tensor or neural-model environments.

## Choosing a host and transition

Choose the **environment host**, the **state transition**, and the **temporal
gradient strategy** independently:

```mermaid
flowchart TD
    Trainer["DifferentiableTrainer + BPTTStrategy"] --> Collector["DifferentiableCollector"]
    Collector --> Protocol["DifferentiableEnvProtocol"]
    Protocol --> Gym["gym_config · DifferentiableEnv"]
    Protocol --> Light["learning_env · registered factory"]
    Gym --> FK["Kinematics · owned FK tensors"]
    Gym --> Scene["Scene.functional_step"]
    Scene --> Physics["Dynamics · DexUni MuJoCo adjoint"]
    Scene --> NeRD["NDM · NeRDTransition"]
    Light --> NeRD
    Light --> RWM["NDM · MotionModelEnv + RWM"]
    Light --> Analytic["Kinematics / analytic equations"]
```

- Use **`trainer.gym_config`** with a registered
  {class}`~embodichain.lab.gym.envs.differentiable_env.DifferentiableEnv` task
  when the task needs a prepared Newton scene.
- Use **`trainer.learning_env`** with a registered factory when the task runs
  directly on PyTorch tensors or borrowed model/replay resources without
  creating a second World, robot façade, or renderer.
- Select one training environment per trainer. Online model-based workflows
  (such as SuperMimic) may still own separate physical environments for replay
  collection and closed-loop evaluation.

| Transition (`mode`) | How the next state is computed | Examples |
| --- | --- | --- |
| `kinematics` | The task computes updated coordinates and velocities (owned Newton FK tensors or analytic equations). | DifferentiableHover FK, PointMass, legacy Franka Warp callbacks |
| `dynamics` | A differentiable physics solver integrates controls, collisions, and contact response. First supported provider: CUDA DexUni `pure_mujoco` analytic adjoint. | DifferentiableHover Dynamics, ForceSlide-v1, DiffQuadrupedTrack-v1, DiffPegInsert-v1, DiffDexInHandCube-v1, DiffBimanualFlip-v1, DiffCartPole-v1, DiffOpenArmDrawer-v1 |
| `ndm` | A learned neural dynamics model predicts the successor from state, control, context, and optional history. | G1 and DexForce H1 motion tracking, standalone NeRD, Scene-hosted NeRD |

### Unified model-based & differentiable RL capability matrix

All model-based and differentiable RL workflows in EmbodiChain share the same
algorithm layer (`APG`, `APGActorCritic`), BPTT strategy abstraction
(`complete`, `segmented` / SHAC eager & CUDA Graph, `checkpointed_bptt`,
`adaptive_truncated_bptt` / AHAC), and unified `embodichain train-rl` /
`embodichain eval-policy` entry points:

| Stack / Domain | Host & Transition | Analytic Gradients | Key Acceleration & Robustness | Official Entry Points |
| --- | --- | --- | --- | --- |
| **Humanoid Online RWM** (Unitree G1, DexForce H1) | `gym_config` and a tracking `workflow` | Through frozen learned world model | Measured replay and supervised fitting | SuperMimic, H1 RWM, BlinkMimic, XMimic v2 |
| **Neural Rigid Dynamics (NeRD)** (CartPole, Ant) | `learning_env` or Gym `DifferentiableEnv` (`ndm`, `same_step`) | Through exported neural dynamics model | Checkpointed BPTT; matched analytical benchmark | `learning/nerd train-policy`, `scripts/benchmark/rl/nerd_policy.py` |
| **Differentiable Kinematics** (Hover FK, PointMass, Franka) | Gym `DifferentiableEnv` (`kinematics`) or `learning_env` | Through Newton Warp FK or analytic equations | Fast prototyping & exact gradient verification | `differentiable_hover/agents/apg.fk.yaml`, PointMass recipes |
| **Differentiable Rigid-Body Physics** (`ForceSlide-v1`, `DiffQuadrupedTrack-v1`, `DiffPegInsert-v1`, `DiffDexInHandCube-v1`, `DiffBimanualFlip-v1`, `DiffCartPole-v1`, `DiffOpenArmDrawer-v1`, `DifferentiableHover-v0`) | Gym `DifferentiableEnv` (`dynamics`, `same_step`, CUDA DexUni `pure_mujoco` adjoint) | Through articulated joint drives, frictional contact forces, and physics parameters | `TruncatedBPTTStrategy(use_cuda_graph=True)` (~2.4x–2.5x speedup), AHAC contact cutting, `Grad-AdvDR` minimax physics DR, paired `PPO` baselines | `embodichain train-rl`, `embodichain benchmark model-based-rl` |

For reusable differentiable FK, IK, and trajectory retiming layers, see
{doc}`/overview/learning/differentiable_kinematics`. For Newton solver and
device qualification, see
[the Newton differentiable route](../sim/sim_manager/physics/newton/runtime_qualification.md#differentiable-route).
For aligning and fitting dynamics models from offline or replay transitions,
see {ref}`learning-dynamics-models`.

(rl-apg-variants)=
## Online motion tracking

The [training CLI](../../guides/cli.md#motion-tracking-workflows) resolves a
tracking workflow before constructing a generic Gym or learning environment.
G1, H1 and RP1 use the same `OnlineModelBasedSchedule`, measured transition replay,
supervised world-model fitting and `DifferentiableTrainer.update_once()`.
The world model stays frozen while policy gradients pass through imagined states.
Every robot defaults to Newton with MuJoCo Warp and can select Newton with DexUni.
Choose the physical deployment through `trainer.gym_config` or bind an
unassigned agent template with `train-rl --gym-config`. Each collection
advances all physical environments by 20 ms. Gym records terminal successors
before resetting completed rows. The same observation-noise setting applies
to measured and imagined histories.

| Preset | Collections | Policy updates | World-model updates | Imagined starts |
|---|---:|---:|---:|---:|
| SuperMimic | 60,000 | 24,000 | 240,000 | 4,096 |
| BlinkMimic | 60,000 | 24,000 | 120,000 | 2,048 |
| XMimic v2 | 60,000 | 18,000 | 90,000 | 2,048 |

The presets use a constant fitting budget. For a custom Python workflow,
bind collection, model and policy callbacks to `OnlineModelBasedLoop`.
The default metric namespaces are `model/` and `policy/`. Tracking sets
`metric_names=("wm", "apg")` on its scheduler to preserve existing logs.

In `OnlineModelBasedScheduleCfg`, `model_only_cycles` continues collecting
fresh data while postponing policy updates. Set `later_model_updates`
with `switch_cycle`, `switch_seconds`, or both to change the number of fits
per cycle at the first threshold reached. For timed schedules pass cumulative
training time to `loop.step(elapsed_seconds=...)` and persist that clock across
resumes. Prefill leaves fractional credit intact. When staging work, publish
one transition row after its readers finish and return each completed fit
through the step callback exactly once. These are SDK options for custom
loops. The tracking preset YAML files retain their original budgets.

The presets use 4,096 physical environments. `workflow.learning_batch`
counts starts sampled from measured replay. `--num-envs` caps this batch.
The optional `action_adjoint_max_norm` sets a per-environment bound on
the action gradient. Zero disables the bound in all three presets.
`--updates` counts optimizer updates of the policy. The run records physical
collections separately, with prefill excluded from the collection target.
Use the same deployment, dataset and scoring protocol for comparisons.

(motion-recipe-components)=
### Motion recipe components

`train-rl` resolves the shared defaults, `workflow.preset`, YAML overrides
and supported CLI overrides in that order. The resolved recipe in
`configs/train.json` and each checkpoint replaces the selector with
`workflow.source_preset`. This label records provenance. Reloading the
expanded recipe uses its saved values. Explicit deployment settings
take precedence over `workflow.task_options`. Keep the robot's joint order,
signed reflection and calibration in its profile.

`policy.cfg` owns actor and critic networks. `algorithm.cfg.optimizer` and
`algorithm.cfg.critic_optimizer` own their base updates. Keep collection,
replay size, horizon and update budgets under `workflow`. Override these
components under `workflow.method`.

| Block | Settings and effect |
| --- | --- |
| `world_model` | `kind` selects `kinematic` or `structured`. Set `hidden_dims`, `amp_bfloat16`, input `normalization_epsilon` and `norm_update_every`. Structured models use `hidden_norm: layer` or `rms`. Set `optimizer.learning_rate` and `optimizer.kwargs.betas` independently of the actor. |
| `muon` | `actor_encoder`, `actor_decoder` and `world_model` select interior linear weights. Each selected network needs at least two hidden layers and Adam or AdamW as its base optimizer. The first and last linear weights, biases and normalization parameters keep that base optimizer. Unselected networks can also use Adam or AdamW. |
| `sampling` | `kind: uniform` clears priority options. For `tilted_reference`, `priority_fraction` reserves slots for frames with reference rotation entry Rzz below `tilt_threshold` within `lookahead` frames, including the current frame and stopping at clip end. |
| `augmentation` | `mirror_fraction` reflects complete measured windows, including controls and context, before updating model normalization. |
| `symmetry` | `tie_actor` projects gradients before the optimizer step and weights after it, and pools mirrored observation statistics. Tying needs even hidden and latent widths. Mirroring or tying requires compatible profile reflection data. |
| `ema` | `enabled` turns on averaging after successful projected actor updates. `decay` controls smoothing. `use_buffers: true` averages buffers and `false` copies them on each successful update. `evaluation` defaults to `ema` when enabled and can be set to `live`. Collection always uses the live actor. |
| `lr_schedule` | Set `counter` to `collections` or `policy_updates`. Cosine decay reaches `final_fraction` at `decay_steps`. The optional linear `actor_multiplier` uses `start`, `length` and its own `final_fraction` on the same counter. A final multiplier of 1 leaves the cosine unchanged. |

See the {ref}`runnable ablations <tracking-ablations>`. For example,
`workflow.method.sampling: {kind: uniform}` removes XMimic v2's priority
sampling while preserving augmentation, actor symmetry and learning rates.
Positive priority and mirror fractions must each round to at least one
window at the selected `workflow.wm_batch`.

The {ref}`tracking dataset workflow <tracking-mixed-corpus>` controls physical reset sampling
through `workflow.task_options.sampler`. It leaves the preset replay sampler intact.

For paired experiments, set `workflow.paired_ablation: true` and the same
`workflow.seed` on both sides. The policy initializes independently of
world-model construction. Policy starts and exploration noise use separate
random generators. These draws match for identical inputs and replay data.
Differences in learned actions can change subsequent trajectories.
The default is false to preserve the official presets' random draw order.
Keep the pairing setting fixed when resuming a run.

(rl-motion-preview)=
### Reference preview and body velocity rewards

For G1, H1 and RP1, edit a copy of the Gym YAML selected by the recipe. Set
these options under `env.extensions.motion_tracking.task`. Each is independent.
The packaged defaults use offsets 1 through 10 (20–200 ms at 50 Hz) and
`align_body_velocity_heading: false`. The following optional settings
include the current frame and extend the preview to 900 ms.

```yaml
future_offsets: [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]
align_body_velocity_heading: true
```

Use strictly increasing nonnegative integer offsets. Each clip holds its
last frame when an offset extends past the end. The number of offsets determines the preview width. Control still targets the next frame.
Explicit deployment fields take precedence over `workflow.task_options`
at each level, including nested task and sampler settings. Set training
compilation under `workflow.execution.compile_mode`. A deployment can set
its own `env.extensions.motion_tracking.compile_mode` for collection.
The trainer saves the resolved configuration and observation settings.

Heading alignment rotates reference body linear and angular velocities by
the difference between the robot and reference headings before computing
the tracking reward. It leaves the world-space root errors and actor inputs
unchanged. The common score follows the configured reward.
The optional contact diagnostic uses world-space velocity terms. Evaluation restores the checkpoint's preview and reward
frame. Keep these settings unchanged when resuming training. The packaged PPO recipe uses reference displacements.

(tracking-control-score)=
### Selecting the control targets and score

The actor adds a scaled action to the next reference angle.
Joints in the robot profile's `absolute_joints` start from their rest angle
instead. Set `env.extensions.motion_tracking.full_reference_residual` to
`true` for all-reference control. Resets and rewards use the unmodified motion.

Each clip contributes its realized task reward divided by the maximum
reward over the entire reference. The macro mean (`metrics.reward`) is
the score used for the 0.82 threshold. Checkpoints rank by completed
clips, then coverage, then this score. If a solver overflows or an active
contact is nonfinite on any substep, that transition is unusable. A report
with `metrics.invalid > 0` remains available for diagnosis and cannot
select `best.pt`. PPO and model-based evaluation
disable training noise, domain randomization and random starts before
constructing the simulator. Every clip begins at its first frame.

Set `env.extensions.motion_evaluation` to a contact protocol file to
add diagnostics. The H1 example uses `protocol: contact` with calibrated
head and foot geometry. Its `min_contact_return` applies only to
`contact_return` and the optional qualification gate. The YAML also
specifies the expected clips and turns, error limits and anchor file.
Adapt these to the reference library. A capped rollout cannot qualify.

Reference `evaluation.h1.yaml` to share one protocol across both H1 deployments.
Resolve a relative scoring file beside the deployment or environment
component that supplies `env`. Resolve a relative anchor path beside the
file declaring the anchor, including a separate scoring file. Each JSON entry
maps a clip name to its integer frame count (`length`) and zero-based
`frames`. For a clip of length N, use integer frame indices from 95 through
N − 101 inclusive. The nine trials start 25 to 95 frames before the anchor
and end 100 frames after it. At least eight successful trials solve an
anchor. The evaluator reports solved anchors separately.

The curve scorer checks the saved physical collection count against each
filename and requires matching motion content, control calibration, clip
order and score protocol across the whole grid.

### Measuring drift

RWM evaluations report world-space errors in metres, including for actors
that do not observe measured XYZ. Compare the same clips and sampling times.

| Per-clip field | Meaning | Aggregate over available clips |
|---|---|---|
| `root_xy_rmse_m`, `root_z_rmse_m` | Horizontal and vertical root RMSE | Mean |
| `xy_drift_30s_m`, `xy_drift_60s_m`, `xy_drift_120s_m` | Horizontal distance from the reference at that instant | Median |
| `xy_disp_rmse_500ms_m`, `xy_disp_rmse_2s_m`, `xy_disp_rmse_5s_m` | RMSE of actual minus reference horizontal displacement over each sliding window | Mean |

G1, H1 and RP1 use the same tracking metrics. Pose RMSE covers usable
successors including the terminal frame. Replay and drift windows start
at frame zero. An early termination never counts as completion. Missing measurements are `null`. Each aggregate has a `_count` suffix
on a companion field reporting its sample count. Always inspect the count
and coverage, since early failure can hide late drift.
`complete_under_50cm` counts complete clips with 3D root RMSE at most 0.50 m.
For repeated evaluation, run `evaluate.py` in separate directories or
use the example `score_checkpoints.py` for a full compact training run.
Its `--protocol` flag selects a comparison YAML. The default `score_lafan1.yaml`
specifies 57 checkpoints, the repetitions, clip and frame counts and the 0.82 target.
The resolved challenge set forms part of the resume identity.

### CUDA Graph replay for online world-model fitting

Under `workflow.execution`, `compile_mode` selects the PyTorch compilation
mode or `null`. BlinkMimic and XMimic v2 enable `fit_cuda_graph`,
`replay_cuda_graph` and `optimizer_cuda_graph` independently. SuperMimic
leaves all three off. Fitting graphs bypass compilation of the model loss.
Replay graphs cover selection, gather and any reflection. Optimizer graphs
require hidden Muon with fused Adam or AdamW and complete gradients. The actor
projection hooks and EMA update stay outside the captured optimizer work.
The `execution` report in `result.json` and checkpoints shows the actual
path per stage, including unavailable or warming-up graphs. A stage that
has not run in this process reports `not_run`, including model fitting
and window sampling during fixed-model training. For uncaptured fitting,
`torch.compile requested` records compiler intent. A globally disabled
compiler reports `eager (torch.compile disabled)`.

The first two world-model updates warm up the model. The third captures
and replays the forward loss and parameter gradients for complete windows
of fixed batch size and horizon. Each call still advances the optimizer
once. Sampling, normalization, gradient clipping, finite checks and Adam
run outside the graph. Policy updates still differentiate through the
frozen model. CPU fitting and incomplete windows use the ordinary path.

Execution settings can change on resume. A checkpoint stores model parameters,
normalization statistics and optimizer state. The next training process
warms up and captures its own graph. When comparing throughput, exclude
the initial warmup and capture after each launch or resume.

G1, H1 and RP1 save `latest.pt` and the run manifest before evaluating an online
update, even when periodic saves are disabled. If evaluation fails, the
error propagates and the previous best policy stays available. To continue
training, resume from `latest.pt` with a higher target. Recovery discards an
incomplete final metrics record before appending new events.

Training and evaluation use schema 8 checkpoints with a resolved deployment,
learning components and ordered parameter groups. Changing the optimizer
layout, static optimizer hyperparameters or LR counter requires a fresh run. Use the producing revision for
schema 7 policies and training checkpoints. Their implicit component
settings cannot validate an ablation resume. A curve must use one run ID,
training seed and recipe digest. The digest normalizes Adam beta values and
ignores the timing of an inactive actor multiplier. Resume keeps the original
preset label. Both evaluators validate the recorded learning identity and
load the selected policy with its buffers. Physical scoring uses FP32.
Frozen prediction uses checkpoint precision and a fresh buffer sized by
`--collect-steps`, independent of the training sampler and fit horizon. A rejected
actor update never advances EMA. The CLI stops on unhealthy updates and
retains the most recent healthy training checkpoint.
All deployments check the ordered joint targets, scales, drives
and link calibration before restoring training or replaying local policies.
Changing the robot profile under the same name can invalidate a checkpoint. Use `latest.pt` to resume, including the live actor, optimizers
and sampler state. The evaluator uses the selected actor and its normalization
buffers. It falls back to the live actor until the first successful update.
Numbered snapshots and `last.pt` contain the same evaluation weights. The trainer restores random streams and refills measured replay.

The two solver configurations use `update_data_interval: 1`. Use the same interval
on resume. Set it under
`physics_config.solver_cfg` for MuJoCo Warp or
`physics_config.solver_cfg.mujoco_options` for DexUni. Interval zero requires
[complete-world resets](../sim/sim_articulation.md#newton-articulation-resets).

## APG algorithms and BPTT strategies

Algorithms own the return objective and value estimation; temporal strategies
({class}`~embodichain.learning.rl.bptt.BPTTStrategy`) own rollout unrolling,
truncation boundaries, and gradient memory. Both algorithms consume the shared
{class}`~embodichain.learning.rl.bptt.DifferentiableRolloutChunk` payload.

| Algorithm | Actor objective | Policy |
| --- | --- | --- |
| **APG** (`apg`) | Discounted rewards over the rollout (plus optional entropy bonus). | `actor_only` |
| **APG Actor-Critic** (`apg_actor_critic`) | Discounted rewards plus a frozen-critic value estimate at episode truncation or chunk boundaries. | Disjoint actor and scalar critic |

APG Actor-Critic keeps the final reward at a hard termination and zeroes its
bootstrap value. Time-limit truncations bootstrap from the full pre-reset
observation (`info["terminal_observation"]`). Critic parameters and
statistics stay frozen during actor collection and backpropagation while
gradients flow through critic inputs; a separate critic optimizer fits detached
TD(lambda) targets after actor backward.

| `trainer.rollout_mode` (aliases) | Temporal boundary | Requirements & typical use |
| --- | --- | --- |
| `complete` (`full_bptt`) | Independent full-horizon trajectories per microbatch (`gradient_accumulation_steps`). | Stops accumulating rewards after each row's first `done`. Scheduled environments supply per-rollout horizons. |
| `segmented` (`truncated_bptt`, default) | Fixed `segment_length` windows separated by `detach_state()` up to `update_horizon`. | Requires `same_step` auto-reset. Paired with `apg_actor_critic`, this yields SHAC (Short-Horizon Actor-Critic). Set `trainer.use_cuda_graph: true` (or `TruncatedBPTTStrategy(use_cuda_graph=True)`) to capture the `segment_length` rollout + frozen-critic bootstrap + backward pass (and optional critic TD(lambda) Adam loop) into CUDA Graphs via {mod}`embodichain.utils.cuda_graph` (requires CUDA, `update_horizon == segment_length`, `checkpoint_replay=True`, 1-D `Box` observations, and `adversarial_dr` disabled; checkpoints remain interchangeable with eager `segmented`). |
| `checkpointed_bptt` (`checkpointed`) | Two-pass exact full-horizon BPTT: a no-grad forward sweep storing block boundaries, followed by reverse-order differentiable replay. | Requires {class}`~embodichain.learning.rl.env.CheckpointedDifferentiableEnvProtocol` (and `_supports_replay = True` on Scene tasks). Caps graph/tape memory at `O(segment_length)` while matching `complete` gradients. |
| `adaptive_truncated_bptt` (`ahac`) | Online event/contact cutting plus closed-loop horizon control between `min_segment_length` and `segment_length`. | Continuous `same_step` trajectories. Cuts immediately on truthy `cut_info_key` or `contact_metric_key` exceeding `contact_threshold` (or non-finite), and shrinks the active cap after skipped updates, non-finite adjoints, or excessive clipping. Paired with `apg_actor_critic`, this yields AHAC. |

Pass strategy-specific keyword arguments under `trainer.bptt_options`:

| Option (`trainer.bptt_options`) | Default | Effect (`adaptive_truncated_bptt` / `ahac`) |
| --- | --- | --- |
| `min_segment_length` | `1` | Lower bound on both online event cuts and gradient-feedback shrinking. |
| `cut_info_key` | `"bptt_cut"` | Optional boolean/scalar `info` key triggering an immediate chunk cut once `min_segment_length` steps have elapsed. |
| `contact_metric_key` | `"contact_impulse"` | Per-step scalar or tensor `info` key checked against `contact_threshold` (must appear in `DifferentiationSpec.signals` when a threshold is set). |
| `contact_threshold` | `null` | Non-negative threshold; exceeding it or producing a non-finite metric cuts the active chunk. |
| `shrink_factor` | `0.5` | Multiplicative cap reduction applied on skipped updates, non-finite adjoints, or clipping above `max_clipped_fraction`. |
| `growth_step` | `1` | Additive recovery step toward `trainer.segment_length` after a clean update. |
| `max_clipped_fraction` | `0.25` | Action-adjoint clipped-row fraction above which AHAC shrinks its segment cap. |

Choose the strategy by rollout memory and dynamics stiffness:

- Start with `segmented` (SHAC with `apg_actor_critic`) for continuous `same_step` tasks with smooth gradients; enable `trainer.use_cuda_graph: true` on CUDA checkpointed tasks to remove per-step Python/autograd dispatch overhead (optional `bptt_options`: `warmup_steps`, `capture_critic_update`, `track_episode_stats`, and `graph_chunk_steps` to split long horizons into forward/backward chunk graphs sharing a single graph pool for lower peak VRAM, plus optional `preserve_rng_keys` to preserve device RNG state across post-replay handoffs).
- Combine analytic gradients with on-policy PPO updates on the same rollout using `HybridAPGActorCritic` (`algorithm.name: hybrid_apg`, with `ppo_actor_coef`, `fo_actor_coef`, `ppo_before_fo`, `fo_stop_update`) for update-level hybrid FO+ZO training in both eager and CUDA Graph modes while keeping `APGActorCritic` strictly pure first-order; `target_critic_alpha` and `schedule_critic_learning_rate` are supported across both classes in eager and CUDA Graph modes.
- Use `complete` for short fixed horizons or scheduled variable-horizon tasks where the full graph fits in memory.
- Use `checkpointed_bptt` when you need exact full-horizon gradients with `O(segment_length)` peak graph memory on a replay-capable environment.
- Use `ahac` (`adaptive_truncated_bptt`) for contact-rich `same_step` tasks where stiff impacts or sporadic non-finite adjoints require online chunk cuts and automatic horizon backoff.

```yaml
# Exact full-horizon BPTT in O(segment_length) graph memory
trainer:
  rollout_mode: checkpointed_bptt
  segment_length: 8
  update_horizon: 64
  gradient_accumulation_steps: 1
```

```yaml
# Adaptive-horizon actor-critic (AHAC) with contact cutting
trainer:
  rollout_mode: ahac
  segment_length: 16
  update_horizon: 32
  action_adjoint_max_norm: 10.0
  bptt_options:
    min_segment_length: 2
    contact_metric_key: contact_impulse
    contact_threshold: 5.0
    shrink_factor: 0.5
    growth_step: 1
    max_clipped_fraction: 0.25
```

### Masking, weighting, and return normalization

- **Plain `APG` (`apg`)**: In `complete` and `checkpointed_bptt` modes,
  `done` stops subsequent reward and entropy accumulation for each row. A
  `valid=False` mask zeroes only that step's reward while still advancing the
  discount power. Soft `continuation` and `next_valid` weighting belong to
  `apg_actor_critic`.
- **`APGActorCritic` (`apg_actor_critic`)**: Multiplies per-step rewards and
  terminal bootstraps by running survival weights driven by `valid`, `next_valid`,
  hard termination `~terminated`, and differentiable soft `continuation`. Hard
  termination keeps its final reward and zeroes its bootstrap; time-limit
  truncation bootstraps from `info["terminal_observation"]`. Critic regression
  uses detached inputs, TD(lambda) targets, and positive-weight rows only.
- **AHAC chunk scaling**: When `ahac` cuts a rollout of length `H = update_horizon`
  into variable chunks for `apg_actor_critic`, all chunks share
  `return_horizon=H` (with `accumulation_scale=1.0`) so shrinking the cap or
  cutting on contacts preserves uniform per-step policy-gradient and entropy
  weighting across chunks without amplifying gradients or underweighting short
  contact-cut segments, while `objective_log_scale` keeps the reported
  bootstrapped objective step-weighted.

### Budgets, gradient safety, and replay state

- **Update budgets.** Both `trainer.gym_config` and `trainer.learning_env`
  treat `trainer.iterations` as an absolute attempted-update budget unless
  `trainer.total_timesteps` is explicitly set. `global_step` counts collected
  samples; `num_updates`, `num_successful_updates`, and `num_skipped_updates`
  are reported separately.
- **Action-adjoint stabilization.** Setting `trainer.action_adjoint_max_norm`
  installs a per-environment row-local norm hook: finite rows clip
  independently while non-finite rows are zeroed. Both the threshold and the
  reported `action_adjoint_preclip_mean_norm` /
  `action_adjoint_preclip_max_norm` metrics are evaluated in unscaled
  per-environment return units (decoupled from `num_envs`, `normalize_return`
  horizon averaging, and `gradient_accumulation_steps`) across eager, CUDA
  Graph, checkpointed, and AHAC modes, so a task-calibrated threshold transfers
  unchanged across batch sizes and horizons. Start around `1.0`–`10.0`
  depending on per-step reward scale and check `action_adjoint_preclip_mean_norm`
  , `action_adjoint_clipped_fraction`, and `action_adjoint_dropped_rows`. You can also set
  `trainer.action_adjoint_clip_quantile` (in `[0, 1)`) to bound each row by a
  batch-relative quantile of nonzero finite row norms in both eager and CUDA
  Graph modes (taking the tighter bound when paired with
  `action_adjoint_max_norm`). If clipping drops every row and no
  actor gradient remains, both APG variants skip the optimizer and scheduler
  step so Adam momentum does not drift.
- **Reproducible initialization and seed decoupling.** For differentiable
  algorithms (`apg`, `apg_actor_critic`, `hybrid_apg`), plain `mlp` networks with omitted
  `orthogonal_init` default to `orthogonal_init: true` (`sqrt(2)` hidden gain,
  `0.01` output gain, zero bias; set `orthogonal_init: false` to opt out).
  `trainer.model_seed` and `trainer.rollout_seed` decouple initial policy weight
  sampling from environment/rollout RNG streams; setting `rollout_seed` alone
  anchors policy initialization to `trainer.seed`.
- **Staggered episode progress.** Set
  `trainer.random_initial_episode_progress: true` to draw each environment's
  initial `elapsed_steps` uniformly below `max_episode_steps` after the initial
  (or post-resume) reset so horizon truncations do not synchronize across all
  parallel environments.
- **Checkpointed replay state.** During `checkpointed_bptt`, each block
  snapshots the environment's connected continuous state, discrete counters,
  private reset generator, and the policy's registered module buffers
  (preserving BatchNorm running statistics and spectral normalization vectors),
  then restores the first sweep's final buffers on exit. Built-in
  {class}`~embodichain.learning.rl.normalization.RunningObservationNormalizer` statistics are
  accumulated in `O(obs_dim)` streaming moments during Pass 1. With CUDA
  Graphs, each policy parameter's and active Grad-AdvDR physics leaf's first
  gradient is copied once per update so later blocks can safely reuse the
  graph's output buffers. Hidden mutable state outside the replay contract is
  unsupported.

See the {doc}`RL Python API </api_reference/embodichain/embodichain.learning.rl>`
and {doc}`algorithm reference </api_reference/embodichain/embodichain.learning.rl.algo>`
for programmatic entry points and `DifferentiableRolloutChunk` fields. To plug
in a custom temporal strategy, subclass
{class}`~embodichain.learning.rl.bptt.BPTTStrategy` (implementing `canonical_mode`,
`steps_per_update`, `checkpoint_trainer_config`, `run_update`, and optional
`validate_config` / `validate_env` / `state_dict` / `validate_state_dict` /
`load_state_dict` hooks) and register it with
{func}`~embodichain.learning.rl.bptt.register_bptt_strategy`.

(rl-grad-advdr)=
## Differentiable MuJoCo and Grad-AdvDR

DexUni provides a native C++/CUDA analytic adjoint for rigid-only `pure_mujoco`
scenes. Configure solver and adjoint options under
`physics_config.solver_cfg.adjoint` (accepting a DexSim `MuJoCoAdjointCfg`
instance—with presets `for_rl`, `for_fast_rl`, and `for_verification`—or its
field mapping; see {ref}`dexuni-mujoco-adjoint` for the complete parameter
table), and bind named differentiable physics parameters through
`env.differentiation.params`
({class}`~embodichain.lab.differentiation.DiffPhysicsParamSpec`).

Supported physics parameter groups
({data}`~embodichain.lab.differentiation.DIFF_MUJOCO_PARAM_KEYS`):

- **Scalar per entity (1D):** `body_mass`, `dof_damping`, `actuator_kp`,
  `actuator_kv`, `geom_friction`.
- **Gravity per axis:** use `DiffPhysicsParamSpec("gravity", "z", bounds=(-12.0, -6.0))`
  for a per-world vertical acceleration in m/s². Select axes by `x`, `y`, `z`
  or indices 0, 1, 2. Use `batched=False` for a shared scalar.
- **2-element per entity (2D):** `pair_friction`, `pair_solref`, `geom_solref`.

Key runtime contracts:

- Named overrides patch only the selected rows over the live native parameter
  mapping, so untouched rows and parameter groups retain their gradients.
- Shared parameters (`batched=False`) accept scalar or 2-element tensors
  (optionally with a leading singleton dimension) on both persistent and
  per-step override paths.
- `MuJoCoAdjointCfg` defaults to `mesh_contact_mode="manifold"` (analytic
  convex-hull contact VJP) and `unsupported_pair_policy="warn"`. Pass
  `mujoco_options={"enable_multiccd": True}` for non-plane convex mesh pairs so
  MuJoCo Warp generates multi-point contact manifolds.
- Enabled adjoints automatically align `mujoco_options["njmax"]` up to a
  multiple of 16 so dense constraint arrays share a uniform per-world stride,
  and disable Newton step CUDA Graph capture (`use_cuda_graph=False`) while
  letting the analytic adjoint own its forward graph. Omit `njmax` to let
  DexSim size the constraint budget from scene topology, contact dimensions
  and the friction cone. Check for overflow before setting explicit limits.
  See {ref}`DexUni adjoint capacity settings <dexuni-mujoco-adjoint>`.
- **Validity diagnostics & zero-seed safety.** `FunctionalSolverState.history`
  exposes substep-aggregated `"adjoint_valid"` (`bool[num_envs]`) and
  `"adjoint_invalid_reason"` (`int32[num_envs]` bitmask, decoded via
  `dexsim.engine.newton_physics.decode_adjoint_invalid_reason`);
  `DifferentiableContactView` exposes the same fields (`adjoint_valid`,
  `invalid_reason`). Invalid worlds stay finite in forward stepping and are
  zero-seed safe during backward (masking invalid rows to zero keeps shared
  policy/parameter gradients finite).

To train against difficult combinations of physical parameters, give each
target parameter per-world values (`batched=True`) and finite bounds. Enable
`trainer.adversarial_dr` in the agent recipe. The controller uses the
gradients from the selected BPTT strategy to move a subset of worlds toward
higher policy loss. See the {doc}`Grad-AdvDR guide <adversarial_dr>` for the
update rule, configuration defaults, custom environments, and a comparison
with uniform randomization.

(rl-differentiable-scene-tasks)=
## Implementing a differentiable Gym Scene task

Register a subclass of
{class}`~embodichain.lab.gym.envs.differentiable_env.DifferentiableEnv` with
`@register_env(..., supports_rl=True)` using the standard task layout. Declare
`physics: newton` once, place solver settings in `physics_config`, and select
the functional transition under `env.differentiation`
({class}`~embodichain.lab.differentiation.DifferentiationCfg`):

```yaml
id: DifferentiableHover-v0
physics: newton
headless: true
renderer: no-render
device: cuda:0
num_envs: 16
max_episode_steps: 64
physics_config:
  physics_dt: 0.01
  num_substeps: 2
  requires_grad: true
  solver_cfg:
    solver_type: dexuni
    request_body_acceleration: false
    adjoint:
      enabled: true
      precision: fp32_refined
env:
  sim_steps_per_control: 2
  record_episode_outcomes: false
  episode_context_in_info: false
  differentiation:
    mode: dynamics
    params:
      - {group: body_mass, entity: 0, name: mass, bounds: [0.9, 1.1]}
```

`DifferentiableEnv` owns `reset`, `step`, `detach_state`, and `close`. Declare
`self.single_action_space` in `_setup_robot`, optionally cache joint/body
handles from `self.dynamics_view`
({class}`~embodichain.lab.sim.diff.DifferentiableDynamicsView`) inside
`_setup_differentiation()`, and implement four pure hooks on read-only
functional tensors:

| Hook | Responsibility |
| --- | --- |
| `_setup_differentiation()` | Optional lifecycle hook invoked once after the functional transition is bound and before the initial preview reset. Use it to query `self.dynamics_view` (joint/body addresses, actuator limits, wrench slots, world origins) and allocate task buffers without accessing private solver objects. |
| `_initial_physical_state(ids, rng, base)` | Optional hook returning a full-batch detached `FunctionalSolverState` for randomized initial physical coordinates (use `self.dynamics_view.empty_mujoco_state()` and `_functional_state_from_mujoco` in `dynamics` mode). Returning `None` resets to `base`. |
| `_initial_task_state(ids, rng)` | Return batched task memory for the selected `ids` in selection order using the supplied generator. |
| `_map_action(state, action)` | Map policy actions to named solver inputs while preserving action and state gradients (e.g. `{"target": q_target}` with `controlled_joints`, or `{"wrench": self.dynamics_view.body_wrench_tensor(slot, w)}`). Tasks with `_interval_control = True` instead implement `_map_interval_action(state, action, task, interval)` to vary controls across physics intervals inside one control step. |
| `_observe(state, task)` | Compute the observation tensor or `TensorDict` purely from functional state (`self.dynamics_view.qpos(state)`, `qvel(state)`, `body_poses(...)`, `contacts(state)`) without sampling, mutation, or live simulation reads. Managed dynamics tasks that set `_camera_observations = True` may call `_camera_observation(state)` to append detached rendered sensor outputs (disabling CUDA Graph capture). |
| `_evaluate_transition(previous, action, successor, task)` | Return `(reward, terminated, truncated, next_task_state, info)` with device-local float rewards and boolean flags of shape `[num_envs]`. |
| `_differentiation_signals()` | Optional hook returning extra per-transition `info` signal names exposed on `DifferentiationSpec.signals` (defaults to `{"contact_impulse"}` for `dynamics` with `num_substeps=1`). |

Minimal managed task skeleton (see official demonstration tasks
[differentiable_hover.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/classic_control/differentiable_hover.py),
[force_slide.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/manipulation/force_slide.py), and
[diff_quadruped.py](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/locomotion/velocity/diff_quadruped.py),
plus the benchmark-owned `dynamics` suite under
`extensions/src/embodichain/extensions/benchmarks/model_based_rl/tasks/`
(`diff_peg_insert.py`, `diff_inhand_cube.py`, `diff_bimanual_flip.py`,
`diff_cartpole.py`, `diff_openarm_drawer.py`), all providing paired `shac`
(`use_cuda_graph: true` by default), `ahac`, and `ppo` configs — with
`grad_advdr.yaml` additionally provided on `ForceSlide-v1` — runnable through
`embodichain train-rl` and `embodichain benchmark model-based-rl`):

```python
import gymnasium as gym
import numpy as np
import torch
from embodichain.lab.gym.envs.differentiable_env import DifferentiableEnv
from embodichain.lab.gym.utils.registration import register_env


@register_env("MyDiffTask-v0", supports_rl=True, supports_handwritten_demo=False)
class MyDiffTaskEnv(DifferentiableEnv):
    _supports_replay = True  # Opt in once hooks are deterministic under replay.

    def _setup_robot(self, **kwargs):
        self.single_action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        return self.robot

    def _initial_task_state(self, ids, rng):
        origin = self._executor.initial.physical["body_q"][ids, :3]
        offset = torch.rand((ids.numel(), 3), device=self.device, generator=rng) - 0.5
        return {"target": origin + 0.5 * offset}

    def _map_action(self, state, action):
        force = torch.tensor([0.0, 0.0, 9.81], device=self.device) + 5.0 * action.clamp(-1, 1)
        return {"wrench": torch.cat((force, torch.zeros_like(force)), dim=-1).unsqueeze(1)}

    def _observe(self, state, task):
        return torch.cat((state.physical["body_q"][:, :3] - task["target"], state.physical["body_qd"][:, :3]), dim=-1)

    def _evaluate_transition(self, previous, action, successor, task):
        dist_sq = (successor.physical["body_q"][:, :3] - task["target"]).square().sum(-1)
        reward = -dist_sq - 0.001 * action.square().sum(-1)
        terminated = dist_sq.detach() > 2.25
        return reward, terminated, torch.zeros_like(terminated), task, {}
```

Mode-specific input contracts:

- **`kinematics`**: Works with the default or any non-CHA Newton solver (without an enabled DexUni adjoint). `_map_action`
  returns flattened Newton `{"joint_q": ..., "joint_qd": ...}`; FK runs once
  per control via the owned Warp bridge without stepping dynamics.
- **`dynamics`**: Requires CUDA DexUni with an enabled `adjoint`.
  `_map_action` returns `target` and/or `wrench`. For position-driven
  articulations, declare `env.differentiation.controlled_joints` in policy
  action order so the binding resolves each joint's native position actuator
  and zeroes paired velocity-damping slots automatically (mutually exclusive
  with raw `env.differentiation.actuator_names`, which remains available for
  explicit full-width native actuator ordering). Use `self.dynamics_view`
  ({class}`~embodichain.lab.sim.diff.DifferentiableDynamicsView`) instead of
  reaching into private solver objects.
- **`ndm`**: Requires a functional effort provider exposing `joint_f` (such as
  NeRD), `num_substeps: 1`, and `collision_cfg: null`. `_map_action` returns
  `{"joint_f": ...}`. Match the model export's physical layout and time step.

### Stepping, resets, and lifecycle contracts

- **Isolated functional stepping.** Dynamics and NDM modes call
  `Scene.functional_step(..., publish=False)` once per physics interval for
  `sim_steps_per_control` intervals; the SDK executes its configured
  `num_substeps` inside each interval. Never call `sim.update()` inside a
  functional transition. Normal contact impulses (`info["contact_impulse"]`)
  are aggregated across intervals when `mode == "dynamics"` and
  `num_substeps == 1`.
- **Same-step selective reset.** Finished rows reset inside `step()` via Spawn
  replica names while preserving unselected rows' autograd graphs and exposing
  the full pre-reset graph-connected batch in `info["terminal_observation"]`.
  `detach_state()` severs recurrent gradients across the batch without
  resetting episodes or counters.
- **Checkpoint replay opt-in.** Scene tasks opt into `checkpointed_bptt` by
  setting `_supports_replay = True` once `_initial_task_state`, `_observe`, and
  all task state are verified deterministic under `capture_checkpoint_state` /
  `restore_checkpoint_state`.
- **Capability declarations.** Every bound environment exposes an optional
  immutable {class}`~embodichain.learning.rl.env.DifferentiationSpec`
  (`mode`, `lifecycle`, `step_dt`, `recurrent_grad`, `terminal_batch`,
  `checkpoint_replay`, `physics_params`, `signals`). `DifferentiableTrainer`
  validates compatibility with the selected algorithm, BPTT strategy, and
  Grad-AdvDR before collecting.
- **Model-only lifecycles.** Fixed-horizon imagination environments (such as
  SuperMimic `MotionModelEnv`) declare `lifecycle="fixed_horizon"`, keep
  reference validity (`valid`, `next_valid`) and soft `continuation` masks
  without emitting episode ends, and require `complete` or `checkpointed_bptt`
  with `apg_actor_critic`. Standalone NeRD (`NeRDModelEnv`) uses
  `lifecycle="same_step"` and disables checkpoint replay when configured with
  an external non-restorable reset source.
- **Legacy Warp callbacks.** Omitting `env.differentiation` on a
  `DifferentiableEnv` subclass preserves the original Warp-tape callback
  contract (`FrankaReachApgEnv`) with `lifecycle="deferred"` (manual reset
  after backward); the automatic `DifferentiableCollector` /
  `DifferentiableTrainer` rejects this lifecycle.

(rl-differentiable-checkpoints-scope)=
## Checkpoints, scope, and qualification

- **Checkpoints & resume.** Schema-v2 differentiable checkpoints save and
  strictly validate policy, optimizers, normalizer, BPTT strategy config/state
  (including AHAC's active segment cap), `DifferentiationSpec`, and
  Grad-AdvDR state + resolved parameter bounds + RNG before mutating live
  state. Legacy pre-strategy v2 checkpoints for NeRD and `MotionModelEnv` match
  their historical transition contracts and warn about unverifiable `step_dt`
  and `checkpoint_replay`.
- **Current Scene scope.** Managed functional Gym training requires headless
  `NoRender` isolated Newton rigid scenes (`arena_collision_policy: isolated`)
  without sensors, ordinary manager terms (`actions`, `events`, `rewards`,
  `observations`, `dataset`), recording, distributed training, or trainer
  events.
- **SDK and adjoint boundaries.** The current DexSim backend supports both
  Scene-hosted NeRD and the native CUDA DexUni `pure_mujoco` analytic adjoint
  (`composed` kernel; DexUniCHA requires gradients disabled). Run
  `python -m scripts.ci.check_mujoco_adjoint` to verify the adjoint locally
  (skipped cases fail this check). The adjoint supports dense and sparse rigid
  solves with native MuJoCo contacts and nine named parameter groups.
  Each task exercises only a subset of native solver capabilities.
  See {ref}`dexuni-mujoco-adjoint` for complete parameter and coverage details.

(rl-diff-mujoco-benchmark)=
## Standard differentiable RL benchmark & OOD robustness

Use `scripts/benchmark/rl/differentiable_rl.py` to run reproducible
head-to-head comparisons (`SHAC (CG)`, `SHAC (Eager)`, `AHAC`, `Grad-AdvDR`,
and `PPO`) strictly through the unified `train_from_config` and
`evaluate_episodes` pipeline. Each `(task, algorithm, seed)` run executes in an
isolated subprocess and saves `results.json` plus a Markdown `report.md`:

```bash
# Head-to-head ForceSlide-v1 with 5-regime physics-corner OOD evaluation
python -m scripts.benchmark.rl.differentiable_rl \
  --tasks force_slide \
  --algorithms shac shac_eager grad_advdr ppo \
  --seeds 0 \
  --eval-ood-corners \
  --output outputs/benchmarks/diff_rl_force_slide

# 18-DOF articulated quadruped velocity tracking (CG-SHAC vs Eager-SHAC vs PPO)
python -m scripts.benchmark.rl.differentiable_rl \
  --tasks diff_quadruped \
  --algorithms shac shac_eager ppo \
  --seeds 0 \
  --output outputs/benchmarks/diff_rl_quadruped
```

Reference measurements on an NVIDIA GeForce RTX 5090 (CUDA 13.0, PyTorch 2.11,
`num_envs=64`, `249,856` environment steps, 32 deterministic
evaluation episodes at `eval_seed=777`, `seed=0`):

| Task | Algorithm | Wall (s) | SPS | CG Speedup | Nominal Return (`latest` / `best`) | Nominal Success (`latest` / `best`) | Peak VRAM (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DiffQuadrupedTrack-v1` | `shac` (CG) | 63.3 | 3,949 | **2.37x** | **622.93** | **100.0%** | 57.1 |
| `DiffQuadrupedTrack-v1` | `shac_eager` | 149.8 | 1,668 | 1.00x | 629.65 | 100.0% | 47.3 |
| `DiffQuadrupedTrack-v1` | `ppo` | 99.2 | 2,520 | — | 348.57 | 3.1% | 34.6 |
| `ForceSlide-v1` | `shac` (CG) | 36.0 | 6,941 | **2.50x** | 178.78 / 166.11 | 0.0% / 0.0% (`seed=2`: 184.66 / 87.5%) | 46.4 |
| `ForceSlide-v1` | `shac_eager` | 90.0 | 2,777 | 1.00x | 172.37 / 193.18 | 90.6% / 84.4% | 43.8 |
| `ForceSlide-v1` | `grad_advdr` | 188.5 | 1,326 | — | **201.53 / 210.98** | **87.5% / 90.6%** | 43.8 |
| `ForceSlide-v1` | `ppo` | 40.8 | 6,126 | — | 132.73 / 131.84 | 0.0% / 0.0% | 32.6 |

With `--eval-ood-corners`, `ForceSlide-v1` evaluates every policy at the
nominal parameters (`box_mass=0.8`, `box_friction=0.05`) and all four
parameter-bound corners (`box_mass` in `{0.5, 1.2}`, `box_friction` in
`{0.02, 0.12}`) via `env.set_physics_params(...)` (`seed=0`, `best` checkpoint):

| Algorithm (`ForceSlide-v1`, `best`) | Nominal Return / Success | Mean-Corner Return / Success | Worst-Corner Return / Success | Worst Corner |
| --- | ---: | ---: | ---: | --- |
| `grad_advdr` | **210.98 / 90.6%** | **151.87 / 87.5%** | **72.71 / 81.2%** | `box_mass=1.2, box_friction=0.12` |
| `shac_eager` | 193.18 / 84.4% | 143.71 / 78.9% | 51.52 / 65.6% | `box_mass=1.2, box_friction=0.12` |
| `ppo` | 131.84 / 0.0% | 130.61 / 0.0% | 123.79 / 0.0% | `box_mass=0.5, box_friction=0.12` |

`Grad-AdvDR` improves worst-corner return from `51.52` to `72.71` (`+41%`) and
worst-corner success from `65.6%` to `81.2%` (`+15.6 pp`) over nominal-only
`shac_eager` while also improving nominal return (`210.98` vs `193.18`), whereas
`PPO` fails to solve the 6 N normal-force contact task (`0.0%` across all five
regimes) within the same 250k-step budget. On `DiffQuadrupedTrack-v1`, CUDA
Graph SHAC reaches `100.0%` success (`622.93` return) in `63.3 s`—both `2.37x`
faster than eager SHAC and `1.57x` faster in wall clock than PPO (`348.57`
return, `3.1%` success).

(rl-velocity-comparisons)=
## Velocity tracking comparisons

The benchmark in `scripts/benchmark/rl/diff_locomotion` compares CUDA Graph
SHAC, a single-update SHAC variant, PPO and a local NablaPO implementation
on seven implicit-PD tasks. Separate studies cover explicit actuators, APG,
a residual world model and an Isaac Lab reference.

```bash
pkg=scripts.benchmark.rl.diff_locomotion
python -m "$pkg.experiments.plan" main --task h1_rough --seed 11
```

The plan prints four independent commands. Run DexSim with the velocity
extension from this checkout. From the repository root, set
`export PYTHONPATH="$PWD/extensions/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"`.
The benchmark and the rough-terrain tasks use the same
{doc}`velocity terms </api_reference/locomotion_tasks>`. The benchmark
applies its own reward weights and smoothing. Follow the package `README.md`
to configure assets and check the DexSim adjoint options with
`python -m "$pkg.evaluation.preflight" --check-only`. Append `--execute` to
the plan to run the jobs serially. Use `experiments.compare` with the same
study, task and seed to compute paired scores from the saved curves.
`configs/experiments/README.md` maps the controls to source files and
`SPEC.md` defines the rewards and physical success thresholds.

The `shac_sdk` study varies the output-layer initialization and the critic
used to estimate the return after a short rollout. It keeps the native
CG-SHAC policy update. Run `python -m "$pkg.experiments.plan" shac_sdk
--task g1_37dof_rough --seed 37` to inspect the four commands. The target
critic runs require an SDK with CUDA Graph support for `target_critic_alpha`.
See the SDK comparison in `configs/experiments/README.md` for the tested
revision and isolated setup. In the same worktree, `shac_combined` compares
the modified SHAC update with and without the target critic on G1 rough
and Go2 flat. Existing studies keep their original settings.

The YAML files under `configs/tasks/` select robot and terrain IDs. Use
`config.load_task_configs("batch1_implicit_pd")["tasks"]` to inspect the
expanded parameters. The DexSim evaluator uses balanced episode allocation
to score only the first episode in each scene. When comparing saved policies,
match the precision
and contact ordering recorded by `evaluation.eval_policy`.

(rl-apg-pointmass)=
## Examples and evaluation

| Example | Host & transition | What to run |
| --- | --- | --- |
| **Model-Based RL Suite (`dynamics` track)** | Gym `DifferentiableEnv` (`dynamics` DexUni analytic adjoint): official demos `ForceSlide-v1`, `DiffQuadrupedTrack-v1` plus benchmark tasks `DiffPegInsert-v1`, `DiffDexInHandCube-v1`, `DiffBimanualFlip-v1`, `DiffCartPole-v1`, `DiffOpenArmDrawer-v1`. | Launch shared `agents/{shac,ahac,ppo}.yaml` (plus `agents/grad_advdr.yaml` on `ForceSlide-v1`) via `embodichain train-rl --config ...`, or run `embodichain benchmark model-based-rl run --suite dynamics_standard` (legacy shim: `scripts/benchmark/rl/differentiable_rl.py`). |
| **DifferentiableHover** | Gym `DifferentiableEnv` (`kinematics` FK velocity and `dynamics` DexUni force + Grad-AdvDR). | Launch `apg.fk.yaml` or `apg.yaml` in {ref}`Differentiable Gym launch <rl-training-launch>`. No extra robot assets required. |
| **PointMass** | Lightweight `learning_env` (analytic equations). | Compare `apg.yaml`, `apg_actor_critic.yaml`, and `ppo.yaml` on the same dynamics in {ref}`PointMass recipes <rl-training-launch>`. |
| **NeRD CartPole** | Lightweight `learning_env` or Scene `ndm` provider (`NeRDTransition`). | Set the recipe checkpoint to a matching export and run `learning/nerd train-policy` as shown in the {doc}`NeRD guide </resources/models/neural_dynamics/nerd>`. |
| **G1 / H1 + RWM** | Measured simulation with a frozen model during each policy rollout. | [Motion tracking on Unitree G1 and DexForce H1](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/motion_tracking/README.md) walks through replay collection, world-model fitting, APG Actor-Critic updates, and physical evaluation. |

The G1 and H1 tracking presets enable
`env.extensions.motion_tracking.reference_displacement`. Physical and
predicted rollouts both express future reference positions in the current
reference frame for the actor. The critic uses the robot frame. Orientation
targets remain relative to the robot in both paths. Set the option to
`false` for the original actor input that requires robot XYZ. Evaluation uses the observation settings in the checkpoint. Resume checks these settings against the selected deployment.

(rl-apg-evaluation)=

- **Model prediction.** Replay recorded controls open loop from the same
  initial states and compare predicted versus measured trajectories across
  rollout horizons.
- **Policy performance.** Evaluate saved policies closed loop in an independent
  `same_step` environment. For differentiable Gym runs, headless
  `embodichain eval-policy <run>` inherits the saved Gym renderer
  (`no-render`) unless overridden. Fixed-horizon model environments must be
  evaluated in their corresponding physical task rather than an episode-count
  evaluator.

Use `evaluate_world_model.py` for G1 model prediction and
`evaluate.py` for closed-loop evaluation on either robot. The
[NeRD policy benchmark](https://github.com/DexForce/EmbodiChain/blob/main/scripts/benchmark/rl/nerd_policy.md)
also evaluates trained policies against matched analytical physics.
