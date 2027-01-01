# RL training, evaluation and extension

Read this when the request needs these details. [Topic overview](rl-learning.md).

## Training and Evaluation Lifecycle

The standard trainer repeats:

1. start and collect a rollout;
2. update the algorithm;
3. log train metrics;
4. evaluate when the configured step boundary is reached;
5. save periodic and best-evaluation checkpoints.

The training entry owns its acquired environments, writer, tracking run and
process group from construction onward, including initialization failures.
`runtime.py` protects environments until a `PolicyRuntime` is returned; its
caller then owns `close()`. Cleanup runs in reverse acquisition order and keeps
an existing error intact. A writer flush failure on otherwise successful exit
still propagates. Existing W&B runs and distributed process groups are borrowed:
the entry neither reinitializes nor closes them. Simulator cleanup does not exit
the host process.

Evaluation uses an independent environment and
`evaluate_episodes()`. It counts completed asynchronous episodes, reports
terminal metrics, temporarily switches the policy to evaluation mode, and
restores each submodule's prior mode through its `train()` lifecycle, including
frozen normalization layers and custom inference-weight transformations.
The viewer adapter captures these modes at setup and restores them once on close.

`Trainer(event_cfg=..., eval_event_cfg=...)` attaches each phase to its own
environment through `add_events()` before the collector's initial reset.
The host owns startup, interval and reset execution; the trainer
does not execute these terms a second time. Enabled event declarations require
this host lifecycle, including for interval-only events; plain vector environments
accept empty or disabled declarations without an event API. Host reset owns event
state at collector construction, full-rollout resets and checkpoint resume.
Before and after evaluation (including failure), the trainer
uses `flush_recordings()` to discard unfinished frames and wait for committed
videos, leaving recorders open for the next evaluation. See the
[camera lifecycle contract](../manager-functor/manager-functor.md#camera-recording).
The launcher resolves train and active eval camera demand before creating the
first World. Direct Python callers must likewise select rendering before adding
camera events. Phase event names must not collide with task event names.

### Checkpoints and resume

Checkpoints include policy parameters, trainer and complete-rollout counters,
best-evaluation state, observation-normalizer state when enabled, and optimizer
or LR-scheduler state when present. The loader requires schema v2 with complete
compatibility metadata and rank-local RNG/normalization state; GRPO includes its
fixed KL reference. Older schemas and incomplete required metadata are rejected
before model mutation; missing fields are not filled from defaults.
Both trainers expose `load_checkpoint(path, resume_scheduler="restore")`.
CLI `--resume` selects a file or `latest/best` from `--run`; the source and new
output run remain separate. Selectors follow the exact manifest entry, fail when
the entry or its file is missing, and never fall back to another checkpoint.
Training selection defers unrelated file existence checks through
`RunManifest.load(check_files=False)`; default manifest loading still validates
every referenced file for evaluation. Current schema-v2 files restore independently
of source-run snapshots and historical checkpoints. Resume keeps the historical
best score but does not copy its file: the new run gets a best entry only after
an evaluation improves that score.
Budgets are absolute targets and environments start
fresh episodes. `restore` keeps the saved LR horizon; `restart` preserves
optimizer momentum and binds the configured curve to remaining updates.
Zero-ending linear curves cannot resume beyond their horizon in restore mode.
The loader checks semantic and structural compatibility before updating state,
including effective APG rollout, gradient-accumulation and action settings.
Native CLI training-event declarations, including execution order, also
participate in this check; generated run output paths and evaluation-only event
settings do not. New native files record even an empty training-event mapping.
Legacy native v2 files missing this field require their source run manifest and
matching train/Gym snapshots to recover the original declarations before checking
compatibility. They must remain inside that source run for the first resume;
missing or mismatched evidence is rejected before learning state changes, even
when the current configuration has no events. Saving after migration produces a
self-contained checkpoint. Current settings never fill missing historical events.
CLI and Python API checkpoints interoperate; absent shared CLI context produces
a warning while available runtime metadata is checked.
Variable-horizon APG transition budgets use the actual update count to check
an explicit restored LR horizon.
`checkpoint.py` owns shared validation and atomic persistence.
Optional environment training state uses the same v2 file and is collected per
rank. Environments implement `get_training_state`, side-effect-free
`validate_training_state`, and `load_training_state`; validation runs before
learning state changes, and restoration precedes the fresh episode reset.
Every checkpoint includes a per-rank environment-state list; stateless
environments store `None`. G1 Rough uses these hooks for terrain assignments and
its task generator,
requiring the original terrain map and per-rank environment count. Its first
reset preserves the restored assignments; physical episodes still restart.
Configuration snapshots are frozen from loaded data on the first save; later
saves update the run manifest without rewriting those snapshots. Final saves
reuse the current update's periodic or best checkpoint. Subsequent saves and final
reuse verify the previous saved file and active run manifest references; missing
artifacts raise errors instead of being recreated. Unreferenced historical files
are not required. Interrupted updates retain the previous complete checkpoint.

### Update semantics

`trainer.seed` seeds Python, NumPy, Torch, CUDA, and Warp before environment
construction. Set `trainer.torch_deterministic: true` when a reference run
also requires deterministic PyTorch algorithms.

Complete APG mode resets before every independent microbatch and preserves one
graph across the entire environment-provided horizon. It masks rewards after
the first done, freezes observation statistics through backward, applies the
rollout's objective scale, and averages `gradient_accumulation_steps` full
trajectories before one optimizer step. A scheduled horizon remains complete
even at the `total_timesteps` boundary. Checkpointed replay restores registered
policy buffers at every block entry and retains the first sweep's final state.
CUDA graph steps can reuse backward output storage. Checkpointed BPTT copies
each parameter's first accumulated CUDA gradient into independent storage
before starting the next block. Unused parameters keep `grad=None`.
Segmented and AHAC strategies collect one horizon per attempt regardless of
`gradient_accumulation_steps`.

On both CLI routes, `iterations` budgets attempts unless `total_timesteps` is
explicit. `global_step` counts samples and `num_updates` counts attempts.
The summary exposes `num_successful_updates` and `num_skipped_updates`.
Older checkpoints have no historical skip count and start it at zero.
In-process evaluation preserves the training process's random streams.

Grad-AdvDR validates the full parameter mapping, bounds, counter and seeded
generator before loading model or optimizer state. Pre-strategy v2 NeRD
and MotionModelEnv files use their class-specific historical contract and
warn about missing timestep and replay evidence. Current declarations must
match exactly.

Plain APG uses the same reward mask for complete and checkpointed rollouts.
An invalid row skips its current reward but still consumes a discount step.
Only `done` stops subsequent rewards. Soft survival and successor validity
weighting belong to APG Actor-Critic.

Programmatic `APG.accumulate_complete_rollout()` also accepts a graph-connected
`terminal_value` per environment. It contributes with the full-horizon discount
only to valid final rows without a hard termination or truncation. The caller owns value
fitting, freezing estimator parameters while retaining state gradients, and any
soft survival multiplier. The common trainer does not fit a value function
automatically.

Differentiable rollouts can clamp actions to the environment space and install
a per-environment action-adjoint norm hook. Non-finite adjoint rows are zeroed;
finite rows are clipped independently with an overflow- and underflow-safe
norm. Algorithms set `BatchedGradientNormStats.row_loss_scale` (and the CUDA
Graph runner passes the matching static scale) before backward so
`action_adjoint_max_norm` and reported pre-clip norms stay in unscaled
per-environment return units—invariant to `num_envs`, `normalize_return`
horizon averaging, and `gradient_accumulation_steps`. If every
adjoint row was discarded and no other actor gradient remains, skip optimizer
and scheduler steps. AHAC shortens the next segment cap for nonfinite rows,
including mixed batches. A nonfinite contact metric triggers a cut when
threshold checking is enabled. APG also has a pre-clip gradient safety limit.
Eager and CUDA Graph rollouts (monolithic and split-graph) can additionally
bound each row by a quantile of the batch's usable row norms with
`action_adjoint_clip_quantile`; when both limits are active, the smaller one
applies. `APGActorCritic` stays strictly pure first-order and supports a slowly
updated target critic (`target_critic_alpha`, saved with algorithm state), optional FO KL trust-region
control (`fo_desired_kl`, cosine-annealed via `fo_desired_kl_final`, and
`fo_kl_hard_limit`, preserving multi-group LR ratios for optimizers like `muon`),
and critic LR scheduling tied to the actor scheduler
(`schedule_critic_learning_rate`) in both eager and CUDA Graph modes.
Update-level hybrid FO+ZO training lives in the dedicated subclass
`HybridAPGActorCritic` (`algo/hybrid_apg.py`, registered as `hybrid_apg`,
sharing PPO surrogate/KL helpers with `ppo.py` via `algo/common.py`) with
`ppo_actor_coef`, `fo_actor_coef`, `ppo_before_fo`, `fo_stop_update`, and
`critic_follow_ppo_lr`. Setting `bptt_options.graph_chunk_steps` splits CUDA
Graph capture into per-chunk forward and reverse backward graphs sharing one
graph memory pool to reduce peak VRAM on long horizons or high-DOF scenes;
interior chunk boundaries run inside `env.checkpoint_replay()` and
`fo_stop_update` skips backward-graph replay once first-order updates stop.
Differentiable algorithms (`apg`, `apg_actor_critic`, `hybrid_apg`) default
omitted MLP `orthogonal_init` to `True` (`sqrt(2)` hidden, `0.01` output, zero
bias); `trainer.model_seed` and `trainer.rollout_seed` decouple policy weight
initialization from environment/rollout RNG (varying `rollout_seed` alone keeps
policy initialization anchored to `trainer.seed`).
PPO supports adaptive learning rates from Gaussian KL, clipped value loss,
configurable minibatch counts, and optional action-mean bounds. Adaptive KL
scheduling cannot be combined with `algorithm.cfg.lr_scheduler`. For multi-group
optimizers such as `muon` (built via `embodichain/learning/optim/` with
policy `_optimization_modules()` separating sibling actor/critic/encoder/decoder
trees so input/output heads remain on Adam/AdamW), adaptive KL scales groups
proportionally to preserve configured LR ratios and `resume_scheduler="restart"`
restores each group's configured LR. The actor and
critic can maintain independent observation statistics in
`models/normalizer.py`; these stay frozen through collection and PPO epochs,
then update for the next rollout. Evaluation keeps them frozen. A restored
policy must use the original normalization settings.
Time-limit truncations bootstrap rewards with the value stored for the
transition before GAE masks the episode boundary.
See the [PPO configuration options](../../../docs/source/api_reference/embodichain/embodichain.learning.rl.algo.rst#ppo-training-options)
for the public configuration fields.

`Trainer` increments `num_updates` after each algorithm update.
`trainer.save_frequency_updates` enables saving at update intervals. An
explicit positive `save_freq` additionally enables saving by environment steps.
`trainer.random_initial_episode_progress` (off by default) draws the elapsed
step count of every training environment below the time limit after the
collector's initial reset and after the reset that follows `load_checkpoint`,
so the time limits do not fall on the same step in all environments. It writes
the environment's `elapsed_steps` tensor and is rejected with an algorithm
that resets every rollout.

On the simulator path, distributed mode initializes NCCL, assigns one CUDA
device per local rank, wraps the policy in
`DistributedDataParallel`, aggregates step and episode statistics, and
keeps logging, evaluation, and checkpoint ownership on rank zero.
Because action evaluation calls the underlying policy, algorithms explicitly
average gradients before clipping and stepping; adaptive PPO uses global KL.
GRPO removes post-terminal transitions before shuffling when
`truncate_at_first_done` is enabled. Distributed GRPO weights losses and metrics
by valid transition counts and keeps all ranks in the same optimizer steps;
a rank with an empty local tail still joins gradient reduction for other ranks.
All ranks participate in checkpoint operations and error synchronization.
Resume requires the same world size and restores each rank's RNG and local
normalization statistics alongside common policy/optimizer state.
Differentiable algorithms and lightweight learning environments do not
currently support this distributed path.

## Execution and storage boundaries

`SyncCollector` owns standard transition writes. Native `EmbodiedEnv` lends only
previous action/done views through a private collection scope; it does not bind
the learner TensorDict or advance a training cursor. The scope covers reset,
steps and bootstrap, releases borrowed views on failure, and restarts reward
history each rollout. Legacy environments and explicitly bound recording
buffers retain `set_rollout_buffer` and their environment-side writer. Expert
episode storage remains separate. The [Gym execution contract](../env-framework/execution.md)
owns pre-reset return-value preservation and episode metadata.

When a finite terminal value is unavailable, timeout bootstrapping retains the
current-state value fallback. Collection clears stale terminal values even when
callers reuse a raw TensorDict without `Buffer.start_rollout`.

Policies own an optional private `_training_input_spec()` contract declaring
consumed transition fields and whether action evaluation mutates inputs.
`algo/common.py` resolves it once per update, merges algorithm-owned fields and
selects before flattening/minibatch gathers without identifying concrete policy
classes. GRPO includes its KL reference policy's fields; any undeclared consumer
retains the full payload. Field selection and reference-target copying are
independent guarantees. Built-in policy declarations guard subclass/instance
and auxiliary overrides; custom policies default to full payload and defensive
target copies unless explicitly opting in. Declarations are read afresh each
update, and transition-derived `next_value` keeps its existing precedence.
The same declaration identifies observation fields consumed by post-update
normalization. Disabled built-in normalizers skip preparation; custom updater
overrides retain the complete flattened observation payload.
Actor/critic observations, auxiliary labels and adaptive-KL parameters remain
aligned. PPO's public `compute_losses()` detaches reference likelihoods, returns,
values and advantages; custom auxiliary overrides retain defensive target
snapshots. This contract does not make arbitrary auxiliary input mutation safe.
PPO and GRPO accumulate reporting metrics on device until the update ends.
Adaptive learning-rate decisions and non-finite-gradient checks remain at their
existing optimizer boundaries.
PPO reads parameter groups afresh and deduplicates shared parameters each call.
Each group uses sequential native gradient clipping, and non-finite gradients
reject the optimizer step.

`Trainer` snapshots per-step metric means and episode completions on device,
then transfers them at the rollout boundary or on collection failure.
Failure flushing preserves the collection exception and excludes unwritten slots.
Sink errors after successful collection do not prevent consuming the rollout.
TensorBoard/W&B still receive each step's tags and recorded global step; this is
deferred reporting, not temporal averaging. Completed episodes retain step-then-row
order and bounded history.
Distributed ranks exchange only new completions at each rollout boundary;
rank zero merges them in step, rank, then row order into one bounded window.
Other ranks retain local histories. Metric steps use the summed environment
count across ranks rather than the pre-rollout global counter.
Failed distributed collection flushes only local records, without collectives;
metrics use the last synchronized global step because the global advance is unknown.
`DifferentiableTrainer` batches built-in CUDA episode statistics in bounded
chunks, flushing by the collection boundary and on collection failure. Completed
episodes retain step-then-row order and integer-length precision; CPU and custom
step callbacks keep immediate reporting. Action-adjoint diagnostics transfer
together after backward without moving gradient-safety decisions.
Both trainers share scalar sink writes and evaluation score comparison in
`embodichain/learning/rl/_trainer_reporting.py`; their callers retain history,
rank filtering, distributed reduction, scheduling and checkpoint ownership.
Native TensorBoard combines a step's prepared float scalars into one event:
tag/value/step/order remain intact, while walltime and partial-I/O failure
granularity follow that event. Custom scalar writers retain individual calls.
Collection suppresses sink errors; update/evaluation reporting propagates them.
A failed native submission is never replayed because it may already be queued.

`utils/helper.py` owns observation-group resolution for both public flattening
helpers and standard collection's snapshots into owned rollout slots. Both paths
preserve configured group ordering, sorted nested leaves and grouped dtype
promotion. Flattening without a destination may return borrowed storage for one
tensor leaf.
Differentiable collection clones retained initial/current/successor observations
before environment buffer reuse. Inference preparation also owns a snapshot
because custom transforms and
normalizers may modify their inputs in place.

The differentiable collector uses a private built-in sampling path that retains
actions and entropy without storing unused likelihood/value outputs. Critic
observation preparation, normalization and forward still run with the original
grad mode to preserve state, RNG and custom hooks; unused value graphs are
released after sampling. Public `get_differentiable_action` keeps full outputs,
and custom sampling overrides use that public path. APG actor-critic freezes
critic statistics during collection and evaluates values for fitting at its own
update boundary.
APG batches CUDA reporting scalars at each segment's existing pre-backward
boundary and combines ordinary same-device gradient finite checks into one
host read. Every segment still backpropagates and validates before the next;
an invalid accumulation window discards subsequent gradients. Other gradient
layouts/devices retain sequential checks.

## Official Examples

| Example | Environment path | Config location |
|---------|------------------|-----------------|
| CartPole | registered simulator Gym env | `extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/cart_pole/agents/` |
| PushCube | registered simulator Gym env | `extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/agents/` |
| PointMass PPO | registered lightweight env, standard rollout | `extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/point_mass/agents/ppo.yaml` |
| PointMass APG | differentiable lightweight env | `extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/point_mass/agents/apg.yaml` |
| Newton planar reach | experimental differentiable FK reference | `embodichain/learning/rl/experimental/newton/` |

`PointMassRL` is the reference environment for comparing standard and
differentiable training over the same task dynamics. The Newton planar-reach
example is an experimental gradient reference, not a general simulator task.

## Extension Points

### Add an Algorithm

1. Implement a `BaseAlgorithm` subclass and config under `algo/`.
2. Declare the correct `RolloutKind`.
3. Register the config/class pair in `algo/__init__.py`.
4. Add focused algorithm, routing, and rollout-contract tests.

`PPO.compute_losses(batch)` evaluates a prepared transition minibatch without
an optimizer, LR-scheduler or observation-statistics update. Its named scalar
components are unweighted; `total` applies the configured coefficients.
Supply rollout-normalized advantages unless per-minibatch normalization is
enabled. `update()` shares the loss computation and retains its own GAE,
sampling, adaptive-KL scheduling and optimization boundaries.

### Add a Policy

1. Implement the `Policy` contract under `policies/`.
2. Register it with `register_policy` from `embodichain.learning.rl.policies`.
3. Ensure its outputs satisfy every intended algorithm.
4. Provide graph-preserving sampling if used with differentiable rollouts.

### Add a Lightweight Environment

1. Implement `LearningEnvProtocol`, or `DifferentiableEnvProtocol` for APG.
2. Register the factory with `@register_learning_env`.
3. Ensure finished rows auto-reset while returning terminal reward/done with
   the next initial observation.
4. For variable complete APG rollouts, implement
   `ScheduledDifferentiableEnvProtocol` and return the full non-truncated horizon.
5. Expose `observation_normalize_mask` when semantic dimensions must remain
   raw during normalization.
6. Add an official config under
   `extensions/src/embodichain/extensions/tasks/configs/tasks/<domain>/<task>/agents/` when it is a
   bundled task.

Use `check_learning_env(factory)` offline with a fresh environment factory to
check sampled tensor shapes, dtypes, devices and supplied terminal metadata.
The checker closes its environment and restores caller global RNG states;
CUDA states are restored only if CUDA was already initialized. It does not run
inside training or prove autograd correctness, missing bootstrap data, or episode
boundaries absent from the sampled steps.

Use `add-task-env` for simulator-backed task environments and
`manager-functor` for their observation, reward, event, and action
components.

## Actor-critic gradients

APG Actor-Critic retains derivatives through critic inputs while freezing critic
parameters/statistics during actor collection and backward. Terminal-value
gradients, detached lambda-return regression and a separate critic optimizer
have disjoint parameter groups. Task-data masks stay detached.

Optional `update_critic_normalization` runs after actor backward and before
lambda targets; default leaves statistics unchanged. Weighted current states
and valid bootstrap successors contribute, while complete-rollout post-terminal
suffixes do not. Critic minibatches contain only positive-weight samples. An
empty valid set leaves parameters and optimizer momentum unchanged.

## Experimental host replay

`learning/rl/experimental/_host_replay.py` owns a private synchronous transport
boundary around CPU replay storage. The wrapped sampler retains window, mask
and history rules; only transition/sample transfers move data. Returned device
samples own storage independently of subsequent host writes, with dtypes
preserved and gradients detached. Host sampling uses CPU RNG; it does not
preserve a prior CUDA sampling stream.

Its private ring-checkpoint helpers borrow CPU tensors for synchronous saving
and validate capacity, fields, dtypes and cursor metadata before restoring owned
storage. The caller serializes writers, pairs replay with model/RNG receipts,
and closes sampler sequences across simulator restarts. Restoring replay alone
does not restore the physical trajectory or justify exact-resume claims.

The [Sharpa example](../../../examples/learning/sharpa_inhand/README.md) owns
resource profiles and resume requirements. Its `_native_checkpoint.py` owns
synchronous persistence, model/replay pairing checks and resume provenance.
