# RL training, evaluation and extension

Read this when the request needs these details. [Topic overview](rl-learning.md).

## Training and Evaluation Lifecycle

The standard trainer repeats:

1. start and collect a rollout;
2. update the algorithm;
3. log train metrics;
4. evaluate when the configured step boundary is reached;
5. save periodic and best-evaluation checkpoints.

Evaluation uses an independent environment and
`evaluate_episodes()`. It counts completed asynchronous episodes, reports
terminal metrics, temporarily switches the policy to evaluation mode, and
restores its prior mode.

Checkpoints include policy parameters, trainer and complete-rollout counters,
best-evaluation state, observation-normalizer state when enabled, and optimizer
or LR-scheduler state when present. Schema v2 also stores compatibility metadata
and rank-local RNG/normalization state; GRPO includes its fixed KL reference.
Both trainers expose `load_checkpoint(path, resume_scheduler="restore")`.
CLI `--resume` selects a file or `latest/best` from `--run`; the source and new
output run remain separate. Selectors follow the exact manifest entry, fail when
the entry or its file is missing, and never fall back to another checkpoint.
Training selection defers unrelated file existence checks through
`RunManifest.load(check_files=False)`; default manifest loading still validates
every referenced file for evaluation. Schema-v2 files restore independently of
source-run snapshots and historical checkpoints. Resume keeps the historical
best score but does not copy its file: the new run gets a best entry only after
an evaluation improves that score.
Budgets are absolute targets and environments start
fresh episodes. `restore` keeps the saved LR horizon; `restart` preserves
optimizer momentum and binds the configured curve to remaining updates.
Zero-ending linear curves cannot resume beyond their horizon in restore mode.
The loader checks semantic and structural compatibility before updating state,
including effective APG rollout, gradient-accumulation and action settings.
CLI and Python API checkpoints interoperate; absent shared CLI context or older
v2 APG settings produce a warning while available runtime metadata is checked.
Variable-horizon APG transition budgets use the actual update count to check
an explicit restored LR horizon.
Legacy standard/APG-v1 files restore available fields and report missing metadata
or RNG. `checkpoint.py` owns shared validation and atomic persistence.
Optional environment training state uses the same v2 file and is collected per
rank. Environments implement `get_training_state`, side-effect-free
`validate_training_state`, and `load_training_state`; validation runs before
learning state changes, and restoration precedes the fresh episode reset.
Missing state in older files produces a warning for environments with these
hooks. G1 Rough uses them for terrain assignments and its task generator,
requiring the original terrain map and per-rank environment count. Its first
reset preserves the restored assignments; physical episodes still restart.
Configuration snapshots are frozen from loaded data on the first save; later
saves update the run manifest without rewriting those snapshots. Final saves
reuse the current update's periodic or best checkpoint. Subsequent saves and final
reuse verify the previous saved file and active run manifest references; missing
artifacts raise errors instead of being recreated. Unreferenced historical files
are not required. Interrupted updates retain
the previous complete checkpoint. Evaluation reuses the frozen training
normalizer without updating its statistics.

`trainer.seed` seeds Python, NumPy, Torch, CUDA, and Warp before environment
construction. Set `trainer.torch_deterministic: true` when a reference run
also requires deterministic PyTorch algorithms.

Complete APG mode resets before every independent microbatch and preserves one
graph across the entire environment-provided horizon. It masks rewards after
the first done, applies the rollout's objective scale, and averages
`gradient_accumulation_steps` full trajectories before one optimizer step. It
never shortens a scheduled horizon to satisfy `total_timesteps`; without an
explicit timestep budget, CLI `iterations` maps to an exact optimizer-update
budget.

Programmatic `APG.accumulate_complete_rollout()` also accepts a graph-connected
`terminal_value` per environment. It contributes with the full-horizon discount
only to rows without a hard termination or truncation. The caller owns value
fitting, freezing estimator parameters while retaining state gradients, and any
soft survival multiplier. The common trainer does not fit a value function
automatically.

Complete mode can clamp actions to the environment space and install a
per-environment action-adjoint norm hook. Non-finite adjoint rows are zeroed;
finite rows are clipped independently with an overflow-safe norm. APG also has
a pre-clip policy-gradient safety limit that skips unsafe updates.
PPO supports adaptive learning rates from Gaussian KL, clipped value loss,
configurable minibatch counts, and optional action-mean bounds. Adaptive KL
scheduling cannot be combined with `algorithm.cfg.lr_scheduler`. The actor and
critic can maintain independent observation statistics in
`models/normalizer.py`; collection updates these buffers and evaluation keeps
them frozen. A restored policy must use the original normalization settings.
Time-limit truncations bootstrap rewards with the value stored for the
transition before GAE masks the episode boundary.
See the [PPO configuration options](../../../docs/source/overview/rl/config.md)
for the public configuration fields.

`Trainer` increments `num_updates` after each algorithm update.
`trainer.save_frequency_updates` enables saving at update intervals. An
explicit positive `save_freq` additionally enables saving by environment steps.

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
empty valid set leaves parameters and optimizer momentum unchanged. Evaluate
with the frozen training normalizer.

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

The Sharpa example's `_native_checkpoint.py` owns synchronous file persistence,
model/replay pairing checks and resume provenance; `native_full.py` owns the
fresh simulator and collection schedule. A resumed run uses saved learning
settings and rejects changed physical sources or adapter snapshots.

The Sharpa native `reference_host` example retains full learning batches and
capacity, constructs only a small unused GPU replay during learner setup, then
uses the host store. PyTorch's nonreentrant checkpoint wrapper recomputes only
the world-model MLP, preserving state-dict keys and optimizer parameter identity.
It is an eager, single-threaded research path; it does not add distributed
training or asynchronous shared-buffer ownership.
