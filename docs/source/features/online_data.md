# Online Data Streaming

ODS supplies owned, causally aligned training batches from continuously
generated trajectories through a bounded shared CPU cache (L1). The producer and
learner can run independently; explicit provenance and optional per-trajectory
delivery budgets make data use auditable. Shared APIs live in
`embodichain.data_pipeline` and do not depend on a particular learner or task.

For a fixed collection target, measured episode checks and a dataset you
can inspect later, use the {doc}`/overview/generative_sim/expansion_engine`.

Start with the {doc}`online BC lab </tutorial/advanced/ods>` to watch a simulator feed a learner, or try the [raw sampling example](#runnable-examples).

```{raw} html
:file: ../_static/ods/ods-architecture-animated.svg
```

*Animated ODS overview (<a href="../_static/ods/ods-architecture-animated.svg" target="_blank" rel="noopener">open full-size SVG</a>).
Left (**a**): asynchronous simulation collection (`G0`, `G1`, `G2`) overlaps
supervised learner updates, with optional DAgger policy snapshot refreshes.
Right (**b**): four repeating phases—**(1)** publish complete grouped rollouts
into the shared **L1** CPU cache, **(2)** stream owned batches to the learner,
**(3)** retain selected windows (FIFO) or commit immutable DAgger shards with
read-through **L2** LRU caching before protected slot reuse, and **(4)** update
the policy and refresh snapshots.*

| Component | Responsibility |
| --- | --- |
| `OnlineDataEngine` | Own the simulation producer, shared storage, publication, locked selection/copy and optional live sampling ledger. |
| `BatchSource` adapters | Present live, resident tensor and numeric LeRobot data under one explicit schema/context contract. |
| `SequenceDataset` | Iterate causal contexts from a source; the caller owns production, loading, retry and refill. |
| `OnlineDataset`, `ChunkSizeSampler` | Preserve item/batch chunk iteration and dynamic chunk lengths. |
| `configure_ods()` | Calculate bounded reuse, cache and pacing/refill targets from measurements and a versioned profile; the host applies the plan. |
| `ODSFlowController` | Apply an optional measured plan to a caller-managed manual engine: explicit refill, bounded waits, lifecycle draining and batch-start pacing. |

## Guides and ownership

```{toctree}
:maxdepth: 1
:hidden:

ods/architecture
ods/configuration
```

- [Architecture and data flow](ods/architecture.md) covers process structure,
  [L1 and L2 cache handoffs](ods/architecture.md#l1-and-l2-caches), and
  online/offline routes.
- [Throughput configuration](ods/configuration.md): rate units, reuse profiles,
  cache/rate limits, consumer responsibilities and runtime verification.
- [Dataset/source architecture](https://github.com/DexForce/EmbodiChain/blob/main/docs/architecture/dataset-loading-design.md):
  public schemas, source ownership and implementation boundaries.
These guides own reusable ODS behavior. Task-specific parameters, checkpoint
results and historical validation remain with their examples.

---

## OnlineDataEngine

The engine owns live production and publication. The training process chooses
when to consume data, request manual refill and stop production. The engine
does not own an optimizer or infer when a policy has learned the task.

### Configuration and recorded-action meaning

The engine preserves expert-controller recording by default. Policy requests
have a separate schema and may have a different width from both robot state
and expert commands.

| Setting | Meaning |
| --- | --- |
| `gym_config`, `gym_config_path` | Loaded declaration or source JSON/YAML path; choose one. Relative components resolve from the source file. |
| `episode_runner` | Optional `module:function` owning episode reset, execution and qualification; returns `DemoEpisodeResult`. |
| `state_dim` | Stored robot proprioception width. |
| `action_dim` | Optional stored action width; omitted values preserve the historical `state_dim` width. |
| `action_semantics` | `"expert_controller_command"` by default, or explicit `"policy_request"`. |
| `action_contracts` | Ordered ActionManager contract IDs; required with an explicit `action_dim` for policy-request recording. |
| `refill_policy` | `"sample_threshold"` by default, or owner-requested `"manual"` refill. |
| `episode_sample_budget`, `episode_sample_hard_limit` | Optional per-source delivered-chunk budget and its configuration ceiling; supply both positive values or omit both. |
| `include_provenance` | Add numeric frame identity and publication timestamps to sampled tensors. |
| `lifecycle_event_capacity` | Optional bounded publication/eviction log; the owner must drain an enabled log during production and waits. |
| `shutdown_timeout` | Finite, positive graceful-close wait in seconds; defaults to `5.0`. |

For an environment with six relative EEF dimensions followed by one normalized
parallel-gripper dimension, select the request schema explicitly:

```python
from embodichain.data_pipeline.engine import OnlineDataEngineCfg

cfg = OnlineDataEngineCfg(
    gym_config=your_gym_cfg,
    state_dim=9,
    action_dim=7,
    action_semantics="policy_request",
    action_contracts=("eef_pose.relative@1", "gripper.parallel@1"),
    refill_policy="manual",
    include_provenance=True,
)
```

Before generating transitions, the worker checks the live rollout semantics,
proprioception/action widths, ordered contracts, contiguous term slices and
controlled-joint order. It selects the environment's
`rollout_action_semantics` accordingly. Explicit policy recording preserves raw
requests through ActionManager processing, requires finite floating values
within the action-space bounds, and works without a DatasetManager. A
position-only expert with `expert_trajectory.use_action_manager` records the
actual converted manager request while executing its exact FK target. Unmanaged
direct `ControllerAction` commands cannot be stored as policy requests. Expert-controller
recording continues to use `ExpertActionSpec`.

With `gym_config_path`, the engine loads the declaration once and passes the
same mapping and absolute source path to buffer allocation and its forkserver
worker. The child discovers task packages and executes `embodichain.init` hooks
before resolving custom manager functions.
`engine.resolved_gym_config` exposes an owned, component-expanded physical
declaration. Flow control uses it to validate producer counts consistently for
file and dictionary configurations.

For a task-specific acceptance procedure, set `episode_runner="my_task:run_episode"`.
The runner accepts the same arguments as `execute_demo_episode`, owns reset and
may add bounded settling or physical acceptance checks. It returns a
`DemoEpisodeResult` with those checks incorporated into completion/success.
The engine attaches its buffer and validates its live schema before each attempt;
it retains retry limits, publication and cleanup. It does not reset before a
custom runner. Failed results are retried and never published. Without the
option, the engine retains its reset plus standard SDK demo behavior.

With manual refill, `request_refill()` returns a target generation and coalesces
an outstanding request; `wait_for_generation()` waits for complete publication
with a timeout.

With `include_provenance=True`, each sample carries `ods_run_id`,
`ods_episode_id`, `ods_generation`, `ods_frame_index`, `ods_accepted_at_ns` and
`ods_published_at_monotonic_ns`.
Frame indices are zero-based positions in the stored episode. The timestamp
uses Unix nanoseconds when a successful episode is accepted for publication;
publication time separately uses host monotonic nanoseconds. These clocks must
not be subtracted without an explicit alignment. The worker stamps provenance
under the publication lock and samplers copy it with the corresponding payload.
Invalid frames retain `-1` for every provenance field. Engine-local IDs identify
live samples; validated offline corpus manifests provide separate content
identities.

### Statistics and accounting

| Interface | Information and limits |
| --- | --- |
| `check_health()` | Require READY and surface worker failures without sampling or requesting refill. |
| `get_flow_status()` | Compact READY-only generation/accepted-episode counters and optional unlocked/lifetime delivery totals. Counters use separate lock snapshots; quota is a coarse scheduling bound, not proof that a specific context/filter can be sampled. |
| `get_stats()` | Production counts/time, refill generations and sampled chunks. Readable-frame counts exclude the active write window. Sampled chunks count deliveries, not completed optimizer work. |
| `get_sampling_budget_snapshot()` | With quotas enabled, retained identities and assigned/delivered/remaining allowances, plus lifetime delivered chunks. Unlocked quota is a scheduling hint; context and generation filters can further restrict eligibility. |
| `drain_lifecycle_events()` | Optional publication/eviction records and monotonic timestamps. Enable `lifecycle_event_capacity` and drain during production and waits; a full log backpressures the producer. |

The application records completed optimizer work, retired-source exposure,
latency distributions and resource peaks. These interfaces do not generate a
training dashboard or an evaluation report. See
[Verify the plan](ods/configuration.md#verify-the-plan) for measurement checks.

### Causal context and padding

`sample_batch_with_context(batch_size, history_length, prediction_horizon)`
copies a fixed causal history and future supervision around each valid anchor
under the producer lock. The current frame is at `history_length - 1`.
Episode ends, validity gaps and continuity changes bound the context; numeric
padding is zero, while language/provenance padding is `-1`. `valid` selects real
frames and `loss_mask` selects real current/future targets. Decode language only
for valid frames, as `resolve_language()` rejects padding IDs.

**Module:** `embodichain/data_pipeline/engine/data.py`

`OnlineDataEngine` manages an in-memory, shared buffer for streaming trajectory data. A typical usage pattern is:

1. Build and start the engine with `OnlineDataEngineCfg`.
2. Run simulation workers that continually push new experience into the engine.
3. Train by sampling trajectory chunks from the engine via `OnlineDataset`.

Key ideas:

- **Shared buffer**: the simulation producer and training consumers can read/write concurrently.
- **CPU shared memory**: the supported process-shared buffer uses CPU storage;
  sampled tensors can then be transferred to the learner's device.
- **Chunked sampling**: training samples fixed-length or dynamically sized chunks.
- **Transactional rows**: the current write window is locked until a complete,
  successful episode replaces it. Failed generation attempts never become
  sampleable.
- **Variable lengths**: every frame has a `valid` flag. Sampling constructs
  windows only from real frames and never reads zero padding or a stale tail.
- **Episode-uniform sampling**: an eligible episode row is selected uniformly,
  then a valid start offset is selected within that row. Longer episodes do
  not receive extra probability merely because they contain more windows.
- **Explicit lifecycle**: the engine progresses through `CREATED`, `STARTING`,
  `READY`, and a terminal `FAILED` or `STOPPED` state. Sampling is allowed only
  in `READY`, and a stopped or failed instance cannot be restarted.
- **Fail-fast errors**: initial-fill timeouts, rollout failures, hard worker
  exits, and shutdown/recorder failures are raised to the owner. The same
  stable error snapshot is visible to every forked or spawned data consumer.

Each row stores one complete task episode. A row may contain multiple semantic
segments. In addition to observations, actions, and rewards, the shared buffer
contains:

```text
valid, episode_step, segment_id, segment_step,
segment_start, segment_end, segment_accepted, segment_attempt_id,
continuity_id, terminated, truncated, task_index, subtask_index
```

Tasks use the same `create_demo_segments()` protocol as `run-task`; legacy
`create_demo_action_list()` tasks are treated as one segment. The worker checks
termination after every action and retries a failed episode up to
`max_generation_attempts` before reporting an error.

`start()` blocks until the initial fill is complete and is bounded by
`initialization_timeout`. If the worker exits or generation fails, `start()`
raises the worker error instead of waiting indefinitely. A later worker failure
is reported on the next `sample_batch()` call rather than silently serving a
permanently stale buffer.

The simulation child also watches its logical creator's process sentinel.
Creator death wakes idle or active generation through the ordinary close path;
if cleanup stalls, the child exits after `shutdown_timeout`. This uses the
creator's identity even when the forkserver remains alive as the OS parent.

### Minimal setup

```python
from embodichain.data_pipeline.engine import OnlineDataEngine, OnlineDataEngineCfg

cfg = OnlineDataEngineCfg(
    buffer_size=2,              # trajectories kept in the shared buffer
    state_dim=6,                # example state dimension
    gym_config=your_gym_cfg,    # parsed gym config for the task
    initialization_timeout=300, # maximum seconds for the initial fill
)
```

### Shutdown

Prefer a context manager so cleanup runs on both success and failure:

```python
with OnlineDataEngine(cfg) as engine:
    batch = engine.sample_batch(batch_size=32, chunk_size=64)
    train_step(batch)
```

The worker closes its own Gym environment, including writers and simulation.
The creating process joins the worker and its monitor. It releases its shared
rollout storage after shutdown, retaining detached validity metadata for
`get_stats()` and quota audits. Sampled batches remain valid. Consumer
processes and any direct references to the shared buffer keep their storage
until released. No simulator exit flag or global cleanup call is required.

An engine has one lifetime. Create a new engine for the next session. With
Streaming DAgger, the trainer closes its ODS collector and the collector
stops the engine. Keep a separate evaluation environment in its own Gym
context.

For an explicitly managed lifecycle, call `stop()` in the process that created
the engine:

```python
engine = OnlineDataEngine(cfg)
engine.start()
try:
    train(engine)
finally:
    engine.stop()
```

`stop()` is idempotent after a successful cleanup. It waits up to
`shutdown_timeout` seconds for graceful worker close and raises any failure reported while the worker closes its environment or
flushes committed data. If graceful shutdown times out and the worker requires
`terminate()` or `kill()`, durability cannot be confirmed: the engine remains
`FAILED` and `stop()` raises instead of reporting a false `STOPPED` state. When
a `with` body and cleanup both fail, the body exception remains primary and the
cleanup failure is attached as a note.

Start the engine before constructing multiprocessing `DataLoader` workers.
Forked and spawned copies may call `sample_batch()`, but only the original
owner process may call `start()` or `stop()`; consumer destructors never signal
the shared producer.

---

## Per-trajectory delivery protection

Set both `episode_sample_budget` and `episode_sample_hard_limit` on
`OnlineDataEngineCfg` to positive integers with budget <= hard limit. Omit both
for unrestricted historical behavior. Strict process-shared budgets use CPU
storage and identify trajectories by immutable engine run/episode IDs, rather
than reusable cache slots.

One returned batch row/context consumes one selection, independent of chunk
length. Within-batch duplicate draws count separately. Each sampling call
selects, copies and debits its complete requested batch under the shared lock.
A failed copy spends no quota; downstream transforms, optimizer failures and
prefetch do not refund delivered data. A new Dataset iterator does not reset
its source's allowance. Live replacement retires unused credits.

`get_sampling_budget_snapshot()` exposes retained identities, assigned/delivered/
remaining allowances and lifetime delivered chunks. Its unlocked total requires
at least one valid continuity-qualified anchor, but does not apply every
requested length, segment or generation filter. It is a scheduling hint, not
proof that a specific batch can be sampled. Retired-source exposure and completed
optimizer counts require consumer accounting.

| Outcome | Required handling |
| --- | --- |
| Invalid schema/arguments | Fix the configuration; do not treat it as a data wait. |
| `DataUnavailableError` | No eligible unlocked window/anchor exists. A live caller may wait with a deadline if production can change that condition. Fixed data cannot repair it by waiting. |
| `DataBudgetExhaustedError` | Eligible data exists but cannot fund the requested full batch. Stop or have the owner schedule further supply within its declared production budget. No partial batch is silently debited. |
| Worker/read/shutdown failure | Propagate the failure; do not continue indefinitely with old data. |

`OnlineDataBudgetExhaustedError` is the engine-facing alias of common
`DataBudgetExhaustedError`. Eligibility is checked before quota sufficiency;
errors are immediate and Dataset wrappers do not silently retry. Worker health
errors take precedence. Quota depletion does not automatically request refill.
Use the [configuration guide](ods/configuration.md) to connect strict sampling
protection to an explicit host pacing/refill policy.

For a caller-managed manual engine, the optional
[`ODSFlowController`](ods/configuration.md#apply-the-plan) provides reusable
bounded retries, refill and pacing. It does not change Source or Dataset error
semantics, own the optimizer, or start/stop the engine.

## Shared online and offline context sources

`OnlineDataSource`, `TensorDataSource` and `LeRobotDataSource` expose
`sample_context(batch_size, spec, generator=...)` under one `BatchSource`
contract. Every source requires an explicit observation/action schema, action
semantics or representation, and positive control period `step_dt`. Vector width
alone cannot establish compatible meaning, joint order, units or frame convention.

For history H and prediction horizon F, each context has H+F-1 positions and
its current frame is H-1. `obs`, `actions`, `valid`, `loss_mask` and `frame_ids`
retain the same axes across sources. Frame identity is `(source run, episode,
frame)`; padding IDs are -1. Numeric padding is zero, and the loss mask includes
only real current/future targets. Episodes, validity gaps, continuity changes,
segment mode and optional generation filtering constrain eligible contexts.
The public source restores canonical zero padding after feature conversion,
including nonlinear conversions that map neutral inputs to nonzero values.
Model-side transformations outside that adapter must also respect these masks.

The following sketch assumes a truthful schema for the recorded numeric fields:

```python
from torch.utils.data import DataLoader
from embodichain.data_pipeline.datasets import (
    LeRobotDataSource,
    SequenceDataset,
    SequenceSpecCfg,
)

source = LeRobotDataSource(
    "/path/to/dataset",
    schema=schema,
    source_id="recording-v1",
    memory_limit_bytes=512 * 1024 * 1024,
)
sequence = SequenceSpecCfg(history_length=2, prediction_horizon=64)
dataset = SequenceDataset(source, sequence, batch_size=64, max_batches=1000)
loader = DataLoader(dataset, batch_size=None, num_workers=0)
for batch in loader:
    train_step(batch)
```

The LeRobot adapter uses official SDK numeric reads once, then samples resident
CPU tensors. The resident allowance does not bound SDK caches, temporary staging,
total process memory or native GPU allocations. Explicit mappings are required
when recorded field names differ; standard numeric data can be loaded using its schema and column mapping. Image/video and out-of-core decoding are outside this backend.

For live data, use `OnlineDataSource(engine, schema=schema,
observation_transform=feature_fn)` with the same truthful feature/action contract.
The caller starts/stops the engine and schedules any refill/wait. The adapter
owns none of those lifecycle decisions. The transform receives the copied
observations as one argument and produces the declared numeric features. The
adapter reapplies padding using the sampled `valid` and `loss_mask` afterward.

`SequenceDataset` yields items when `batch_size=None` and complete batches when
it is specified; use DataLoader `batch_size=None` for prebatched iteration.
`max_batches` limits one iterator, not source cardinality or training epochs.
Explicit generators and finite iteration require owner-process consumption;
protected resident sources also reject unsupported worker copies. Start with
`num_workers=0`. `OfflineDataset` is a compatibility alias of `SequenceDataset`.

The [Dataset/source design](https://github.com/DexForce/EmbodiChain/blob/main/docs/architecture/dataset-loading-design.md)
provides architecture and boundary details. The following `OnlineDataset`
interface remains available for existing chunk consumers.

---

## OnlineDataset

**Module:** `embodichain/data_pipeline/datasets/online_data.py`

`OnlineDataset` wraps a live `OnlineDataEngine` and exposes a PyTorch `IterableDataset`. It supports two modes:

### Item mode (default)
- Create the dataset with `batch_size=None` (default).
- Each iteration yields a single `TensorDict` of shape `[chunk_size, ...]`.
- Use `DataLoader(dataset, batch_size=B)` to let the DataLoader stack items into batches.

```python
from torch.utils.data import DataLoader
from embodichain.data_pipeline.datasets import OnlineDataset

dataset = OnlineDataset(engine, chunk_size=64)
loader = DataLoader(
    dataset,
    batch_size=32,
    collate_fn=OnlineDataset.collate_fn,
)
for batch in loader:
    # batch shape: [32, 64, ...]
    train_step(batch)
```

### Batch mode
- Create the dataset with `batch_size=N`.
- Each iteration yields a pre-batched `TensorDict` of shape `[N, chunk_size, ...]`.
- Use `DataLoader(dataset, batch_size=None)` to bypass auto-collation.

```python
dataset = OnlineDataset(engine, chunk_size=64, batch_size=32)
loader = DataLoader(
    dataset,
    batch_size=None,
    collate_fn=OnlineDataset.passthrough_collate_fn,
)
for batch in loader:
    # batch shape: [32, 64, ...]
    train_step(batch)
```

### Dynamic chunk sizes
Pass a `ChunkSizeSampler` instead of an `int` to `chunk_size` to sample a new length each iteration step.

```python
from embodichain.data_pipeline.datasets.sampler import UniformChunkSampler

sampler = UniformChunkSampler(low=16, high=64)
dataset = OnlineDataset(engine, chunk_size=sampler)
```

In batch mode, the sampler is called once per step so all trajectories in the batch share the same chunk length.

### Segment-aware sampling

Set `sampling_mode` according to the training objective:

```python
# Chunks may span adjacent subtasks (default).
episode_dataset = OnlineDataset(engine, chunk_size=64, sampling_mode="episode")

# Every chunk stays inside one pick/place segment.
segment_dataset = OnlineDataset(engine, chunk_size=32, sampling_mode="segment")

# Every chunk contains an internal transition between two segments.
boundary_dataset = OnlineDataset(engine, chunk_size=32, sampling_mode="boundary")
```

All three modes still require every sampled frame to be valid. `boundary`
requires a chunk size of at least two and raises a clear error when no internal
boundary can satisfy the requested length.

---

## ChunkSizeSampler

**Module:** `embodichain/data_pipeline/datasets/sampler.py`

`ChunkSizeSampler` is a small interface that returns a positive integer chunk size each time it is called.

Built-in samplers:

- `UniformChunkSampler(low, high)`: discrete uniform over `[low, high]`.
- `GMMChunkSampler(means, stds, weights, low, high)`: Gaussian mixture with optional bounds.

Example (GMM):

```python
from embodichain.data_pipeline.datasets.sampler import GMMChunkSampler

sampler = GMMChunkSampler(
    means=[16.0, 64.0],
    stds=[4.0, 8.0],
    weights=[0.6, 0.4],
    low=8,
    high=96,
)
```

---

## Runnable examples

A runnable example that wires everything together is provided in:

- `examples/data_pipeline/online_dataset_demo.py`

The generic chunk example shows item
mode, batch mode and dynamic chunk sizes. Run it with:

```bash
python examples/data_pipeline/online_dataset_demo.py
```

---

## See Also

- [RL Architecture](../overview/rl/index.rst) — RL training pipeline
- [Expert Data Expansion](../guides/data_expansion.rst) — Generating offline datasets
