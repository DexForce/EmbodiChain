# ODS architecture and data flow

This page defines the cache hierarchy, process ownership, causal context
contract, and delivery-budget / error semantics shared across
`embodichain.data_pipeline`. Task execution, optimizer updates, checkpointing,
and student evaluation remain application responsibilities.

## L1 and L2 caches

```{raw} html
:file: ../../_static/ods/ods-architecture-animated.svg
```

*Animated ODS cache mechanisms (<a href="../../_static/ods/ods-architecture-animated.svg" target="_blank" rel="noopener">open full-size SVG</a>):
panel **(b)** contrasts bounded **L1 → L2 FIFO retention** (eviction drops
retained windows) against **DAgger archive replay** (commit immutable shards
before `consumer_ack`, with a read-through **L2 LRU** cache whose evictions
preserve the durable archive).*

| Storage | Owner and data | Lifetime |
| --- | --- | --- |
| **L1 shared CPU cache** | `OnlineDataEngine` stores a parallel rollout as one trajectory row per environment and publishes complete rows as a group. Sampling copies eligible rows under the shared lock. | The selected release policy gates reuse of an occupied group. |
| **L2 local CPU cache** | Consumer-side `TensorCache` holding either selected retiring anchors (FIFO) or cached reads of immutable shards (LRU). Indexed reads return owned rows. | Bounded by tensor bytes and optional entry count; the learner chooses replay indices and live/history mix. |
| **Durable archive** | `TensorShardStore` stores immutable tensor shards and a committed manifest for cumulative DAgger history. | Persists across L2 eviction; both cached and uncached shards remain sampleable. |

- **Retained-anchor replay (FIFO)**: every episode in the destination L1 group
  must reach its minimum committed draw count (credited on successful live
  optimizer updates) before slot reuse. With `configure_l2_cache()`, ODS copies
  selected valid anchors and masked action targets into bounded FIFO L2 storage
  before replacement. L2 reads carry zero live draw credits.
- **Standard DAgger with archive replay (LRU)**: the collector copies valid
  frames from L1, commits immutable shards and the cumulative manifest, then
  acknowledges the group via `consumer_ack`. On learner sampling, L2 cache
  misses load the shard from disk and LRU eviction frees L2 space without
  removing history from the archive.

## Execution and lifecycle ownership

- **Process topology**: the engine is owned by the calling process, not a
  separate daemon service. Its owner spawns one forkserver simulation worker
  running vectorized environments (`num_envs = P`) and allocates process-shared
  CPU storage; only the creator process may call `start()` or `stop()`.
- **Transactional publication & episode-uniform sampling**: each row stores one
  complete episode (single- or multi-segment via `create_demo_segments()`).
  The active write window stays locked until a complete, accepted rollout
  replaces it—failed attempts are retried up to `max_generation_attempts` and
  never become sampleable. Eligible rows are sampled uniformly before picking a
  valid start offset, so longer episodes are not over-weighted. Refill publishes
  groups incrementally; pass an explicit generation filter or call
  `wait_for_generation()` when a complete generation is required.
- **Lifecycle states & fail-fast errors**: `OnlineDataEngine` transitions
  `CREATED → STARTING → READY → STOPPED | FAILED` and cannot be restarted once
  terminated. `start()` is bounded by `initialization_timeout`; worker exits,
  rollout failures, and creator-process death wake or fail cleanly. `stop()` is
  idempotent after clean shutdown and waits up to `shutdown_timeout` for
  graceful worker teardown; if forced `terminate()`/`kill()` is needed, the
  engine stays `FAILED` and raises rather than reporting `STOPPED`.
- **Standalone vs. live data**: `TensorDataSource` and `LeRobotDataSource`
  sample from resident CPU tensors without launching a simulation worker or
  implicit refill loop. Exact online-vs-offline comparisons require matching
  recorded values, schema, frame IDs, sequence spec, transforms, RNG, and
  budget/filter state.

For the full module graph and per-class documentation, see
{doc}`/overview/architecture/index`,
{doc}`/api_reference/embodichain/embodichain.data_pipeline`, and the
[Dataset/source design](https://github.com/DexForce/EmbodiChain/blob/main/docs/architecture/dataset-loading-design.md).

## Causal context and schema contract

`OnlineDataSource`, `TensorDataSource`, and `LeRobotDataSource` share one
`BatchSource.sample_context(batch_size, spec, generator=...)` contract:

- **Explicit schema**: every source requires an explicit observation/action
  schema, action semantics/representation, and positive `step_dt`. Vector width
  alone cannot establish meaning, joint ordering, units, or frame conventions,
  and a schema fingerprint identifies the declaration rather than numerical
  content.
- **Window layout**: for history `H` and prediction horizon `F`, each context
  has length `H + F - 1` with the current frame at index `H - 1`. Returned keys
  (`obs`, `actions`, `valid`, `loss_mask`, `frame_ids`) share identical axes
  across all sources.
- **Boundaries & padding**: episode ends, validity gaps, continuity changes,
  and optional segment/generation filters bound eligible windows. Real context
  frames set `valid=True`; real current/future supervision targets set
  `loss_mask=True`. Numeric padding is `0` (reapplied automatically after any
  `observation_transform`), while language indices (`task_index`,
  `subtask_index`) and provenance/frame IDs pad with `-1`. Decode language via
  `resolve_language()` only on valid frames.
- **Provenance clocks**: with `include_provenance=True`, frame acceptance time
  (`ods_accepted_at_ns`) uses Unix nanoseconds while publication time
  (`ods_published_at_monotonic_ns`) and controller interval callbacks use host
  monotonic time; do not subtract across clock domains without explicit
  alignment.

## Delivery budgets and error semantics

When both `episode_sample_budget` and `episode_sample_hard_limit` are set to
positive integers (`budget <= hard_limit`), strict process-shared CPU accounting
tracks each trajectory by its immutable `(run_id, episode_id)` identity rather
than reusable cache slots:

- **Accounting rules**: each returned batch row/context consumes **1**
  selection regardless of chunk length; within-batch duplicate draws count
  separately. Selection, copy, and debit happen atomically under the shared
  lock: a failed copy spends no quota, whereas downstream transforms,
  prefetching, or failed optimizer steps do not refund delivered chunks. New
  Dataset iterators do not reset allowances, and live slot replacement retires
  unused credits permanently.
- **Health & scheduling probes**: `check_health()` checks `READY` state and
  worker health without sampling; `get_flow_status()` returns lightweight
  generation/episode/quota counters from separate lock snapshots;
  `get_sampling_budget_snapshot()` returns the full retained-source audit.
  Unlocked quota is a coarse scheduling hint—sequence length, segment, and
  generation filters can further restrict eligibility.

| Outcome | Required handling |
| --- | --- |
| Invalid schema or arguments | Fix configuration; do not retry as a data wait. |
| `DataUnavailableError` | No eligible unlocked window exists. A live owner may wait with a deadline while production runs; fixed resident data cannot recover by waiting. |
| `DataBudgetExhaustedError` (`OnlineDataBudgetExhaustedError`) | Eligible data exists but cannot fund a complete batch (no partial batch is silently debited). Schedule further supply or stop cleanly. |
| Worker, read, or shutdown failure | Propagate immediately; do not continue with stale data. |

Source and Dataset APIs raise immediately without hidden retries or automatic
refill requests. For caller-managed manual engines, the optional
[`ODSFlowController`](configuration.md#apply-the-plan) retries only transient
live `DataUnavailableError` / `DataBudgetExhaustedError` up to its deadline
while draining lifecycle events and checking worker health.
