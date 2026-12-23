# ODS architecture and data flow

ODS supplies owned training batches from accepted simulation trajectories
through a bounded shared cache. The broader data pipeline gives live and stored
numeric trajectories one causal sampling interface. Task execution, learning
and evaluation remain application responsibilities.

## Runtime structure

Solid arrows show data flow. Dotted arrows show application control. Each
`BatchSource` selects its configured live or stored input.

```mermaid
flowchart TB
    Producer["Expert producer"] --> Engine["OnlineDataEngine<br/>L1 shared CPU cache, locked copy and quotas"]
    Engine --> Source["BatchSource<br/>Owned causal batches"]
    Stored["Resident tensors / LeRobot files"] --> Source
    Source --> Learner["Learner<br/>Direct sampling or SequenceDataset"]
    Learner --> Eval["Independent student evaluation"]
    Host["Application owner<br/>Plan, optional flow control and shutdown"]
    Host -.-> Engine
    Host -.-> Learner
```

The engine is not a separate training service. Its owner creates the producer
process and shared storage. The producer runs vectorized environments; P is not
a requirement for P separate OS processes. Sampling executes in the calling
consumer and retains selection, copy and quota debit under the shared lock.
Feature conversion can run on the owned copy after releasing that lock.

Applications own optional recording and independent student evaluation. Live
training does not automatically persist every sample. The evaluator loads
checkpoints and measures student rollouts; it has no implemented feedback edge
that requests targeted collection from the producer.

## L1 and L2 caches

```{raw} html
:file: ../../_static/ods/ods-architecture-animated.svg
```

*Animated ODS cache mechanisms (<a href="../../_static/ods/ods-architecture-animated.svg" target="_blank" rel="noopener">open full-size SVG</a>):
panel **(b)** contrasts bounded **L1 → L2 FIFO retention** (eviction drops
retained windows) against **DAgger archive replay** (commit immutable shards
before `consumer_ack`, with a read-through **L2 LRU** cache whose evictions
preserve the durable archive).*

The grouped workflows here require [grouped publication (#1268)](https://github.com/DexForce/EmbodiChain/pull/1268)
and [standard DAgger and shared L2 (#1327)](https://github.com/DexForce/EmbodiChain/pull/1327).

| Storage | Owner and data | Lifetime |
| --- | --- | --- |
| **L1 shared CPU cache** | `OnlineDataEngine` stores a parallel rollout as one trajectory row per environment, then publishes the rows as a group. Sampling copies eligible rows from published groups under the shared lock. | The selected release policy gates reuse of an occupied group. |
| **L2 local CPU cache** | The consumer uses `TensorCache` for selected retiring anchors or cached reads of immutable shards. Indexed reads return owned rows. | Tensor bytes and optional entry count bound residency. The learner chooses replay indices and its live/history mix. |
| **Durable archive** | `TensorShardStore` holds immutable tensor shards and their committed manifest. Standard DAgger samples from that cumulative history. | The archive preserves the historical training rows across L2 eviction. |

**Retained-anchor replay.** Every episode in the destination
group must reach the minimum committed draw count before its slot can be reused.
Successful live optimizer updates commit those draws. On a ready manual grouped
CPU engine, `configure_l2_cache()` can enable bounded FIFO retention. ODS captures
selected valid anchors and masked action targets before authorizing
replacement. The learner chooses its live and retained samples. L2 reads
carry zero live draw credits.

**Standard DAgger with archive replay.** The collector copies valid frames
from L1, commits the immutable shards and cumulative manifest, then
acknowledges the group under `consumer_ack`. The learner samples frame indices
from the committed history. A cache miss loads the selected shard from disk.
LRU evicts resident shards to make room in L2. Both cached and uncached shards
remain in the archive's sampling pool.

## Module ownership

| Layer | Public owner and responsibility |
| --- | --- |
| Production and shared state | `engine/data.py`: lifecycle, worker health, publication, sampling, generation accounting, provenance and optional live delivery ledger. |
| Local tensor cache | `datasets/tensor_cache.py`: bounded CPU tensor entries, FIFO/LRU eviction, and owned indexed reads. |
| Durable DAgger ingest | `learning/il/ods.py` commits labels before acknowledging an L1 group. `datasets/tensor_shards.py` owns immutable shards and cached reads. |
| Language metadata | `engine/language.py`: append-only engine-local task/subtask dictionaries used by copied numeric language IDs. |
| Planning | `configuration.py`: typed reuse/runtime inputs, measured-rate calculations and immutable `ODSConfiguration`. The host applies the plan. |
| Owner-side flow control | `runtime.py`: opt-in `ODSFlowController` for manual refill, bounded waits, lifecycle draining and plan-based batch pacing. The application starts/stops the engine and owns training. |
| Contract and schema | `datasets/sequence.py`, `schema.py`: `BatchSource`, `SequenceSpecCfg`, typed sampling errors, semantic declaration validation and schema fingerprints. |
| Live/resident adaptation | `datasets/sources.py`: `OnlineDataSource` delegates to its caller-owned engine; `TensorDataSource` owns resident numeric data and its optional separate ledger. |
| Numeric SDK loading | `datasets/lerobot.py`: `LeRobotDataSource`, explicit field mapping, bounded reads and a resident allocation limit. |
| Iteration | `datasets/sequence_data.py`: `SequenceDataset`. `OfflineDataset` aliases it; `OnlineDataset` retains the existing chunk API and opt-in context iteration. |
| Shared numerical sampling | `datasets/_sampling.py`: window indices, padding and quota-draw helpers used without combining source lifecycle/lock ownership. |
| Application | `examples/learning/act/`: PushCube expert collection, grouped training, checkpoint selection and physical evaluation. |

Schema validation cannot infer action meaning from a vector width. Observation
timing, action semantics, order, step duration and any feature conversion must
describe the data truthfully. A schema fingerprint identifies the declaration,
not the callable implementation or numerical dataset content. Engine-local
origin IDs also do not establish portable dataset content identity.

## Online and offline execution

In whole-buffer live mode, the owner starts the engine and waits for its initial
fill. The worker accepts task rollouts and publishes complete episodes.
`OnlineDataSource` delegates to the engine's locked sampler and returns
canonical owned contexts.
The host schedules further fills and training, optionally through
`ODSFlowController`; shutdown belongs to the engine creator.
Refill publishes batches of rows incrementally: readable rows can temporarily
belong to different generations. A generation filter is explicit;
`wait_for_generation()` reports completion of the entire requested fill.

**Stored:** the caller constructs a `TensorDataSource` or loads numeric LeRobot
data through the official SDK. The reader validates its declared schema,
mapping, temporal data and resident allowance. Subsequent contexts come from
resident CPU tensors, not per-minibatch disk streaming. Loading creates no
simulation producer and supplies no implicit refill or epoch policy.

Both paths return contexts of length `H + F - 1`, with the current frame at
`H - 1`. Real context frames use `valid`; only real current/future targets use
`loss_mask`. Padding, episode/continuity boundaries and declared segment and
generation filters keep the pre-action observation/action pairing causal.

Exact source comparisons freeze recorded values/schema and align selected frame
IDs, sequence specification, transforms/RNG and quota/filter state. A refreshing
online run and a fixed offline corpus can still select different data and learn
differently. Shared APIs alone do not establish identical sample traces or a
training-efficiency advantage.

## Control and protection boundaries

- `configure_ods()` is a static planner. It does not run calibration, mutate a
  live engine, choose a learning-safe profile or invoke the optimizer. The
  application can explicitly select `ODSFlowController` to enforce the plan's
  refill threshold and batch-start pacing with bounded waits. The controller
  is creator-process/thread only and does not start or stop the engine.
- `request_refill()` is owner-only and coalesces an outstanding request.
  `wait_for_generation()` waits for a complete fill. Optional bounded lifecycle
  logging must be drained during production and waits.
- A returned chunk costs one source selection. Duplicate draws count separately;
  copy failure spends nothing and downstream failure does not refund delivery.
  Live replacement retires unused allowance. Each source owns its ledger;
  there is no distributed global quota across independent sources/runs.
- `DataUnavailableError` means no eligible window exists;
  `DataBudgetExhaustedError` means eligible data cannot fund the requested batch.
  The opt-in controller retries only these transient live errors up to its
  deadline while draining events and checking health. Worker/read failures
  propagate. Dataset iteration adds no hidden retry, refill or budget reset.
- Model/optimizer/RNG recovery belongs to the application. Starting a new
  engine creates a fresh live cache and run ID.

See [configuration](configuration.md) for whole-buffer rate/cache formulas and
runtime checks, and the [Dataset/source design](https://github.com/DexForce/EmbodiChain/blob/main/docs/architecture/dataset-loading-design.md)
for live and resident source contracts.
