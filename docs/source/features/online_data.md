# Online Data Streaming

Online Data Streaming (ODS) feeds owned, causally aligned training batches from
continuously running simulations to a policy learner through a bounded shared
CPU cache (**L1**). Producers and learners operate asynchronously with optional
**L2** caching, durable DAgger archives, explicit provenance, and auditable
per-trajectory delivery budgets. All shared APIs live in
`embodichain.data_pipeline` and are independent of any specific learner or task.

For a fixed offline collection target with saved episodes you inspect later, use
the {doc}`/overview/generative_sim/expansion_engine` instead.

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

## Choose a workflow

| Goal | Path | Start here |
| --- | --- | --- |
| Stream expert demonstrations while training | `OnlineDataEngine` + `OnlineDataSource` + `SequenceDataset` | {doc}`/tutorial/advanced/ods` |
| Run online Streaming DAgger with snapshot refresh & archive replay | Grouped `OnlineDataEngine` + `TensorShardStore` + `TensorCache` (LRU) | {doc}`/tutorial/advanced/streaming`, {doc}`/tutorial/advanced/dagger` |
| Sample resident CPU tensors or numeric LeRobot data under the same schema | `TensorDataSource` / `LeRobotDataSource` + `SequenceDataset` | [Shared context sources](#shared-online-and-offline-context-sources) |
| Plan bounded reuse, buffer size, and host-side pacing | `configure_ods()` + `ODSFlowController` | {doc}`Throughput configuration <ods/configuration>` |
| Collect a fixed, audited offline dataset | Offline expert data expansion | {doc}`/overview/generative_sim/expansion_engine` |

## Core components and guides

```{toctree}
:maxdepth: 1
:hidden:

ods/architecture
ods/configuration
```

| Component | Responsibility |
| --- | --- |
| `OnlineDataEngine` | Owns the simulation producer, shared L1 CPU cache, transactional publication, locked sampling/copy, and optional delivery ledger. |
| `BatchSource` adapters | Expose live (`OnlineDataSource`), resident tensor (`TensorDataSource`), and numeric LeRobot (`LeRobotDataSource`) trajectories under one causal schema contract. |
| `SequenceDataset` | Iterates causal contexts from any `BatchSource` (`OfflineDataset` is a compatibility alias). |
| `OnlineDataset`, `ChunkSizeSampler` | Legacy `IterableDataset` wrapper supporting fixed or dynamic chunk lengths and segment-aware sampling. |
| `configure_ods()` | Static planner deriving bounded reuse (`K`), cache capacity (`C`), and pacing/refill targets from measured rates. |
| `ODSFlowController` | Optional owner-side coordinator for manual refills, bounded waits, lifecycle event draining, and batch-start pacing. |

Deep-dive references:

- [Architecture and data flow](ods/architecture.md): L1/L2/archive cache
  mechanics, execution ownership, causal context layout, and delivery-budget /
  error semantics.
- [Throughput configuration](ods/configuration.md): rate measurement, cache and
  reuse formulas, `ODSFlowController` integration, verification, and
  troubleshooting.
- {doc}`/api_reference/embodichain/embodichain.data_pipeline`: full API
  signatures, `OnlineDataEngineCfg` fields, statistics probes, and language
  snapshot utilities.

## Quick start

### Live streaming with `OnlineDataEngine`

Configure `OnlineDataEngineCfg` with a Gym config (`gym_config` or
`gym_config_path`) and manage the engine lifecycle with a context manager so the
worker environment and shared storage close cleanly on exit or error:

```python
from torch.utils.data import DataLoader
from embodichain.data_pipeline.datasets import (
    OnlineDataSource,
    SequenceDataset,
    SequenceSpecCfg,
)
from embodichain.data_pipeline.engine import OnlineDataEngine, OnlineDataEngineCfg

cfg = OnlineDataEngineCfg(
    gym_config=your_gym_cfg,
    state_dim=9,
    action_dim=7,
    action_semantics="policy_request",  # default: "expert_controller_command"
    action_contracts=("eef_pose.relative@1", "gripper.parallel@1"),
    buffer_size=16,                     # >= 2 * num_envs so sampling overlaps refill
    refill_policy="sample_threshold",   # automatic refill; use "manual" with ODSFlowController
    include_provenance=True,
    initialization_timeout=300,
)

with OnlineDataEngine(cfg) as engine:
    source = OnlineDataSource(
        engine, schema=your_schema, observation_transform=feature_fn
    )
    sequence = SequenceSpecCfg(history_length=2, prediction_horizon=64)
    dataset = SequenceDataset(source, sequence, batch_size=64, max_batches=1000)
    for batch in DataLoader(dataset, batch_size=None, num_workers=0):
        train_step(batch)
```

Key `OnlineDataEngineCfg` options (see
{doc}`/api_reference/embodichain/embodichain.data_pipeline.engine` for full
details):

- **Action schema**: defaults to `"expert_controller_command"` (`action_dim`
  falls back to `state_dim`). Set `action_semantics="policy_request"` with
  explicit `action_dim` and ordered `action_contracts` to record raw
  ActionManager requests.
- **Custom episode qualification**: pass `episode_runner="my_task:run_episode"`
  returning a `DemoEpisodeResult` to customize reset and acceptance checks while
  keeping engine retry, publication, and cleanup semantics.
- **Manual refill & strict budgets**: pair `refill_policy="manual"` with
  positive `episode_sample_budget <= episode_sample_hard_limit` and optional
  `ODSFlowController` (see [Apply the plan](ods/configuration.md#apply-the-plan)).
- **Provenance & lifecycle logs**: `include_provenance=True` stamps per-frame
  run/episode/generation/frame IDs and timestamps; `lifecycle_event_capacity`
  enables a bounded publication/eviction log (must be drained via
  `drain_lifecycle_events()` or `ODSFlowController`).

### Shared online and offline context sources

`OnlineDataSource`, `TensorDataSource`, and `LeRobotDataSource` implement the
same `BatchSource` contract and yield identical causal context tensors
(`obs`, `actions`, `valid`, `loss_mask`, `frame_ids`; see
[Causal context and schema contract](ods/architecture.md#causal-context-and-schema-contract)):

```python
from torch.utils.data import DataLoader
from embodichain.data_pipeline.datasets import (
    LeRobotDataSource,
    SequenceDataset,
    SequenceSpecCfg,
)

source = LeRobotDataSource(
    "/path/to/dataset",
    schema=your_schema,
    source_id="recording-v1",
    memory_limit_bytes=512 * 1024 * 1024,
)
sequence = SequenceSpecCfg(history_length=2, prediction_horizon=64)
dataset = SequenceDataset(source, sequence, batch_size=64, max_batches=1000)
for batch in DataLoader(dataset, batch_size=None, num_workers=0):
    train_step(batch)
```

`LeRobotDataSource` loads numeric fields once into bounded resident CPU tensors
(image/video and out-of-core decoding are outside this adapter). Start with
`num_workers=0` when using finite iteration, explicit generators, or protected
resident sources.

### Chunk iteration (`OnlineDataset` and `ChunkSizeSampler`)

For existing chunk-based training loops, `OnlineDataset` wraps a live
`OnlineDataEngine` as a PyTorch `IterableDataset` with:

- **Item mode** (`batch_size=None`, default): yields `[chunk_size, ...]` items
  for `DataLoader(dataset, batch_size=B, collate_fn=OnlineDataset.collate_fn)`.
- **Batch mode** (`batch_size=N`): yields pre-batched `[N, chunk_size, ...]`
  tensors for `DataLoader(dataset, batch_size=None, collate_fn=OnlineDataset.passthrough_collate_fn)`.
- **Dynamic chunk lengths**: pass `UniformChunkSampler(low, high)` or
  `GMMChunkSampler(means, stds, weights, low, high)` as `chunk_size`.
- **Segment-aware sampling**: set `sampling_mode` to `"episode"` (default, may
  span subtasks), `"segment"` (stays inside one segment), or `"boundary"`
  (contains an internal segment transition; requires `chunk_size >= 2`).

See {doc}`/api_reference/embodichain/embodichain.data_pipeline.datasets` for
full signatures and options.

## Runnable examples

- **Online BC lab**: {doc}`/tutorial/advanced/ods` — four Panda arenas streaming
  twelve episodes through an eight-slot ring buffer.
- **Streaming DAgger**: {doc}`/tutorial/advanced/streaming` and
  {doc}`/tutorial/advanced/dagger` — policy snapshot refresh and durable archive
  replay.
- **Generic chunk sampling** (item mode, batch mode, dynamic chunk sizes):

```bash
python examples/data_pipeline/online_dataset_demo.py
```

## See Also

- [Architecture and data flow](ods/architecture.md) — L1/L2/archive caches and
  sampling/error semantics
- [Throughput configuration](ods/configuration.md) — rate planning,
  `ODSFlowController`, and troubleshooting
- [RL Architecture](../overview/rl/index.rst) — RL training pipeline
- [Expert Data Expansion](../guides/data_expansion.rst) — offline dataset
  generation
