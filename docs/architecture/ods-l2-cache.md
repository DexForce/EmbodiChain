# Shared L2 tensor cache and ODS handoff

## Decision

The data pipeline owns bounded, process-local CPU tensor storage. Training owns
which keys/rows to request, random generators, new/history ratios, model encoding
and optimizer success. No cache API samples training data or grants ODS credits.

`TensorCache` stores immutable, named tensor trees with a common leading row
axis. Public insertion snapshots input; reads return owned indexed rows. Limits
are tensor bytes and optionally entry count. FIFO is the online replay default;
LRU is available for disk read-through. Keys are caller-scoped identities, not
physical buffer slots. Insertions of a group are atomic: invalid/oversized groups
leave existing entries intact. An existing key cannot be silently overwritten.
The cache is used only by its creating process/thread; distributed consumers
own separate caches or explicitly distribute copied batches.

The limits cover resident tensor payload, not Python metadata or caller batches.
Admission uses one staged group plus the existing ODS window/index temporaries
in addition to the cache; ODS rejects a capture
configuration unless one complete producer group fits the capacity. Reading
copies selected rows only, never the entire cache. No GPU transfer or disk I/O
occurs under ODS publication locks.

## ODS integration

A creator explicitly configures its grouped CPU engine with `configure_l2_cache`.
Capture dimensions (anchors per episode, target horizon, selected fields) and RNG
are supplied by the consumer. This preserves the existing anchor/padding
semantics. The cache does not select a training replay policy. BC can request a
one-step horizon; ACT can retain future action windows.

Before the next occupied group is released, ODS copies valid anchors with their
masked targets, absolute frame IDs, run/episode/generation identities and
continuity IDs into L2. Copies precede slot reuse authorization. Capture or
admission failure leaves the request, release receipt and credits unchanged.
Blocked/coalesced requests do not insert twice. Successful cache reads never
change live optimizer credits. Existing draw-floor and explicit consumer-ack
release rules remain mandatory; RAM retention cannot substitute for durable
archive acknowledgement. Engines without L2 preserve their existing behavior.

This first integration supports grouped manual CPU publication only. The legacy
explicit `try_refill_group_with_anchors` API stays available when automatic L2
capture is not configured. Retained language IDs remain engine-local; resolve
through the originating engine while retaining its registry. L2 does not merge
schemas or remap language IDs across engines.

## Consumers

ACT's `GroupReplay` retains only sampling and optimizer journals; it requests
history from the engine's common cache. Its default policy remains up to eight
history trajectories per batch, 32 anchors each, with the most recent 96 entries;
an additional explicit byte cap bounds image storage.

BC uses the same ODS handoff with horizon one and selects its own keys and rows.
No BC-specific storage implementation is needed.

DAgger's `TensorShardStore` uses the same cache implementation with LRU eviction.
All collected labels remain in immutable disk shards and cumulative manifests.
Evicting a memory entry never removes a DAgger training row. The ODS DAgger
adapter still commits its complete durable archive before acknowledging reuse;
adding a second truncated replay buffer is unnecessary for standard DAgger.

## Validation

Cover ownership under caller mutation, byte/entry eviction, atomic admission,
index order/duplicates, disabled/oversized cache and process/thread boundaries.
Exercise real ODS release methods on CPU buffers: padding/continuity, provenance,
failed capture, coalescing, live-credit isolation and consumer acknowledgements.
Reuse cumulative DAgger eviction/recovery tests. Run a simulator-free BC update
from retained ODS rows and ACT-shaped target reads. Measure indexed reads and
retirement copies on representative uint8 images with fixed CPU threading;
report memory separately from application-owned batches. No robot-learning or
learning-gain claim follows from these infrastructure checks.

## Usage

Configure after `engine.start()` on the creating thread. The engine must use
manual grouped CPU publication with provenance. L2 is off until explicitly
configured. For a BC consumer:

```python
import random
import torch
from embodichain.data_pipeline.datasets import TensorCacheCfg
from embodichain.learning.sl import SupervisedBatch

history = engine.configure_l2_cache(
    TensorCacheCfg(max_bytes=512 << 20, max_entries=128, eviction="fifo"),
    anchors_per_episode=32,
    horizon=1,
    anchor_fields=["obs"],  # select the actual configured observation columns
    generator=torch.Generator(device="cpu").manual_seed(7),
)
replay_rng = random.Random(8)  # consumer policy, separate from capture RNG

# Existing successful live updates / durable receipts still gate refill.
generation = engine.try_refill_group()  # automatically captures displaced rows
entries = history.entries()
if entries:
    selected = replay_rng.choice(entries)
    offsets = torch.tensor(
        [replay_rng.randrange(selected.rows) for _ in range(16)], device="cpu"
    )
    records = history.read(selected.key, offsets)
    batch = SupervisedBatch(
        inputs=records["obs"],
        targets=records["actions"][:, 0],
        masks={"valid": ~records["action_is_pad"][:, 0]},
        metadata={"episode_ids": records["ods_episode_id"]},
    )
    learner.update(batch)  # historical update grants no live ODS credits
```

ACT selects its own chunk horizon and loss mask, e.g. targets
`records["actions"]` and mask `~records["action_is_pad"]`; it also owns RGB
conversion and normalization. The migrated ACT example filters retained fields
to the live batch layout before concatenation. Set `retired_cache_bytes` in its
protocol to change its default 1 GiB payload limit. Changing that limit may
reduce retained history, so record it with the training recipe.

For DAgger, the existing `DaggerDataset(..., cache_bytes=..., shard_bytes=...)`
API is unchanged. Its shared LRU cache loads missing shards from the committed
archive. The ODS L2 anchor cache has no disk fallback: a missing/evicted key
raises `KeyError`, and the consumer chooses another sample or live data.

Retirement capture stores a bounded anchor subset, not every frame, and does
not create causal observation histories. Applications needing arbitrary new
windows or exact process recovery must keep a durable complete archive. Changing
camera, action, normalization or target contracts requires a new cache/capture
session; numeric shape equality alone does not imply semantic compatibility.
