# Standard DAgger and optional ODS transport

The standard runner freezes a collecting student, queries an expert on every
visited pre-action state, appends all labels to the historical corpus, and fits
the student with the shared supervised learner. Each environment independently
chooses its acting policy using beta. Failed episodes retain valid labels.

For a physical experiment, [learn while simulating](streaming/README.md)
compares fixed demonstrations, round-based aggregation and an asynchronous
ODS producer on a Panda robot. The smaller point example below runs without
simulator assets.

## CPU recipe

```bash
embodichain run-example learning/dagger/standard --output /tmp/point-dagger
# Equivalent source-checkout invocation:
python -m examples.learning.dagger.standard --output /tmp/point-dagger
```

The example uses a two-dimensional numerical environment and an analytic
feedback expert. It writes immutable data shards, a round checkpoint and a
summary. Its success rate is not a robotics-task qualification.

Use the same configuration and `--resume /tmp/point-dagger/run/last.pt` to
continue a stopped run. A checkpoint binds model/optimizer, round and sampling
state, data content, expert identity and recipe semantics. Restore an older
checkpoint into a fresh output directory; it cannot overwrite newer results.
Simulator state is not restored: collection restarts at a deterministic round
boundary. Both policy and expert implement `begin_collection(request)` to reset
private randomness from the request seed, in addition to per-lane `reset(ids)`.

`DaggerDataset` stores complete history, not a FIFO subset. Shards and read
cache have byte limits; full-history indexing metadata remains proportional to
the number of labels. Current manifests and frozen views rebuild cumulative
metadata. Long-run metadata scaling is a separate optimization from image cache
capacity; benchmark the actual corpus size before making throughput claims.

## Programmatic composition

`DaggerTrainer(cfg, collector, expert, learner, dataset, output)` combines:

- `DaggerCollector`, a vector Gym-style collector with explicit auto-reset
  semantics, finite episode limits, and optional separate student/expert views.
- `ExpertPolicy`, which returns `ExpertLabels` for the current observation
  without stepping the environment. Missing current labels fail standard mode.
- `SupervisedLearner` and a task/model-owned objective and normalization.
- `DaggerDataset`, a frame-uniform cumulative source with an explicit schema
  and versioned encoder.

An expert's input may contain privileged state. Only the selected student view
enters the learner. Ordered action meanings, units, control period, normalization,
expert version and model recipe belong in the schema/signature.
The numeric source_kind is zero for a state reached through an expert-only
episode prefix and one after any student-controlled step. Task success and
whether an outcome was measured are stored independently of label validity.

## ODS backend

Import `ODSDaggerCollector` and `dagger_record_spec` explicitly from
`embodichain.learning.il.ods`. Core IL imports do not load ODS or the simulator.

Supply an ordinary `OnlineDataEngineCfg`, the same `DaggerDataset` that the trainer
uses, a run-local snapshot directory, a numeric observation/action declaration,
and an importable worker factory. The factory signature is:

```python
def build_worker(env, policy_state, factory_options):
    # Construct the same policy architecture and frozen transforms as the learner.
    # Load policy_state, build the task's queryable expert, and return:
    return collector, frozen_policy_adapter, expert
```

The factory must return the same observation/action semantics as local
collection. The adapter checks expert identity and exact record shapes/dtypes.
Model weights, request seed, beta, version and factory options cross the process
boundary through checked snapshots, not pickled live policies. Source-relative
Gym configuration resolution remains with ODS.

Use a buffer containing at least two full producer groups. Round episode
budgets must be divisible by the producer width. The adapter selects manual
publication, CPU provenance, optional numeric payload fields and
`group_release_policy="consumer_ack"`. It copies bounded row/frame slices,
commits the complete group to the historical dataset, then acknowledges that
generation. Archival failure leaves the group protected. This allows a
collect-before-fit round to exceed ring capacity without fake optimizer credits.

ODS generations identify publications; policy versions identify collecting
students. Stored collection indices recover the same logical frame order even
when complete episodes are published in a different order. Standard training
uses the same dataset and optimizer path for either backend.

A full robot experiment needs a feedback expert capable of labelling
learner-induced states. A post-grasp-only placement teacher is a limited intervention expert; it does
not qualify as a full-task standard DAgger oracle.

## ACT labels and execution

`ACTDaggerEncoder` accepts single-step labels or chunks proposed directly from
the same current state. Step labels supervise only the first ACT output.
`act_expert_segment_batch` separately constructs targets from actual continuous
expert-controlled traces, stopping at label gaps, handoffs and episode changes.
Labels acquired on future student states are not silently promoted into an
expert rollout chunk.

`ACTDaggerObjective` calls LeRobot 0.7.1's native masked ACT objective through
`SupervisedLearner`. Observation and action transforms stay model-owned and
must match inference.

`ACTDaggerPolicy` defaults to step supervision: it queries every control and
does not ensemble untrained future outputs, even if the native policy config
contains an ensemble coefficient. Explicit `supervision="chunk"` enables a
longer query period and native-style temporal ensembling. Selected lane resets
invalidate only their plans and histories.

## Streaming DAgger and telemetry

`StreamingDaggerTrainer` is an explicit asynchronous variant using one producer
group per frozen snapshot. It overlaps production and archived-history training,
durably archives each group before acknowledging reuse, and waits within a finite
deadline when the configured snapshot update budget is exhausted. Its checkpoint
is a warm-start artifact, not exact live-worker recovery.

ODS writes snapshot, archival and first-successful-update events to events.jsonl
and CPU-ready label events to label_events.jsonl in its snapshot directory.
Join episode/frame IDs within the session to measure label-to-update delay;
publication uses the native producer timestamp when available. These clocks
are monotonic on one host. First-use accounting is session-local and resets
when a new backend instance is created. Telemetry can be disabled explicitly.

## Focused validation and measurement

```bash
python -m pytest -q tests/learning/il tests/data_pipeline/test_tensor_shards.py
# Native ACT checks require the repository's LeRobot 0.7.1 environment.
python -m pytest -q tests/models/policy/test_act_dagger.py
```

Production-contract tests cover backend equivalence beyond ring capacity,
checkpoint rollback protection, private expert RNG recovery, archival failures,
ACT masks and lane caches, and streaming warm-start behavior. The ODS
equivalence test uses the real publication controller with deterministic
in-process physical dispatch; native simulator qualification remains separate.
