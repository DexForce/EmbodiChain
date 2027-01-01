# Data pipeline and persistence

This topic owns online worker/sampling contracts and durable demonstration
recording. Generic manager dispatch belongs to
[manager-functor](../manager-functor/manager-functor.md); asset lookup/download
belongs to [data-assets](../data-assets/data-assets.md).

## Entry points

| Request | Owner |
|---|---|
| Online worker and sample selection | `embodichain/data_pipeline/engine/data.py`: `OnlineDataEngine` |
| Throughput-derived settings and protected reuse profiles | `embodichain/data_pipeline/configuration.py`: `configure_ods`; sampler enforcement in `engine/data.py` |
| Explicit owner-side refill, waits and pacing | `embodichain/data_pipeline/runtime.py`: `ODSFlowController`; compact READY-only flow status in `engine/data.py` |
| PyTorch iteration | `embodichain/data_pipeline/datasets/`: `sequence_data.py` owns `SequenceDataset`; `online_data.py` preserves `OnlineDataset`; `OfflineDataset` is an alias |
| Shared sequence contract and sources | `embodichain/data_pipeline/datasets/sequence.py`, `sources.py`, `_sampling.py` |
| Shared L2 tensor retention (ODS retirement and shard reads) | `embodichain/data_pipeline/datasets/tensor_cache.py`; storage/eviction only, sampling remains consumer-owned |
| Immutable tensor shards and bounded read cache | `embodichain/data_pipeline/datasets/tensor_shards.py`; cumulative manifests retain all rows while indexing metadata grows with history |
| Numeric and bounded RGB LeRobot loading | `embodichain/data_pipeline/datasets/lerobot.py`: `LeRobotDataSource`, explicit field mapping and image selection |
| Group publication and committed sampling credits | `embodichain/data_pipeline/engine/data.py`: group snapshots, labelled fragments and retirement accounting |
| Commit/discard/finalization dispatch | `embodichain/lab/gym/envs/managers/dataset_manager.py` |
| Synchronous LeRobot persistence | `embodichain/lab/gym/envs/managers/datasets.py`: `LeRobotRecorder` |
| Background persistence | `embodichain/lab/gym/envs/managers/async_datasets.py`: `AsyncLeRobotRecorder` |
| Depth sidecars | `embodichain/data_pipeline/depth_video/writer.py`, `reader.py` |
| Offline collection retries and final partial batch | `embodichain/lab/scripts/run_task.py` |
| File-only validation and grouped quality splits | `embodichain/data_pipeline/datasets/inspection.py`; `embodichain dataset validate\|split` |
| Annotated real2sim source/prototype and task-specific DemoSkill preparation | `embodichain/data_pipeline/real2sim/`; `embodichain real2sim prepare\|validate` |
| Durable commit diagnostics and metadata repair | `embodichain/data_pipeline/recording/journal.py`; `embodichain dataset recover` |
| NeRD-specific HDF5 windows and teacher collection | `extensions/src/embodichain/extensions/models/dynamics/nerd/data.py` and `examples/learning/nerd/_support/_generation.py`; contracts in [neural dynamics](../neural-dynamics/neural-dynamics.md) |
| Isolated LeRobot 0.6.1 language/depth conversion | `tools/lerobot_export/` (Python >=3.12, independent dependencies) |

Real2Sim normalization keeps source qpos, raw velocity, optional command and
pose evidence separate. Phases and source-frame declarations are explicit;
hard events must survive the control grid. JSON/NPZ bundles disable pickle and
verify content digests. A qpos-only prototype supports fixed-scene replay;
tabletop Cartesian transfer needs source TCP poses. Prototype preparation and
planning do not establish collision freedom or physical task success. See
[Real2Sim motion](real2sim.md) for ownership and source binding.

Read [online sampling](online-sampling.md) for worker states, refill, shared
errors, action schemas, sample provenance, causal histories and example-runner
boundaries. Read [persistence](persistence.md)
for fragment transactions, async ownership, depth output and shutdown. Read
[offline dataset tools](offline-datasets.md) for lineage, quality filtering,
validation, and conversion across Python/LeRobot versions.

Reusable user documentation belongs to the [ODS guide](../../../docs/source/features/online_data.md)
and [configuration/runtime checks](../../../docs/source/features/ods/configuration.md).
Example-local documentation owns its task binding, CLI/artifact names,
comparison protocol and historical evidence. Keep generic operational contracts
in the core guides.

`BatchSource.sample_context()` returns owned TensorDicts under a shared
`SequenceSpecCfg`; `SequenceDataset` supplies the common iteration interface.
The package's `schema.py` owns common semantic validation and schema fingerprints;
all source constructors require explicit action semantics and control period.
ODS and resident sources reuse window/mask and quota-draw
helpers while retaining distinct lifecycle/lock ownership. `LeRobotDataSource`
requires explicit action semantics, step duration, field mapping and a resident
memory limit; imports do not initialize simulation or import the SDK until load.
The first backend samples resident numeric tensors after bounded SDK reads.
`LeRobotDataSource` optionally decodes selected RGB image features on demand,
using the same canonical frame index built during numeric loading and a shared
bounded uint8 CPU cache. Video decoding is unsupported. The official ACT example uses LeRobot's own
dataset loader for training; this source remains available to SL/ODS consumers.

`learning/sl/sequence.py` bridges these sources through an explicit encoder;
the [SL context](../supervised-learning/supervised-learning.md) owns its identity
and recovery admission. Online lifecycle and delivery credits remain here.
Neither trainer RNG restoration nor encoding failure rewinds source quotas.

See the
[loading design](../../../docs/architecture/dataset-loading-design.md) for source boundaries.

## Reference motions

`datasets/motion/archive.py` handles resident and staged NPZ reads, layout checks,
state validation and identity. Split fingerprints alone ignore quaternion sign.
`datasets/motion/library.py` owns `MotionLibrary`: resident root/joint reference states,
explicit clip boundaries and current/future-frame queries. Portable archives
record joint order and quaternion convention. CSV preparation calls
`compute/trajectory/floating.py` for uniform-time resampling and velocity
estimation. Task environments own reference progress and reset selection;
world-model transition collection remains with the learning workflow.

`datasets/motion/sources/` decodes PartyMimic, any4hdmi and BONES-SEED.
Importers own take grouping. The builder consumes explicit recording maps and treats names as opaque.
`datasets/motion/corpus.py` builds named splits, checks isolation and publishes
a robot-specific manifest with sampling and evaluation defaults. Consumers
use `MotionCorpus` from `datasets.motion`. Use `MotionSplit.verify` to compare
an existing digest and clip names. Use `verify_archive` to read and check
the actual files in checkpoint joint order before paired evaluation.
Preserve preparation records and upstream notices through corpus selection
and conversion. Namespace them by split and source for paired or mixed inputs.
Bind `MotionCorpus.digest` to the candidate pools, both splits and their
source and recording metadata. The data example
owns the pinned YAMLs under `examples/data_pipeline/motion/datasets/`.
`build_corpus` returns `MotionCorpus`. Iterate `splits()` in source order
and publish `ConvertedSplit` records via `write_retargeted`. Keep all manifest
validation and serialization inside the dataset package.

`retargeting/_pipeline.py` publishes conversions of a selected corpus,
single archive or BVH clips. `retargeting/_jobs.py` schedules whole clips
on spawned workers and separates source geometry checks from target results.
Keep assembly in source order. `compute/motion.py` defines rig and clip records.
The solver must not import dataset or conversion modules. BVH decoding uses a fixed mapping and clip-relative ground.
Cache keys and lazy solver construction use the same staged rig configuration,
URDF and collision meshes. Cache hits need no solver. `extensions/src/embodichain/extensions/robots/motion.py`
combines `motion.yaml` with `retargeting.yaml` offline. Use `tracking.yaml` only for task controls and scoring.
Resolve URDFs through registered robot assets or explicit overrides. Motion directories never select geometry.
`lab/sim/motion/solvers/retargeting/` owns `RetargetSolver`, including FK,
target mapping, Newton IK, swept contact projection and bounded local repair.
Keep robot differences in the rig. `_support.py` separates sole clearance
from tangential motion. `_stance.py` refits only windows that lost support,
preserving the feasible poses if seam or contact checks fail.
Use `quality.json` for clip aggregates, `corrections.npz` for frame-aligned
projection deltas and the motion retargeting benchmark for independent
paired FK errors. Keep learning and reset logic independent of the source rig.

`datasets/motion/sampling.py` owns reference-start curriculum statistics. It mixes
uniform bins, capped low-return softmax and historical low-return weights. Repeated
bins in one completed-episode batch are averaged before EMA updates.
`include_returns=False` preserves the uniform or cluster-balanced base
and any configured failure quota. The sampler checkpoints motion layout
and statistics. The task owns its named sampling RNG.

## Online worker contract

Shared image buffers are allocated by `init_rollout_buffer_from_config()` in
`gym/utils/gym_utils.py`. It expands physical components and combines independent
sensors with the selected robot's mounted defaults, without constructing a
simulation. The environment acquisition switch controls both sources. See
[environment configuration](../env-framework/configuration.md) for ownership.

Online batches also carry engine-local, append-only task/subtask IDs. The shared
registry and `resolve_language(batch)` expose the frozen texts separately from
TensorDict data, without tying old samples to reused trajectory rows. See
[online sampling](online-sampling.md) for capacity and process boundaries.

The creator process owns `start()` / `stop()`. A forkserver worker fills CPU
shared memory: `CREATED → STARTING → READY`; `FAILED` and `STOPPED` are terminal.
Startup waits for initial fill with a timeout and demonstration generation has
bounded attempts. Worker errors are published to all consumers; failed engines
are replaced with new instances rather than restarted.
The monitor waits for sentinel readiness without consuming the forkserver's
single-reader exit-status pipe. Owner and monitor serialize status reads and
process-handle closure with a local lock; shutdown releases it before joining
the monitor. Consumer deserialization recreates that process-local lock.
Workers close their own Gym environment before returning. The parent reaps the
worker before dropping its shared rollout references. Detached validity and
quota eligibility metadata support stopped audits. Consumer copies release
their references independently. Construct a fresh engine for another session.

`sample_batch()` is READY-only. Selection excludes the currently written range,
checks validity/continuity/segment boundaries, and copies the selected payload
while holding the shared write lock. Moving selection or copying outside that scope
can expose partially overwritten rows. Refill follows the configured automatic
or manual policy. Explicit raw-policy recording validates its ordered live
action contracts independently of the expert-controller schema; see
[online sampling](online-sampling.md) before changing stored action meaning.

Distinguish a terminal worker failure from a sampling request with no eligible
unlocked window. The latter raises `DataUnavailableError` (a `RuntimeError`)
immediately without itself setting `FAILED` or triggering a refill. Datasets
propagate both kinds of exception without an automatic retry loop. Applications
can opt into `ODSFlowController` around their manual engine for bounded retries,
refill and plan-based pacing; start/stop and training stay application-owned.

## Persistence contract

`env.step()` buffers frames. An explicit reset/commit reaches
`DatasetManager.apply("save", env_ids)` before physical reset or buffer clearing.
Normal output rows are filtered through the environment-owned `EpisodeContext`;
its lifecycle and rejection rules are owned by
[environment execution](../env-framework/execution.md). Finalization
drains committed work; it does not commit a live rollout. Final partial vector
batches use `commit_env_ids` to select dataset rows while preserving a full
physical reset. The recorder requires an exactly representable integer FPS.

Expert rollout observation/action payloads are allocated without filling the
configured episode capacity. Only entries marked by `valid` may be consumed;
invalid payload values are unspecified. Reset invalidates the selected rows
without clearing their large image tensors. This avoids touching unwritten
CPU RGB-D frames at startup while preserving dtype and observation contents.

Default expert rollout actions use the environment's `ExpertActionSpec`,
independently of the policy action space. The default position mode preserves
active-joint qpos storage and rejects qvel/qf-only controller commands. Position-velocity
mode stores a flat `[qpos, qvel]` vector;
LeRobot feature width and ordered names follow that layout, while episode and
trajectory metadata publish its version, joint names, slices, mode, and
environment `step_dt`.

For [calibrated scenes](../randomization/randomization.md#calibrated-joint-sampling)
the per-episode JSONL sidecar includes the complete calibration snapshot and
the actions use encoder coordinates. Synchronous and asynchronous exports
capture it before row reuse. In LeRobot 0.7.1 the recorder normalizes
single-frame integer extrema to the multi-frame Parquet statistics type.

LeRobot recording preserves that existing expert schema when `action_contract`
is omitted. Expert contracts select `joint_position` or
`joint_position_velocity` and continue to derive width, names, and slices from
`ExpertActionSpec`. Policy contracts select `eef_pose_parallel_gripper` or
`joint_position_parallel_gripper`; their width, ordered names, and term slices
come from the live `ActionManager` descriptors. The descriptor sequence must
match the declared representation and is stored as
`embodichain.action_terms` in action-feature metadata and episode sidecars.
Policy recorders validate EEF finiteness and normalized gripper bounds before
ActionManager processing, then validate again before persistence. A
`ControllerAction` cannot be written into this policy schema.
Recorders consume the task-owned episode instruction snapshot. Program roots,
handwritten `task_instruction`, and explicit per-episode overrides are resolved
by `demo.py`; recorder `instruction` is only a legacy fallback. Snapshots and
segment annotation sources survive async enqueue and fragment export, including
unannotated dynamic programs whose goal remains explicitly unknown.

Language annotations are independent of the action contract: LeRobot `task` /
`task_index` retain the overall task and `subtask` / `subtask_index` identify the
current segment instruction through `meta/subtasks.parquet`. Natural-segment
fragments retain both levels. Missing segment instructions fall back to the
overall task. Executed controller commands are not a separate dataset feature.

`dataset.save_episode()` is the LeRobot commit point. A later depth/sidecar
failure cannot roll back that episode. Fragment IDs provide same-recorder
deduplication and sticky partial-commit errors. Per-episode fsynced commit
journals add durable evidence for offline diagnosis and conservative sidecar
repair; they cannot roll back an unknown SDK commit or resume unfinished videos.
Recording run/source/episode UUIDs link full episodes, fragments and optional
`.pt` replay artifacts. The host still owns state capture and restore.

Async persistence clones tensor payloads to CPU and copies metadata before
enqueue. One FIFO worker owns LeRobot access. Finalize rejects new work, drains,
joins and surfaces errors. Set ``async_queue_maxsize`` to a positive payload
count to apply producer backpressure when memory bounds matter; the default
``0`` preserves the historical unbounded queue. Queue depth and backpressure
time are available through the recorder's async stats.

## Change sites and focused validation

| Change | Tests |
|---|---|
| Public schemas, sources, context wrappers and SDK reads | `tests/data_pipeline/test_schema.py`, `test_sources.py`, `test_lerobot_source.py` |
| Worker states, valid sampling, continuity, DataLoader | `tests/data_pipeline/test_online_data.py` |
| Sync commit, FPS, fragments and depth routing | `tests/gym/envs/managers/test_dataset_functors.py` |
| Legacy/action-contract schemas and official task mapping | `tests/gym/envs/managers/test_dataset_functors.py` |
| Clone isolation, FIFO, errors and drain | `tests/gym/envs/managers/test_async_dataset_functors.py` |
| Save/discard dispatch | `tests/gym/envs/managers/test_dataset_manager.py` |
| Depth codec/temp files/metadata | `tests/data_pipeline/depth_video/` |

For corrupt or duplicate recordings, establish whether failure preceded or
followed the LeRobot commit before changing retry logic. For engine failure,
inspect the shared worker error and attempt limit before adding consumer retries.
Measure writer throughput using a runnable task, recording hardware, image size,
environment count and writer settings alongside the results.
The CPU-only `benchmark_segment_annotations.py` isolates the validated frame-map
lookup from simulation and storage costs.
