# DAgger collection and training

`learning/il/types.py` owns explicit collection requests, policy/expert contracts
and beta schedules. Both adapters initialize private random state in
`begin_collection(request)`; per-lane resets clear episode/control state.
`collector.py` labels the pre-action observation, independently mixes each lane's
acting policy, copies observations before stepping, and emits owned CPU records.
Expert inputs may be privileged; the student view alone enters supervised inputs.
Episode identities combine round and ordinal, independently of request quotas.

`task_program.py` supplies the optional native Task Program expert. It binds one
physical row, the deployment's full-joint position/velocity action contract, and
`expert.environment` with collector `auto_reset=False`. Queries cache proposals;
the wrapper confirms only actual host steps before advancing the bridge and
measuring validation. Nominal mode requires beta=1. Feedback mode admits only
verified effect authority with declared in-flight tracking and rejects
unqualified replay/parallel calls; registered feedback additionally needs a fingerprinted factory/live
lowerer contract. See [Task Program execution](../task-programs/execution.md#parallel-and-registered-calls).
It reuses authored recovery and does not infer arbitrary initial task
state. Admission is not deployment physical qualification.
`scripts/benchmark/task_program/expert_qualification.py` owns the static inventory
and bounded native validation entry point.

`dataset.py` owns full-history aggregation and frame-uniform sampling.
Generic immutable storage and byte-limited read caches belong to
`data_pipeline/datasets/tensor_shards.py`; its LRU reads reuse the common
`data_pipeline/datasets/tensor_cache.py` implementation also used by ODS L2.
Cache eviction changes residency, never full-history sampling eligibility.
Collection indices preserve logical
sample order across transport-specific episode completion order. Index metadata
is cumulative and remains proportional to history size.

`trainer.py` orchestrates collect/aggregate/fit/publish around `SupervisedLearner`.
Only complete round checkpoints support exact recovery. They bind dataset
content, optimizer, RNG, expert identity and recipe/encoder semantics. A failed
round requires restoring a committed checkpoint; older checkpoints require a
fresh destination when newer output already exists. Environment state is reset
from the next request, never restored from an in-flight episode.

`phases.py` owns optional fixed-successful-update activation through
`DaggerPhaseCfg` and `DaggerPhaseController`. Bootstrap and BC warm-up keep beta
at one; an explicit threshold activates constant or linear expert-execution
mixing. The round and streaming trainers register it under `dagger_phase` and
notify it only after a successful learner update. Checkpoints bind the phase
configuration, committed count, activation reason and collecting-policy version;
failed optimizer attempts and policy publication do not advance beta. This gate
does not inspect evaluation scenes or certify the expert. Existing trainers may
omit it and retain their configured round-based beta schedule.

The optional `learning/il/ods.py` backend exports owned policy weights and uses
an importable worker factory returning the same collector, policy and expert
contracts. Complete groups are durably archived before release; release and
bounded copies are owned by [online sampling](../data-pipeline/online-sampling.md).
ODS generation and policy version are separate identities. Whole-group quotas
are required for this backend. Historical helper-only and task intervention launchers are not maintained
by this increment; integrations select the common collection and learner APIs.

ACT-specific encoding, objectives and per-lane inference live in
`extensions/models/policy/act/dagger.py`. Step labels supervise only the current
output and require first-action execution without temporal ensemble. Direct
expert chunks and executed expert segments have distinct encoding entry points;
segment targets stop at resets, handoffs and missing labels.

`experiments.py` contains disabled-by-default stage acquisition/replay and
coverage-release policies. `streaming.py` is an explicit one-group-per-snapshot
variant with bounded update age and waits. Its artifacts support warm starts,
not exact restoration of live producers. Calibration belongs to independent
development scenes and acquisition mapping remains task-owned.

Use `tests/learning/il/`, shard tests and `tests/models/policy/test_act_dagger.py`
for contract checks. The [CPU recipe](../../../examples/learning/dagger/README.md)
exercises the numerical loop. Full robot learning requires an expert covering
learner-induced states; an intervention-only placement expert does not establish
that capability.
