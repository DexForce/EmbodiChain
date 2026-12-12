# Task Program feedback experts and the two-task ODS study

This runner selects the official visual Franka PushCube and dual-camera Panda
StackCube deployments. The physical scenes, sensors and reset distributions
belong to their task components. Learning uses the common IL collectors,
immutable cumulative dataset, ACT adapters and supervised learner.

The historical StackCube task and reference predicates were recovered from
EmbodiChain commit `8b9f8a146540679f71ab7b4e22ba727191f8917c`. The production
task module retains the RLinf copyright and Apache license. The new feedback
geometry preserves the prior reactive teacher's fixed wrist, measured grasp
offset compensation, support-triggered opening and terminal hold.

## Expert and action contracts

Both deployments invoke `ObservedCartesianControl` through configured,
allowlisted registered Semantic Calls. Two 150-control invocations provide
300 current-state labels. Task-owned geometry sources supply desired TCP
poses, opening choices and availability. The Atomic layer generates bounded
DLS joint targets; `TaskProgramExpert` owns query caching, actual-command
receipts, tracking and reset/terminal settlement.

The calls preserve symbolic state. Grasp, support and release are interpreted
from measured geometry; this study does not certify arbitrary symbolic-state
reconstruction. Physical task acceptance is evaluated independently.

The study submits explicit nine-joint position `ControllerAction` targets for
expert and student alike. A single current action is supervised and executed
at every control step. Parallel fingers are projected together to the calibrated
open/close targets. These are distinct from the original StackCube relative
EEF requests; historical scores remain a separately identified reference.

Student inputs contain delivered RGB, measured joint positions, elapsed control
time and color descriptors computed only from RGB. Privileged object poses,
expert phase and recovery state are not student inputs. Bootstrap normalization,
initial model and optimizer/BC checkpoint are shared within each task/seed.

## Methods

| Arm | Data acquisition and fitting |
| --- | --- |
| A | Collect the nominal corpus, then offline fit from the shared BC prefix. |
| B | Expert-only grouped ODS publication overlaps cumulative-history fitting. |
| C | Local frozen-policy collection, aggregate all history, then fit per round. |
| D | C's schedule through ODS, with durable archive before acknowledgement. |
| E | ODS streaming DAgger, refreshing snapshots only between complete groups. |

C/D isolate transport under the same round algorithm. E changes availability
and snapshot freshness. A/B also differ in curriculum; a fixed recorded-trace
benchmark is required for a transport-only overhead claim. Stage/coverage
experiments are disabled in the primary comparison.

The optional protocol field `beta_rampdown_updates` defaults to 4000 successful
post-warm-up updates. With the fixed 2000-update warm-up, a value of 12000 keeps
the same linear 0.5-to-0 schedule but reaches zero at update 14000. Expert-only
arms retain beta one. A different decay defines a separate experiment version.
A declared paired pilot may reuse its same-run bootstrap learner, normalization
and RNG at the BC boundary, constructing a new phase controller from the new
protocol and committed update count. This is a warm start, not exact phase
recovery; the previous phase configuration is not loaded. Formal learning seeds
still collect a new common bootstrap and initialize from cold weights.

The optional `action_reference` is `absolute` by default. The separate
`arm_current_q` recipe stores the same raw nine-joint physical labels, but fits
seven arm targets as `(expert_target - current_qpos) / original_action_std`.
Arm centers are zero; the two fingers retain their original absolute mean,
standard deviation and 0.02 projection threshold. Stored `action_mean` still
contains the raw absolute statistics; the residual codec zeroes its arm centers.
Observation preprocessing,
native ACT L1 and the native physical action contract are unchanged. Residual
normalization and checkpoints declare their codec, and data is committed under
`native-act-arm-current-q-H1-v1`; old manifests cannot be silently retagged.

Bootstrap additionally saves `initial_rng.pt` after the untrained `initial.pt`
and before any optimizer update. A paired residual bootstrap must import a
zero-update learner and its complete initial RNG together, rebuild its raw D0
through public read/append operations, and fit its own 2k updates. It must not
load an absolute BC warm-up as residual weights. Remove the view-generated
`sample_index` when copying raw records. The private `_fit_bootstrap` reuses the
same fitting loop for this declared initialization. Reusing a historical
absolute control requires actual raw-D0, initial, optimizer, sampler and RNG
compatibility evidence; a failed equivalence check requires a new paired
absolute control. This codec experiment keeps beta decay at the original 4000.

## Execution

Create a new run directory containing `protocol.json`, `source_receipt.json`,
the disjoint manifests and explicit expert gate receipts. `prepare.py` freezes
the source scene pool, split and per-seed collection order. Record actual asset
and runtime hashes; `STACKCUBE_PANDA_URDF` binds the exact Panda asset before
configuration decoding. A source checkout may use run-local package metadata
to select its bundled task entry points without modifying the shared runtime.

Before expansion, qualify nominal and disturbed expert execution, verify
query purity/actual receipts, collect a new shared bootstrap corpus, perform the
fixed-update BC warm-up and probe the BC student's visited states. Unavailable
labels block the affected DAgger run. Valid labels from failed task episodes
remain eligible data.

```bash
python -m scripts.benchmark.learning.ods_dagger.driver \
  --root RUN --label bootstrap --mode bootstrap --seed SEED
python -m scripts.benchmark.learning.ods_dagger.study \
  --root RUN --phase train --seeds 615202 615203 615204
python -m scripts.benchmark.learning.ods_dagger.study \
  --root RUN --phase evaluate --panel test --update 24000 --backend spawn
```

`study` checks the frozen source, refuses to overwrite failed or partial jobs,
and maintains the independent evaluation index. The global GPU leases and
experiment slots bound execution to two single-GPU jobs. Allowed/excluded cards
are protocol data, reflecting the user's current allocation instructions.
Only idle cards without compute processes are admitted. Producer and learner
share the allocated card; no DDP is used.

Policy evaluation uses a fresh process for each scene to prevent renderer
history from contaminating paired initial RGB. A paired cohort remains on one
GPU. Verify physical initial states and raw RGB byte identity before computing
paired conclusions. StackCube reports the pinned reference predicate and the
final 20-control strict stability window separately; PushCube retains its
original final distance/height/fall rules. Evaluation never queries the expert.

```bash
python -m scripts.benchmark.learning.ods_dagger.verify_eval \
  --receipts A/receipt.json B/receipt.json --output NEW-verification.json
python -m scripts.benchmark.learning.ods_dagger.audit \
  --root RUN --task stack --seed SEED --arm E --output NEW-audit.json
python -m scripts.benchmark.learning.ods_dagger.report \
  --root RUN --output-dir NEW-REPORT-DIR
```

Audit reads are bounded and do not alter dataset eligibility. Gzip is lossless;
the independent L2 read cache bounds residency, not cumulative history.
Round checkpoints support the public trainer's exact boundary recovery.
Streaming artifacts are warm starts and do not restore live producers.

Raw trajectories, run protocols, checkpoints, media, receipts and reports stay
outside the repository. A partial study is explicitly incomplete. Resource
tables use measured GPU reservation receipts, itemize shared bootstrap and
evaluation costs, and do not sum overlapping production/training durations.
