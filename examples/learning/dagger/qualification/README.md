# Task Program expert qualification

The adapter is implemented independently of ODS. It reuses configured Task
Programs and their existing tracking, effects, recovery and validators. The
supported native action contract is full robot joint positions, or concatenated
joint positions and velocities, with one environment per worker process.

The inventory covers **108 runnable manipulation configurations / 112 physical
backend rows** in configuration reference `60d987a3192e97415e6ecd03650dd00c2ee8f77f`.
This includes the 105 catalog deployments plus three runnable development or
acceptance configurations. The trials used the earlier DAgger code base `7f06c5c4f`; code and
configuration versions are deliberately recorded separately. This is a compatibility audit, not a claim that the older code base
supports every newer deployment field.

- 54 rows pass strict composition and program preflight.
- 9 expert rows cannot preflight against this code base or available assets.
- 48 rows have no Task Program expert; one Task Program is policy-owned.
- Of the 54 preflight passes, 11 are feedback candidates. The other 43 remain
  nominal-only under this adapter's admission contract.

The implementation branch itself contains 85 runnable configs / 89 backend
rows: 50 expert preflight passes, 38 without a Task Program expert, and one
policy-owned program. The current-reference inventory is the superset used for
native qualification; it does not silently omit newly added task families.

## Measured outcomes

The native sweep attempted all **54** preflight-compatible rows: **35 completed**,
**14 failed**, **3 reached the process timeout**, and **2 reached the step bound**.
Seven failures are newer Newton configuration-schema mismatches; one is a
missing cloth asset. The remaining six occur during planning/runtime execution
or segment validation. The two step-bound cases are drawer-storage deployments.
The original harness-only serialization failure was corrected and rerun once;
both its original and corrected receipts are retained. All six planning/runtime
or segment-validation failures were also reproduced through the ordinary
`execute_demo_episode` path without the new expert wrapper; see the
[baseline receipts](baseline-receipts.json). They are not evidence that a new
task-specific DAgger implementation is needed.

The final feedback sweep attempted all **11** admitted candidates: **8 completed**
and **3 failed**. All seven repeated-pick/place variants completed; among four
handover variants, dual Franka completed while W1, dual UR5 and Tianji did not.
Completed cases include 887 actual substitutions of measured joint positions.
These are bounded, single-seed intervention observations, not a statistical
success rate and not a guarantee for arbitrary student-induced states.

## Evidence

- [Complete deployment matrix](matrix.md): every reference configuration and
  physical backend, including unsupported rows and failed native trials.
- [Reference inventory](inventory-current.json) and
  [implementation-branch inventory](inventory-branch.json): strict-loader results.
- [Native receipts](native-receipts.json): raw outcomes, intervention counts,
  actual steps, failure messages and per-process source hashes where available.
- [Run manifest](manifest.json): versions, hardware, seed, horizons and scope.

The nominal sweep and feedback trials use seed 0, one environment per process,
a 3,000-control-step limit and a 120-second process timeout. Rendering uses
`hybrid` with offscreen SDL; task sensors remain active. Movie/dataset output and
visual randomization are disabled. Nominal trials submit exact expert commands.
Feedback trials replace every seventeenth command with measured qpos and zero
qvel, counting only replacements that differ from the expert proposal. Every
successful query is repeated to check that the label stays identical and neither
qpos nor elapsed simulation steps change.

`completed` records normal program exhaustion and its configured segment
validators. `task_success` is the environment's result; where
`physical_acceptance_declared` is false, it must not be interpreted as an
independent final physical objective. That field denotes final rules only;
verified semantic effects and segment validators can still supply measured
acceptance. `failed`, `step_limit`, `timeout` and unavailable configurations
remain visible. A time or step limit is an incomplete trial, not evidence that
no suitable expert can be written.

Initial development receipts are retained, including instrumentation failures.
Their early `config_revision` incorrectly pointed to the code base; each affected
receipt has an explicit provenance correction. Later receipts bind the actual
config origin, source hashes and launcher-config hash. The final feedback pass
uses source contents matching the committed adapter. Repeating the feedback
sweep after lifecycle/identity fixes is recorded as a separate pass, not used to
select a best success rate. There are no trained-policy or multi-seed claims.

## What remains task-specific

The common adapter removes the need to implement a separate Python DAgger expert
for each task that already has a suitable Task Program. It cannot create missing
gripper capabilities, grasp models, measured effects or recovery policies.

The inventory exposes concrete remaining work:

1. **Version and asset compatibility:** newer recovery/planning fields, registered
   predicates, fluid observation fields and some embodiment overrides are absent
   from the stacked base. Some native Newton configurations also require a newer
   physics config schema. Missing cloth/rope assets are explicit gaps.
2. **Feedback qualification:** projected and purely timed programs need measured
   effects, in-flight feedback and bounded recovery before student control can
   be admitted. Fixed-motion replay and unqualified registered/parallel calls
   remain rejected for mixed control.
3. **Physical reliability:** programs can pass admission yet fail planning or
   segment acceptance. Repair and qualify those authored task policies with
   independent perturbation seeds before using them as broad DAgger oracles.
4. **New task experts:** RL-only dexterous-hand, assembly and PushCube deployments
   require an expert definition. They were inventoried but no new expert was
   created in this iteration, following the agreed scope.
5. **Further mechanisms:** task-state-aware suffix selection needs observed
   predicates rather than guessed held-object state. Recovery-stage sampling,
   uncertainty-based expert queries and ODS feedback prioritization can build
   on these contracts once expert coverage has been qualified.

See [design, API usage and reproduction commands](../TASK_PROGRAM_EXPERT.md).

## Publication base

The PR targets #1327 (`codex/standard-dagger`) at `e1b584a9a`, including its
shared L2 cache increment. The adapter was rebased before publication; all source
hashes in the final feedback receipts still match the rebased files. Original
trial commit IDs and configuration references remain unchanged in the receipts.
The native trials were not rerun after this rebase; focused IL, bridge/environment
integration and shared-cache checks validate the updated base separately.

## Code validation

After rebasing onto the current #1327 head, the focused IL, bridge/environment,
shared-cache, documentation-checker and context-tool selection passed **224 tests**.
This is separate from the historical validation and native trials below.

The final focused selection passed **219 tests** across IL, Task Program bridge
and environment integration, API documentation checks and context tooling.
Black 26.10.1 and the read-only API coverage gate passed (5,318/5,318 exports).
The complete Sphinx dummy build succeeded with 943 warnings; a separate strict
build of the newly exposed APIs passed with zero warnings.

Independent architecture/lifecycle and AI/verification reviews were completed.
The confirmed issues were corrected: actual config-source provenance, expert
identity binding to integration/joint layout/control cadence, and validation when
the final executed action coincides with an episode timeout. Regression coverage
also checks repeated-query purity, actual student-action receipts, duplicate
receipts, pre-step dtype/nominal/stale-action rejection, reset ownership and
standard collector integration over multiple episodes.
