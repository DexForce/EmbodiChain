(task-program-troubleshooting)=

# Troubleshooting

Start with the first failure in the output. Keep the deployment, seed, local
program and full log together. For the Quickstart, reproduce with seed 7,
`--num_envs 1 --max_episodes 1 --physics newton`, the downloaded short
program and data saving disabled.
If the failure occurs during execution, add `--debug-mode` to the complete
Quickstart command to print the failed demo result and per-segment diagnostics.
For configuration failures, begin with the
[resolved deployment report](deployment.md#inspect-the-resolved-deployment)
to identify the selected files, backend, and effective bindings.

The two errors explicitly marked **reproduced** below were observed on the
{doc}`validation` baseline. Other entries describe diagnostic branches; a symptom
alone is not proof of its listed possible causes.

## Debug with a repository skill

Invoke `$add-task-program` in its **Validate/repair** mode. Supply the runnable
deployment, any `--task-program` override, and the first error or failed segment.
The detailed workflow lives in `.agents/skills/add-task-program/references/validation.md`.

1. **Check the configuration offline.** Run the [deployment inspector](deployment.md#inspect-the-resolved-deployment)
   with `--json --explain`. Use `normalized_program` to check the flow,
   `calls[].authored_path` to find the failing occurrence in YAML, and
   `resolved_configuration` to identify which component supplied a value.
2. **Trace the first failed binding.** Check the physical UID and semantic ID,
   then the embodiment resource and the selected call catalog. For an unknown
   call, check its spelling and availability first. Use `$add-semantic-call`
   when the intended operation needs a new registered lowering.
3. **Reproduce execution failures.** Keep the deployment and seed fixed, run
   one environment with `--debug-mode`, and inspect the first failed call.
   Compare the planning or effect result with the segment's
   `metadata.post_policies` and `metadata.validation` to locate the failure.

> Use `$add-task-program` to diagnose this deployment. Static preflight passes,
> but the first Place fails its position validator at seed 7. Trace the selected
> target and compare it with the measured resting pose in the attached log.

## The program or a component file cannot be found

**First check:** the path named by the exception and the current working directory.
`--task-program program.yaml` is relative to your shell directory. Deployment
component paths resolve relative to the deployment file. A physical environment
component by itself is not a runnable deployment.

**Diagnose:** rerun `embodichain show-task embodichain.extensions.tasks:repeated_pick_place`
and compare its deployment with the Quickstart's complete package reference.
Check that the downloaded file is YAML rather than an HTML error page. For a
local deployment, inspect its `environment`, `embodiment`, and `task_program`
references in that order.

**Repair:** use an existing readable program path and a complete deployment.
Do not copy only `task.franka.yaml` into an empty directory while retaining
relative component paths. Python `load_task_program()` takes a filesystem path;
it does not implement the launcher's package-resource lookup.

## The requested physics backend does not match the deployment

**First check** the runnable deployment's `environment` selector. A
`default`/`newton` mapping can select either declared variant with `--physics`.
A single `environment.component` declares one backend in the selected file.

**Repair** by using the backend declared by the component, or by selecting a
deployment with a component for the requested backend. The selected environment
file supplies its own physics settings. See
[select a task and environment](deployment.md#select-a-task-and-environment).

## A scene object is unknown

**Reproduced:** changing the first Pick to `object: missing_cube` raises:

```text
TaskProgramValidationError: $.program.repeat.body[0].steps.pick.object: program.body.items[0].steps.call.object: Unknown scene entity 'missing_cube'. [reference_validation_failed]
```

**First check:** that exact program path. The bracket index is zero-based.
Programs use `entity_id` from `integration.yaml.scene_binding`, which maps to a
physical `simulation_uid`. They happen to both be `cube` here; that is not a
universal naming rule. An affordance such as `cube_grasp` is another semantic
entity, not a substitute for the object itself.

**Repair:** restore `object: cube`. To add a genuinely new object, update its
physical environment and semantic binding through the integration workflow in
{doc}`scene_registry`; renaming the program reference alone cannot add it.
This reproduced error occurred before environment construction and stepping.

## A field is rejected

**Reproduced:** adding `speed: 0.5` under the repeat node raises:

```text
TaskProgramDecodeError: $.program.repeat.speed: Unknown field 'speed'; allowed fields are ['body', 'count', 'kind']. Motion speed/timing belongs in execution_policy.yaml (motion.velocity_limit / motion.sample_count), not in program.yaml. [unknown_field]
```

**First check:** indentation, the node named in the error, and any misplaced-field
hint pointing to `execution_policy.yaml`, `integration.yaml`, or
`task.<embodiment>.yaml`. A field valid in one configuration owner is not
automatically valid in another.

**Repair:** remove the field or move it to the owning configuration file. Use
`embodichain task-program schema --kind program` (or map the checked-in schemas
under `schemas/task_program/` in your local `.vscode/settings.json`) for editor
autocompletion and consult [motion timing](recipes.md#change-motion-timing) for
execution-policy changes. This reproduced error also occurred before stepping.

## The MLLM response fails at a `call` path

With `mllm_payload_mismatch`, check the original JSON at the reported path.
The MLLM frontend looks up each `call` in its original position under the
explicit program tree. For example, a sequential call can be at
`program.items[0].call`.

Emit an `invoke` node with a nested `call` object at that position. See
[choosing a form](authoring.md#choosing-a-form) for the recommended JSON shape
and the call subset accepted by the MLLM frontend.

## A call is unknown or has no lowerer

**First check:** the call's `kind`, and for a registered call its ID/revision,
against the selected integration's catalog. A spelling mistake, unsupported
call family, or missing registered lowerer are distinct possibilities.

**Diagnose:** restore the original supported program. If that works, compare the
new call with the integration's available calls. Integration authors can run
the [read-only deployment inspector](validation.md#maintainer-checks) to perform
catalog preflight and static lowering without constructing a simulator.

**Repair:** use a supported call or add it through the trusted integration.
Do not put Python imports or executable functions in YAML. See
[registered calls](architecture.md#registered-calls) and {doc}`robot_profiles`.

## The program, scene, robot or policy contracts do not match

**First check:** `program_id` and the components selected by `--gym_config`.
`--task-program` only changes the program; it does not replace the integration.

**Diagnose:** compare the integration's required scene and embodiment contracts
with its scene binding and selected embodiment/policy. Also check physical UIDs
against the selected environment. Reusing a program from an unrelated task or
mixing component versions can cause this symptom.

**Repair:** restore a compatible complete deployment and its matching program ID.
Do not rename contract IDs just to silence validation. For deliberate component
composition, follow {doc}`/tutorial/task_program`.

## Grasp generation or motion planning fails

**First check:** the first failing segment/call in the execution log. A static
preflight pass establishes structural compatibility, not physical feasibility.

**Diagnose:** run the original program at seed 7 in one environment; compare the
object pose, target pose, selected robot and grasp affordance. Possible causes
include an unreachable target, incorrect orientation/frame, inadequate clearance,
or an unavailable grasp/IK solution. Preserve the failure trace from `--debug-mode`.

**Repair:** restore a known working target, then change one value at a time. If
the original deployment fails, inspect installation/assets and robot setup before
changing the program. See {doc}`robot_profiles` and
{doc}`/overview/sim/atomic_skills/index` for integration-level planning diagnostics.

### DexUni reports a constraint overflow while preparing grasp labels

The label worker builds a separate gripper simulation. If its log reports
`nefc overflow`, check the capacity of that simulation. Changing the task
world's solver settings alone will not change the label worker.

For example, the UR5 with the DH PGI-140-80 produced validated cube labels
with the fragment below. Use a **Newton-only** copy of the embodiment and
merge these settings into its existing
`skill_profile.runtime_services.grasp_pose_generators.eef` mapping. Keep
the original generator type and sampling fields.

```yaml
validation_physics_config:
  num_substeps: 10
  solver_cfg:
    solver_type: dexuni
    mujoco_options:
      integrator: implicitfast
      cone: elliptic
      impratio: 1000.0
      njmax: 256
      nconmax: 96
```

Point your local Newton deployment at that copy and prepare its grasp cache
again. Check for further capacity or convergence warnings before using the
labels. A successful label run still needs a physical execution check.
See {doc}`/overview/sim/sim_manager/physics/newton/dexuni` for solver options.

## Motion finishes but position or stability checks fail

**First check:** the failed Place segment's `metadata.validation` and
`metadata.post_policies`, in the debug trace or saved episode sidecar.
A completed progress bar or `projected` runtime result does not override a failed
measurement.

**Diagnose:** inspect `position_error`, `object_position`, `target_position`,
`target_value_index`, and the settling status/thresholds. Check that the resting
target list has the same XY/order as the release list and uses the correct center
height. Possible causes include a missed grasp, collision, residual motion,
or a validator that mistakenly checks the elevated release pose.

**Repair:** correct the target semantics or the physical execution problem, then
rerun unchanged acceptance criteria. Do not enlarge the tolerance solely to
obtain a passing dataset. `wait_stable` checks settling; it does not force a cube
into the requested position. See [acceptance boundaries](architecture.md#runtime-lifecycle).

## The task ran but no dataset was saved

**First check:** remove `--filter_dataset_saving` and `--preview`, select a
deployment with a dataset recorder, and use `--dataset-dir` as in the Quickstart.
`--output-dir` is not the ordinary recorder output override.

**Diagnose:** look for the recorder's `Saved dataset to:` path and finalization
message. Check invalid-attempt warnings: a rejected episode may be discarded.
At this baseline the collection summary can say “episode saved” even when saving
is disabled, so it is insufficient evidence. Do not confuse a visualization video
with a state/action dataset.

**Repair:** run the checked program with saving enabled, then use
`preview_lerobot_data ... --latest --expect-segments 4`. A readable dataset root
contains `meta/info.json`. If interrupted during persistence, follow
{doc}`/guides/offline_expert_datasets` for validation/recovery; do not manually
invent a completion record.

## One environment works but randomized or batch runs fail

**First check:** identify the exact selected deployment and whether it enables
expansion, randomized resets, or different collection defaults.

**Diagnose:** retain the seed, environment-row identity, recipe/candidate selection
and per-row failure data. Check object reachability, target frames and acceptance
for the failing row. One successful seed does not establish valid coverage for
other layouts. Reproduce the smallest failing configuration before scaling up.

**Repair:** fix the scene/configuration or narrow its supported variation based
on measured results. Requalify the intended seeds and batch settings. See
{doc}`/guides/run_task` and {doc}`/guides/data_expansion`; expansion is outside
the Quickstart's qualification scope.

## DexSim fails during import

**First check:** run the installation guide's import verification in the same
Python environment as the CLI. During this work, a development DexSim tree failed
with `cannot import name 'reconstruct_cable_rings_kernel'`; a mismatched Warp
installation then produced `DexSim AOT runtime mismatch`.

**Repair:** install the SDK-matched DexSim wheel and its matching dependencies
using the package indexes in {doc}`/quick_start/install`. Verify that DexSim
imports successfully before running physical validation.
