# Task Programs

## Resolve the deployment

Run from the checkout with the core and extensions installed in the same environment.

```bash
S=.agents/skills/tune-dexuni/scripts
python "$S/inspect_task.py" HandOver-DexUni-v1
python "$S/inspect_task.py" TaskProgramRepeatedPickPlace-SO101Follower-DexUni-v1
```

An exact Gym ID must resolve to a single local deployment. A runnable YAML path
also works. The inspector uses the installed catalog, physical component resolver
and Task Program preflight. It rejects Default, other Newton solvers and CHA.
For deployments with `environment.newton` or `environment.variants.newton`,
both inspection and replay select that authored component. A deployment with
only a Default variant cannot be used. Check `components.environment` for
the selected file before applying any task-specific changes.
Use `components` for file ownership, `robot` for composed drive declarations
and `rigid_bindings` to translate semantic IDs to simulator UIDs. Preset defaults,
asset inertia and active contact ownership still need verification after prepare.
For compiled calls and policy overrides on a single-backend deployment use
`embodichain task-program inspect DEPLOYMENT --explain --json`. On multi-backend
deployments this general command retains its Default selection. A successful
Newton inspection alone does not qualify a projected execution policy for
the verified expert adapter.

The task adapter runs [collision preflight](collision.md) after reset, before
preparing program grasps or executing commands. Use `--preflight-only` to
inspect the scene without measuring an episode. Report warnings and continue
unless a body has a blocking finding or inspection is incomplete.
Preflight and trials run headless with the deployment's sensor and renderer
settings. The default `auto` renderer lets Gym reserve native rendering when
an enabled camera such as `cam_high` in `HandOver-DexUni-v1` needs it.

## Measure a placement

```bash
python "$S/run_trials.py" --adapter "$S/task_trial.py" \
  --case TaskProgramRepeatedPickPlace-SO101Follower-DexUni-v1 \
  --output /tmp/so101-placement --candidate '{"num_substeps":20}'
```

This adapter supports a single environment, verified expert execution and
one world-frame `object_near_target` validator in the final segment. It uses the
deployment seed or 7 if absent and keeps dataset recording off.
The built-in grasp preparation may populate the label cache on the first run.
The input fingerprint covers the seed, program, selected component files,
prepared labels and actual selected grasp identities.

For calls that sample grasps, the adapter uses the endpoint bindings to
identify the hand and checks the final plan's physical grasp metadata. It
rejects a changed label, object-relative pose, endpoint, order or closing
target. After selection it requests two new affordance branches with the
deployment seed unchanged. Inspect `resample/holdouts.json` and
`fresh-preflight/preflight.md` before reviewing `regression.csv`. For each
object and hand, every sampled grasp must differ in label and object-relative
pose from all grasps used in the search and earlier branches, even across
repeated calls. Each branch must pass its own paired checks.

For an external Pick, `recorded_picks` keeps the prototype identity fixed.
The adapter checks joint commands and timing for qpos replay. Fixed recordings
and explicit grasp targets do not consume sampling branches. When an
`eef_pose` refinement selects a mesh grasp, `program_grasps` also records
the selected label, candidate index, object-relative pose and closing target.
Branches 1 and 2 request the next two feasible anchors within the original
refinement limits. Missing or repeated grasps fail the holdout.

The expert can respond to measured state, so inspect retries
and segment boundaries before attributing a change to contacts alone.

Only `num_substeps` changes in the in-memory task physics config. The outer
physics interval, control rate and label validation settings stay fixed.
`task.json` captures the original declarations. Check `result.json` for active
solver values. Success requires completion and acceptance by
`execute_demo_episode` across the whole program. Loss is final position error
in metres. A low error after a failed transfer cannot qualify. Review peak
lift, elapsed steps and `episode.json` for failed segments and validators.

If preparation fails, keep the log and stop the search. For a MuJoCo
`actfrcrange` error, inspect `zero_effort_rules` and compare the named joint's
`max_effort` with its URDF effort limit and mimic declaration. Changing a passive
joint's drive to bypass initialization invalidates the comparison.
The adapter rejects a trial if a failed segment or one of its parallel branches
reports a `skill_planning_failed` event, regardless of the specific failure code.
It also rejects call preparation errors even when no events were emitted.
A truncated episode cannot be scored. A completed physical failure remains
a valid negative measurement.
Inspect `episode.json` and `solver_diagnostics.json` for the cause. A stop
command after failed IK cannot qualify a physical baseline.

## Extend coverage

For a different measured objective, adapt `task_trial.py` to its scene bindings
and validators. Retain the production bridge, environment reset events, task
targets and acceptance policy. A projected effect alone supplies no physical
verdict. Collect measured evidence or report that the trial is unsupported.
Keep changes local to the decoded environment or an isolated copy of its owning
component. Shared robot defaults and other deployments must remain unchanged.
Use a distinct held-out deployment with a compatible objective and units for
regression. Recheck both its baseline and the candidate with the same settings.
