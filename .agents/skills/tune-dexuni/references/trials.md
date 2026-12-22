# Running and reviewing trials

Run from the checkout. Choose a fresh output directory for each experiment.
`scripts/run_trials.py` runs each case in a new Python process under the same
interpreter. Omitting `--candidate` measures only the reference. The default
is two runs per setting. Use more repeats for noisy physics. One run is a
smoke test. Set `--tolerance` in loss units before looking at the results.

[Collision preflight](collision.md) runs on all inputs before the first trial.
Stop on findings or missing evidence. Never write back an earlier candidate
after a blocked inspection.

Each `--candidate` supplies a flat JSON object of absolute numeric values.
Only keys in the adapter's baseline `parameters` are eligible. Reject
ineffective overrides, solver path switches, changes to the input fingerprint
or outer physics clock, missing metrics and non-finite losses. Inspect
`run.log` for contact capacity errors and convergence warnings. Preserve
the native diagnostics when narrowing a reproduction.

A candidate must succeed every time without a severe overlap flag. If the
baseline always succeeds, the candidate's worst loss must beat the baseline's
best by more than the tolerance. Among eligible candidates prefer the lowest
worst loss.
The baseline wins ties. With `--holdout`, evaluate the selected setting
against the held-out case's baseline. Repeated command digests, repeated grasp
labels and unchanged settings cannot qualify. A successful baseline must
remain successful with worst loss within tolerance. Require success even if that
baseline failed. Check that each holdout represents different physical input,
and that a shared override makes sense in both cases. Do not use holdout
results to pick another candidate.

## Outputs

- Start with `report.md` and `trials.csv`. Inspect all failure rows. Wall
  time includes startup. Compare replay or episode time separately under
  equivalent conditions.
- Read `baseline.json`, `effective_parameters.json`, `solver_diagnostics.json`
  and each numbered directory's `request.json`, `result.json` and `run.log`.
- `best_config.yaml` is a proposed trial override with a verdict.
  `parameter_diff.json` describes the search selection. Neither is a complete
  deployment. An empty override retains the baseline. Failed holdouts clear
  the proposed override. Review `regression.csv` when a candidate reached the
  holdout stage. Reject any candidate with invalid runs, worse physical
  plausibility or unacceptable resource cost.

## Task-specific writeback

Keep the search isolated. After successful repeat and holdout checks, apply
only the validated parameter differences to the configuration loaded by the
requested task. Skip writeback for exploratory candidates, failed or
incomplete validation, or a later failed replay. Leave holdout tasks unchanged.

- For examples, scope changes to the selected example, fixture and DexUni
  path. Keep shared tutorial helpers, robot presets and solver defaults intact.
- For Task Programs, use supported deployment overrides such as
  `embodiment.overrides.joint_drive_props` for eligible drives. The environment
  owns `physics_config` when `environment.component` is selected. If that
  component is shared, use a task-specific copy referenced only by the target
  deployment. Never duplicate component-owned fields in the deployment.

If no supported task-local configuration can isolate the change, retain the
validated diff and explain the limitation. Changing defaults requires an
explicit user request.

## Adapting a new scene

Use `--adapter /path/to/adapter.py --case CASE`. The driver executes
`python adapter.py TRIAL_DIRECTORY` with the repository as working directory.
Use an adapter you have reviewed. Read `request.json` with `case`, `overrides`
and `reference` (first baseline directory for this case, initially null).
Use a fresh scene and apply overrides before spawning. Keep the scene's
normal cleanup and authoritative physical checks.

Handle `request.get("preflight")` first. In this mode overrides are empty.
Build the same unmodified scene, prepare it, apply any normal initialization
that changes collision or mass properties, then call
`collision_check._inspect_scene(sim, directory, owners)` with absolute input
file paths. Return immediately after writing `collision.json`. Do not play
the commands, produce `result.json` or compute a score. Use the same simulation
context manager for preflight and replay. Split setup from playback so
inspection can return immediately after preparation.

For measured trials, write `result.json` with these fields.

| Field | Required evidence |
|---|---|
| `dexsim` | Installed `dexsim-engine` version including the build suffix |
| `solver_diagnostics` | Prepared scene's `get_solver_diagnostics(include_options=True)` after a physics step |
| `parameters` | Flat numeric readbacks of permitted knobs, including unmodified values |
| `fingerprint` | Stable digest of immutable inputs, including executed commands and durations for open-loop replay |
| `metrics` | Boolean `success`, nonnegative numeric `loss` (smaller is better), named physical metrics with units |

Use null for unavailable optional data. Exit nonzero on an incomplete trial.
Save a measured failed attempt with `success=false` when it reached execution.
Review [physics](physics.md) for parameter eligibility and observation limits.
