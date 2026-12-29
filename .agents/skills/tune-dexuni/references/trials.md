# Running and reviewing trials

## Locate the physics settings

Before preflight, trace the supplied file to the scene it launches. Use the
task's normal inputs unless the user specified others. For each setting,
record its source file and key, effective value and intended write location.
Check who else loads that file. Leave the baseline untouched during discovery.

- **Python example.** Follow the entry point, argument defaults, config loaders
  and final overrides into the physics and robot configs used at spawn.
  Record the command and effective settings without `--config`. If the user
  supplied a profile, record its effects separately. Treat an unused profile
  as a candidate. Confirm the adapter's baseline matches the normal launch
  before comparing changes. See the [example adapters](examples.md).
- **Task Program.** Run `python .agents/skills/tune-dexuni/scripts/inspect_task.py FILE`
  from the checkout. Open `components.environment` and compare its authored
  `physics_config` with the resolved values. Trace drive settings through
  `components.embodiment` and the deployment's overrides. For other Gym tasks,
  follow the selected Newton component through the normal config loader.
- If given a component or helper, follow its callers to the runnable task.
  Ask which deployment to tune only if multiple targets remain ambiguous.
  Confirm the resolved settings against the prepared scene before trials.

## Run trials

Run from the checkout. Choose the adapter explicitly with `--adapter` and use a
fresh output directory for each experiment. `scripts/run_trials.py` runs each
case in a new Python process under the same interpreter. The adapter defines
the meaning of `--case` and `--holdout`. Omitting `--candidate` measures only
the reference. The default is two runs per setting. Use more repeats for noisy
physics. One run is a smoke test. Set `--tolerance` in loss units before
looking at the results.

[Collision preflight](collision.md) runs on all inputs before the first trial.
Report warnings and continue. Stop on blocking findings or missing evidence.
Never write back an earlier candidate after a blocked inspection.

Each `--candidate` supplies a flat JSON object of absolute numeric values.
Only keys in the adapter's baseline `parameters` are eligible. Reject
ineffective overrides, solver path switches, changes to the input fingerprint
or outer physics clock, missing metrics and non-finite losses. Inspect
`run.log` for contact capacity errors and convergence warnings. The driver
rejects MuJoCo Warp capacity warnings, Newton and VBD buffer or cache
overflows, and contact reduction hash table insertion failures even if the
process exits successfully. Contacts can be lost before the query counts
dropped rows. Preserve the native diagnostics when narrowing a reproduction.

A candidate must pass the adapter's physical checks on every run. Repeated
entries with the same effective settings share one score. A failed
physical check disqualifies the setting for the entire search. If an adapter
fails or returns invalid evidence during the search, the run exits with
`Invalid trials` before holdouts and leaves the proposed overrides empty.
Without a readback the failed request may match a successful setting after
solver rounding.

Only a baseline that succeeds on every repeat sets a loss bound. In that case
the candidate's worst loss must beat the baseline's best by more than the
tolerance. Among eligible candidates prefer the lowest worst loss. The
baseline wins ties.

With `--holdout`, evaluate the selected setting against the held-out case's
baseline. If the adapter requests resampling, the driver asks it for fresh
inputs **after** selection and successful manual holdouts. Repeated command
digests, repeated grasp labels and unchanged settings cannot qualify. Require
success on every holdout repeat. Compare worst losses within tolerance only
when the holdout baseline also succeeds every time. Check that each holdout
represents different physical input and that a shared override makes sense
in both cases. Do not use holdout results to pick another candidate.

For a task that samples grasps, inspect the resolved source of the grip.
Capture the executed label and side, object-relative transform,
closure command and input fingerprint. Run the same checks on fresh poses
after selection. If the adapter cannot freeze or resample, stop at diagnostics
and report what is missing. Never infer sampling from a filename, a generic
`grasp` field or the presence of an end effector.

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

Update the task's own code or automatically loaded configuration in place.
For inherited settings, add the smallest task-local override. Keep unrelated
keys, shared defaults and other backends unchanged. Never depend on a trial
directory, an environment override or a manual `--config` argument.

- **Python example.** If the loader only reads a profile when `--config`
  is supplied, make it load the validated profile automatically for the
  selected fixture. Alternatively, apply the values in the example's
  DexUni setup after shared settings are constructed and before spawning.
  Preserve explicit profile precedence. Keep the trial adapter and normal
  entry point on the same task settings before applying trial overrides.
- **Gym or Task Program.** Put physics settings in the inline environment or
  the selected physical component. If shared, make a private copy, preserve
  relative references and point only this deployment's Newton selector at it.
  Create `physics_config` there if absent. Merge validated keys at their native
  paths (e.g. `physics_config.num_substeps` or `physics_config.solver_cfg.vbd_options.iterations`).
  Never duplicate component-owned fields in the deployment.
  Use `embodiment.overrides.joint_drive_props` for supported drive changes.

Rerun each targeted input in a fresh process without `--config` or the trial
adapter. Keep the other launch arguments unchanged. Compare each changed
value read back from the prepared scene with the validated run and repeat
the same physical checks. A successful process exit alone is insufficient.
Check that explicit profiles still work and other consumers are unaffected.

## Adapting a new scene

Use `--adapter /path/to/adapter.py --case CASE`. The driver executes
`python adapter.py TRIAL_DIRECTORY` with the repository as working directory.
It puts the checkout and the skill's scripts directory on `PYTHONPATH`.
Use an adapter you have reviewed. Read `request.json` with `case`, `overrides`
and `reference` (first baseline directory for this case, initially null).
Use a fresh scene and apply overrides before spawning. Keep the scene's
normal cleanup and authoritative physical checks.

Handle preflight and any [resampling request](#post-selection-resampling)
before replay. For `request.get("preflight")`, overrides are empty.
Build the same unmodified scene, prepare it, apply any normal initialization
that changes collision or mass properties, then call
`collision_check._inspect_scene(sim, directory, owners)` with absolute input
file paths. Return immediately after writing `collision.json`. Do not play
the commands, produce `result.json` or compute a score. Use the same simulation
context manager for preflight and replay. Split setup from playback so
inspection can return immediately after preparation. The driver requires a
known rigid solver path (`solver`), a boolean coupling flag (`two_way`) and
the installed version (`dexsim`) in each case's preflight evidence. All
trials, including the first baseline, must match their own case's values.

For measured trials, write `result.json` with these fields.

| Field | Required evidence |
|---|---|
| `dexsim` | Installed `dexsim-engine` version including the build suffix |
| `solver_diagnostics` | Prepared scene's `get_solver_diagnostics(include_options=True)` after a physics step |
| `parameters` | Flat numeric readbacks of permitted knobs, including unmodified values |
| `fingerprint` | Stable digest of immutable inputs, including executed commands and durations for open-loop replay |
| `metrics` | Boolean `success`, nonnegative numeric `loss` (smaller is better), named physical metrics with units |
| `frozen_inputs` (optional) | Object of additional invariants such as scoring boundaries. Must match the first baseline for that case exactly. Keep the fingerprint independent of scoring choices. |
| `report` (optional) | A `description` string and a `columns` object mapping headings to formatted string values for that trial. Use the same headings throughout the experiment and keep raw numbers in `metrics`. |
| `resample` (optional) | Set to `true` for sampled inputs that require fresh holdouts. Omit or set to `false` for fixed inputs. |

Use positive finite numbers for solver `dt` and `last_substep_dt` and a
positive integer for `num_substeps`. Collision evidence requires a positive
integer `pieces` and three finite `com_mm` coordinates for each measured body.
Boolean values cannot substitute for numbers. Check `preflight.md` when
the driver rejects incomplete evidence.

An adapter can report a physical metric named `error`. The driver records
execution and validation failures separately in `trial_error`. Keep the
reserved names `trial`, `case`, `name`, `overrides`, `wall_s`, `trial_error`,
`grasp`, `fingerprint`, `parameters` and `report_columns` out of `metrics`.

Use null for unavailable optional data. Exit nonzero on an incomplete trial.
Include every disqualifying physical condition in `metrics.success`. Save a
measured failed attempt with `success=false` when it reached execution. An
optional `metrics.failure` string explains the failure in the report.
Review [physics](physics.md) for parameter eligibility and observation limits.

### Post-selection resampling

When the search baseline declares `resample: true`, the driver invokes the
same adapter with the `resample/` directory. Its `request.json` contains
`resample: true`, the search `case`, the selected `overrides`, the first
baseline directory in `reference`, and the baseline directories for the
search and manual holdouts in `history`. Read their `result.json` files to
exclude previously executed inputs. Keep the original sampling policy.

Write `holdouts.json` as a list of at least two distinct new cases. An
optional `expected` object names top-level result fields that every replay
must reproduce. For example, an adapter can freeze a generated input ID.

```json
[
  {"case": "sample-a", "expected": {"input_id": 17}},
  {"case": "sample-b", "expected": {"input_id": 42}}
]
```

The driver preflights every fresh case under `fresh-preflight/` and pairs its
baseline and selected settings. It rejects repeated fingerprints and checks
sampled grasp evidence when present. A failed hook, missing cases, changed
evidence or failed holdout clears the proposed overrides. See `resample/run.log`,
`fresh-preflight/preflight.md` and `regression.csv`.
