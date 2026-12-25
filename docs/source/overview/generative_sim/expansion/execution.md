# Execution and Validation

A collection job has two separate questions. Did the robot satisfy the
task? Did the resulting episode reach durable storage? Count an episode
only after both checks succeed.

## Preflight and run

From a checkout with the SDK, official extensions and simulation
dependencies installed, inspect the UR5 cohort before collecting data.

```bash
JOB=examples/expansion/engine/job.default.yaml
embodichain expansion preflight --job "$JOB"
```

Check `physics_backend`, `num_envs`, `capture_media`, `output_dir` and
`supports_resume`. The example requests eight episodes in at most 16
attempts. For Newton, preflight `job.newton.yaml` instead. Each job
selects a deployment with its own backend.

Start a new run only when the configured output path is unused. The
following commands use the default job above. The first run may need
robot assets and grasp preparation.

```bash
embodichain expansion run --job "$JOB"
embodichain expansion inspect --output /tmp/embodichain-expansion/default
```

## Read the report

The Gym host prepares each compatible batch, executes the program and
records measured states. For the cube task, inspect lift, placement,
release and collision evidence. When a job requires sustained contact,
missing samples cannot establish that the grasp was maintained.

| Cohort inspection field | What it tells you |
| --- | --- |
| `attempts` and `outcomes` | How many attempts were recorded and how each ended. |
| `rollout_attempted` | How many attempts reached physical execution or were still running. |
| `measured_successes` | How many attempts passed the measured acceptance checks. |
| `committed` and `target_episodes` | How many unique receipts count towards the requested quota. |
| `coverage` | How the committed data spans geometry, physical conditions, visual variants and source groups. |
| `stages` and `complete` | Whether collection and the requested downstream stages have finished. |

For example, six commits from eight attempts leave two episodes to collect
towards a target of eight. Look at `outcomes` before increasing the budget.
If a bounded collection stops short, the command exits with status 2.

For a rolling run, read `expansion.json` at the output root and compare
`committed_episodes` for each operator with its quota. Pass a specific
`dataset/<operator>` directory to `expansion inspect --output`.

## Resume or export

For a resumable cohort, reuse the job with its original output directory.

```bash
embodichain expansion resume --job examples/expansion/engine/job.default.yaml
```

Resume verifies pinned inputs, reconciles existing receipts and recovers
frozen writes before scheduling new work. An interrupted rollout that is
retried gets a new attempt identity. Rolling jobs require a fresh run.

If only the export needs to be retried, use the output of a cohort that
requested LeRobot export, such as the [RGB-D example](visual.md).

```bash
embodichain expansion resume --output /tmp/embodichain-expansion/rgbd --stage export
```

This operation reads confirmed artifacts without opening a World.
`stage_complete` refers to the export request. The whole job can still
be incomplete if the collection target was missed. Check the published
dataset with [offline dataset tools](../../../guides/offline_expert_datasets.md)
and see the [CLI reference](../../../guides/cli.md#expansion-engine) for
preview and recovery commands.
