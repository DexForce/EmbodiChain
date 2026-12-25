# Learn while simulating

Read the [Streaming DAgger tutorial](https://dexforce.github.io/EmbodiChain/main/tutorial/advanced/streaming.html)
or train a Panda arm from scratch. The learner and the ODS producer run in
separate processes. Collection and evaluation both run Newton with DexUni
on CPU. No pre-trained model, renderer or external dataset is needed.

Install the core SDK and official extensions on Linux. Run from a directory
where you can create a new output folder. First use downloads the Panda assets.

```bash
embodichain run-example learning/dagger/streaming --output outputs/panda-stream --open
```

Open the printed local page during training or reopen `index.html` next to
`progress.js` afterwards. On a remote machine omit `--open` and copy both
files to your browser host. The view reads measurements at update boundaries.
Select a method, arena and update, then press Play or drag to rotate the view.
Each frame projects simulator link origins. The line to the orange target
shows the remaining flange error. The replay is slowed down for inspection.

## Four controlled experiments

| Mode | Who controls the arm | When the learner updates |
| --- | --- | --- |
| `bc` | Expert | After collecting the complete fixed dataset |
| `standard` | Mixture of frozen student and expert | After each complete group |
| `streaming` | Same mixing schedule | From archived history while ODS collects the next group |
| `ods` | Expert | While ODS supplies new demonstrations |

The default `--mode compare` runs streaming, offline BC and standard DAgger.
Select any individual mode for a shorter experiment.

```bash
embodichain run-example learning/dagger/streaming --mode ods --groups 3 --updates-per-group 12 --output outputs/online-bc
```

Each group has 8 parallel arenas and 24 control steps per episode. The default
5 groups and 48 updates per group give 960 labels and 240 successful optimizer
updates per method. Student initialization, target seeds, batch size and
held-out goals match across methods. Standard and streaming DAgger use
expert action probabilities 1, 0.5, then 0. The expert labels all pre-action
states, including states visited by the student. BC uses only expert actions.

## What is measured

The task samples target postures within a bounded neighborhood of home.
The first three joints move and the last four hold their initial targets.
The actor maps three joint errors to bounded corrections. Both controllers
use the same measured angles and home posture to emit seven absolute
position targets. The expert can label every student state in this task.
Evaluation counts a hit when the final flange is within 25 mm of the target
position from FK. This measures local reaching, without a grasp or orientation test.

Compare `report.json` against `streaming/snapshots/events.jsonl` and
`label_events.jsonl`. The ring holds two groups. Commit precedes acknowledgement.
The archived history can grow beyond the ring. Used counts distinct episode/frame
pairs that participated in successful gradient steps. A completion drain can
archive more frames after the last update. A policy version identifies a
frozen student, while a generation identifies an ODS publication.

The dashboard also displays published and requested groups, produced episodes
and buffer capacity at each evaluation boundary.
The chart shows cumulative archived labels per elapsed second, including
evaluation and worker startup. Scheduling affects availability and results.
Eight held-out targets illustrate the data flow and cannot establish a
performance ranking. The streaming checkpoint in `run/streaming.pt` supports
warm starts only. Standard DAgger writes round checkpoints under `run/`.

See the [advanced labs](https://dexforce.github.io/EmbodiChain/main/tutorial/advanced/index.html)
and [DAgger contracts](../README.md) for the algorithms and telemetry.
