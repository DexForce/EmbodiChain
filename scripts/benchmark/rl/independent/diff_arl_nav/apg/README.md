# Navigation APG with 4,096 training environments

The actor maps vehicle state and depth observations to four rotor commands.
It started from random weights with seed 14262. Every update samples 16
control steps in each of 4,096 worlds. The two continuations use only
checkpoints of this APG run. The three stages total 75,366,400 transitions.

| Stage | Last update used | Learning rate at start | Validation | Benchmark |
| --- | ---: | ---: | ---: | ---: |
| [Stable flight](stable.yaml) | 400 | 0.0003 | 144/256 | — |
| [Clearance at 0.24 s](clearance.yaml) | 1,000 | 0.00012 | 207/256 | 204/256 |
| [Clearance at 0.34 s](forecast.yaml) | 1,150 | 0.000045 | 209/256 | **205/256** |

## Training

Use three separate clean checkouts with the runtime from `f46109adb` and
the matching task extension. Set `RECIPE` to the absolute path of this
directory. Each patch applies independently to the original task. Ensure
that each training process imports its own patched checkout. Keep a fourth
checkout unmodified for validation and benchmarking.

1. In the first training checkout, reward an upright attitude and penalize
   speed and spin. Save the checkpoint at update 400 (26,214,400 steps).

   ```bash
   git apply "$RECIPE/stable.patch"
   python -m embodichain.learning.rl.train --config "$RECIPE/stable.yaml"
   ```

2. Set `STABLE` to that checkpoint. The second stage adds a penalty near
   obstacles and walls, using both current clearance and projected clearance
   0.24 seconds ahead. It uses a 0.75 m penalty margin. Keep the checkpoint at
   update 1,000 (65,536,000 steps), including its observation statistics.

   ```bash
   git apply "$RECIPE/clearance.patch"
   python -m embodichain.learning.rl.train --config "$RECIPE/clearance.yaml" \
     --resume "$STABLE" --resume-scheduler restart
   ```

3. Set `CLEARANCE` to the checkpoint at update 1,000. After the benchmark
   miss, extend the projection to 0.34 seconds and raise its cost coefficient
   from 0.25 to 0.32. Keep the checkpoint at update 1,150.

   ```bash
   git apply "$RECIPE/forecast.patch"
   python -m embodichain.learning.rl.train --config "$RECIPE/forecast.yaml" \
     --resume "$CLEARANCE" --resume-scheduler restart
   ```

The YAML files retain the original job limits. Use the checkpoints at the
updates above for each handoff. From launch to writing the selected weights,
the three stages took 36 min 9 s, 1 h 1 min 44 s and 15 min 24 s on a shared
GPU. These times include startup and exclude the gaps between runs.

## Validation and benchmark

Use the unpatched `env.yaml` for every evaluation, with a 0.50 m penalty
margin and a 0.20 m collision radius. Run deterministic actions with the
checkpoint's observation statistics. Count the first episode of each of 256
worlds. A successful flight lasts 10 seconds without a collision and ends
less than 1.5 m from the goal.

Validate every 50 updates on seed 2731. The counts through each handoff were

| Updates | Successful first episodes out of 256 |
| --- | --- |
| 50–400 | 0, 0, 0, 128, 134, 141, 143, 144 |
| 450–1,000 | 174, 181, 182, 187, 201, 197, 192, 201, 195, 197, 193, **207** |
| 1,050–1,150 | 204, 203, **209** |

Lock the first checkpoint with at least 205 validation successes for one
benchmark on seed 777. The first attempt missed by one episode. The new
training run passed at exactly the threshold. Seed 777 was already known,
so this result measures performance on a fixed benchmark.

An EC replay reproduced the same 205 successful world IDs. In world 0 the
vehicle finished 0.08 m from the goal, with 0.19 m minimum clearance at the
100 sampled positions. The 20 analytic obstacles affect depth and collision
checks but have no visible meshes.

| Update | Checkpoint SHA-256 |
| ---: | --- |
| 400 | `c15421b06878f2ff63f1ffcf75fefa39f6801e52d6accba4f01892f910ce3199` |
| 1,000 | `9492e3c857c3bdaaf544617d5befaa7de2942224065d4ccb24e16637e490deae` |
| 1,150 | `8f4c39a6844b3ae74c2ba3dd30ee3eb4eec0dd4127c9a137dc68ef2a845d2779` |
