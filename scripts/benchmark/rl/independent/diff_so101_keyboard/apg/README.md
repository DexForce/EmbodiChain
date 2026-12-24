# SO-101 keyboard APG with 4,096 training environments

At update 350 the policy typed the target correctly in **211 of 256**
first episodes on benchmark seed 777. The run started from random weights
with training seed 14240. It took 21 min 22 s from launch to saving this
checkpoint on a shared GPU.

| Update | Transitions | Validation on 2731 | Benchmark on 777 |
| ---: | ---: | ---: | ---: |
| 50 | 1,638,400 | 22/256 | — |
| 100 | 3,276,800 | 25/256 | — |
| 150 | 4,915,200 | 31/256 | — |
| 200 | 6,553,600 | 47/256 | — |
| 250 | 8,192,000 | 105/256 | — |
| 300 | 9,830,400 | 170/256 | — |
| 350 | 11,468,800 | 209/256 | **211/256** |

## What changed

The actor produces all six joint commands. Its 51 inputs are computed from
the 1,422 public observation values and fixed robot and keyboard geometry.
The encoder compares the typed prefix to the target to identify the next
letter or Backspace. It uses forward kinematics for the fingertip and
estimates how far the key moved from five triples of visible key centres.
The median limits the influence of neighbouring keys that are held down.
The network learns the motion without inverse kinematics, prescribed joint
targets, demonstrations or weights from another run.

The training reward gives credit for reducing the edit count, approaching
the key, pressing it and releasing a depressed key. It penalizes accidental
keystrokes and pressure on other keys. The original completion and abnormal
termination checks apply throughout.

## Reproduce the run

Use two clean checkouts of `f46109adb` with matching simulation dependencies
and the task extension. Set `RECIPE` to the absolute path of this directory.
Keep [env.train.yaml](../env.train.yaml) in its parent directory. It raises
the training constraint capacity from 128 to 512.

In the training checkout apply both patches and run [train-4096.yaml](train-4096.yaml).

```bash
git apply "$RECIPE/keyboard-model.patch" "$RECIPE/reward.patch"
python -m embodichain.learning.rl.train --config "$RECIPE/train-4096.yaml"
```

The configuration preserves the original limit of 2,000 updates and cosine
schedule. APG uses an eight-step horizon and an initial learning rate of
0.00045. Keep the first checkpoint that reaches 205 validation successes,
testing every 50 updates.

In the evaluation checkout apply only the observation encoder.

```bash
git apply "$RECIPE/keyboard-model.patch"
```

Use [eval-4096.yaml](eval-4096.yaml) with the original task and its
`env.yaml`. Override the world count to 256 for scoring. Use deterministic
actions and count only the first episode of each world. Reject runs with
a solver overflow. Score the locked checkpoint once on the fixed benchmark
seed. Both evaluations finished all 256 episodes.

Checkpoint SHA-256 at update 350

`e3129f2a2d607588c6959dcfeec6efe258a386805043e627d51b19b871cfa3cf`
