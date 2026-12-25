# SO-101 keyboard PPO with 4,096 training environments

The policy completed **210 of 256** first episodes on benchmark seed 777.
Update 1,300 was the first checkpoint to reach the validation threshold.
Training used seed 14241 and 16 steps per update. Both stages used the
same PPO policy, observation encoder and 4,096 environments.

| Stage | Update | Cumulative transitions | Validation on 2731 | Benchmark on 777 |
| --- | ---: | ---: | ---: | ---: |
| Initial checkpoint used to resume | 550 | 36,044,800 | 17/256 | — |
| New reward | 950 | 62,259,200 | 152/256 | — |
| New reward | 1,150 | 75,366,400 | 195/256 | — |
| New reward | 1,200 | 78,643,200 | 186/256 | — |
| New reward | 1,250 | 81,920,000 | 197/256 | — |
| Locked checkpoint | 1,300 | 85,196,800 | 207/256 | **210/256** |

## What changed

At update 550, 231 of the 239 timed-out episodes had no correct key press
in the final 50 steps. Rewarding proximity and partial key travel allowed
the fingertip to settle near a key without triggering it. The second stage
rewards progress toward the key, changes in depression, correct actuation,
release and a reduction in edits left. It penalizes holding the key down,
pressure on other keys and incorrect presses.

The actor and critic each read 48 features derived from the 1,422 public
observation values and fixed geometry. The encoder finds the next required
letter or Backspace from the target and typed buffer. It computes the
fingertip position and velocity with forward kinematics. PPO learns all
six joint commands from scratch in the first stage. The second stage
resumes only that PPO checkpoint. Neither stage uses demonstrations,
a motion controller or prescribed joint targets.

## Reproduce the two stages

Use clean copies of commit `f46109adb` for each stage and for scoring.
Set `RECIPE` to the absolute path of this directory. Keep the shared
[training environment](../env.train.yaml) in its parent directory.
It raises the training constraint capacity from 128 to 512.

1. Start the [initial run](initial-4096.yaml) with an adaptive learning
   rate starting at 0.00035. Save the checkpoint at update 550.

```bash
git apply "$RECIPE/keyboard-model.patch" "$RECIPE/initial-reward.patch"
python -m embodichain.learning.rl.train --config "$RECIPE/initial-4096.yaml"
```

2. In the second clean checkout, set `PPO_550` to the absolute path of
   `v4096_keyboard_ppo_tips_step_36044800.pt`. The [second run](resume-4096.yaml)
   restarts the adaptive schedule at 0.0002. Its limit of 1,750 updates
   includes the first 550. The passing checkpoint adds 750 updates.

```bash
git apply "$RECIPE/keyboard-model.patch" "$RECIPE/resume-reward.patch"
python -m embodichain.learning.rl.train --config "$RECIPE/resume-4096.yaml" \
  --resume "$PPO_550" --resume-scheduler restart
```

3. In the scoring checkout, apply only the observation encoder.

```bash
git apply "$RECIPE/keyboard-model.patch"
```

Use [initial-eval.yaml](initial-eval.yaml) and [resume-eval.yaml](resume-eval.yaml)
for their respective stages with the original task and `env.yaml`.
Override the number of environments to 256. Evaluate deterministic actions
every 50 updates on seed 2731 and select the first checkpoint with at least
205 successes. Score that checkpoint once on seed 777. Count the first
episode of every environment and reject solver overflows. All 256 episodes
finished on both seeds at update 1,300.

| Update | Checkpoint SHA-256 |
| ---: | --- |
| 550 | `59c9f1b96f1a2a2166c41d2ddcaa9ed53e3ebeac4a1d886ce0e54cf04be8adfd` |
| 1,300 | `0dd6dcf6b28a57244eb3e50edeea28d7cfec1395035165593cf229e4f27ad65e` |
