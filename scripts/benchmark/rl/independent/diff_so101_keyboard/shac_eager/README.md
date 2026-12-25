# SO-101 keyboard SHAC with 4,096 training environments

The update 1,400 checkpoint completed **205/256** first episodes on validation
seed 2731 and **207/256** on benchmark seed 777. Both evaluations finished all
256 episodes using the original task. Training used seed 14242 and an
eight-step horizon for 45,875,200 cumulative transitions.

## Training sequence

All five stages use eager SHAC with the same encoder, actor and critic.
The first starts from random weights. Each later stage resumes the checkpoint
in the preceding row, including its optimizer state, and restarts the
learning-rate schedule. Update numbers are cumulative.

| Stage | Training config | Evaluation config | Reward patch | Update | Validation | Actor learning rate at restart |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Approach the next key | [Target](target-4096.yaml) | [Target](target-eval.yaml) | [Target](target-reward.patch) | 250 | 107/256 | 0.0004 |
| Reduce the step size | [Slow](slow-4096.yaml) | [Slow](slow-eval.yaml) | [Target](target-reward.patch) | 300 | 143/256 | 0.00008 |
| Reward actuation and release | [Switch](switch-4096.yaml) | [Switch](switch-eval.yaml) | [Switch](switch-reward.patch) | 950 | 190/256 | 0.000033 |
| Penalize loading adjacent keys | [Guard](guard-4096.yaml) | [Guard](guard-eval.yaml) | [Guard](guard-reward.patch) | 1,300 | 203/256 | 0.000015 |
| Close the remaining gap to actuation | [Hover](hover-4096.yaml) | [Hover](hover-eval.yaml) | [Hover](hover-reward.patch) | 1,400 | **205/256** | 0.000006 |

The actor and critic use 51 features computed from the public observation
and fixed geometry. The policy learns all six joint commands. The final
reward encourages the fixed fingertip to align with the required key and
reach its actuation depth. This term switches off when the key was already
down, so it leaves the finger free to release the key.

## Reproduce the run

Set `RECIPE` to the absolute path of this directory. Keep the shared
[training environment](../env.train.yaml) in the parent directory. It raises
the solver constraint capacity during training. Use a fresh checkout of
`f46109adb03a44ed2736d7646fa0d4c67ef9ef35` for each stage and another for
evaluation. Each reward patch applies to the original task on its own.

Start the first stage and save the update 250 checkpoint.

```bash
git apply "$RECIPE/keyboard-model.patch" "$RECIPE/target-reward.patch"
python -m embodichain.learning.rl.train --config "$RECIPE/target-4096.yaml"
```

For each of the remaining rows, set `PARENT` to the absolute checkpoint path
from the preceding row, `STAGE` to the lower-case stage name and `REWARD`
to the lower-case reward name. For example, the second stage uses
`STAGE=slow` and `REWARD=target`.

```bash
git apply "$RECIPE/keyboard-model.patch" "$RECIPE/$REWARD-reward.patch"
python -m embodichain.learning.rl.train --config "$RECIPE/$STAGE-4096.yaml" \
  --resume "$PARENT" --resume-scheduler restart
```

In the evaluation checkout, apply only the [encoder](keyboard-model.patch).

```bash
git apply "$RECIPE/keyboard-model.patch"
```

Use the evaluation config in the corresponding row. Override the environment
count to 256 and use deterministic actions with the original `env.yaml`.
Check every 50 updates on seed 2731. In the final stage, update 1,350 scored
197/256. Update 1,400 was the first to reach the threshold of 205. Score
that checkpoint once on seed 777 and reject solver overflows.

| Update | Cumulative transitions | Checkpoint SHA-256 |
| ---: | ---: | --- |
| 250 | 8,192,000 | `b88abae6c7e5fb6a5dc257bf93bf103b53731c9fe31850cea8a3c24682ab20a5` |
| 300 | 9,830,400 | `63275c7db08af3232f5e9d97d9943b2eba37b3c87cfec883b1db836909fabfc4` |
| 950 | 31,129,600 | `874d0f0629e60116b45d4d63b000db0840171e259c86e3e56b7ad2ecca4b7c35` |
| 1,300 | 42,598,400 | `2c1f102ff3862e2202e4644c5bd7b03916f7ed60d2696799b02f52a0274f27f2` |
| 1,400 | 45,875,200 | `dd5516717f00ab149722286cf015de1a721064c5078e8e9464236ffdd7e81a72` |
