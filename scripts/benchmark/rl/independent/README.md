# Independent reinforcement learning runs

A baseline actor predicts the environment action directly from its observations.
The environment retains its native actuators. Each run starts from random weights
or continues its own task and algorithm. A policy with a task-specific controller
that generates actions during evaluation is ineligible.

## Runs awaiting a qualifying result

| Task | Algorithm | Training config | Seed | Environments | Steps per update per environment |
| --- | --- | --- | ---: | ---: | ---: |
| SO-101 keyboard | PPO | [train.yaml](diff_so101_keyboard/ppo/train.yaml) | 14241 | 1024 | 32 |
| SO-101 keyboard | APG | [train.yaml](diff_so101_keyboard/apg/train.yaml) | 14240 | 1024 | 12 |
| SO-101 keyboard | SHAC (eager) | [train.yaml](diff_so101_keyboard/shac_eager/train.yaml) | 14242 | 1024 | 12 |
| OpenArm drawer (clamp) | APG | [train.yaml](diff_openarm_drawer/apg/train.yaml) | 14243 | 1536 | 16 |

The previous four results are withdrawn. With the learned outputs set to zero,
the old keyboard controllers alone passed 220, 220 and 211 of 256 episodes in
the order above. The previous OpenArm actor used an analytical reach and joint
controller and scored 0 of 256 with its learned outputs disabled. All four new
runs use the built-in `actor_critic` policy and the original rewards, with fresh
initializations. They require no patches, custom registrations or old weights.

The keyboard [training environment](diff_so101_keyboard/env.train.yaml) raises
only the solver constraint capacity (`njmax` from 128 to 512) after an overflow
during exploration. Keep the relative directory layout. For scoring, use the
original keyboard `env.yaml` and reject a replay with a solver overflow.

Set `CONFIG` to the absolute path of one of the four YAML files. From a clean
checkout of `7cbec28286d1503009f9f6445e93f0e537da020b` with the matching
simulation dependencies and extension package available, run

```bash
python -m embodichain.learning.rl.train --config "$CONFIG"
```

Save a checkpoint every 100 updates. Select a checkpoint on a separate
validation seed (2731). For the benchmark, load that checkpoint with
its observation statistics. For the keyboard, set `trainer.gym_config` to
`embodichain/extensions/tasks/configs/tasks/manipulation/diff_so101_keyboard/env.yaml`.
For OpenArm, keep the original `env.clamp.yaml` from the training config. Use deterministic actions
on 256 environments with seed 777. Count the task's success flag at the first
termination or time limit of each environment. All 256 must finish and at least
205 must succeed. Report the actual score separately from validation.

## Earlier qualifying runs

| Task | Algorithm | First qualifying score | Recipe |
| --- | --- | ---: | --- |
| Navigation | SHAC (eager) | 206/256 | [Stages](diff_arl_nav/shac_eager/README.md) |
| Shadow handover | APG | 208/256 | [Stages](diff_shadow_handover/apg/README.md) |
| OpenArm drawer (clamp) | SHAC (eager) | 206/256 | [Stages](diff_openarm_drawer/shac_eager/README.md) |

These scores used seed 777 for checkpoint selection and describe fixed-seed
performance. The handover task counts a pass after 20 steps in the receiving
target region. All 208 successful episodes in the replay eventually dropped
the ball.
