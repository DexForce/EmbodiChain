# Independent reinforcement learning runs

The benchmark counts **30 of 57** task and method pairs, with 27 of 42 state
results and 3 of 15 visual results. These are retained historical results.
The separate original-reward PPO column is for reference only.

A baseline actor predicts the environment action directly from its observations.
The environment retains its native actuators. A task-specific feedback controller
or a training objective that prescribes the actor's actions disqualifies a run.
Each run starts from random weights or continues its own task and algorithm.

## Replacement runs awaiting a qualifying result

| Task | Algorithm | Training config | Seed | Environments | Steps per update per environment |
| --- | --- | --- | ---: | ---: | ---: |
| SO-101 keyboard | PPO | [train.yaml](diff_so101_keyboard/ppo/train.yaml) | 14241 | 1024 | 32 |
| SO-101 keyboard | APG | [train.yaml](diff_so101_keyboard/apg/train.yaml) | 14240 | 1024 | 12 |
| SO-101 keyboard | SHAC (eager) | [train.yaml](diff_so101_keyboard/shac_eager/train.yaml) | 14242 | 1024 | 32 |
| OpenArm drawer (clamp) | APG | [train.yaml](diff_openarm_drawer/apg/train.yaml) | 14243 | 1536 | 16 |
| Navigation | PPO | [train.yaml](diff_arl_nav/ppo/train.yaml) | 14261 | 1024 | 24 |
| Navigation | APG | [train.yaml](diff_arl_nav/apg/train.yaml) | 14262 | 256 | 16 |
| Navigation | SHAC (eager) | [train.yaml](diff_arl_nav/shac_eager/train.yaml) | 14263 | 256 | 16 |
| OpenArm drawer (clamp) | SHAC (eager) | [train.yaml](diff_openarm_drawer/shac_eager/train.yaml) | 14264 | 1536 | 16 |

All eight earlier results are withdrawn. With the learned outputs set to zero,
the old keyboard controllers alone passed 220, 220 and 211 of 256 episodes in
the order above. The previous OpenArm APG actor used an analytical reach and joint
controller and scored 0 of 256 with its learned outputs disabled.

Navigation previously used a geometric flight controller. The actor now supplies
four normalized rotor commands directly. Each maps to a target thrust of
`3 * action + 3` N, limited to 0.1–6 N, followed by the hover motor dynamics.
The last four state features before the depth image store the previous rotor
commands. The old three-output checkpoints are incompatible. The 10 s time
limit, collision test and final distance threshold of less than 1.5 m are unchanged.

OpenArm SHAC previously used training rewards for following a hand-coded gripper
target and drawer speed. Training and evaluation now use the stock
`env.clamp.yaml` without patches. All eight runs use fresh `actor_critic`
networks and retain the task success criteria.

The keyboard [training environment](diff_so101_keyboard/env.train.yaml) raises
only the solver constraint capacity (`njmax` from 128 to 512) after an overflow
during exploration. Keep the relative directory layout. For scoring, use the
original keyboard `env.yaml` and reject a replay with a solver overflow.

Set `CONFIG` to the absolute path of the selected training YAML. Use the current
PR checkout for seeds 14261–14264. The first four runs (14240–14243) used
the runtime at `7cbec28286d1503009f9f6445e93f0e537da020b` with these config
files. With matching simulation dependencies and the extension package, run

```bash
python -m embodichain.learning.rl.train --config "$CONFIG"
```

Save a checkpoint every 100 updates. Select a checkpoint on a separate
validation seed (2731). For the benchmark, load that checkpoint with
its observation statistics. For the keyboard, set `trainer.gym_config` to
`embodichain/extensions/tasks/configs/tasks/manipulation/diff_so101_keyboard/env.yaml`.
Keep the training deployment for OpenArm and navigation. Use deterministic actions
on 256 environments with seed 777. Count the task's success flag at the first
termination or time limit of each environment. All 256 must finish and at least
205 must succeed. Report the actual score separately from validation.

## Earlier qualifying runs

| Task | Algorithm | First qualifying score | Recipe |
| --- | --- | ---: | --- |
| Shadow handover | APG | 208/256 | [Stages](diff_shadow_handover/apg/README.md) |

This result used seed 777 for checkpoint selection and describes fixed-seed
performance. The handover task counts a pass after 20 steps in the receiving
target region. All 208 successful episodes in the replay eventually dropped
the ball.
