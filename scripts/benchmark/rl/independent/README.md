# Independent reinforcement learning runs

**36 of 57 pairs pass with 4,096 parallel training environments** as of
25 December 2026. Each pair is one environment and one of PPO, APG or SHAC.
The original-reward PPO column is a separate reference. The same 256-world
evaluation applies at every training size.

| Training environments | State | Vision | Total |
| --- | ---: | ---: | ---: |
| 4,096 | 31/42 | 5/15 | 36/57 |
| All recorded sizes | 31/42 | 5/15 | 36/57 |

The five priority reruns all passed at 4,096 environments. Each task and
method pair counts once, including when a separate historical transfer
also passed. The links give the training settings and earlier results.

| Task and method | Update | Transitions | Validation | Benchmark |
| --- | ---: | ---: | ---: | ---: |
| [Camera CartPole PPO](diff_cartpole_camera/README.md#ppo) | 50 | 1,638,400 | 218/256 | 220/256 |
| [Camera CartPole APG](diff_cartpole_camera/README.md#apg) | 70 | 18,350,080 | 226/256 | 226/256 |
| [Camera CartPole SHAC](diff_cartpole_camera/README.md#shac-eager) | 280 | 36,700,160 | 236/256 | 246/256 |
| [Navigation PPO](#navigation-ppo-with-direct-rotor-commands) | 275 | 27,033,600 | 209/256 | 220/256 |
| [OpenArm drawer APG](diff_openarm_drawer/apg/README.md) | 400 | 13,107,200 | 209/256 | 205/256 |

A baseline actor predicts the environment action directly from its observations.
The environment retains its native actuators. A task-specific feedback controller
or a training objective that prescribes the actor's actions disqualifies a run.
Each run starts from random weights or continues its own task and algorithm.

## SO-101 keyboard PPO

The [two-stage PPO run](diff_so101_keyboard/ppo/README.md) reached
**207/256** on validation and **210/256** on the benchmark at update
1,300 (85,196,800 transitions). It resumed its own update 550 checkpoint.
The second stage rewards progress through a key press and release.
The actor learns all six joint commands.

## SO-101 keyboard APG

The [keyboard APG run](diff_so101_keyboard/apg/README.md) reached
**209/256** on validation and **211/256** on the benchmark after 350 updates
(11,468,800 transitions). The policy learned all six commands from random
weights using key travel estimated from observed positions. This result
counts independently of the withdrawn keyboard controller experiments.

## SO-101 keyboard SHAC

The [five-stage SHAC run](diff_so101_keyboard/shac_eager/README.md) reached
**205/256** on validation and **207/256** on the benchmark at update 1,400
(45,875,200 transitions). It continued the same SHAC policy from update 1,300.
The final training reward encourages the fingertip to reach the key's
actuation depth once aligned. All three keyboard methods now pass.

## Navigation APG with direct rotor commands

The [three-stage APG run](diff_arl_nav/apg/README.md) passed at update 1,150
with **209/256** on validation and **205/256** on the benchmark. It continued
from its own 204/256 checkpoint and used a longer clearance forecast during
training. Evaluation used the original task at every stage.

## Navigation PPO with direct rotor commands

### 4,096 environments

[Training config](diff_arl_nav/ppo/train-4096.yaml) · seed 14261 ·
24 control steps per update · 16 mini-batches of 6,144 transitions.
Set `RECIPE` to the absolute directory containing the linked YAML.
Run from a clean checkout of `f46109adb`. The actor uses the depth image
and vehicle state and outputs four rotor commands. Training starts from
random weights and keeps the task's 0.50 m clearance penalty margin and
0.20 m collision radius throughout. Evaluation uses the same deployment.

```bash
python -m embodichain.learning.rl.train --config "$RECIPE/train-4096.yaml"
```

Save every 25 updates. On validation seed 2731 the first eleven checkpoints
scored 0, 0, 36, 95, 138, 150, 180, 188, 192, 202 and **209** successes out
of 256. The first eligible checkpoint at update 275 (27,033,600 transitions)
scored **220/256** on benchmark seed 777. Both evaluations use deterministic
actions and each world's first episode. The checkpoint was written 32 min 5 s
after launch, including startup on a shared GPU.

Checkpoint SHA-256
`a22d029e34f476ccd6e5bab74ce35392bb2ae821315d32a059d41e051f132766`.

### Earlier run with 1,024 environments

[Training config](diff_arl_nav/ppo/train.yaml) · seed 14261 · 1,024 environments
· 24 steps per update. A fresh actor outputs all four rotor commands. It uses
the depth image and vehicle state. There is no flight controller.

Use the training command below with a copy of the YAML. For each stage set
`trainer.iterations` to the cumulative update count and
`trainer.total_timesteps` to that count times 24,576. Start at 100 updates
without a checkpoint. For subsequent rows add
`--resume "$PREVIOUS_CHECKPOINT" --resume-scheduler restore` using the preceding
row's PPO checkpoint. Retain the adaptive schedule and observation statistics.

Through update 600, train in this checkout with the default 0.50 m clearance
penalty margin. That checkpoint passed validation but missed the benchmark
by seven episodes. Preserve that result. For the next experiment, resume its
weights and apply the [training patch](diff_arl_nav/ppo/margin.patch) in a
separate training checkout. Run this command once at its root before update 601.

```bash
git apply scripts/benchmark/rl/independent/diff_arl_nav/ppo/margin.patch
```

This expands only the training penalty margin to 0.75 m. Evaluate every
checkpoint in the unpatched checkout with the 0.50 m margin. The collision
radius stays at 0.20 m. Validate each 100-update stage. Lock the first
eligible checkpoint of each experiment for one benchmark evaluation.
The benchmark seed was seen in the first experiment, so these are fixed-seed
results.

| Updates | Steps | Validation, seed 2731 | Benchmark, seed 777 |
| ---: | ---: | ---: | ---: |
| 100 | 2,457,600 | 2/256 | — |
| 200 | 4,915,200 | 60/256 | — |
| 300 | 7,372,800 | 166/256 | — |
| 400 | 9,830,400 | 199/256 | — |
| 500 | 12,288,000 | 202/256 | — |
| 600 | 14,745,600 | 206/256 | 198/256 |
| 700 | 17,203,200 | 212/256 | 212/256 |

The revised run passed **212/256** benchmark episodes
at 17,203,200 steps. Training processes ran for 2 h 15 min 28 s in total on a
shared GPU, including startup and shutdown but excluding evaluation and queue
time. With the same weights on the earlier room implementation (`6280a9103`),
validation scored 212/256 and the benchmark scored 212/256.
The EC camera shows the vehicle. The analytic obstacles are present in the
depth input and collision checks but have no visible meshes.

Checkpoint SHA-256
`bf29a69eb3ed2091fd597a36dfac45ba48d393e48b10056b23984260ce0d905a`

## Earlier replacement runs at smaller training sizes

| Task | Algorithm | Training config | Seed | Environments | Steps per update per environment |
| --- | --- | --- | ---: | ---: | ---: |
| SO-101 keyboard | PPO | [train.yaml](diff_so101_keyboard/ppo/train.yaml) | 14241 | 1024 | 32 |
| SO-101 keyboard | APG | [train.yaml](diff_so101_keyboard/apg/train.yaml) | 14240 | 1024 | 12 |
| SO-101 keyboard | SHAC (eager) | [train.yaml](diff_so101_keyboard/shac_eager/train.yaml) | 14242 | 1024 | 32 |
| OpenArm drawer (clamp) | APG | [train.yaml](diff_openarm_drawer/apg/train.yaml) | 14243 | 1536 | 16 |
| Navigation | APG | [train.yaml](diff_arl_nav/apg/train.yaml) | 14262 | 256 | 16 |
| Navigation | SHAC (eager) | [train.yaml](diff_arl_nav/shac_eager/train.yaml) | 14263 | 256 | 16 |
| OpenArm drawer (clamp) | SHAC (eager) | [train.yaml](diff_openarm_drawer/shac_eager/train.yaml) | 14264 | 1536 | 16 |

The eight withdrawn results include the previous navigation PPO result,
replaced above, and the seven pairs in this table. With learned outputs set to zero,
the old keyboard controllers alone passed 220, 220 and 211 of 256 episodes in
the order above. The previous OpenArm APG actor used an analytical reach and joint
controller and scored 0 of 256 with its learned outputs disabled.

Navigation previously used a geometric flight controller. The actor now supplies
four normalized rotor commands directly. Each maps to a target thrust of
`3 * action + 3` N, limited to 0.1–6 N, followed by the hover motor dynamics.
The last four state features before the depth image store the previous rotor
commands. The old three-output checkpoints are incompatible. A flight must
last 10 s without a collision and end less than 1.5 m from the target.
The updated check catches positions outside the room even after a vehicle
crosses an entire wall in a single control step. It still checks internal
obstacles at the sampled positions.

OpenArm SHAC previously used training rewards for following a hand-coded gripper
target and drawer speed. Training and evaluation now use the stock
`env.clamp.yaml` without patches. All eight replacements start from fresh `actor_critic`
networks and retain the task success criteria.

The keyboard [training environment](diff_so101_keyboard/env.train.yaml) raises
only the solver constraint capacity (`njmax` from 128 to 512) after an overflow
during exploration. Keep the relative directory layout. For scoring, use the
original keyboard `env.yaml` and reject a replay with a solver overflow.

Set `CONFIG` to the absolute path of the selected training YAML. The four original
replacement runs with seeds 14261–14264 used `6280a9103`. Use the matching checkout
for each navigation PPO recipe above. The first four runs (14240–14243) used
the runtime at `7cbec28286d1503009f9f6445e93f0e537da020b` with these config
files. With matching simulation dependencies and the extension package, run

```bash
python -m embodichain.learning.rl.train --config "$CONFIG"
```

For these earlier replacements, save a checkpoint every 100 updates. Select a checkpoint on a separate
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
