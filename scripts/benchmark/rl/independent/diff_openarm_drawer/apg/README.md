# OpenArm drawer APG

## 4,096 training environments

**205/256 benchmark episodes passed (80.08%).** This matches the minimum
count of 205. The result covers one training seed and one benchmark seed.
Training started from random weights in EC at `f46109adb` with seed 14243.
The APG policy directly controls seven arm joints and the gripper.

[Training config](train-4096.yaml) · [Evaluation config](eval-4096.yaml)

```bash
RECIPE=scripts/benchmark/rl/independent/diff_openarm_drawer/apg
python -m embodichain.learning.rl.train --config "$RECIPE/train-4096.yaml"
```

Each update uses 4,096 environments and eight control steps, or 32,768
transitions. The actor uses an initial action standard deviation of 0.06,
Adam at 0.00025 with cosine decay, an action adjoint cap of 0.15 and
observation normalization. The run uses eager execution. A separate CUDA
graph attempt ran out of memory during capture before any checkpoint.

Training uses the existing `env.facing.yaml` deployment. Its additional
terms reward alignment of the finger axis with the vertical and scale the
hold and opening rewards by how directly the hand faces the drawer.
Evaluation uses `env.clamp.yaml` and the saved observation statistics. The
deployments have identical physics, action mapping and success criteria.

| Update | Transitions | Validation, seed 2731 | Benchmark, seed 777 |
| ---: | ---: | ---: | ---: |
| 100 | 3,276,800 | 0/256 | — |
| 200 | 6,553,600 | 0/256 | — |
| 300 | 9,830,400 | 0/256 | — |
| 400 | 13,107,200 | 209/256 | 205/256 |

Use deterministic actions and each world's first episode. Select the first
checkpoint with at least 205 validation successes and score it once on
the benchmark seed. All 256 episodes finished after 480 control steps.
The opening must exceed 22.5 cm. Both pads must contact the handle and
the hold score must exceed 0.5 for at least 80% of the pull, counted from
openings above 2 cm through the first crossing. The mean final opening
across all benchmark episodes was 23.72 cm.

The qualifying checkpoint was written 28 min 35 s after launch on a shared
GPU, including startup and excluding evaluation. SHA-256 for
`short_open_apg_step_13107200.pt` is
`da3159736f50b568c92c10518b606723ff04104e60d40cde14b506f35ecd0470`.

Several settings changed together, including the horizon, seed, action
noise, gradient cap, learning rate and training reward. The run establishes
that 4,096 environments can pass. It does not isolate a single cause of
the earlier failures.

## Historical transfer

The [original APG policy](https://github.com/DexForce/EmbodiChain/blob/5e0de7cf29d995ae7ab39fe3b231fe4d349cd0ed/examples/learning/diff_mujoco_rl/README_isaaclab_ports.md#L62)
trained from scratch in the example suite with 256 environments and seed 1.
[Replaying the same weights](https://github.com/DexForce/EmbodiChain/commit/5953d278bc03ec3ae48e637de7aae4b1dc041fe6)
gave **215/256 in the suite and 256/256 in EC**. This establishes transfer.
Training in EC also changes how substep joint speeds are handled, so the
two training trajectories can diverge. The withdrawn controller-assisted
run at 221,184 steps was a separate experiment.

The archived evaluations on seed 777 scored 0, 215 and 0 successes out of
256 at updates 5,760, 11,520 and 17,280. The last checkpoint lost the
grasp. We verified the middle checkpoint against its recorded SHA-256
`c9bb9464d1e47669aa0c6a5a56ed7a0a5609123b300f16136984efbbb4d8acd1`.
Replaying that actor with its observation statistics on EC at `f46109adb`
reproduced 256/256. All episodes ran for 480 steps and finished with an
average drawer opening of 24.91 cm.

## Training scale

The [scale change](https://github.com/DexForce/EmbodiChain/commit/c2c95e1d1b4fa4ad8c8bc58ac491c71e5b1c45a3)
kept the 16-step horizon and transition budget. The optimizer now takes
one sixteenth as many steps for a given number of transitions. The historical
run first passed at its second evaluation, at 47,185,920 transitions.
At 4,096 environments even the full budget gives fewer updates than that.

| Training quantity | Original | [EC preset](../../../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/diff_openarm_drawer/agents/apg.clamp.yaml) |
| --- | ---: | ---: |
| Environments | 256 | 4,096 |
| Transitions per update | 4,096 | 65,536 |
| Updates at 47,185,920 transitions | 11,520 | 720 |
| Updates at 235,929,600 transitions | 57,600 | 3,600 |

## What happened in the 4,096-environment retry

This run changed several variables. It used an initial action standard
deviation of 0.05, while both the original and the EC preset specify 0.30.
After update 300 the run resumed with a larger alignment weight and a
restarted cosine schedule. Returns across these stages are incomparable.

| Alignment weight | Updates evaluated | Success at each checkpoint | Observed behavior |
| ---: | --- | ---: | --- |
| 0.5 | 60, 120, 180, 240, 300 | 0/256 | Pads reached the handle at an angle and failed to grip. |
| 2.0 | 330 through 600 every 30 | 0/256 | Pads leveled out but stopped about 8 cm short, below the bar. |

The last scored checkpoint had 39,321,600 transitions. Update 630 was
unscored. A [separate 1,536-environment trial](train.yaml) changed the seed,
learning rate, exploration and action gradient limit. Neither experiment
isolates the effect of parallelism.

## Controlled comparison at a 16-step horizon

Use two copies of the EC preset with seed 1, 4,096 environments, the
original clamp reward, a 16-step horizon and 3,600 updates. Give each
run its own experiment name and save every 60 updates. Set
`policy.initial_action_std` to 0.30 and 0.05 respectively. Start each
actor from scratch and keep the cosine schedule uninterrupted. Compare
grip, opening and hold at matched updates. Both runs started from random initialization.

Use deterministic actions and the checkpoint's observation statistics.
Select the first checkpoint with at least 205 of 256 successful first
episodes on seed 2731. Evaluate those exact weights once on seed 777
with the same threshold. Keep the training and evaluation sizes separate.
