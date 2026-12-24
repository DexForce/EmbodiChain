# OpenArm drawer APG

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

## Controlled comparison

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
