# Bounded CG-SHAC policy update

This example changes the direction of one policy update in CUDA Graph SHAC.
It uses the existing rollout, per-step gradient limits, value targets, critic
fit and failure checks. A [capture hook](../../../../embodichain/learning/rl/_truncated_bptt_cuda_graph.py#L532-L536)
records the actor inputs, samples and clipped action gradients.

## Results from the walking study

The numbers below come from the original benchmark runs on the learner
merged in [#1392](https://github.com/DexForce/EmbodiChain/pull/1392).

Seven tasks used 41,287,680 samples per run and seeds 11, 23, 37, 47 and 59.
Each cell averages the area under the tracking success curve divided by the
sampling budget. All zero scores are included. The [frozen study](https://github.com/DexForce/EmbodiChain/tree/9c720b3782bdef94743d3738ca8fc8472cf7f7bb/scripts/benchmark/rl/diff_locomotion)
produced the reference implementations and reproduction commands.

| Task | Original SHAC | Bounded SHAC | PPO | Local NablaPO* |
| --- | ---: | ---: | ---: | ---: |
| G1 flat | 17.85% | 81.97% | 19.00% | 84.14% |
| Go2 flat | 54.78% | 73.38% | 87.68% | 82.96% |
| Seven tasks, equal weight | 39.09% | 75.67% | 54.70% | 78.42% |

The [same reward](https://github.com/DexForce/EmbodiChain/blob/9c720b3782bdef94743d3738ca8fc8472cf7f7bb/scripts/benchmark/rl/diff_locomotion/envs/rewards.py#L133-L181)
applied to all methods within a task. It rewards tracking and swing clearance
and penalizes foot slip and unsafe posture. G1 has a soft lower-height barrier.
Go2 also penalizes deviations from 0.34 m. Passing a tracking test does not
guarantee an upright gait.

## Update rule

For a fixed batch of normalized observations, let $J$ be the Jacobian of the
action means and $g$ the full-batch ascent gradient. Estimate curvature on
a rotating quarter $Q$ of the rows. Solve with 16 conjugate-gradient iterations.

$$
\left(\frac{J_Q^\top J_Q}{|Q|}+0.02I\right)d=g
$$

The SHAC objective and critic targets stay the same. The update uses one
direction per batch. The local NablaPO* baseline fits target actions six times
per batch. Neither the target critic nor the hybrid PPO path from
[#1466](https://github.com/DexForce/EmbodiChain/pull/1466) is required.

The [step](step.py) limits the parameter displacement to one and checks
the actual RMS change of the means over the entire batch. The SDK still
computes its Adam proposal. The strategy replaces that proposal and restores
the starting exploration scale after each update. The critic keeps Adam.

In 14 paired runs with fixed exploration, the mean score was 50.54% with
Adam, 21.47% after bounding Adam alone, 76.19% with the bounded natural
direction and 75.54% with additional gradient clipping. The last step
increased the stricter tracking score by 14.05 percentage points overall
and decreased it in all four Go2 comparisons.

## Use in another task

Use a Gaussian policy with a biased Linear/ELU mean network and separate
`log_std` initialized for standard deviation 0.30. The walking benchmark uses
a linear output. The example also supports the final tanh in the SDK
`DiffQuadrupedTrack-v1` actor. Enable action clipping and trainer observation
normalization. Leave `cfg.bptt_options` empty when passing an explicit strategy. The study used 16-step windows and 630 updates. Supply
the task's configured `DifferentiableTrainerCfg`, environment, policy and
`APGActorCritic`. Use `advance_rng=True` only with the frozen study's
checkpoint format. For another environment, keep the default
`advance_rng=False` so the SDK owns checkpoint restoration.

```python
from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainer
from scripts.benchmark.rl.shac.strategy import NaturalSHACStrategy, make_schedule

strategy = NaturalSHACStrategy(total_updates=630, limit=0.02, relative_clip=3.0)
trainer = DifferentiableTrainer(
    cfg=cfg, env=env, policy=policy, algorithm=algo, bptt_strategy=strategy
)
actor_lr = make_schedule(algo.optimizer, 630, 0.08, warmup=20)
critic_lr = make_schedule(algo.critic_optimizer, 630, 0.10, warmup=20)
trainer.collector.reset(seed=37)
for _ in range(630):
    trainer.update_once()
    actor_lr.step()
    critic_lr.step()
```

Set `relative_clip=0` to keep only the native per-step clip. The Go2 trial
also raised `limit` to 0.04. Run the CPU checks from the repository root
with `python -m pytest tests/benchmark/test_shac_update.py`.
