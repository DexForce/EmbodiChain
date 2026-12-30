# Experiment index

Use the [quickstart](../../README.md) to select a study and check its commands.
[studies.yaml](studies.yaml) defines tasks, seeds and method labels.
[variants.yaml](variants.yaml) maps each experimental label to its implementation
and overrides. A study can refer to runs shared with another study.

| Study | Comparison |
| --- | --- |
| `main` | Original CG-SHAC, modified SHAC (`robust`), PPO, CG-NablaPO*. Batch 1, seeds 11, 23, 37, 47, 59 |
| `shac_sdk` | Native CG-SHAC with two output initialization scales and an optional target critic |
| `shac_combined` | Modified CG-SHAC with the current or target critic on G1 rough and Go2 flat, seed 37 |
| `ref`, `explicit` | Spec v1.1, batches 1 and 2 including APG and the shared Isaac Lab reference |
| `old`, `old2`, `model` | Spec v1.0, both batches and a separate Batch 1 comparison with SuperMimic |
| `scaling` | Go2, seed 11, 256 to 4,096 environments. Reuses the 4,096-environment runs from `old` |
| `startup`, `screen`, `pilot` | First 30, 300 or 300 updates. The pilot uses the first 300 updates of the full `std` run |
| `fail`, `align`, `explore`, `ladder` | Startup on H1/G1 rough, common startup across algorithms, fixed exploration, cumulative SHAC changes |
| `controls`, `stock` | One versus six actor fits, clipping and the effect of startup changes on CG-NablaPO* |
| `cap` | Paired direction, step-size and clipping controls, seven tasks, seeds 11 and 23 |
| `go2`, `matchgo`, `tuned` | Go2 step bound and clipping controls, then the robot-specific recipe on all tasks |
| `hold`, `holdgo`, `clip` | Seeds 71 and 83. The last two comparisons restrict the tasks to Go2 |
| `step_limit` | Six actor fits with and without SHAC clipping during backpropagation, seven tasks, seeds 11, 23 and 37 |
| `minibatch` | Instrumented CG-NablaPO* actor fitting, seven tasks, seeds 11, 23 and 37 |

Unless overridden, the suite supplies seeds 11, 23 and 37. The standard
`cg_shac` entry calls the SDK directly. `startup` uses the same update with
extra diagnostics. Keep short runs separate from full-budget comparisons.
The [historical cases](../suites/ablations.yaml) use `runners.train --case`.

## SDK comparison

The `shac_sdk` study keeps the same tasks, rewards, learning rates, observation
normalizer and one Adam policy update per batch. Each run uses the SDK's own
CUDA Graph strategy. All four names have separate output directories.

| Variant | Initial actor and critic output gains | Bootstrap values |
| --- | --- | --- |
| `sdk_reference` | 0.05 and 1.0 | Current critic |
| `small_heads` | 0.01 and 0.01 | Current critic |
| `target_critic` | 0.05 and 1.0 | Target critic |
| `small_heads_target` | 0.01 and 0.01 | Target critic |

The benchmark already uses orthogonal initialization. Only the last layer
of each network changes. With `target_critic_alpha=0.2`, the SDK retains 20%
of the previous target weights and takes 80% from the newly fitted critic
after each round. Both the actor bootstrap and critic targets use this copy.

The [original SDK](https://github.com/DexForce/EmbodiChain/pull/1392)
supports the two current-critic runs. The full comparison uses the learner
from [#1466](https://github.com/DexForce/EmbodiChain/pull/1466).
To reproduce that combination, run the following from the benchmark checkout
with the dependencies and assets in the [setup guide](../../README.md).
Choose an unused sibling directory. Only the new worktree receives the SDK
files. The task registry and viewer stay at the benchmark revision.

```bash
sdk=6d0440d36a858e34c916f4a9d892aea17c7a52f1
git fetch --no-tags https://github.com/DexForce/EmbodiChain.git "$sdk"
git worktree add --detach ../walking-sdk HEAD
cd ../walking-sdk
git restore --source="$sdk" --worktree --overlay -- \
  embodichain/learning/rl embodichain/learning/models/mlp.py embodichain/utils/cuda_graph.py
git restore --source=HEAD --worktree -- \
  embodichain/learning/rl/_workflows.py embodichain/learning/rl/policy_evaluation/viewer.py
export PYTHONPATH="$PWD/extensions/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
pkg=scripts.benchmark.rl.diff_locomotion
python -m "$pkg.experiments.plan" shac_sdk --task g1_37dof_rough --seed 37
```

Append `--execute` to train. Use an independent `--root` for each SDK
revision. To compare versions with the parameters unchanged, run only
`--arms sdk_reference` on both checkouts.

To test the target critic with the modified SHAC update, stay in the same
SDK worktree. The two runs keep the historical output gains and all settings
from `robust`. They write to separate directories from the original study.
The target critic supplies the value at the end of each segment for both
the policy gradient and the critic targets.

```bash
python -m "$pkg.experiments.plan" shac_combined --root outputs/walking-sdk
```

Inspect the two commands per task, then append `--execute`. Use
`python -m "$pkg.experiments.compare" shac_combined --root outputs/walking-sdk`
to compare `robust_current` and `robust_target` within each task. One seed
per task gives a paired example, with no estimate of variation across seeds.

## SHAC controls

| Arm | Difference from the preceding reference | Code |
| --- | --- | --- |
| `warmonly` | Starting at 5%, ramp actor and critic learning rates to their peaks over 20 windows, then apply cosine decay | [startup](../../experiments/startup.py) |
| `direct` | Add to `warmonly` by retaining the advancing reset, command and observation-noise generator states after graph replay | [rollout](../../runners/rollout.py) |
| `std` | After the `direct` update, restore the exploration standard deviation to 0.30. Preserve optimizer moments and joint gradient clipping | [strategy](../../runners/shac.py) |
| `cap` | Shrink the `std` Adam proposal if necessary to satisfy the bound on changes in action means | [bounded step](../../algorithms/shac.py) |
| `natural` | Keep the `cap` bound and replace Adam's direction with the damped action-metric solve | [action metric](../../algorithms/action_metric.py) |
| `robust` | Add relative clipping to `natural` after the existing per-step limit. Each action derivative is capped at three times the full window's lower median length, including zero rows | [bounded step](../../algorithms/shac.py) |
| `wide`, `natural40` | Double the peak bound from 0.020 to 0.040 for `robust` and `natural`, respectively | [variants](variants.yaml) |

For the natural direction, let $J$ be the Jacobian of the policy means on
fixed observations and $g$ the full parameter gradient for ascent. A rotating
quarter of the rows $Q$ estimates the metric. Use 16 conjugate-gradient iterations
on

$$
\left(\frac{J_Q^\top J_Q}{|Q|}+0.020I\right)d=g.
$$

The trial step limits the parameter norm to one and the predicted RMS action
change to the scheduled bound. Measure the actual mean-action change over all
rows and reduce the step until it fits. The bound ramps up for 20 windows,
stays at its peak to 30% of training, then decays to 15% of that peak. This
procedure commits one policy change per rollout. The `cap` control can only
shorten Adam's proposal.

`scaled` selects `wide` on implicit Go2 and `robust` elsewhere. `tuned` selects
`natural40` on implicit Go2 and `robust` elsewhere. These aliases share the
same biped runs. Treat a robot-specific recipe as a selected configuration.

Short controls isolate the effect of detaching the bootstrap gradient (`stopv`),
changing the first critic layer after normalization (`rebase`), gradual statistics
(`slow`), lower actor or critic rates (`actor`, `critic`), a shrinking Adam update
with learned noise (`radius`), and per-step absolute or median clipping (`abs1`,
`med3`). [Window diagnostics](../../experiments/diagnostics.py) compare the same
observations with old and new statistics. These traces describe a rerun.
They cannot identify an unrecorded first failure in a prior run.

## CG-NablaPO* controls

[Target construction](../../algorithms/targets.py) clips finite positive-length
derivatives at three times their lower median. It normalizes the displacement
by the RMS over valid live rows. Both the initial mean and target are bounded
at $\pm6$. Means outside that range receive a restoring target even with a zero
adjoint. [Actor fitting](../../algorithms/fitting.py) optimizes the masked
mean-squared error against fixed targets without repeating the physics rollout.

`n6` adds the `direct` startup settings to the six-fit baseline. `n1` performs
one fit under those same settings. `n6raw` disables relative clipping for
six fits.

In `step_limit`, both arms keep the same warmup, advancing random streams,
target construction and six full-batch fits. `fit_shac` additionally clips each
scene's action gradient to norm 10 during backpropagation. That changes the
gradient reaching earlier actions. The threshold uses the sum of per-scene
returns, equivalent to SHAC's loss-scaled limit. The window trace includes the
counts of clipped and invalid rows, and the largest input and output norms.
Compare these runs in a separate output root for fresh paired repeats of `n6`.

The `minibatch` study uses the original CG-NablaPO* startup for all
five arms, including an independent full-batch control.

| Arm | Fits per rollout | Rows per fit | Sampling |
| --- | ---: | ---: | --- |
| `f6` | 6 | 65,536 | All |
| `q6` | 6 | 16,384 | With replacement |
| `f8` | 8 | 65,536 | All |
| `q8` | 8 | 16,384 | With replacement |
| `e8` | 8 | 8,192 | With replacement |

The rollout has $4096\times16$ rows. With $K$ independent fits of $m$ draws
from $N$ rows, the expected proportion seen at least once is
$1-(1-1/N)^{Km}$. Compare `f6` with `q6` for batch size and `q6` with `q8`
for fit count. The `q8` control matches the draw count and minibatch size in
[NablaMimic, Table 18](https://arxiv.org/pdf/2611.39503v1#page=22).
`e8` matches its ratio of draws to rollout rows. The task, rollout dimensions
and optimizer settings differ.

```bash
pkg=scripts.benchmark.rl.diff_locomotion
python -m "$pkg.experiments.plan" minibatch --task go2_flat_implicit --seed 11
# After running the same plan with --execute
python -m "$pkg.experiments.compare" minibatch --task go2_flat_implicit \
    --seed 11 --reference f6 --runs --windows
```

The planner rotates the order within each task and seed. The row sampler uses
an independent generator per rollout. [Fit probes](../../experiments/fit_probe.py)
measure costs, distinct rows and target error. Compare stage timings only among
instrumented runs. The norm-check interval includes synchronization with the host.

## Paired differences

For matched multi-seed runs, add `--resamples 20000` to `experiments.compare`.
This draws training seeds with replacement within each task and keeps the same
draws for both methods. `sensitivity` contains the 2.5th and 97.5th percentiles,
the range of per-seed means and the range after omitting each robot in turn.
Robot families are grouped by the first component of the task identifier.
The intervals describe the fixed benchmark tasks. They do not estimate
performance on new robots. Missing metric pairs are excluded from sensitivity
analysis for that metric as a whole.

`train_at_budget` and `wall_at_budget` use the latest available checkpoint.
Their `budget_auc` counterparts integrate the last observed success over time
and assign zero before the first evaluation. Both clocks use `--seconds`.
`all_drop` is the mean percentage reduction in squared target error per probe.
`all_step` is the RMS movement as a percentage of the distance to the target.
`all_projection` measures how far that movement proceeds along the target
direction, relative to the target distance.

## Window diagnostics

Add `--windows` to [compare](../../experiments/compare.py) for a study that
records `windows.jsonl` or `fit.jsonl`. The examples below assume completed jobs under the
default root. Use the same filters and root as the corresponding plan.

```bash
pkg=scripts.benchmark.rl.diff_locomotion
python -m "$pkg.experiments.compare" startup --task h1_rough --seed 37 --windows
python -m "$pkg.experiments.compare" cap --reference std --windows
python -m "$pkg.experiments.compare" controls --reference n6 --windows
```

[Window statistics](../../experiments/window_stats.py) pool updates by arm.
Each training run contributes many related windows. Use the paired scores
across seeds for learning outcomes. Exclude skipped updates from the movement
and fitting comparisons.

- **Startup.** Evaluate the same second-window value targets with the first
  critic, once with the new observation statistics and once with identity
  scaling. Keep rewards and terminal masks fixed. From update three, compare
  reset velocity candidates and recovered exploration draws with the previous
  window at matching row positions. Candidates include rows without a reset.
- **SHAC.** Measure the actual RMS change $a$ in the policy mean on the old
  normalized inputs. Count separately how often recomputing the normalization
  moves the same raw observations beyond the bound $b$. Compare
  $(a/b)\cos(\Delta\mu,g)$ with $\max(0,\cos(\Delta\mu_{\rm Adam},g))$.
  The latter gives Adam the entire budget along its proposed action direction.
  Here $g$ is the action derivative after per-step clipping and the action
  clamp. The filtered comparison also applies batch-relative clipping.
  Projection measures local alignment. It cannot predict the training return.
- **Repeated fitting.** For `n1`, `n6` and `n6raw`, measure the RMS target
  error before any fit, after the first fit and after the last. Restrict the
  geometric comparison to fully active, completed fits with a nonzero target
  displacement. For first-step cosine $c$, the smallest squared error along
  that direction, relative to the initial error, is $1-\max(0,c)^2$.
  `beats_first_direction` counts final errors below that minimum by more than
  $10^{-6}$ in relative squared error.

For the `minibatch` study, `--windows` uses the separate fitting probes.
For each probe with positive initial weighted error, compute the reduction
$100(1-E_{\rm after}/E_{\rm before})$ on the whole rollout. Large increases
in error can dominate the mean. `median_drop` pools individual probes across
runs. `decreased` and `increased` count probes in which the error fell or rose.
`lowest_drop` identifies the smallest reduction and reports the RMS distance
to the target, the RMS policy movement and the cosine between those two
directions. The cosine is undefined for zero movement. All probes remain
in the logged data.
