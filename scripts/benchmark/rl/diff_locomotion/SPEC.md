# Velocity tracking protocol

The primary comparison measures how quickly each method learns to follow commands
on the same DexSim task. Compare physical success across methods. Return depends
on reward design and has no common scale across suites or simulators.

## Tasks and training budgets

| Set | Tasks | Actuation |
| --- | --- | --- |
| [Batch 1](configs/tasks/batch1_implicit_pd.yaml) | `go2_flat_implicit`, `go2_rough_implicit`, `cassie_flat`, `h1_flat`, `h1_rough`, `g1_37dof_flat`, `g1_37dof_rough` | Implicit PD |
| [Batch 2](configs/tasks/batch2_explicit_actuators.yaml) | `go2_flat`, `go2_rough`, `go1_flat_actnet`, `anymal_d_flat`, `spot_flat` | DC motor, MLP, LSTM with detached history, or delayed and remotized PD |

The [registry](envs/robots.py) defines gains, observations, command ranges and
success thresholds. Rough tasks use a five-level heightfield. Training randomizes
initial conditions, uses observation noise and applies velocity pushes. The main
suites disable mass and friction randomization. The perturbation study changes
them at evaluation. With `deterministic=false` and `fp32_refined`, repeating a seed
can still give a different contact trajectory.

Each main run uses 4,096 environments for 41,287,680 real control steps. The initial
evaluation and 21 more at intervals of 1,966,080 steps yield 22 checkpoints. Full
suites disable early stopping. The [historical controls](configs/suites/ablations.yaml)
have a separate 41,943,040-step budget, 2,097,152-step evaluation interval and
early stopping. Compare them on their own grid.

| Method | Work per update | Interpretation |
| --- | --- | --- |
| `cg_shac` | 16 steps per environment, one Adam actor update, 8 critic epochs with 4 minibatches each | Original EmbodiChain CUDA Graph strategy |
| `robust` | Same rollout and critic, one bounded actor update | Modified SHAC with fixed exploration and an approximate natural gradient |
| `cg_nablapo` | Same rollout and critic, six full-batch actor fits | Local NablaPO-inspired strategy, labeled CG-NablaPO* |
| `ppo` | 24 steps, 5 epochs with 4 minibatches each | Model-free PPO with adaptive learning rate |
| `apg` | 16 steps, one actor update | Truncated analytic gradient with an actor-only policy |
| `supermimic` | 16 real steps after initial collection, 24 model updates, up to 8 imagined policy updates | Local world-model control in Spec v1.0, seed 11 |
| `isaac_lab` | RSL-RL PPO in Isaac Lab 3.0.0 GA | External reference with its own task definitions and training rewards |

The budget matches samples. Optimizer work, precision of gradient estimates,
exploration, parameterization and wall time differ. See the
[actor controls](configs/experiments/README.md) for comparisons that change
one setting at a time.

## Training rewards

Let $e_v$ be the norm of planar velocity error, $e_\omega$ the absolute yaw-rate
error and $C_\delta(e)=\sqrt{e^2+\delta^2}-\delta$. Each DexSim reward uses
$r_t=\Delta t\,R_t$ with $\Delta t=0.02\,\mathrm{s}$. The shared continuous
term $B$ contains task-specific regularization and tracking rewards. For most
robots these include $w_v\exp(-e_v^2/\sigma_v^2)+w_\omega\exp(-e_\omega^2/\sigma_\omega^2)$.
Spot uses exponential terms in the error magnitudes and its own regularization.

| Mode | Reward per second |
| --- | --- |
| `isaac_raw` | $B$ plus the local task's discrete contact, gait or termination terms |
| [Spec v1.0](configs/suites/spec_v1_0.yaml) `diff_smooth` | $B+P_1+S_1$ |
| [Spec v1.1](configs/suites/spec_v1_1.yaml) `diff_smooth_v2` | $B+P_2+S_2$ |

$$
P_1=0.25+\sum_{j\in\{v,\omega\}}0.2\,w_j^{(1)}
  \log\left(1+\exp\left(\frac{1-C_{0.1}(e_j)}{0.2}\right)\right).
$$

$$
P_2=b-1.5\,C_{0.25}(e_v)-C_{0.25}(e_\omega).
$$

The default weights for $P_1$ are $(2.5,0.75)$ and $b=2.5$ for $P_2$.
Spot uses $(3,1)$ and $b=3$. The slope of $P_1$ decays at large errors.
$P_2$ keeps a finite corrective slope. The terms $S_i$ include swing clearance,
height-gated slip and safety penalties where configured. Spec v1.1 also enables
the additional swing-clearance term for Spot. Hard termination, resets and
action bounds remain. See [reward assembly](envs/env.py) and
[task-specific terms](envs/reward_terms.py) and [both smooth modes](envs/rewards.py).

PPO and the differentiable methods use the same DexSim training reward within
each main suite. Spec v1.1 also raises the CG-NablaPO* actor learning rate from
$0.001$ to $0.002$ and decays its target displacement. A change between suites
therefore combines several effects for this method.

## Evaluation and aggregation

[Evaluation](evaluation/metrics.py) uses `fp32`, policy means, 256 seeded scenes,
random initial conditions, and no observation noise or pushes. Score the first
episode per scene, up to 1,000 control steps (20 seconds). Let $F_i$ mean that
scene $i$ completed all steps without a fall. Bars denote the time average
of the per-step error magnitudes.

$$
s=\frac{1}{256}\sum_{i=1}^{256}\mathbf 1
\{F_i \land \bar e_{v,i}<0.5 \land \bar e_{\omega,i}<\theta\}.
$$

The yaw threshold $\theta$ is $0.4\,\mathrm{rad/s}$ for quadrupeds and
$0.8\,\mathrm{rad/s}$ for bipeds. Strict success uses $0.25\,\mathrm{m/s}$
and $0.25\,\mathrm{rad/s}$. A completed episode can fail either tracking
threshold. Split total failures into early exits and completed episodes with
tracking errors.

For steps $x_i$ and success fractions $s_i$, the normalized area under the
learning curve (AUC) is

$$
A=\frac{1}{x_m-x_0}\sum_{i=1}^{m}
(x_i-x_{i-1})\,\frac{s_i+s_{i-1}}{2}.
$$

- [Study scores](experiments/compare.py) report $100A$, final percentages and
  paired differences in percentage points. Each task receives equal weight.
  `final_sd` averages within-task sample standard deviations across seeds.
- Threshold time is recorded on the third consecutive evaluation at or above
  80%. Report the hit count alongside the time difference on joint hits.
  At a fixed time budget use the last recorded evaluation available by then.
  Missing observations remain missing.
- The wall-time AUC in each run summary adds the origin $(0,0)$ before the
  first evaluation if necessary. The DexSim wall clock includes setup and
  evaluation. Its training clock subtracts these intervals. The Isaac Lab
  runner reconstructs elapsed time from training and isolated checkpoint
  evaluations. Checkpoint I/O and process setup differ between runners.

## Interpretation limits

The [Isaac Lab runner](runners/isaac_ppo.py) shares the tracking thresholds
and evaluation budget. Both runners reject falls. DexSim includes the final
pre-reset error of a fall in its diagnostic averages. The native wrapper
reports an auto-reset state on that step, so its diagnostic averages omit
the frame. Assets, randomization, command streams and terrain
layouts differ. Both Go2 actuation views share one Isaac Lab DC-motor reference.
Spot uses a flat surface in DexSim and a different native terrain in Isaac Lab.
The [transfer runner](evaluation/isaac_fidelity.py) reorders joints and retains
the receiving task's default pose and action scale. It passes the recorded
root linear velocity directly to the receiving API. An offset between the
root origin and center of mass can contribute to drift. The runner reports
the largest default-joint offset and an active count for each replay step.
Open-loop errors are conditional on both trajectories remaining active.
Historical summaries lack these counts and could carry the last available
error forward. New summaries leave missing comparisons null.

The [SuperMimic runner](runners/supermimic.py) fits a [residual model](algorithms/world_model.py)
using four-step windows and a mask that excludes transitions across resets. Its real-data value targets can propagate across a timeout into the next
episode. Its model fitting and imagined steps consume time outside the real
sample budget. Report this control separately from multi-seed comparisons.
