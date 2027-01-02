# Reuse a policy update with another task

The policy updates in this directory require PyTorch. The simulation, critic
bootstrap, observation normalizer and episode boundaries belong to the caller.
Use [the experiment index](../configs/experiments/README.md) to reproduce the
benchmark with its training settings.

For one rollout, flatten time and environments in the same order for all inputs.
Hold the policy and normalizer fixed while collecting that rollout. Pass
**ascent** derivatives to both algorithms. Negate loss gradients exactly once.

| Input | Shape | Meaning |
| --- | --- | --- |
| `x` | $(TB,D)$ | Normalized observations used by the actor |
| `raw` | $(TB,A)$ | Sampled actions before bounding, including exploration noise |
| `da` | $(TB,A)$ | Return derivative with respect to the bounded action |
| `valid` | $(TB,)$ | One scalar per row from the rollout's validity mask |

The following CPU example exercises one actor update in two independent
branches. The objective is a synthetic tracking error with a known derivative.
For a real task use the action derivatives from its differentiable rollout.

```python
from copy import deepcopy

import torch
from torch import nn

from scripts.benchmark.rl.diff_locomotion.algorithms.fitting import fit_actions
from scripts.benchmark.rl.diff_locomotion.algorithms.shac import apply_shac_step
from scripts.benchmark.rl.diff_locomotion.algorithms.targets import (
    clip_batched_gradient_norm_median_graphsafe,
    make_targets,
)

torch.manual_seed(11)
policy = nn.Sequential(nn.Linear(5, 16), nn.ELU(), nn.Linear(16, 2))
x = torch.randn(64, 5)
raw = policy(x) + 0.30 * torch.randn(64, 2)
low, high = torch.tensor(-1.0), torch.tensor(1.0)
a = torch.maximum(torch.minimum(raw, high), low)
da = 0.5 - a.detach()
valid = torch.ones(len(x))

# Modified SHAC. Save the gradients before global clipping and the Adam step.
reference = deepcopy(policy)
adam = torch.optim.Adam(policy.parameters(), lr=0.002)
slope = da / len(x)
a.backward(-slope)
gradient = -torch.cat([p.grad.flatten() for p in policy.parameters()])
nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
adam.step()
measures = apply_shac_step(
    policy, reference, x, gradient, slope, raw.detach(), (low, high),
    update=1, limit=0.020, direction="natural", relative_clip=3.0,
)

# CG-NablaPO*. Regress on one set of targets from the same starting policy.
regressor = deepcopy(reference)
optimizer = torch.optim.Adam(regressor.parameters(), lr=0.002)
clipped = clip_batched_gradient_norm_median_graphsafe(da, 3.0)
targets = make_targets(regressor(x), clipped, valid, step_rms=0.08, bound=6.0)
fits = fit_actions(
    regressor, regressor.parameters(), optimizer, x, targets,
    steps=6, batch_size=0, max_grad_norm=1.0,
)
print(measures["actual_rms"], fits.completed)
```

- **SHAC.** Save a separate reference actor each window. Keep optimizer state
  across windows. The benchmark's [SHAC adapter](../runners/shac.py) records
  action derivatives after per-step clipping and preserves the reduction used
  for the loss. It calls `action_limit` to schedule the bound. The example
  uses a constant bound and small derivatives. The action metric supports
  independent biased linear layers separated by unit-alpha ELUs. Another
  architecture needs corresponding Jacobian products. Check them against
  automatic differentiation as in the [CPU tests](../../../../../tests/benchmark/test_locomotion_algorithms.py).
- **CG-NablaPO*.** The [adapter](../runners/nablapo.py) differentiates the
  sum of returns at the bounded actions. Keep target means and weights fixed
  across fits. The regression bound applies to policy outputs before conversion
  to joint targets. It may differ from the simulator's action bounds. For a
  sampling study use a separate device generator and the same row count as
  the selected [variant](../configs/experiments/variants.yaml).
- **New robot.** For this benchmark, add a `LocoTaskSpec` to
  [the registry](../envs/robots.py), verify joint and foot order, action scale,
  termination rules, and the observation layout. Add a study with an explicit
  list of task IDs. Run one short prefix in a fresh directory and inspect
  `effective.json` and `windows.jsonl` before expanding the seed list.
  Document any changes to the reward, control interval or success thresholds.
