# Gradient-based adversarial domain randomization (Grad-AdvDR)

**Grad-AdvDR** uses gradients from a differentiable rollout to find physical
conditions that increase the current policy's loss. The policy learns from
these difficult cases alongside fresh uniform samples. Use it when you know
plausible bounds for uncertain parameters and can differentiate the task loss
with respect to each parameter.

For example, a hover controller can undershoot its target with a heavy body
and overshoot with a light one. The gradient tells each simulated world which
way to change its mass given its current trajectory.

## Run the Hover example

Install the {ref}`official extensions <official-task-environments>` and use
CUDA with a DexSim build that supports the DexUni MuJoCo adjoint. Run the
**dynamics** recipe. The FK variant commands velocity directly and has no
mass parameter to optimize.

```bash
HOVER=embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover
embodichain train-rl --config "$HOVER/agents/apg.yaml"
tensorboard --logdir outputs
```

Two files control the experiment. The {ref}`training tutorial <rl-training-config>`
includes both full recipes.

* **`env.yaml`** enables the adjoint and binds `body_mass` at row `0` to
  the name `mass` under `env.differentiation.params`. Each world gets its
  own mass between 0.9 and 1.1 kg. The nominal mass is 1 kg.
* **`agents/apg.yaml`** enables the controller with this block and inherits
  the other {ref}`controller defaults <advdr-options>`.

```{literalinclude} ../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover/agents/apg.yaml
:language: yaml
:start-at: trainer:
:end-before: policy:
```

In TensorBoard, select the `hover_apg` run. The first two updates sample all
16 masses uniformly. Updates **3, 5, 7 and 9** can take an adversarial step.
With valid gradients and no skipped updates, `train/adv_dr/steps_taken` ends
at **4**, while `train/adv_dr/stepped` ends at **0** because update 10 is
between steps. Each update contributes 16 worlds × 16 control steps, so the
first ascent appears at global step 768.

## Why the two gradients point to different updates

Uniform domain randomization (Uniform-DR) minimizes expected loss over a
fixed distribution. It can miss combinations of extremes. If failure needs
four independent parameters to each fall in a specific tenth of their
range, only one in 10,000 uniform draws hits that region on average.

There are several ways to search for harder cases.
[Robust adversarial RL](https://proceedings.mlr.press/v70/pinto17a.html)
trains a second policy to apply disturbances. A black-box search such as the
[cross-entropy method](https://www.jmlr.org/papers/volume18/14-467/14-467.pdf#page=27)
can refit a sampling distribution to high-loss trials. Grad-AdvDR moves
the physical parameters directly using the loss gradient in each world.

Write {math}`\theta` for the policy weights, {math}`\phi` for one world's
physical parameters and {math}`\Phi=[l,h]` for their allowed ranges. The
robustness objective is the following minimax problem.

:::{math}
\min_\theta \max_{\phi \in \Phi} \mathcal L(\theta,\phi)
:::

Here {math}`\mathcal L` is the actor loss for the chosen
{ref}`APG algorithm and BPTT strategy <rl-apg-variants>`. In the closed loop
{math}`a_t=\pi_\theta(s_t)` and {math}`s_{t+1}=f(s_t,a_t,\phi)`, a mass
change affects subsequent states, actions and rewards. Backpropagation
through time (BPTT) follows these dependencies to both sets of inputs.

```mermaid
flowchart TD
    A["Bind per-world physics parameters"] --> B["Roll out the policy and compute actor loss"]
    B --> C["Backpropagate through the dynamics"]
    C --> D["Policy descent · all worlds"]
    C --> E["Physics ascent · adversarial worlds"]
    E --> F["Clip to bounds and periodically reseed"]
    D --> G["Next update"]
    F --> G
    H["Fresh uniform samples · anchor worlds"] --> G
```

On an adversarial update, the controller binds a fresh differentiable
**leaf tensor** for each bounded parameter. The policy optimizer uses
{math}`\nabla_\theta\mathcal L` to reduce loss across the batch. The
controller reads {math}`g=\nabla_\phi\mathcal L` from those leaves after
the same backward passes. This requires parameter derivatives but no separate
adversary rollout. A strategy can still use multiple backward calls or
replay blocks.

For each adversarial world the default `sign` mode updates component
{math}`i` by projected gradient ascent.

:::{math}
\begin{aligned}
d_i &=
\begin{cases}
\operatorname{sign}(g_i) & \text{if } g_i \text{ is finite and } |g_i| > \varepsilon \\
0 & \text{otherwise}
\end{cases}\\
\phi_i^{+} &= \operatorname{clip}
\bigl(\phi_i+\alpha(h_i-l_i)d_i,\;l_i,\;h_i\bigr).
\end{aligned}
:::

Scaling by the span gives the same fractional step for parameters with
different units. In Hover, `adv_alpha=0.1` gives a 0.02 kg step. A positive
mass gradient at 1.09 kg proposes 1.11 kg, which clips to 1.10 kg.
Here {math}`\alpha` is `adv_alpha` and {math}`\varepsilon` is `grad_eps`.
In `normalized` mode the controller divides each valid gradient by the
root mean square of valid adversarial entries for that parameter key,
then clips the direction to {math}`[-1,1]`. Weaker gradients can thus take
smaller steps.

## What happens on each update

{class}`~embodichain.learning.rl.adversarial_dr.GradAdvDRController` wraps
the trainer's existing update. It initializes the batch uniformly and
assigns the first `round(num_envs * adv_frac)` worlds (at least one) to
the adversarial group. The remaining **anchors** sample the whole range
on every update. The schedule uses zero-based policy update attempts.

```text
before_update(u):
    if u < warmup:
        resample all worlds uniformly
    else:
        resample only the anchors uniformly
    active = u >= warmup and (u - warmup) % interval == 0
    bind gradient leaves if active, detached values otherwise

run the selected BPTT strategy once

after_update(u, metrics):
    if active and the policy update was not skipped:
        apply bounded ascent to valid adversarial entries
        if any entry qualified: count a step and reseed if due
    bind detached values and log the adversarial group
```

The uniform anchors maintain coverage while the adversarial group searches
for failures. Ascent follows a local gradient over the selected horizon.
It cannot certify a global worst case. At a contact switch the local
derivative can also be a poor predictor of the next rollout.

(advdr-options)=
## Configure and tune the controller

Omitting `trainer.adversarial_dr` or setting it to `null` disables the
controller. Supplying a mapping, even `{}`, constructs
{class}`~embodichain.learning.rl.adversarial_dr.AdversarialDRCfg` with
the following defaults.

| Field | Default | Effect |
| --- | --- | --- |
| `enabled` | `true` | Set to `false` to disable the controller while retaining its settings. |
| `adv_frac` | `0.5` | Fraction of worlds assigned to ascent, in `(0, 1]`. At `1` there are no uniform anchors after warmup. |
| `adv_alpha` | `0.10` | Positive step size as a fraction of each component's range. |
| `adv_warmup_updates` | `40` | Number of initial uniform updates. Set to `0` to start ascent immediately. |
| `adv_interval` | `2` | Attempt ascent every N updates starting with the first update after warmup. |
| `adv_reseed_every_adv` | `4` | Resample a subset of adversarial worlds after this many successful ascent steps. Set to `0` to disable reseeding. |
| `adv_reseed_frac` | `0.25` | Fraction of the adversarial group to resample together across all keys, in `(0, 1]`. At least one row is redrawn when due. |
| `update_mode` | `sign` | Use `sign` or `normalized` for the ascent direction. |
| `grad_eps` | `1e-8` | Ignore non-finite gradients and entries with magnitude at or below this threshold. |
| `seed` | `null` | An integer gives the controller its own random generator. Otherwise it uses the default generator. |

Start with meaningful physical bounds and enough warmup for the policy to
learn basic control. Adjust one setting at a time and check performance at
fixed parameters.

* If nominal return drops, reduce `adv_frac` to retain more anchors. Check
  the actual group size after rounding, especially in small batches.
* If the same worlds stay at a bound, try a shorter reseeding period or a
  larger reseeded fraction to explore other failure modes.
* If training becomes unstable when ascent starts, reduce `adv_alpha`,
  lengthen `adv_interval` or extend warmup. A longer interval holds the
  adversarial values fixed between attempts while anchors keep changing.

To resume, keep the controller configuration, parameter names, shapes and
bounds compatible with the checkpoint. The trainer restores the current
batch, ascent count and any dedicated generator state. See
{ref}`resume training <rl-training-resume>`.

## Connect a custom environment

With a {ref}`differentiable Gym task <rl-differentiable-scene-tasks>`,
choose `dynamics` and enable the solver adjoint. Under
`env.differentiation.params`, select a group and entity for each variable.
An entity can be a name or a zero-based row in that group. Give it a unique
name, finite bounds and the default `batched: true`. The controller targets
all bounded keys. Omit the bounds for parameters you want to leave alone.
See {ref}`differentiable MuJoCo and Grad-AdvDR <rl-grad-advdr>` for the
supported parameter groups and runtime contracts.

For a custom tensor environment, implement
{class}`~embodichain.learning.rl.env.DifferentiablePhysicsParamsProtocol`
on top of the differentiable environment contract. If the environment
declares a `differentiation_spec`, set `physics_params=True`.

| Method | Contract for a scalar mass in B worlds |
| --- | --- |
| `physics_param_bounds()` | Return `{"mass": (0.9, 1.1)}`. For a vector, supply scalar limits or limits matching its trailing shape. |
| `default_physics_params(batched=True)` | Return `{"mass": tensor}` with shape `(B,)` on the environment device. A vector of width two uses `(B, 2)`. |
| `set_physics_params(params)` | Keep the supplied tensors connected to subsequent steps. Accept `None` to restore nominal parameters. |

For example, if `self.mass` holds the bound tensor, use
`force / self.mass[:, None]` for a `(B, 3)` force. Calling `.item()`,
detaching the mass or copying it into a buffer under `no_grad` breaks the
gradient path. Check a short rollout with a nonzero control and a
mass-sensitive loss. The bound leaf should receive a finite, nonzero gradient
after backward. The
[controller tests](https://github.com/DexForce/EmbodiChain/blob/main/tests/learning/test_adversarial_dr.py)
show a tensor environment with two parameters.

## Diagnose a run

Inspect the following TensorBoard scalars or the corresponding entries in
`trainer.get_summary()["train_history"]`. Each entry describes one policy
update attempt.

| Observation | What to check |
| --- | --- |
| No `train/adv_dr/` metrics | Check that the recipe selects a differentiable trainer and enables `adversarial_dr`. The environment must expose at least one bounded per-world parameter. |
| `train/adv_dr/stepped` stays zero | Check warmup and cadence first. The default warmup exceeds the entire ten-update Hover run, so the example overrides it. Then check `train/skipped_update` and the parameter gradients. |
| `train/adv_dr/steps_taken` rises but mass barely changes | A step counts when any key has a valid adversarial gradient. Clipping can leave values unchanged. Opposite movements can also cancel in the mean. |
| `mean`, `q25` and `q75` under `train/adv_dr/mass/` converge | These summarize the adversarial rows after any ascent and reseeding, flattening all components per key. Inspect `trainer.adversarial_dr.current_params()` for individual rows. |

## Compare nominal, uniform and adversarial training

Training returns come from different mass distributions. To compare policies,
run three fresh jobs and evaluate the same checkpoint role on the same fixed
masses. For Hover, keep the dynamics, seed, policy, optimizer and ten-update
budget unchanged. Use the run above for Grad-AdvDR. For the other two jobs,
copy the `agents/apg.yaml` recipe from {ref}`the tutorial <rl-training-config>`
and edit only the following fields under `trainer`.

| File | `exp_name` | `adversarial_dr` |
| --- | --- | --- |
| `nominal.yaml` | `hover_nominal` | Remove the block. Hover uses its default mass. |
| `uniform.yaml` | `hover_uniform` | Keep `seed: 7` and set `adv_warmup_updates: 10` so every update resamples all worlds. |

```bash
embodichain train-rl --config nominal.yaml
embodichain train-rl --config uniform.yaml
```

If you change the training budget, extend the uniform run's warmup to cover
**all** attempts. Setting `adv_frac` to zero is invalid. Disabling the
controller would repeat the nominal run.

For a nominal evaluation see {doc}`/guides/policy_evaluation`. To test
specific masses, save the code below as `check_hover.py` and run
`python check_hover.py outputs/<run-directory>` once per run. It loads the
latest policy into a separate environment and fixes the mass for each
evaluation. A seeded reset and one scored episode per world give each
policy the same 16 initial targets at each mass.

:::{dropdown} Evaluate a Hover checkpoint at three masses
```python
import sys

import torch

from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)
from embodichain.lab.sim import SimulationManager
from embodichain.learning.rl.evaluation import evaluate_episodes
from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
from embodichain.learning.rl.runtime import build_gym_policy_runtime
from embodichain.utils.utility import load_config

discover_task_packages()
execute_init_hooks()
run = RunManifest.load(sys.argv[1])
_, checkpoint = run.select_checkpoint("latest")
cfg = load_config(run.configs["train"])
cfg["trainer"]["gym_config"] = str(run.configs["gym"])
device = torch.device("cuda:0")
runtime = build_gym_policy_runtime(
    cfg,
    device=device,
    num_envs=16,
    headless=True,
    renderer="no-render",
    gpu_id=0,
)
try:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    runtime.policy.load_state_dict(state["policy"])
    mass = runtime.env.default_physics_params(batched=True)["mass"]
    for kg in (0.9, 1.0, 1.1):
        runtime.env.set_physics_params({"mass": torch.full_like(mass, kg)})
        scores = evaluate_episodes(
            policy=runtime.policy,
            env=runtime.env,
            device=device,
            seed=123,
            num_episodes=16,
            episode_allocation="balanced",
        )
        print(kg, scores["eval/avg_reward"], scores["eval/avg_length"])
finally:
    runtime.close()
    SimulationManager.flush_cleanup_queue()
```
:::

### Example results

The table shows mean episode return (higher is better) from one short run
per method at [revision b3de905](https://github.com/DexForce/EmbodiChain/commit/b3de905335890a989bc9d2a9a3b80144bad8073e)
with DexSim 0.7.0 and PyTorch 2.11.0. Each run used training seed 17,
2,560 transitions and zero skipped updates. Evaluation used seed 123.
All scored episodes lasted 64 control steps.

| Training | 0.9 kg | 1.0 kg (nominal) | 1.1 kg |
| --- | ---: | ---: | ---: |
| Nominal | −24.96 | −4.39 | −12.78 |
| Uniform-DR | −24.40 | −4.78 | −11.64 |
| Grad-AdvDR | −24.73 | −5.10 | −10.31 |

Grad-AdvDR had the highest return at 1.1 kg and the lowest nominal return
in this run. This short example checks the workflow. To assess robustness,
repeat across training seeds, fix an independent evaluation grid in advance
and report nominal, mean and worst observed returns separately. For several
parameters, include joint extremes as well as individual sweeps.
