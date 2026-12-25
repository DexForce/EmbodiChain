# Differentiable Environment

Choose `DifferentiableEnv` when a loss must propagate through a sequence of
actions and successor states. A conventional policy-gradient task that only
needs observations, rewards and termination flags can use {doc}`env`.

## Select the transition

Register a subclass with `supports_rl=True`. The Gym host requires
`NewtonPhysicsCfg` with `requires_grad=True`. For a managed transition,
set `env.differentiation.mode` in the deployment.

| Mode | State transition | Check before running |
| --- | --- | --- |
| `kinematics` | Forward kinematics on owned tensors | Use the default or any non-CHA Newton solver without an enabled DexUni adjoint; does not step dynamics. |
| `dynamics` | Simulated dynamics with an adjoint | Enable the DexUni MuJoCo adjoint. |
| `ndm` | Learned neural dynamics | Provide a compatible model, one solver substep and no collision pipeline. |

Omitting `differentiation` retains the legacy Warp callback path for existing
subclasses. Setting the field on a plain `EmbodiedEnv` does not turn it into
a differentiable task.

## Implement the task

The managed path owns stepping and reset. Define the action space in
`_setup_robot()` and use the functional state supplied to each hook.

| Hook | What to return |
| --- | --- |
| `_initial_task_state` | Per-arena task state for the new episodes. |
| `_map_action` | Controls derived from the action and state. |
| `_observe` | The policy input derived from the current state. |
| `_evaluate_transition` | Reward, termination, truncation, next task state and info. |

Read tensors through `self.dynamics_view` and keep the transition free of
live scene mutations. Calling `sim.update()` here would advance a second
time. Ordinary action, observation, event, reward and recording managers
are unsupported in the managed path.

## Keep gradients across the right rows

On a managed step, completed rows reset while other rows retain their
gradient history. The terminal observation is the **full pre-reset batch**
with its graph. The ordinary {doc}`Gym loop <runtime>` instead returns a
compact terminal snapshot for the completed rows. Use `detach_state()`
at a gradient boundary to keep the numerical state and cut its history.

For a complete configuration, task skeleton and solver constraints, see
{doc}`/overview/rl/model_based`. The trainer owns the gradient horizon and
checkpoint strategy.
