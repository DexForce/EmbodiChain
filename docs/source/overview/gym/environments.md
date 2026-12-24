# Environments

Start with the task's **control loop**. A policy that needs a new observation
can usually reuse `EmbodiedEnv`. A controller that needs a different transition
or a gradient through that transition needs a different extension point.

| What you need | Environment | Where to put the behavior |
| --- | --- | --- |
| Control scene creation and action application in Python | {doc}`Base Environment <base_env>` | Subclass `BaseEnv` with an `EnvCfg`. |
| Combine a robot, sensors, events, task logic and recorders | {doc}`Embodied Environment <env>` | Supply an `EmbodiedEnvCfg`. Add a subclass only for task-specific behavior. |
| Differentiate a return through a simulated rollout | {doc}`Differentiable Environment <differentiable_env>` | Implement a `DifferentiableEnv` task and select its transition. |

## Class hierarchy

```text
gymnasium.Env
└── BaseEnv                 Gym loop, simulation lifetime, batched spaces
    └── EmbodiedEnv         scene, managers, task and demo execution
        └── DifferentiableEnv   gradient-aware transitions
```

`EmbodiedEnvCfg` extends `EnvCfg`. A differentiable task can use the same
configuration type while replacing the ordinary manager loop with
functional transitions. Check its supported fields before reusing a task.

A trainer can also run a lightweight tensor or learned environment through
`trainer.learning_env`. Those environments implement a training protocol
outside this class hierarchy. See {doc}`/overview/rl/index` for the choice
between `gym_config` and `learning_env`.

## Example decisions

- **Add the cube pose to a policy input.** Add an {doc}`observation term <observation_functors>`
  to the existing deployment.
- **End an episode when a cube falls.** Use a {doc}`failure condition <termination_functors>`
  in a configured RL deployment.
- **Collect a scripted transfer.** Use the {doc}`expert execution path <execution>`
  and select a {doc}`recording output <recording>`.
- **Write a new action-to-state transition with gradients.** Start with
  {doc}`differentiable_env` and check the solver requirements first.

```{toctree}
:hidden:
:maxdepth: 1

base_env
env
differentiable_env
```
