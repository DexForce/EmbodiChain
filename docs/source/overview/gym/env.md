(embodied-environments)=
# Embodied Environment

`EmbodiedEnv` extends {doc}`BaseEnv <base_env>` with a configurable scene,
managers, task outcomes and demonstration support. The same class can run
a policy that pushes a cube or execute a Task Program that transfers it.
The deployment determines which behavior is available.

## Core architecture

`EmbodiedEnvCfg` extends `EnvCfg`. The configuration describes the scene.
The environment constructs the simulation, binds the managers to prepared
entities and tracks each row's episode in `EpisodeContext`.

| Question | Where to look |
| --- | --- |
| Which robot and objects exist? | The {doc}`scene and embodiment fields <configuration>`. |
| Who translates an action into a command? | The {doc}`Action Manager <action_functors>` or an explicit controller command. |
| Which state does the learner see? | The policy view of an {doc}`observation frame <observation_functors>`. |
| Did the task succeed? | The {doc}`execution mode and outcome criteria <execution>`. |
| Which rows can be exported? | The {doc}`recording policy and episode eligibility <recording>`. |

(environment-timing)=
## Environment lifetime

Create the environment once and reset it between episodes. Keep the outer
Gymnasium wrapper in the `with` block. It owns the wrapped environment's
lifetime, and the environment closes its simulation. See the
{doc}`two-arena example <index>` and {doc}`runtime`.

(file-based-component-ownership)=
(baseenvcfg-parameters)=
(embodiedenvcfg-parameters)=
## Configuration system

Start with Newton and DexUni for new scenes. Use {doc}`configuration`
to select a compatible deployment or write a Python configuration.

### Example configuration

In {doc}`PushCube <index>`, `robot` declares the arm and
gripper, `rigid_object` declares the cube, and the reset event creates
a virtual target. A target stored as a tensor does not require another
physical object.

(event-manager)=
(observation-manager)=
(dataset-manager)=
(reproducible-event-randomization)=
(action-manager-configuration)=
## Manager systems

Choose terms independently. For example, adding a cube pose observation
does not require a custom action or reward. See {doc}`managers` for the
configuration fields, call boundaries and built-in terms.

## Rollout buffer modes

A training rollout stays aligned across the batch. A demonstration
recorder can freeze a completed row while other episodes continue.
See {doc}`recording` for the two layouts and their save boundaries.

(reinforcement-learning-environment)=
(for-reinforcement-learning-tasks)=
(for-imitation-learning-tasks)=
## Creating a custom task

Start with the smallest change that expresses the task.

- **Change the robot or environment.** Select a different component in
  the deployment. Check that the requested control parts, scene identifiers
  and sensor names still exist.
- **Change one operation.** Add a {doc}`custom functor </guides/custom_functors>`
  and select it in the appropriate manager.
- **Define a supported task in configuration.** A configured RL deployment
  can use `rl_task` to define the goal and failure conditions. A Task Program
  can define an ordered manipulation sequence. See {doc}`execution` for
  the supported combinations.
- **Implement task-specific behavior in Python.** Register a subclass of
  `EmbodiedEnv`. For a Python-owned RL task, `compute_task_state()` can
  return per-row success and failure masks and a metrics dictionary.
  For an expert, implement `create_demo_segments()` and a measured final
  check in `is_task_success()`.

## See also

For a working configuration and environment subclass, follow
{doc}`/tutorial/modular_env`. For a lower-level Gym loop, start with
{doc}`/tutorial/basic_env`.
