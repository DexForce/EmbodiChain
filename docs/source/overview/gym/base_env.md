# Base Environment

`BaseEnv` owns a `SimulationManager` and exposes a batch of arenas through
one Gymnasium environment. It manages the episode clocks, observation and
action spaces, physics steps and selected resets. Subclass it when your
task needs direct control over how the scene is built or driven.

## Build the scene in two stages

The {doc}`RandomReach example </tutorial/basic_env>` registers a UR10
environment and moves a target cube. It separates **declaring** the robot
from **reading** its prepared joint limits.

```{literalinclude} ../../../../scripts/tutorials/gym/random_reach.py
:language: python
:start-at: def _declare_robot
:end-before: def _prepare_scene
:dedent: 4
```

The single-robot action space describes one arena. The environment builds
the batched space exposed as `env.action_space`. Always read the space of
the environment you actually created. A managed task can expose fewer
action dimensions than the robot has joints.

## Choose a hook

| Hook | Responsibility |
| --- | --- |
| `_declare_robot()`, `_prepare_scene()` | Declare the robot and other scene assets before preparation. |
| `_setup_robot()` | Read prepared metadata and define the single-arena action space. |
| `_initialize_episode(env_ids, ...)` | Initialize the selected rows. Keep other episodes intact. |
| `_step_action(action)` | Apply commands. The environment advances physics afterwards. |
| `_update_sim_state()` | Update task state after physics and before observation capture. |
| `_extend_obs(obs, ...)` | Add task-specific batched readings to the observation. |

Use the {doc}`runtime sequence <runtime>` to choose when a value becomes
available. For example, measuring a joint immediately after writing a target
gives a different reading from measuring it after the control interval.

## Register or reuse

A Python task uses `@register_env(...)`. Its module must be imported before
the ID is used. The registered class decides which constructor arguments
it accepts. The {doc}`configuration-driven route <configuration>` can register
supported tasks with the existing `EmbodiedEnv` instead.

See the {doc}`Gym API </api_reference/embodichain/embodichain.lab.gym.envs>`
for hook signatures and {doc}`/tutorial/basic_env` for the complete script.
