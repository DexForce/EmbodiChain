# Managers & Functors

A **manager** coordinates a family of operations at specific points in the
{doc}`environment loop <runtime>`. A **term** is one named declaration in
its configuration. A **functor** is the function or callable object
that implements the term. The manager determines the call signature,
timing and result type.

## Pick the boundary you need

| Change you want | Manager | Deployment field |
| --- | --- | --- |
| Move a cube at reset or vary the lights on a schedule | {doc}`Events & Randomization <event_functors>` | `env.events` |
| Turn policy outputs into joint commands | {doc}`Actions <action_functors>` | `env.actions` |
| Expose the cube pose or normalize a joint reading | {doc}`Observations <observation_functors>` | `env.observations` |
| Give the policy a learning signal | {doc}`Rewards <reward_functors>` | `env.rewards` |
| Decide when a row succeeds, fails or times out | {doc}`Terminations <termination_functors>` | Root `rl_task` |
| Export selected episodes | {doc}`Datasets <dataset_functors>` | `env.dataset` |

These are the fields of an inline file. In Python the corresponding
fields live on `EmbodiedEnvCfg`, including `cfg.rl_task`. A deployment can
use a subset. The managed differentiable path has its own
{doc}`transition hooks <differentiable_env>`.

## Trace a goal through PushCube

The {doc}`PushCube deployment <index>` uses one physical cube and a virtual
goal. Four names connect an observation to the scene.

See the {doc}`two observation terms <observation_functors>` in the deployment.

- `cube_pos` identifies the configured term. `func` selects its implementation.
- `entity_cfg.uid: cube` resolves the **physical body** through `SceneEntityCfg`.
- `name: object/cube_pos` places the result in the policy observation at
  `obs["object"]["cube_pos"]`.
- `target_pose_key: goal_pose` reads the **virtual target** created by the
  reset event. Both the distance reward and the success condition use
  that same key.

Try changing the observation key. The policy must now read the new key,
but the scene UID and the goal used to score the motion stay unchanged.

## Add a term

Use an existing implementation when only its parameters change.
For a new operation, match the manager's signature, declare the entities
it needs and return values on the environment device. A stateful class
can clear per-episode state in `reset(env_ids)`. Reset only the selected
rows. The {doc}`custom functor guide </guides/custom_functors>` covers
registration, parameter validation and examples.

```{toctree}
:hidden:
:maxdepth: 1

event_functors
action_functors
observation_functors
reward_functors
termination_functors
dataset_functors
```
