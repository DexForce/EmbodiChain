# Terminations

A reward answers **how useful was the action?** A termination condition
answers **should this episode end?** Add a root `rl_task` to a supported
deployment to activate `TerminationManager` on `EmbodiedEnv`. A Python
task without this field keeps its own success and termination logic.

## Read the PushCube conditions

```{literalinclude} ../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/env.configured_rl.yaml
:language: yaml
:start-at: rl_task:
```

`success.goal` tests whether the cube is **less than 0.1 m** from
`goal_pose` in local X and Y. `failure.fallen` tests whether its local Z
coordinate is below −0.1 m. A cube can be close to the goal in XY and
still fall below the table.

## From conditions to Gym flags

Each group contains named `ConditionCfg` terms. They return one boolean
value per arena. The manager combines the groups independently for each row.

| Group | How results combine |
| --- | --- |
| `success` | All declared terms must pass. An empty group gives no success. |
| `failure` | Any failure term suffices. Invalid measurement evidence also fails the affected row. |
| `truncation` | Any truncation term or the environment's time limit can truncate the row. |

Read `info["task_outcome"]` after `step()`. With the default
`ignore_terminations=False`, these are representative outcomes for PushCube.

| Cube and deadline | `physical_success` | `accepted` | `terminated` | `truncated` |
| --- | --- | --- | --- | --- |
| Outside the goal, still in play | False | False | False | False |
| Inside the goal with valid evidence | True | True | True | False |
| Inside the XY goal but below the table | True | False | True | False |
| First reaches the goal on the time limit | True | False | False | True |

Accepted success requires valid measurements, physical success, no failure
and no truncation. Failure and truncation can also occur together.
`ignore_terminations=True` suppresses the Gym termination flag while
preserving the measured outcome and truncations.

To diagnose a row, inspect `outcome = info["task_outcome"]`, then
`outcome["conditions"]["success.goal"]` for `satisfied`, `valid` and
the term's `metrics`. The snapshot describes the completed transition even
when the returned observation already belongs to the next episode.

## When conditions run

For ordinary configured RL, the host computes conditions once after
physics and interval events, with the imminent time limit included.
Policy-driven Task Programs first advance stage progress from the captured
observation. Reward composition also uses the captured frame, and invalid
reward evidence can invalidate acceptance. Info, reward computation and
Gym flags use the same outcome cache. Reading a snapshot does not advance
a stateful condition.

## Built-in conditions

| Functor | Evidence |
| --- | --- |
| `object_near_target` | Distance to a virtual goal on selected axes. The default comparison is strict. |
| `object_below_height` | Local object height below a threshold. |
| `evaluation_condition` | A configured evaluation rule and its measurements. |
| `program_stage_condition` | Progress of an ordered policy Task Program. |

## Custom conditions

A condition implements `func(env, **params) -> ConditionResult`. Return
boolean `satisfied` and `valid` tensors of shape `(num_envs,)` on the
environment device. Keep metric names, shapes and dtypes stable. Validate
entity selectors at construction, then read randomized targets after reset.
Stateful functors reset only the requested rows.

See {doc}`/guides/configured_manipulation_rl` for deployment and replay
requirements, and {doc}`execution` for the distinction between a Gym
outcome and expert acceptance.
