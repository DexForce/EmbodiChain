# Task Execution & Evaluation

A robot can finish its commanded trajectory and still drop the cube.
To diagnose that episode, first identify **who issued the commands**.
Then check the measurements that determine success and the rules that
control recording.

## Choose the command source

::::{tab-set}
:::{tab-item} RL policy
**Observation → policy → action terms → physics → outcome and reward**

A policy supplies one row of actions per arena. In PushCube,
`ActionManager` converts those six numbers into arm joint targets.
The {doc}`reward <reward_functors>` measures progress and the
{doc}`termination conditions <termination_functors>` decide which rows end.
A Python task can implement `compute_task_state()` instead.
:::
:::{tab-item} Direct control
**Script → controller command → physics → measured observation**

A script or controller can provide `ControllerAction` to `EmbodiedEnv`.
The normal direct path applies controller-ready joint commands, bypassing
policy action processing. The environment still owns stepping, sensing and
reset. A deployment with policy-owned Task Program resources requires
policy actions.
:::
:::{tab-item} Expert
**Task → segment → actions → validation → commit or discard**

A handwritten expert yields `DemoSegment` objects. A Task Program expert
can instead generate the segments from a compiled plan. The demo executor
checks terminal signals after each action and defers ordinary automatic
reset until the episode can be validated and consumed.
:::
:::{tab-item} Replay
**Trajectory → restore state → advance frames → inspect measurements**

`ReplayWrapper` reads a recorded trajectory. Dynamic replay sends the
recorded actions through the environment. Kinematic and control replay
let you inspect state. Reaching the last frame is a playback boundary.
See {doc}`recording` for the required reset context.
:::
::::

## Two ways to use a Task Program

| Setting | Who acts? | Who evaluates progress? |
| --- | --- | --- |
| `execution: expert`, the default | The expert adapter lowers semantic calls to Atomic Skills. | Segment validators and final task acceptance. This mode excludes `rl_task`. |
| `execution: policy` | The policy owns the declared action resources and sends manager actions. | The program tracks ordered stages from observations. This mode **requires** `rl_task`. |

The official two-block stacking deployment assigns both manipulators to
the policy. Its success condition reads program progress. The same
controller cannot give an expert and a policy ownership of either arm on
the same step.

```{literalinclude} ../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/tableware/stack_blocks_two/task.policy.cobotmagic.yaml
:language: yaml
:start-at: task_program:
```

For component paths, supported stages and validation rules, see
{doc}`/overview/task_program/deployment`. For a policy that needs only a
geometric condition, see {doc}`/guides/configured_manipulation_rl`.

## Trace an expert transfer

In the {doc}`pick-and-place deployment <configuration>`, a segment can
approach an object, close the gripper and move it toward a destination.
A segment boundary and an episode boundary answer different questions.

| Question | Evidence to inspect |
| --- | --- |
| Did the executor reach the end of the segment? | Segment results, executed lengths and terminal reasons in `DemoEpisodeResult`. |
| Did the cube arrive and remain in place? | A measured segment validator or final task rule. Evaluate the observed object pose, not just the requested joint target. |
| Did the episode end early? | The row's Gym `terminated` and `truncated` flags. A segment may finish with neither flag set. |
| Can a trajectory be saved? | The collection policy, qualification checks and row eligibility in `EpisodeContext`. See {doc}`recording`. |

If the cube slips during transfer, the arm may reach the commanded joint
angles while the placement validator fails. A positive approach reward
does not establish a successful placement. An optional measured physical
objective can also report a separate score without changing the task's
success or dataset selection.

## Write a Python expert

Implement `create_demo_segments()` on a registered `EmbodiedEnv` subclass.
Yield segments lazily so a later plan can read the scene left by an earlier
one. This excerpt from the **handwritten** PushCube expert shows how the
last segment attaches a validator. The configured RL deployment used on
the framework homepage does not supply this expert.

```{literalinclude} ../../../../extensions/src/embodichain/extensions/tasks/manipulation/push_cube.py
:language: python
:start-at: yield DemoSegment(
:dedent: 12
```

Give each segment an action iterable, a name and, when relevant, an
instruction and a target. Its optional zero-argument validator returns
a result per arena. Implement `is_task_success()` for the final measured
goal. Existing `create_demo_action_list()` tasks run as a single legacy
segment.

Use `env.task_instruction` in a file for the overall handwritten task
goal. A Task Program uses the program root for that goal. Segment
instructions describe the current subgoal. See
{doc}`/guides/expert_task_language` for overrides and
{doc}`/guides/run_task` for execution, retries and collection.
