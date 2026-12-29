# Runtime & Lifecycle

An ordinary Gym environment owns one simulation with a batch of arenas.
A call to `step()` advances every participating row on the same physics
clock. Each row has its own episode counter. Resetting a row starts a new
episode there while its neighbors continue.

## A control step has a duration

`step_dt = physics_dt × sim_steps_per_control`. The
{doc}`PushCube example <index>` uses four physics steps of 0.01 seconds per
action. The policy therefore acts every 0.04 seconds, or 25 Hz. Internal
solver substeps refine each physics step without changing that period.

If you supply `target_control_frequency`, it takes precedence over
`sim_steps_per_control`. The requested period must be an integer multiple
of `physics_dt`. At 0.01 seconds, 25 Hz works and 30 Hz fails validation.
Read `env.unwrapped.step_dt` to check the resolved interval.

## From construction to cleanup

::::{tab-set}
:::{tab-item} Create
Load the deployment and register the task before calling `gym.make()`.
The environment declares its entities, prepares the physical scene and
binds managers. Startup events run during initialization. Use the outer
wrapper in `with gym.make(...) as env:` so wrapper cleanup also runs.
:::
:::{tab-item} Reset
`env.reset(seed=7)` returns `(obs, info)`. The environment consumes previous
episode buffers, resets selected physical rows, runs reset events and
initializes task targets before returning the new observation. Pass
`options={"reset_ids": [1]}` to select just the second arena. Use
{doc}`recording` to decide whether previous data should be saved.
:::
:::{tab-item} Step
`env.step(action)` returns `(obs, reward, terminated, truncated, info)`.
The leading dimension is the arena index. In the ordinary loop, finished
rows can reset within the same call. Read the terminal snapshot below
when you need the final state of an episode.
:::
:::{tab-item} Close
The context closes on normal return, exceptions and interruption.
For a longer-lived owner, call `env.close()` explicitly. A successful
close is idempotent and releases only this environment's simulation.
It discards pending recordings and finishes committed writes. A failed
write is reported to the caller.
:::
::::

## What happens inside a step?

For a policy-controlled `EmbodiedEnv`, follow one transition in this order.

1. **Apply the action.** With configured {doc}`actions <action_functors>`,
   the manager splits the policy tensor into terms and applies commands.
   Direct controller commands have a separate {doc}`execution path <execution>`.
2. **Advance physics.** Run the resolved number of steps. Terms that opt
   into substep refresh can update commands during this interval.
3. **Update the scene.** Apply due {doc}`interval events <event_functors>`
   and update physical measurements.
4. **Capture observations and conditions.** Ordinary configured RL evaluates
   conditions after interval events. Policy Task Programs and composed
   rewards use the captured frame to advance progress or evaluate evidence.
   See {doc}`termination_functors` for the exact ordering.
5. **Compute the result.** Assemble `info` and {doc}`rewards <reward_functors>`,
   advance the episode counters and read the row-wise termination and
   truncation masks.
6. **Retain the transition.** Write enabled rollout and trajectory buffers
   and preserve completed rows before automatic reset. The returned reward
   and flags describe the transition that just finished.

Expert execution and replay manage their own completion boundaries.
The {doc}`managed differentiable loop <differentiable_env>` also has a
different terminal observation contract.

## Follow two rows across a reset

Continue the {download}`PushCube script <examples/inspect_push_cube.py>`.
Both rows have already taken one step. Reset row 1, then send two more
zero actions. The shortened horizon makes the first time limit visible.

```{literalinclude} examples/inspect_push_cube.py
:language: python
:start-at: obs, info = env.reset(options=
:end-before: if __name__
:dedent: 8
```

In the seeded run, neither row reached its goal or failed physically.

| Boundary | Row 0 | Row 1 | What the caller sees |
| --- | --- | --- | --- |
| First action | 1 | 1 | Two live cube poses |
| Reset row 1 | 1 | 0 | A new goal for row 1 |
| Second action | 2 | 1 | Both rows continue |
| Third action, before auto-reset | 3 | 2 | `truncated = [True, False]` |
| Return from the third action | 0 | 2 | A new episode in row 0 and the continuing state in row 1 |

### Which observation should you use?

The **live** batch has two rows. The **terminal** snapshot contains
one row for each completed episode. Use the same key in both views.

```python
live = obs["object"]["cube_pos"]  # (2, 4, 4)
terminal = info["terminal_observation"]
last = terminal["object"]["cube_pos"]  # (1, 4, 4)
arena_ids = info["terminal_env_ids"]  # [0]
```

Here `last[0]` is the cube pose at the end of arena 0's first episode.
`live[0]` already shows the next episode. Always use `arena_ids` to map
the compact snapshot back to its original rows.

`info["terminal_observation_mask"]` is a full-batch mask for time-limit
bootstrapping, equal to `truncated & ~terminated`. It can be false for a
row that ended in success or failure. Use `terminated | truncated` to
identify **all** completed rows.

## Episode identity and reproducibility

`EpisodeContext` tracks episodes and recording eligibility by row.
`info["episode_context"]` exposes snapshots when enabled. Structured
outcomes can appear under `terminal_outcomes` on a step and
`reset_episode_outcomes` on an explicit reset. Use
`info["task_outcome"]` for configured RL measurements on the transition.

A training-only task can opt out of context snapshots with
`episode_context_in_info=False`. Disabling structured reports with
`record_episode_outcomes=False` has additional restrictions for recording
and Task Program consumers. Neither setting replaces the Gym flags.

Resetting with a seed rewinds named event streams. Resetting without a new
seed continues them. See {doc}`event_functors` for interval counters and
reproducibility limits.
