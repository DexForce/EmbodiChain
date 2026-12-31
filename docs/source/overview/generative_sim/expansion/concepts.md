# Expansion Concepts

Start with the task outcome you want to preserve. In a pick-and-place job,
the cube must reach the target and remain there after release. The initial
pose, grasp and route can vary within the job's declared limits.

## Follow one candidate

| Stage | What it represents | What to check |
| --- | --- | --- |
| Source | A deployment and its native planner or a prepared motion prototype | Which changes does this source permit? |
| Recipe | A repeatable choice of operator, parameters and source revision | Which values were sampled? |
| Attempt | One physical execution or a recorded failure before execution | Did planning finish and did the rollout satisfy the task? |
| Commit | A receipt for a validated, stored episode | Did this episode earn credit towards the quota? |

If a write is interrupted after the host has frozen the episode, the job
can retry that write. Repeating the physical execution creates a new
attempt. A confirmed receipt counts once.

## Choose a collection mode

A task deployment can contain an `expansion` block. A standalone job
can instead reference a `deployment` and carry the same block. In both
cases the environment selects the physics backend. Preflight resolves
the job and reports its capacity.

| Setting | Cohort | Rolling |
| --- | --- | --- |
| `execution.mode` | `cohort` | `rolling` |
| Quota | `collection.target_episodes` for the job | `collection.episodes_per_operator` for each operator |
| Capacity | `execution.batch_size` compatible rows | `execution.batch_size` rows per group, up to `execution.workload_count` groups |
| Recovery | Resume the job from saved attempts and receipts | Start a fresh output directory |
| Example | `job.default.yaml` | `job.rolling.yaml` |

The examples live under `examples/expansion/engine/`. The default example
uses the flat cohort format. The rolling example shows how to reference a
preset and override its quota and capacity.

```{literalinclude} ../../../../../examples/expansion/engine/job.rolling.yaml
:language: yaml
```

Run `embodichain expansion preflight --job examples/expansion/engine/job.rolling.yaml`.
This job uses two arenas, one active group and one operator requesting four
episodes. In contrast, the [UR5 exercise](../../../tutorial/data/expansion.rst)
requests four episodes **each** for two operators per strategy. Increasing
the batch size changes how many rows run together. It leaves the quota intact.

## Who does what?

- `ExpansionEngine` schedules compatible work. `ExpansionSession` tracks
  candidate lifecycles, coverage, budgets and confirmed receipts.
- `GymExpansionHost` owns the World. It prepares scenes, resets the rows,
  executes the program and assembles observations on the control clock.
- The episode sink persists accepted data and confirms writes. A separate
  export step can package the confirmed episodes for learning.

Continue with [Scene Expansion](scene.md) or go directly to
[Execution and Validation](execution.md).
