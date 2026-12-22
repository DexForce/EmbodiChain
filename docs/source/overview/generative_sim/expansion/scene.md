# Scene Expansion

Keep a UR5 pick-and-place program fixed and vary where the cube and its
goal start. A candidate must fit the table, remain reachable and allow a
collision-free approach. The rollout must still demonstrate the task.

## Choose where sampling starts

| Strategy | First choice | What can reject it? |
| --- | --- | --- |
| `scene_first` | Propose a layout within the allowed region. | An approach, grasp or placement is outside the robot workspace. |
| `robot_first` | Start from a reachable grasp pose and derive a layout around it. | The resulting layout violates a support, spacing or task constraint. |

The [UR5 exercise](../../../tutorial/data/expansion.rst) uses the following
ranges for both the cube and the goal. The X and Y bounds allow a shift
of up to 6 cm in either direction. Z and yaw stay fixed.

```{literalinclude} ../../../../../scripts/tutorials/expansion/ur5_pick_place/expansion.yaml
:language: yaml
:start-at: scene:
:end-before: trajectory:
```

Compare both strategies with the same seed and quota. For each operator,
record the number of attempts per committed episode. Review the rejection
reasons before deciding whether to adjust the layout bounds or the grasp.

## Reuse an existing layout

The [Scene Engine](../scene_engine.md) can export a scene.
[Scene Services](../../sim/scene/workflows.md#generate-layouts-for-several-environments)
can propose new poses for existing entities. Use `embodichain gensim scene expand`
when the desired output is a collection of layouts. Use an expansion job
when the desired output is a set of measured demonstrations.

For a cohort with a feasibility atlas, keep each layout together with its
robot installation. [Scene and robot feasibility](../../sim/scene/integrations.md#expansion-engine-and-scene-robot-feasibility)
can screen proposals before collection. Recheck the task and collisions
on every execution, including previously successful proposals.

## Vary physical properties

The bundled `job.default.yaml` keeps the object set fixed and varies the
cube's mass scale and friction. Mass scaling also scales inertia. Friction
uses absolute coefficients. The host checks the applied values against the
candidate's requested settings.

```{literalinclude} ../../../../../examples/expansion/engine/job.default.yaml
:language: yaml
:start-at: mass_scale:
```

Changing physical topology requires a separate deployment World. To vary
the motion while keeping the layout fixed, see [Trajectory Expansion](trajectory.md).
