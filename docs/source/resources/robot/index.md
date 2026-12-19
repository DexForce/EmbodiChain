(manufacturers)=
# Robots

Select a category to compare models, find a catalog ID and preview a robot in simulation.

<!-- robot-catalog -->

## Quick start

List the available presets, then preview a model using its exact catalog ID.
The first preview downloads any missing assets.

```bash
embodichain list-robot
embodichain preview-robot --robot Franka --viser
```

**Control DOF** counts independently controlled joints for the default configuration.
Mimic followers are excluded. See the [catalog guide](../../guides/robot_catalog.md)
for variants and the [preview guide](../../guides/preview_robot.md) for viewer options.

(robot-composition)=
## Working with robots

- [Compose a dual-arm robot](../../guides/dual_arm.md)
- [Configure parallel-jaw grippers](../../guides/parallel_jaw_grippers.md)
- [Check locomotion defaults](../../guides/locomotion.md)
- [Resolve end-effector assets](../end_effectors.md)
