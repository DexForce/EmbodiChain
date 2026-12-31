# Task Program examples

- [Fault recovery](recovery/README.md) runs physical fault injections and verifies the Task Program response.
- [Franka Pick/Place](franka_pick_place.py) runs a packaged program with direct simulation stepping.
- [SO101 PickUp](so101_pickup.py) runs the `pick_cube` segment of the packaged SO101 Follower workbench task with the arm's own gripper.

Prepare the grasp labels for the Franka example with the same Newton
environment that the example uses. The initial validation needs CUDA.

```bash
TASK=embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
embodichain affordance precompute-grasp-cache --gym-config "$TASK" --physics newton
embodichain run-example sim/task_program/franka_pick_place
```

Run `python -m examples.sim.task_program.so101_pickup` to watch the grasp, or
append `--headless` to run without a viewer. The first run prepares and caches
physical grasp labels. This example uses the SO101 DexUni deployment with
the cube on the arm's centreline for a vertical approach. It checks that
the cube is still at least 25 mm
above its starting height after two more seconds of simulation.

[Independent calibrated arms](calibrated_arms/README.md) runs a UR3 transit and a synchronized UR5 pair with randomized bases and joint zeros.

[Calibrated pick and place](calibrated_pick/README.md) uses independent Franka hands to move two cubes over rails and verifies the stacks after release.
