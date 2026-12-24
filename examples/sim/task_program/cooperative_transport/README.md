# Carry a beam over a post

Two FR3 arms grip opposite ends of a 580 mm beam, lift it 80 mm and place
it 200 mm farther along the x axis. The post stands 120 mm high between
the grippers. A direct transfer would strike it with the middle of the beam.

## Run

Install the simulation dependencies, FR3 assets, Pinocchio and Coal. Run
these commands at the repository root. DexSim uses a device context even
with CPU physics.

```bash
python .agents/skills/add-task-program/scripts/inspect_deployment.py \
  examples/sim/task_program/cooperative_transport/task.yaml --explain

python -m embodichain run-task \
  --gym-config examples/sim/task_program/cooperative_transport/task.yaml \
  --headless --renderer no-render --seed 42 --max_episodes 2 \
  --record_trajectory --trajectory_save_dir outputs/cooperative_transport
```

The [program](task_program/program.yaml) invokes `simulation.coordinated_transport`.
The [embodiment](embodiment.yaml) maps the two logical roles to the south
and north grippers. The [integration](task_program/integration.yaml) gives
both motion resources a payload binding for `beam` with distinct carrier
frames. Each binding permits contact only on its own finger links. Both
declare the plane as a support for pickup and placement.

## How the shared motion is planned

1. The paired grasp offsets fix the two contact locations in beam coordinates.
   Each hand approaches and closes on its own schedule of joint targets,
   synchronized on one control clock.
2. The planner records the rigid transform from each carrier to the beam.
   It tries a direct path first, then bounded vertical and lateral detours.
   Moving obstacles can also cause a delayed departure. All carriers follow
   one translation and rotation at each sample. Joint limits, speed, requested
   acceleration and physical collision checks constrain the projected path.
3. Every arm and every beam shape participates in the checks. A sampled
   configuration is rejected if the predicted beam poses disagree by more
   than 4 mm or 2 degrees. During execution, a change beyond 15 mm or
   5 degrees from a carrier's first observed attachment stops that row.
   These are kinematic checks. They do not measure grasp force.
4. The [policy](policy.yaml) supplies 240 ticks and allows three local
   replans. When the fixed motion window is too short for a detour, increase
   `sample_count`. An exhausted search fails the affected row.

This deployment uses the two-role contract. The [group example](../group_transport/README.md)
shows how three or more hands can acquire, carry and release together.
For an already held object with more carriers, declare a binding for each resource,
supply its held relation in `TaskState`, and request a single joint goal
through a control group containing all carriers. A target that breaks
closure, a partial group or extra intermediate goals are rejected. The
[three-carriage test](../../../../tests/lab/task_program/test_shared_path.py)
exercises this path with permuted joint order.

## Reproduce online recovery

```bash
python -m pytest -q -o addopts= --run-gpu \
  tests/gym/envs/task_program/test_obstacle_avoidance.py \
  -k cooperative_transport
```

The test starts with the post out of the way in the second arena and
moves it into the transfer path at tick 146. The controller recomputes the
common path using current joint and beam poses, retaining both squeeze
commands and the original destination. Only the second arena spends a
replan. Both continue on one clock. The replacement trajectory contains
`move`, `hold`, `release` and `retreat`. Contact during closure, release
or retreat cannot trigger a fresh pickup.

The [avoidance guide](../multi_arm_avoidance/README.md) describes the
physical model, forecasting and limits of discrete checks.
