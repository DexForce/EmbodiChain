# Automatic obstacle avoidance for Task Program

Two UR5 arms rotate past separate posts on the same control clock. Both
straight joint paths intersect a post. The [program](task_program/program.yaml)
specifies one target per arm and one barrier. No detour waypoint is supplied.

## Run the example

Run from the repository root with the simulation dependencies, the UR5
assets, Pinocchio and its Coal collision bindings. DexSim requires its
device context even for the CPU configuration.

```bash
python .agents/skills/add-task-program/scripts/inspect_deployment.py \
  examples/sim/task_program/multi_arm_avoidance/task.yaml --explain

python -m embodichain run-task \
  --gym-config examples/sim/task_program/multi_arm_avoidance/task.yaml \
  --headless --renderer no-render --seed 42 --max_episodes 2 \
  --record_trajectory --trajectory_save_dir outputs/multi_arm_avoidance
```

The two arenas have separate deterministic search streams. Each output
contains the commands and measured robot states. Look at the shoulder and
elbow angles while the base joints rotate. The extra motion clears the
post even though only the first joint differs substantially at the goal.

## Enable for a different deployment

Keep `motion.strategy: ik_interp` and adaptive interpolation in the
[execution policy](policy.yaml). Use timed free-space moves. The
[task integration](task_program/integration.yaml) owns this service.

```yaml
runtime_services:
  obstacle_avoidance:
    kind: rrt_connect
    seed: 42
    max_extensions: 512
    step: 0.35
    resolution: 0.025
    clearance_m: 0.01
```

| Setting | Default | Meaning |
|---|---:|---|
| `seed` | 0 | Nonnegative local seed, keyed by physical arena and waypoint leg. |
| `max_extensions` | 512 | Search budget per blocked leg per arena, from 1 to 10,000. Includes unsuccessful extensions and both trees. |
| `step` | 0.35 | Maximum Euclidean extension in joint coordinates, greater than 0 and at most 1. |
| `resolution` | 0.025 | Largest sampled increment along any physical joint in rad or m, from 0.001 to 0.05. |
| `clearance_m` | 0 | Nonnegative separation requested from Coal for each tested geometry pair. |

Use named motion endpoints from the [embodiment](embodiment.yaml). A group
can span several arms. Joint indices come from the live robot, including
interleaved columns. Other groups and other native robots in the arena
remain collision bodies. The example's mounting distance, joint names,
number of arms and UR solver are deployment choices.

The planner tries a direct edge between every required pair of joint
keyframes after IK. If blocked, bidirectional RRT-Connect searches inside
the joint bounds, then removes unnecessary intermediate nodes. The planner
retimes detours with the existing velocity and acceleration limits and
checks the resulting control samples. A blocked start or goal, failed IK,
or exhausted search produces a failed row holding its start. The runtime
still applies the program's ordinary failure and barrier policy.

Parallel branches planned in the same coordinator pass use declaration
order for priority. Earlier trajectories keep their timing. A later arm
first tries to start immediately, then tries up to eight start delays
through the end of the preceding trajectories. Shorter paths hold their
endpoints. This is bounded coordination. Some feasible plans can require a
different priority order or a joint search across a combined group.
The merged command and the final encoded joint transition are checked again
against live physical poses. A newly blocked command is rejected.

## Physical scope

- The service uses CPU collision queries for both CPU and CUDA simulation.
  It supports fixed-base scalar URDF chains with collision geometry and
  direct mimic followers. Command independent joints only.
- Rigid obstacles use physical box, sphere and capsule descriptors or a
  convex hull of collision vertices. A hull can close openings in a concave
  mesh. Geometry must match across arenas. Poses may differ. Rebuild the
  bridge after topology or scale changes.
- Checks include non-adjacent self pairs, peer links, rigid bodies and the
  default ground except fixed mounting links. Unsupported physical assets
  and constraints are rejected. No grasp contact exemptions are implied.
- This service is for free-space transits. It does not reroute Cartesian
  lines, fixed grids, recorded samples, contact tasks or attached payloads.
  `dynamic_collision_mode` controls the backend planning world separately.
  The service reads current simulator poses at planning and command time.
  It does not predict obstacle motion or guarantee continuous separation.

The [simulation tests](../../../../tests/gym/envs/task_program/test_obstacle_avoidance.py)
also face the arms towards each other to exercise a shared crossing and
move one post onto a goal to check failure isolation with reversed rows.
