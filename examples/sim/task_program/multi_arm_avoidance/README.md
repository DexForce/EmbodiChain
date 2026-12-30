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
    prediction_horizon_s: 1.0
    lookahead_steps: 12
```

| Setting | Default | Meaning |
|---|---:|---|
| `seed` | 0 | Nonnegative local seed, keyed by physical arena and waypoint leg. |
| `max_extensions` | 512 | Search budget per blocked leg per arena, from 1 to 10,000. Includes unsuccessful extensions and both trees. |
| `step` | 0.35 | Maximum Euclidean extension in joint coordinates, greater than 0 and at most 1. |
| `resolution` | 0.025 | Largest sampled increment along any physical joint in rad or m, from 0.001 to 0.05. |
| `clearance_m` | 0 | Nonnegative separation requested from Coal for each tested geometry pair. |
| `prediction_horizon_s` | 1.0 | Forecast time in seconds, from 0 to 10. Zero uses current poses. |
| `lookahead_steps` | 12 | Number of upcoming command frames checked on each tick, from 1 to 128. |
| `payloads` | [] | Optional bindings between logical grasps and physical rigid bodies. |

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

## Moving obstacles and replanning

The service uses measured linear and angular velocities for dynamic rigid
bodies. For a scripted kinematic body it estimates velocity from two
consistent pose increments on the physics clock. A jump updates the current
pose immediately. Reading the same physics step twice preserves the estimate.
The forecast integrates constant world-frame velocities until the horizon,
then holds the predicted pose. The checker samples translations every 10 mm
or less and rotations every 0.025 rad or less, including while an arm waits.
A moving obstacle can delay even the first arm by up to the forecast horizon
(rounded up to control ticks, capped at 512 ticks). The planner tries
eight delays in addition to immediate departure.

The execution session checks the next `lookahead_steps` joint commands
from measured positions before dispatch. The example allows three local
replans in [policy.yaml](policy.yaml). Set `recovery.max_replans` to zero
to fail the affected rows immediately. When a row needs a new path, only
that row consumes a replan credit. The active cohort gets a fresh plan on
its shared clock. Inspect `plan_attempts[].recovery_counters.replans` in
the runtime metadata. A failed plan, exhausted budget or unsafe merged
command cannot authorize the old trajectory.

## Carrying objects

A deployment with a gripper can declare the following binding inside
`obstacle_avoidance`. Replace the names with the actual task and URDF names.

```yaml
payloads:
  - resource: south
    robot: south_fr3
    link: fr3_hand
    object: south_cube
    contact_links: [fr3_leftfinger, fr3_rightfinger]
    support_contacts: [default_plane, south_stand]
```

`resource` is the task-state key shared by the motion and grasp endpoints.
`robot` and `object` are physical UIDs. Set `entity_id` if the object's
semantic ID differs from its UID. Use a movable URDF body frame on the
carrier for `link`. Every held relation needs a binding. For a shared load,
bind the same object and semantic ID to each of its distinct carrier
frames. Use [cooperative transport](../cooperative_transport/README.md)
for synchronized pickup, object-space detours and in-flight recovery.

On each observation the service measures the transform from the link to
the physical object. Candidate FK moves all of its collision shapes with
that link. They are checked against other links, other payloads, obstacles
and the ground. The service does not change the object's physics state.
Only the named pads can touch their assigned object during pickup, transport
and release. The lift uses the measured grasp before the symbolic pickup
commits. Release returns the object to the scene. During closure and release
the checker uses fresh poses for the contacting object because finger
impulses make free-motion extrapolation unreliable. Optional
`support_contacts` allow up to 2 mm of settling only on the specified bodies
during lift and placement approach. Omit both contact lists for strict
separation.

Free-space transport can detour. Prescribed Cartesian pickup and placement
samples retain their geometry and receive execution checks within the
current phase. For single-carrier skills, a collision during closure, lift,
release or retraction fails the affected rows to avoid repeating a contact effect.

## Physical scope

- The service uses CPU collision queries for both CPU and CUDA simulation.
  It supports unit-scale fixed-base scalar URDF chains with collision geometry and
  direct mimic followers. Command independent joints only.
- Rigid obstacles use physical box, sphere and capsule descriptors or a
  convex hull of collision vertices. A hull can close openings in a concave
  mesh. Geometry must match across arenas. Poses may differ. Rebuild the
  bridge after topology or scale changes.
- Checks include non-adjacent self pairs, peer links, rigid bodies and the
  default ground except fixed mounting links. Unsupported physical assets
  and constraints are rejected.
- Adaptive `ik_interp` remains required. Fixed grids, external recordings
  and arbitrary contact tasks are outside this service. The backend
  `dynamic_collision_mode` setting is independent of the simulation checks.
- The forecast cannot anticipate a change in acceleration or a teleport.
  Bounded search and discrete queries provide no continuous clearance
  guarantee. The final command checks still use the latest observation.

The [simulation tests](../../../../tests/gym/envs/task_program/test_obstacle_avoidance.py)
cover a shared crossing, reordered rows, a load that strikes an overhead
beam on a direct path, a moving post and an obstacle introduced after dispatch.
