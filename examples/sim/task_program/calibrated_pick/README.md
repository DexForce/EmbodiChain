# Pick and place with independently calibrated grippers

Two fixed-base FR3s move their own 50 mm cubes across 40 mm rails onto
dynamic support blocks. Each arena draws both independent base transforms
and both joint-2 offsets together. The synthetic posterior correlates the
two base X translations by 0.45. No baseline length is assumed. The arms
act in sequence, so the second station is idle during the first transfer.
For simultaneous motion, see the [three-arm example](../calibrated_arms/README.md).

Run from the repository root with DexSim, the Franka assets, Pinocchio and
Coal installed. The CPU preset still requires a working DexSim device context.
Collect the full batch to save both episodes.

```bash
python .agents/skills/add-task-program/scripts/inspect_deployment.py \
  examples/sim/task_program/calibrated_pick/task.yaml --explain

python -m embodichain run-task \
  --gym-config examples/sim/task_program/calibrated_pick/task.yaml \
  --headless --renderer no-render --seed 42 --max_episodes 2 \
  --record_trajectory --trajectory_save_dir outputs/calibrated_pick
```

## Binding another arm or hand

[env.yaml](env.yaml) owns the physical bodies and the calibration reset event.
Each `arms[]` entry can declare `eef: {id: south_eef, part: eef}`. The ID must
be unique across arms and hands. The part names the native control group on
that arm's `robot_uid`. Keep calibrated joint zeros on the arm. A hand adds
command columns without changing the dimension of the posterior. For a
measured installation see [calibration and validation](../calibrated_arms/calibration.md).

[embodiment.yaml](embodiment.yaml) mounts each gripper on its declared
`robot_uid`. Use the logical hand ID as the gripper instance key and the
grasp endpoint's control part. Keep the physical group names in `motion_part`
and `control_part`. Use only independently driven joints in
`control_joint_names`. The preset still specifies both physical finger targets.

| Resource | Motion | Grasp | Native robot | Command columns |
|---|---|---|---|---|
| `south` | `south_arm` | `south_eef` | `south_fr3` | 0–6 and 7 |
| `north` | `north_arm` | `north_eef` | `north_fr3` | 8–14 and 15 |

Both robots have native parts `arm` and `eef`. The profile order determines
the packed command order even though the north robot is created first.
Each robot records nine physical positions. Only eight positions are sent
per robot because the second finger follows the first.

## Execution and collision checks

The [program](task_program/program.yaml) validates each lift, waits for the
cube and stand to settle after release, then checks their relative position
and orientation. The [integration](task_program/integration.yaml) specifies
the grasp transform and lift waypoints. The simulator moves the cubes through
finger contact. It does not attach or teleport them.

`runtime_services.parallel_safety.kind: calibrated_workcell` checks serial
commands, waits and merged parallel commands. The check interpolates from the
observed physical state to the next drive targets before encoder conversion.
It tests endpoints and intermediate samples at most 0.025 rad or m apart per
joint, rejecting steps requiring more than 256 samples. It includes mimic
followers, other arms, non-adjacent links, the default ground above which
the base is mounted, and the latest poses of rigid obstacles. Physical
obstacle shapes must be homogeneous boxes, spheres or capsules across arenas.
Use fixed-base scalar URDF joints with collision geometry and direct mimic
relations to active joints. Mesh obstacles, changing geometry, grouped
bodies and constraints require another collision service.

`pad_contacts` exempts each declared pad **link** only against the specified
dynamic object for this deployment. It applies throughout the episode.
The palm, other hand, rails and supports retain collision checks. A collision
rejects the command. The check does not search for another path, predict
future obstacle movement, or certify continuous separation. Carried objects
remain dynamic scene bodies. The [simulation test](../../../../tests/gym/envs/task_program/test_calibrated_planning.py)
checks their recorded clearance separately using a bounding sphere, moves
an obstacle into one validation row, and verifies dynamic replay after a
different reset seed.
