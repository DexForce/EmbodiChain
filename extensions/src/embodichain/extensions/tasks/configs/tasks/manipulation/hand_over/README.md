# Hand Over

The task transfers a can between two grippers, then places and releases it at
the delivery target. Deployments select the physical scene, reusable
embodiment, Task Program integration and verified motion policy.

| Deployment | Config | Scene |
| --- | --- | --- |
| **dual_ur5_robotiq_arg2f_140 (default)** | `task.dual_ur5_robotiq_arg2f_140.yaml` | Existing dual-UR5 scene |
| dual_ur5_dh_pgi_140_80_can | `task.dual_ur5_dh_pgi_140_80.yaml` | Existing dual-UR5 scene |
| dual_franka_robotiq_arg2f_140 | `task.dual_franka_robotiq_arg2f_140.yaml` | Upright can and 500 mm support |
| tianji_marvin | `task.tianji_marvin.yaml` | 750 mm tabletop in front of Marvin |

## Run the default Robotiq 2F-140 handover

From the repository root, prepare the grasps and run the transfer in the native
simulator window. The preparation command finds the pickup hand and receiving
hand from the program's calls and resolves the can targeted by each hand.

```bash
python -m embodichain affordance precompute-grasp-cache \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/hand_over/task.dual_ur5_robotiq_arg2f_140.yaml

python -m embodichain run-task \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/hand_over/task.dual_ur5_robotiq_arg2f_140.yaml \
  --no-headless --renderer fast-rt --seed 7 --max_episodes 1 --filter-dataset-saving
```

Both hands use the upright-can example's 210 mm TCP, 90° local-Z mounting
rotation and zero open command. Each hand follows its own selected label's
`close_qpos`, including when an affordance branch changes either grasp.
The target gap is the sampled `open_length` minus 10% of the maximum gap
between the inner collision surfaces, limited to the measured stroke.
The signed 0.5 rad command applies in fixed mode. Hand drive stiffness,
damping and maximum effort are 1,000, 100 and 10,000.
The dual UR5 arms retain the original can scene, delivery target and
measured transfer checks.

The UR5 transfer samples up to 200 candidate grasps per approach
direction for physical validation. Both hands reuse the same labels when their
gripper, object and sampling settings match. During planning, the source TCP
must approach within 10° of the pickup direction and the receiver within 30°
of its transfer direction. Adjust `max_candidates`, `pickup_approach_tolerance_deg`
and `receive_approach_tolerance_deg` in [the handover integration](task_program/integration.yaml).
To run the DH PGI variant, use `task.dual_ur5_dh_pgi_140_80.yaml` in both commands.

## Tianji Marvin

Prepare both hands before the first run and after changing either hand's
closing policy. The simulated Marvin fingers need a near-closed target to
hold the can during transfer. This deployment sets `preload_ratio: 0.6`
on both grippers. For the 63 mm can and a 101 mm maximum pad gap, the
commanded gap is about 2.3 mm. Contact with the can limits actual travel.

The elongated can lies across a narrow pickup stand in the arms' shared
workspace. The stand leaves room below the finger pads, and both arms start
in the shared compact ready pose with lowered elbows. The left arm picks up the can,
and the right arm receives it and delivers it to the other side of the table.
The receiver approaches from its side, the sender withdraws after releasing,
and the receiver retracts after opening at delivery. Slower hand interpolation
and an explicit receiving hold reduce contact impulses during transfer. Both grippers must
provide measured acquisition/release evidence. After the can settles, the
program checks that its position is within 50 mm of the resting target. A
separate release pose leaves room for the fingers while opening above the table.
Marvin's two arm-chain roots coincide at the torso origin; the handover keeps
the lifted can in the shared pickup region instead of projecting it toward
that origin.

```bash
python -m embodichain affordance precompute-grasp-cache \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/hand_over/task.tianji_marvin.yaml

python -m embodichain run-task \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/hand_over/task.tianji_marvin.yaml \
  --headless --viser --renderer hybrid --seed 0 --max_episodes 1 --filter-dataset-saving
```

Use `--no-headless` without `--viser` for the native window. The shared Marvin
embodiment supplies simulation-calibrated TCPs, gripper commands and joint-position
constraint evidence. Sensor-enabled runs expose the robot preset's
`cam_left_wrist` and `cam_right_wrist`: 640×360 RGB with aligned ideal depth.
These use D405-equivalent nominal optics and mesh-estimated mounts, not
hardware calibration. Use `--disable-sensor` to skip camera acquisition;
`--filter-dataset-saving` disables training-data recording independently.

## Dual Panda and ARG2F-140

`task.dual_franka_robotiq_arg2f_140.yaml` qualifies the ARG2F-140 HandOver variant
against an upright, uniformly scaled can and a 50 cm support surface. It selects
explicit left/right participants, uses 40-step hand transitions and a compatible
280-sample motion budget, and retains the original source hand configuration.

The final target releases the can 5 mm above `delivery_rest_pose`, which accounts
for the can's source mesh height on the support. Acceptance requires a settled
can within 4 cm of that rest position and its local Y axis aligned with world Z
for at least half a second. The can's source longitudinal axis is Y, so a generic
local-Z upright validator would measure the wrong axis.

Use the corresponding deployment rather than substituting this embodiment into
Marvin's tabletop scene/integration. Its stretched can, pickup stand and fixed
handover target describe a different physical setup. Capability-contract
compatibility alone does not qualify that setup for another robot.

The checked path includes expert execution, semantic effect gates, final physical
acceptance and dynamic action replay. The hardware, contact/TCP calibration and
closure commands remain owned by the selected embodiment/gripper configuration.
