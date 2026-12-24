# Grasp a beam with three parallel jaws

Three FR3 arms close on a single dynamic 940 mm beam. Its center starts
at x = 0.38 m. The task is to carry it 0.20 m forward over a 120 mm post
and set it down. The object weighs about 3.53 N. A post between two hands
blocks the center portion of the beam. All six pads participate in the
contact checks. The simulator moves the beam through physical contact.

## Run the example

Use the repository environment with the Franka assets, DexSim, Pinocchio,
Coal and SciPy installed. The default CPU simulator also uses a device
context. The example runs in two independent arenas.

```bash
python .agents/skills/add-task-program/scripts/inspect_deployment.py \
  examples/sim/task_program/group_transport/task.yaml --explain

python -m embodichain run-task \
  --gym-config examples/sim/task_program/group_transport/task.yaml \
  --headless --renderer no-render --seed 42 --max_episodes 2 \
  --record_trajectory --trajectory_save_dir outputs/group_transport
```

The [program](task_program/program.yaml) invokes `simulation.coordinated_transport`
once. The [embodiment](embodiment.yaml) assembles three FR3 chains on a
fixed base. The [integration](task_program/integration.yaml) binds each
motion endpoint and its gripper to the same resource. The [policy](policy.yaml)
allows three local replans. The registered call requires release.

## Configure another group

For three or more arms, add `load_sharing` to the `coordinated_transport`
lowerer. The ordered `carriers` list defines consecutive program slots
`carrier_0` through `carrier_N-1`. Assign a distinct motion and grasp resource
to each slot. Resource names are arbitrary. Bind every resource to the same
rigid body in `obstacle_avoidance.payloads` and give each a carrier frame and
two distinct contact links. The planner also supports separate robot roots
when the host supplies a packed planning view. The [two-arm example](../cooperative_transport/README.md)
uses the original `left` and `right` contract.

| Field | Meaning |
|---|---|
| `object_to_eef` | Row-major object-to-TCP transform. Local TCP y is the jaw axis and z is the approach axis. |
| `contact_position_m` | Position of a finger joint when its pad first touches the object. Increasing coordinates open the jaws. |
| `stiffness_n_m` | Effective measured stiffness per pad in N/m of commanded compression. Calibrate with the actual drive and mimic linkage. |
| `max_normal_n` | Per-pad force limit. Available stroke can tighten this limit. |
| `weight` | Positive preference for supporting a larger share of gravity. |
| `com_m` | Center of mass in object coordinates, in metres. |
| `friction` | Conservative coefficient for the contact pair. |
| `reserve` | Multiplier of at least one on each support share when computing squeeze. |
| `preload_n` | Additional opposing force on each pad. |
| `admittance_m_ns` | Wrist relief in metres per newton-second, default 0.0005. Set zero to disable wrist relief while retaining squeeze feedback. |

### Load and squeeze

The allocator reads each physical mass at planning time. It minimizes the
sum of squared vertical forces divided by the carrier weights. The shares
must be nonnegative, sum to the weight of the object and balance roll and
pitch moments about the specified center of mass. Saturated carriers are
limited by both available stroke and pad force. Infeasible rows fail before
pickup. With weights 1, 1.6, 1 and a centered load, the three target support
forces are 0.981, 1.570 and 0.981 N.

The squeeze target per finger is `preload_n + reserve * support_n / (2 * friction)`.
An inverse stiffness model converts this to a closing position. Each candidate
object path is checked against translational inertia at the sampled center of
mass. The weaker side of each jaw pair must retain sufficient friction
capacity and the stronger side must stay within its force limit.

### Feedback, online recovery and release

At each control tick the controller sums the most recent native impulses
between each assigned pad and the beam and divides by the represented
physics interval. A low-pass estimate of the pair mean adjusts the common
closing command. The projected difference between opposing pad loads drives
wrist relief. The projection removes the resultant force and moment using
the grasp matrix for the configured jaw axes. Relief is bounded to 1 mm,
converted to joint increments with damped Jacobians and collision checked
before dispatch. This controls the component of internal force observable
along the jaw axes.

Pickup requires pad contact at lift entry. Sustained underload or overload,
a lost contact report or a broken grasp stops the affected row. Recovery
during transport starts from measured joints and object pose, skips the
pickup sequence and retains the original destination. After opening, the
last retreat check requires all assigned pads to have separated.

Reproduce the live obstruction with the following test.

```bash
python -m pytest -q --run-gpu \
  tests/gym/envs/task_program/test_obstacle_avoidance.py -k group_transport
```

The test moves a post into arena 1 at tick 146. It reads contact impulses
independently, checks both final placements and verifies a single replan in
that arena. Look in `plan_attempts[].planner_diagnostics.metadata.load_sharing`
for support and squeeze targets, feasibility, the sensor UID and measurement
type. The live contact sensor is named `team_grip_beam`.

### Scope

These parameters describe a slow horizontal transfer with parallel jaws.
The default CUDA solver reports normal impulse. Default CPU reports total
impulse magnitude, which provides a proxy for normal load. Neither trace
in this example measures the vertical friction share directly. The support
shares are model targets. The translational check omits angular inertia
and torsional contact moments. Discrete collision checks, finite search and
control-rate contact sampling do not certify continuous clearance, peak
substep loads or hardware operation.
