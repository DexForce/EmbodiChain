# Task Program planning for independently calibrated arms

Run these commands from the repository root with the simulation dependencies,
the UR presets and Pinocchio with collision support installed.

```bash
python .agents/skills/add-task-program/scripts/inspect_deployment.py \
  examples/sim/task_program/calibrated_arms/task.yaml --explain

python -m embodichain run-task \
  --gym-config examples/sim/task_program/calibrated_arms/task.yaml \
  --headless --renderer no-render --seed 42 --max_episodes 2 \
  --record_trajectory --trajectory_save_dir outputs/calibrated_arms
```

The two arenas use separate draws from one synthetic calibration posterior.
Collect a full batch to auto-save both trajectories. With two environments,
a one-episode tail uses the dataset-only partial commit path. The CPU configuration
still needs a functioning DexSim installation and its device context.

See [calibration and validation](calibration.md) to fit a version, import a RoboRAS package or check a recorded workcell for drift.

## Reading the deployment

| Program resource | Logical control part | Native robot and part | Packed columns |
|---|---|---|---|
| probe | probe_arm | unit_c, UR3, arm | 12–17 |
| west | west_arm | unit_b, UR5, arm | 0–5 |
| east | east_arm | unit_a, UR5, arm | 6–11 |

1. [The embodiment](embodiment.yaml) declares three separate robots. Joint and
   part names are local to the native robot. Resources select logical arm IDs.
2. [The reset event](env.yaml) defines the packed order and base poses. Each
   independent arm contributes a rotation vector, a translation and one
   selected joint zero in this example. The 21 by 21 covariance correlates
   the UR5 zeros and two translation coordinates. The UR3 base is rotated 90
   degrees. There is no fixed-distance constraint.
3. [The program](task_program/program.yaml) moves the UR3 alone. The UR5 pair
   then moves concurrently and joins at a barrier. The unaddressed drives keep
   their targets. Each phase has 50 control steps under [the policy](policy.yaml).
4. [The integration](task_program/integration.yaml) supplies row-major 4 by 4
   targets in the local arena frame. Native solvers operate in physical joint
   coordinates. The Gym bridge subtracts the selected rows' joint zeros once.
   Replay consumes the resulting absolute encoder commands.

To add a robot, declare its preset, select its native part and solver, add
the corresponding UID and logical arm to the reset event, and extend the
posterior in profile order. Map a resource endpoint to that arm ID and author
its target and call. After resetting selected rows, create a new bridge for any
batch that includes them. Other batches can continue.

## Limits of this example

The registered `calibrated_empty_arena` validator checks merged parallel
commands against the actual base transforms and URDF collision geometry.
It samples the segment from measured positions to the next drive targets at
most 0.025 joint units apart, including the endpoints, with at most 256 samples.
It checks robot pairs and nonadjacent self pairs. It requires fixed roots,
complete scalar joint control, and an arena without a ground plane, external
objects or constraints. It does not plan around obstacles or guarantee
continuous collision clearance. The serial transit uses ordinary IK interpolation.

The policy uses projected completion. The [simulation regression](../../../../tests/gym/envs/task_program/test_calibrated_planning.py)
separately measures physical tool positions, checks idle commands, rejects
overlapping collision geometry and stale runtimes, and replays recorded data
after a seed change.
