# Batched Differentiable Trajectory Optimization (Gym-Free DexUni Adjoint)

Optimize 8 distinct 3D ballistic throw trajectories simultaneously (`2.1 m – 3.4 m`,
`-45° .. +45°`, target height `3.05 m`, descending entry angle `>= 46°`) in one
CUDA DexUni analytic adjoint pass — with **zero external assets** and **no Gym
environment wrapper**.

## Run

```bash
embodichain run-example learning/differentiable_traj_opt/optimize_ballistic_throw \
  --output outputs/diff_traj_opt_demo
```

Requires CUDA and a DexSim build with the DexUni `pure_mujoco` adjoint (included
in stock EmbodiChain `main`). Typical runtime is under 10 seconds on a single GPU.

## What this example demonstrates

1. **Pure-PyTorch B-spline parameterization (`embodichain.compute.trajectory.splines`)**:
   `BSplineTrajectoryParam` with `start_repeat=1, end_repeat=2` generates smooth
   launch force profiles with clamped endpoints, regularized by
   `knot_smoothness_penalty` and `knot_hold_penalty`.
2. **Gym-free differentiable rollouts (`embodichain.lab.sim.diff.session`)**:
   `DifferentiableDynamicsSession` and `DifferentiableDynamicsView` step any
   prepared `SimulationManager` directly while aggregating per-environment
   `adjoint_valid` masks across the push horizon.
3. **Guarded batched optimization (`embodichain.lab.sim.diff.traj_opt`)**:
   `DifferentiableTrajectoryOptimizer` jointly optimizes the B-spline force knots
   and per-target flight times (`aux_params={"log_tf": ...}`) with
   `BatchedOptGuardCfg` (per-env NaN/invalid masking, L2 gradient clipping,
   derailment rollback, and convergence snapshots).
4. **Independent physical parity verification (`verify_trajectory_parity`)**:
   Replays the solved launch forces in a fresh non-differentiable DexUni
   simulation over the complete ballistic flight under gravity, verifying both
   sub-millimetre/sub-cm/s release parity and actual descending target-plane
   crossing accuracy.

## Outputs (`--output`)

- `results.npz`: best knots, best controls, per-target metrics, auxiliary flight
  times, and convergence snapshots (`TrajOptResult.to_npz_dict()`).
- `summary.json`: per-target crossing radial error, entry angle, apex height,
  and replay parity metrics.
- `summary.png`: log-scale convergence curves and 3D replayed trajectories
  (generated automatically when Matplotlib is installed).

## Closed-Loop GPU MPC Benchmark (`mpc_ballistic_throw.py`)

Closes the feedback loop on the exact same 8 basketball targets using
`embodichain.lab.sim.mpc` (`GradientMPCPlanner` and `SamplingMPCPlanner` for
**DIAL-MPC** and **MPPI**), comparing open-loop trajectory optimization against
shrinking-horizon closed-loop MPC under both nominal launches and an unexpected
mid-launch velocity impulse (`dv = (0.0, +0.55, -0.45) m/s` at step `4`):

```bash
embodichain run-example learning/differentiable_traj_opt/mpc_ballistic_throw \
  --output outputs/mpc_ballistic_demo
```

Writes `summary.json` and `mpc_comparison.png` (nominal vs. disturbed crossing
errors and 3D disturbance-recovery arcs).
