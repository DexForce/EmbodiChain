# Motion Generation Benchmark

Pure motion-generation evaluation across **Offline Planning** (`plan(case) -> TimedTrajectory`) and **Online Reactive Control** (`step(obs, target, limits) -> Command`), decoupled from grasp synthesis and manipulation state machines.

## Builtin Robot Tiers

Each of the 5 builtin robots (`franka`, `piper`, `ur5`, `tianji_left`, `w1_left`) provides three deterministic, paired `.safetensors` suite tiers:

- `<robot>_smoke` (**60 paired rows**: 48 offline / 60 online, uniform `B=4`) — fast CI and regression smoke gate (`< 5-10 s`).
- `<robot>_standard` (**576 paired rows**: 480 offline / 576 online, uniform `B=16`) — daily development & PR comparison sweet spot (`~±2%` CI, paired across Offline/Online and across `1.0x / 0.5x / 0.25x / single-joint` motion limits).
- `<robot>_full` (**2,560 paired rows**: 2,176 offline / 2,560 online, uniform `B=16`) — release & paper evaluation tier (`< ±1%` CI).

## Tracks

1. `reaching`: Multi-modal (`joint`, `position`, `orientation`, `pose`) single-goal reaching from `interior` and single-joint `near_limit` (1-4%) starts.
2. `multi_waypoint`: Ordered multi-waypoint reaching (`K in {2, 4, 8, 16}` in the full suite) across wide `interior` sequences and fine `short_approach` surface sequences.
3. `tight_limits`: Paired goals evaluated under `1.0x`, `0.5x`, `0.25x`, and single-joint `0.25x` velocity/acceleration budgets.
4. `hold_stability` (Online): Active closed-loop post-arrival hold (`motion_then_hold` and `start_at_goal`) auditing strict rest speed (`<= 0.025 rad/s`) and pose drift.
5. `dynamic_switch` (Online): Mid-flight target preemption during active motion.
6. `unreachable`: Certified out-of-envelope Cartesian targets verifying clean rejection without kinodynamic or self-collision violations.

## Arrival and precision

The default docking limits are 5 mm, 0.05 rad orientation, 0.01 rad joint
error and 0.025 rad/s rest speed. Intermediate fly-through goals allow
10 mm, 0.10 rad orientation and 0.02 rad joint error without a speed test.
The built-in suites request 10 ms samples from online controllers that
support substeps. NMG also checks intermediate samples during offline rollout
before optional retiming.

The 10 mm, 5 mm and 2 mm tiers score reachable targets separately. An
incorrect unreachable report fails every tier. Hold cases require the full
hold duration and use peak errors and speed over that interval. Compare
reports generated with the same sampling and scoring protocol.

## Quick Start

```bash
embodichain benchmark motion-generation --suite franka_smoke --device cuda
embodichain benchmark motion-generation --suite franka_standard --methods toppra curobo nmg_offline nmg_online dls_servo
```

## Optional `torch.compile` Acceleration

Pass `--compile` (or `compile=True` in `run_benchmark`) to pre-warm TorchInductor
fusion for batched kinematics and `pt2`/`weights` NMG policies during `build()`,
isolating compilation overhead from reported planning and per-step latencies.
