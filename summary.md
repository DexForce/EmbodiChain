# Differentiable RL training runs

## Time & Memory

| Task | Method | Seeds | First pass (min) | Training-phase steps/s |
|---|---|---:|---:|---:|
| DiffCartPole-v1 | PPO | 5 | 4.6 [3.8, 5.1] | 46,106 [41,859, 54,739] |
| DiffCartPole-v1 | APG | 5 | 5.0 [3.2, 8.1] | 72,633 [51,306, 90,413] |
| DiffCartPole-v1 | SHAC (Eager) | 5 | 3.5 [2.4, 5.0] | 58,903 [46,465, 73,719] |

## Success & Other Metrics

| Task | Method | Seeds | Passed | Held after pass | Last success (%) | First pass (M steps) | Area under curve | Worst drop, mass x0.8-1.2 (pts) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DiffCartPole-v1 | PPO | 5 | 5 | 5 | 91.5 [83.2, 99.2] | 10.90 [9.96, 11.53] | 0.254 [0.197, 0.381] | 0.2 [0.0, 0.8] |
| DiffCartPole-v1 | APG | 5 | 5 | 5 | 98.7 [96.5, 100.0] | 17.83 [12.58, 25.69] | 0.045 [0.000, 0.093] | 0.0 [0.0, 0.0] |
| DiffCartPole-v1 | SHAC (Eager) | 5 | 3 | 3 | 74.9 [58.6, 84.0] | 9.44 [7.86, 12.06] | 0.407 [0.333, 0.472] | 7.0 [2.0, 12.5] |

## Leaderboard

| Rank | Method | Tasks | Runs | Passed | Mean last success (%) |
|---:|---|---:|---:|---:|---:|
| 1 | APG | 1 | 5 | 5 | 98.7 |
| 2 | PPO | 1 | 5 | 5 | 91.5 |
| 3 | SHAC (Eager) | 1 | 5 | 3 | 74.9 |

## Notes

- Cells are the mean [lowest, highest] over the seeds of a method; first-pass columns cover the seeds that passed.
- Training time is the wall time of the training process up to a checkpoint; the evaluations run in separate processes. Steps/s is taken from the trainer log between its first and last line.
- Peak memory of a training run is not recorded; `measure_engine` reports the memory of a rollout and its backward pass.
- Area under the success-rate curve covers 0 to 13.11 M steps for DiffCartPole-v1.
- One row per run is in the CSV written next to this report.
