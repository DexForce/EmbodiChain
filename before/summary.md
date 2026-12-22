# Differentiable RL training runs

## Time & Memory

| Task | Method | Seeds | First pass (min) | Training-phase steps/s |
|---|---|---:|---:|---:|
| DiffCartPole-v1 | PPO | 5 | 5.6 [3.9, 8.1] | 36,881 [23,556, 47,611] |
| DiffCartPole-v1 | APG | 5 | 8.4 [5.3, 13.6] | 46,757 [32,986, 62,024] |
| DiffCartPole-v1 | SHAC (Eager) | 5 | 7.9 [3.6, 12.0] | 29,171 [17,018, 44,401] |

## Success & Other Metrics

| Task | Method | Seeds | Passed | Held after pass | Last success (%) | First pass (M steps) | Area under curve | Worst drop, mass x0.8-1.2 (pts) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DiffCartPole-v1 | PPO | 5 | 4 | 2 | 91.8 [79.3, 100.0] | 10.32 [9.18, 11.80] | 0.248 [0.064, 0.359] | 0.2 [0.0, 0.4] |
| DiffCartPole-v1 | APG | 5 | 5 | 3 | 99.4 [96.9, 100.0] | 19.92 [15.73, 26.21] | 0.048 [0.002, 0.113] | 0.0 [0.0, 0.0] |
| DiffCartPole-v1 | SHAC (Eager) | 5 | 3 | 2 | 71.2 [58.6, 80.5] | 9.39 [7.86, 11.80] | 0.398 [0.333, 0.467] | 6.7 [1.6, 12.5] |

## Leaderboard

| Rank | Method | Tasks | Runs | Passed | Mean last success (%) |
|---:|---|---:|---:|---:|---:|
| 1 | APG | 1 | 5 | 5 | 99.4 |
| 2 | PPO | 1 | 5 | 4 | 91.8 |
| 3 | SHAC (Eager) | 1 | 5 | 3 | 71.2 |

## Notes

- Cells are the mean [lowest, highest] over the seeds of a method; first-pass columns cover the seeds that passed.
- Training time is the wall time of the training process up to a checkpoint; the evaluations run in separate processes. Steps/s is taken from the trainer log between its first and last line.
- Peak memory of a training run is not recorded; `measure_engine` reports the memory of a rollout and its backward pass.
- Area under the success-rate curve covers 0 to 13.11 M steps for DiffCartPole-v1.
- One row per run is in the CSV written next to this report.
