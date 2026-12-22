# Differentiable simulation throughput, memory and gradient check

## Time & Memory

| num_envs | rollout_steps | mode | cost_time_ms | steps_per_s | rollout_ms | backward_ms | peak_gpu_mb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 128 | forward only | 1411.46 | 1,451 | 1411.46 | - | - |
| 16 | 1 | forward + backward | 14.60 | 1,096 | 11.49 | 2.78 | 8.7 |
| 16 | 2 | forward + backward | 31.33 | 1,021 | 23.03 | 7.95 | 8.7 |
| 16 | 4 | forward + backward | 71.41 | 896 | 49.54 | 23.82 | 8.8 |
| 16 | 8 | forward + backward | 115.40 | 1,109 | 95.42 | 20.07 | 8.9 |
| 16 | 16 | forward + backward | 232.95 | 1,099 | 188.04 | 44.91 | 9.2 |
| 16 | 32 | forward + backward | 436.07 | 1,174 | 376.34 | 58.94 | 9.7 |
| 16 | 64 | forward + backward | 862.65 | 1,187 | 749.15 | 113.80 | 10.7 |
| 16 | 128 | forward + backward | 1729.55 | 1,184 | 1499.44 | 227.20 | 12.7 |

## Success & Other Metrics

| num_envs | rollout_steps | finite_action_gradient | gradient_check_envs | median_relative_error_pct | max_relative_error_pct |
| --- | --- | --- | --- | --- | --- |
| 16 | 1 | True | - | - | - |
| 16 | 2 | True | - | - | - |
| 16 | 4 | True | - | - | - |
| 16 | 8 | True | - | - | - |
| 16 | 16 | True | - | - | - |
| 16 | 32 | True | - | - | - |
| 16 | 64 | True | - | - | - |
| 16 | 128 | True | - | - | - |

## Leaderboard

No leaderboard rows were produced.

## Notes

- Task `DiffCartPole-v1`, control step 0.016666666666666666 s, action dimension 1, random actions.
- Device `cuda:0` (NVIDIA A100-SXM4-80GB, 1962 MiB in use and 56% utilization before the measurement); python 3.11.16, embodichain 0.3.3, dexsim 0.7.0.dev16973, torch 2.7.0+cu128, warp-lang 1.17.0, newton 1.8.0, mujoco 3.17.0, mujoco-warp 3.17.0.
- Wall time from `time.perf_counter()` with PyTorch and Warp synchronized around every pass; one warm-up pass, then the median of 3 passes. `cost_time_ms` is one pass: the rollout, and the backward pass where it is taken. 2 PyTorch CPU threads.
- `peak_gpu_mb` is the peak of PyTorch's CUDA allocator over a rollout and its backward pass, read outside the timed window of the same pass; allocations outside PyTorch and CPU memory are not measured.
- No algorithms are compared, so there is no leaderboard.
