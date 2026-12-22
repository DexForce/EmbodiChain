# Differentiable simulation throughput, memory and gradient check

## Time & Memory

| num_envs | rollout_steps | mode | cost_time_ms | steps_per_s | rollout_ms | backward_ms | peak_gpu_mb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | 128 | forward only | 1350.95 | 6,064 | 1350.95 | - | - |
| 64 | 1 | forward + backward | 14.64 | 4,370 | 11.95 | 2.69 | 9.0 |
| 64 | 2 | forward + backward | 29.33 | 4,365 | 22.34 | 6.98 | 9.1 |
| 64 | 4 | forward + backward | 67.52 | 3,791 | 45.60 | 22.73 | 9.4 |
| 64 | 8 | forward + backward | 124.59 | 4,109 | 89.09 | 36.69 | 9.8 |
| 64 | 16 | forward + backward | 224.37 | 4,564 | 178.28 | 46.09 | 10.7 |
| 64 | 32 | forward + backward | 424.62 | 4,823 | 354.67 | 69.94 | 12.5 |
| 64 | 64 | forward + backward | 839.83 | 4,877 | 701.11 | 138.72 | 16.0 |
| 64 | 128 | forward + backward | 1696.89 | 4,828 | 1415.62 | 282.42 | 23.1 |

## Success & Other Metrics

| num_envs | rollout_steps | finite_action_gradient | gradient_check_envs | median_relative_error_pct | max_relative_error_pct |
| --- | --- | --- | --- | --- | --- |
| 64 | 1 | True | - | - | - |
| 64 | 2 | True | - | - | - |
| 64 | 4 | True | - | - | - |
| 64 | 8 | True | - | - | - |
| 64 | 16 | True | - | - | - |
| 64 | 32 | True | - | - | - |
| 64 | 64 | True | - | - | - |
| 64 | 128 | True | - | - | - |

## Leaderboard

No leaderboard rows were produced.

## Notes

- Task `DiffCartPole-v1`, control step 0.016666666666666666 s, action dimension 1, random actions.
- Device `cuda:0` (NVIDIA A100-SXM4-80GB, 1962 MiB in use and 56% utilization before the measurement); python 3.11.16, embodichain 0.3.3, dexsim 0.7.0.dev16973, torch 2.7.0+cu128, warp-lang 1.17.0, newton 1.8.0, mujoco 3.17.0, mujoco-warp 3.17.0.
- Wall time from `time.perf_counter()` with PyTorch and Warp synchronized around every pass; one warm-up pass, then the median of 3 passes. `cost_time_ms` is one pass: the rollout, and the backward pass where it is taken. 2 PyTorch CPU threads.
- `peak_gpu_mb` is the peak of PyTorch's CUDA allocator over a rollout and its backward pass, read outside the timed window of the same pass; allocations outside PyTorch and CPU memory are not measured.
- No algorithms are compared, so there is no leaderboard.
