# Differentiable simulation throughput, memory and gradient check

## Time & Memory

| num_envs | rollout_steps | mode | cost_time_ms | steps_per_s | rollout_ms | backward_ms | peak_gpu_mb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 128 | forward only | 1331.53 | 96 | 1331.53 | - | - |
| 1 | 1 | forward + backward | 14.40 | 69 | 12.56 | 2.07 | 8.6 |
| 1 | 2 | forward + backward | 28.07 | 71 | 23.15 | 4.30 | 8.6 |
| 1 | 4 | forward + backward | 53.13 | 75 | 44.28 | 8.88 | 8.6 |
| 1 | 8 | forward + backward | 105.48 | 76 | 90.88 | 16.66 | 8.7 |
| 1 | 16 | forward + backward | 224.51 | 71 | 187.74 | 30.65 | 8.7 |
| 1 | 32 | forward + backward | 417.81 | 77 | 356.63 | 58.84 | 8.8 |
| 1 | 64 | forward + backward | 834.87 | 77 | 717.72 | 120.09 | 9.0 |
| 1 | 128 | forward + backward | 1730.37 | 74 | 1438.31 | 227.37 | 9.5 |

## Success & Other Metrics

| num_envs | rollout_steps | finite_action_gradient | gradient_check_envs | median_relative_error_pct | max_relative_error_pct |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | True | - | - | - |
| 1 | 2 | True | - | - | - |
| 1 | 4 | True | - | - | - |
| 1 | 8 | True | - | - | - |
| 1 | 16 | True | - | - | - |
| 1 | 32 | True | - | - | - |
| 1 | 64 | True | - | - | - |
| 1 | 128 | True | - | - | - |

## Leaderboard

No leaderboard rows were produced.

## Notes

- Task `DiffCartPole-v1`, control step 0.016666666666666666 s, action dimension 1, random actions.
- Device `cuda:0` (NVIDIA A100-SXM4-80GB, 1386 MiB in use and 48% utilization before the measurement); python 3.11.16, embodichain 0.3.3, dexsim 0.7.0.dev16973, torch 2.7.0+cu128, warp-lang 1.17.0, newton 1.8.0, mujoco 3.17.0, mujoco-warp 3.17.0.
- Wall time from `time.perf_counter()` with PyTorch and Warp synchronized around every pass; one warm-up pass, then the median of 3 passes. `cost_time_ms` is one pass: the rollout, and the backward pass where it is taken. 2 PyTorch CPU threads.
- `peak_gpu_mb` is the peak of PyTorch's CUDA allocator over a rollout and its backward pass, read outside the timed window of the same pass; allocations outside PyTorch and CPU memory are not measured.
- No algorithms are compared, so there is no leaderboard.
