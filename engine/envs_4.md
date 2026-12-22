# Differentiable simulation throughput, memory and gradient check

## Time & Memory

| num_envs | rollout_steps | mode | cost_time_ms | steps_per_s | rollout_ms | backward_ms | peak_gpu_mb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 128 | forward only | 1318.80 | 388 | 1318.80 | - | - |
| 4 | 1 | forward + backward | 13.19 | 303 | 11.19 | 2.01 | 8.6 |
| 4 | 2 | forward + backward | 26.63 | 300 | 22.88 | 3.75 | 8.6 |
| 4 | 4 | forward + backward | 51.95 | 308 | 44.84 | 7.30 | 8.7 |
| 4 | 8 | forward + backward | 103.64 | 309 | 88.67 | 14.96 | 8.7 |
| 4 | 16 | forward + backward | 216.94 | 295 | 180.24 | 32.61 | 8.8 |
| 4 | 32 | forward + backward | 415.48 | 308 | 356.20 | 58.51 | 9.0 |
| 4 | 64 | forward + backward | 872.88 | 293 | 759.51 | 113.36 | 9.4 |
| 4 | 128 | forward + backward | 1759.11 | 291 | 1528.96 | 230.15 | 10.1 |

## Success & Other Metrics

| num_envs | rollout_steps | finite_action_gradient | gradient_check_envs | median_relative_error_pct | max_relative_error_pct |
| --- | --- | --- | --- | --- | --- |
| 4 | 1 | True | - | - | - |
| 4 | 2 | True | - | - | - |
| 4 | 4 | True | - | - | - |
| 4 | 8 | True | - | - | - |
| 4 | 16 | True | - | - | - |
| 4 | 32 | True | - | - | - |
| 4 | 64 | True | - | - | - |
| 4 | 128 | True | - | - | - |

## Leaderboard

No leaderboard rows were produced.

## Notes

- Task `DiffCartPole-v1`, control step 0.016666666666666666 s, action dimension 1, random actions.
- Device `cuda:0` (NVIDIA A100-SXM4-80GB, 589 MiB in use and 2% utilization before the measurement); python 3.11.16, embodichain 0.3.3, dexsim 0.7.0.dev16973, torch 2.7.0+cu128, warp-lang 1.17.0, newton 1.8.0, mujoco 3.17.0, mujoco-warp 3.17.0.
- Wall time from `time.perf_counter()` with PyTorch and Warp synchronized around every pass; one warm-up pass, then the median of 3 passes. `cost_time_ms` is one pass: the rollout, and the backward pass where it is taken. 2 PyTorch CPU threads.
- `peak_gpu_mb` is the peak of PyTorch's CUDA allocator over a rollout and its backward pass, read outside the timed window of the same pass; allocations outside PyTorch and CPU memory are not measured.
- No algorithms are compared, so there is no leaderboard.
