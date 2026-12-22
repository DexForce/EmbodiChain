# Differentiable simulation throughput, memory and gradient check

## Time & Memory

| num_envs | rollout_steps | mode | cost_time_ms | steps_per_s | rollout_ms | backward_ms | peak_gpu_mb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256 | 128 | forward only | 1287.55 | 25,450 | 1287.55 | - | - |
| 256 | 1 | forward + backward | 13.52 | 18,930 | 11.23 | 2.36 | 10.5 |
| 256 | 2 | forward + backward | 28.87 | 17,738 | 21.94 | 6.89 | 10.9 |
| 256 | 4 | forward + backward | 64.45 | 15,888 | 43.01 | 21.45 | 11.8 |
| 256 | 8 | forward + backward | 123.80 | 16,542 | 86.28 | 37.66 | 13.5 |
| 256 | 16 | forward + backward | 216.60 | 18,910 | 177.37 | 43.45 | 17.0 |
| 256 | 32 | forward + backward | 417.91 | 19,602 | 346.26 | 70.14 | 24.0 |
| 256 | 64 | forward + backward | 827.38 | 19,802 | 688.10 | 139.29 | 37.9 |
| 256 | 128 | forward + backward | 1679.01 | 19,516 | 1396.76 | 282.25 | 65.7 |

## Success & Other Metrics

| num_envs | rollout_steps | finite_action_gradient | gradient_check_envs | median_relative_error_pct | max_relative_error_pct |
| --- | --- | --- | --- | --- | --- |
| 256 | 1 | True | 256 | 0.1195 | 194.0308 |
| 256 | 2 | True | 256 | 0.0579 | 7.3922 |
| 256 | 4 | True | 256 | 0.0303 | 1.7038 |
| 256 | 8 | True | 256 | 0.0153 | 4.7339 |
| 256 | 16 | True | 256 | 0.0106 | 2.4045 |
| 256 | 32 | True | 256 | 0.0130 | 0.1237 |
| 256 | 64 | True | 256 | 0.0247 | 29.4721 |
| 256 | 128 | True | 256 | 0.0397 | 45.7434 |

## Leaderboard

No leaderboard rows were produced.

## Notes

- Task `DiffCartPole-v1`, control step 0.016666666666666666 s, action dimension 1, random actions.
- Device `cuda:0` (NVIDIA A100-SXM4-80GB, 589 MiB in use and 3% utilization before the measurement); python 3.11.16, embodichain 0.3.3, dexsim 0.7.0.dev16973, torch 2.7.0+cu128, warp-lang 1.17.0, newton 1.8.0, mujoco 3.17.0, mujoco-warp 3.17.0.
- Wall time from `time.perf_counter()` with PyTorch and Warp synchronized around every pass; one warm-up pass, then the median of 3 passes. `cost_time_ms` is one pass: the rollout, and the backward pass where it is taken. 2 PyTorch CPU threads.
- `peak_gpu_mb` is the peak of PyTorch's CUDA allocator over a rollout and its backward pass, read outside the timed window of the same pass; allocations outside PyTorch and CPU memory are not measured.
- No algorithms are compared, so there is no leaderboard.
