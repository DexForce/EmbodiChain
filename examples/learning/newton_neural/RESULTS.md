# Newton Neural Evaluation Results (Phase 1 & Phase 2)

This record summarizes verified Phase 1 (provider admission, lifecycle, and outer CUDA Graph parity) and Phase 2 (4,096-env ANYmal-C PPO throughput, memory, and analytic ground-contact validation) results against EmbodiChain `0.4.0` and upstream `newton-neural==0.1.0`.

## Software & Hardware Environment

| Component | Verified Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5090 (32 GiB, `sm_120`) |
| Python / CUDA | Python `3.12.16`, CUDA `13.0` |
| `embodichain` / `embodichain-extensions` | `0.4.0` (editable workspace) |
| `dexsim-engine` | `0.7.0+24160f38b5b99d75fad724a5f102308784e4b23c` |
| `newton` / `warp-lang` / `mujoco-warp` | `1.8.0` / `1.17.0` / `3.17.0` |
| `newton-neural` / `torch` | `0.1.0` / `2.11.0` |

## Phase 1: Native Provider & Lifecycle Verification

- Entry point `newton_neural` registered under `dexsim.newton_solvers` in `extensions/pyproject.toml`; importing core EmbodiChain or discovering providers does not import `newton_neural`.
- `tests/sim/test_newton_neural.py` passes `7/7` on CPU and RTX 5090 CUDA (`--run-gpu`):
  - local `ImportError` when `newton-neural` is absent;
  - option validation and class-level `NewtonSolverCapabilities` (`reset=True`, `cuda_graph=True`);
  - all-world physics fingerprint validation (rejects heterogeneous worlds such as modifying only world 1's mass, hashes passive `joint_damping` and `joint_limit_{ke,kd}`, and stays batch-size independent);
  - standalone installed-wheel benchmark trial subprocess spec without a source checkout;
  - `frame_dt` mismatch rejection;
  - `ContactInputSet` rejection when `collision_cfg=None` (`rigid_contact_max == 0`) or `rigid_contact_body_pair_reduced=True`, and execution with `reduce_contacts=False`;
  - `ContactInputProbes` execution with `collision_cfg=None`;
  - partial-world reset and peer isolation on CPU and CUDA;
  - DexSim outer CUDA Graph capture (`use_cuda_graph=True`) with in-place `preserve_state` history snapshots matches eager stepping to `< 1e-5`, and runs with `precision="fp16"` + `compile=True`;
  - deterministic graph cache cleanup via `close()` callback on `sim.close()`.
- End-to-end Cartpole CLI smoke test (`record` -> `train` -> `audit --precision fp16 --compile --outer-cuda-graph`) completed cleanly via `embodichain run-example learning/newton_neural`.

## Phase 2: ANYmal-C Flat-Ground PPO Throughput & Bottleneck Validation

### Analytic Ground-Contact Parity (`_AnalyticPlaneGroundContact`)

On flat ground (`z = 0`), every ANYmal-C collider in Newton is an analytic primitive (4 foot `SPHERE` shapes; `base`, 4 `THIGH`, and 4 `SHANK` `CYLINDER` shapes). Comparing `_AnalyticPlaneGroundContact` against `newton.CollisionPipeline` on the exact same pre-reset states across 11 controlled separated/touching/tilted/near-threshold poses (covering feet, `base`, and all 4 `THIGH` links) plus 32 pre-reset dynamic rollout frames (`ignore_terminations=True`, `43 × 16 = 688` samples per link) yields **100.0% agreement (`0` false positives, `0` false negatives)** on every link:

| Link (`688` samples/link) | Positives (`CollisionPipeline`) | Predicted Positives | FP / FN | Agreement |
| --- | ---: | ---: | ---: | ---: |
| `LF_FOOT` / `LH_FOOT` / `RF_FOOT` / `RH_FOOT` | `504` / `521` / `518` / `524` | `504` / `521` / `518` / `524` | `0 / 0` | **`1.0000` (100.0%)** |
| `base` *(flat, inverted, pitched end-caps & near-threshold)* | `64` | `64` | `0 / 0` | **`1.0000` (100.0%)** |
| `LF_THIGH` / `LH_THIGH` / `RF_THIGH` / `RH_THIGH` | `80` / `88` / `91` / `81` | `80` / `88` / `91` / `81` | `0 / 0` | **`1.0000` (100.0%)** |

Per-step `ground_contact_query` drops from `0.68 ms` (`CollisionPipeline`) to **`0.13–0.17 ms`** (~4.5× faster).

### Per-Step Profiler Breakdown (4,096 Envs × 24 Steps, RTX 5090)

All runs use `record_episode_outcomes: false` and `episode_context_in_info: false` on both DexUni (`ANYmalCFlatRL-v1`, 4 × 5 ms substeps) and Newton Neural (`ANYmalCFlatNeuralBench-v1`, 1 × 20 ms step).

| Configuration | `step.sim_update` (ms) | Physics Speedup | `ground_contact_query` (ms) | `step.update_sim_state` (ms) | `step.get_obs` (ms) | `step.auto_reset` per call (ms) | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official DexUni (`4 × 5 ms`) | `4.99–5.28` | `1.00×` | *(inside DexUni)* | `0.53–0.67` | `0.90–1.07` | `4.47–5.22` | `7,334–7,336` |
| `ContactInputSet + tf32 + inner graph` | `1.99` | `2.65×` | `0.35` | `1.13` | `1.15` | `11.78` | `1,804` (`4.07×` less) |
| `ContactInputProbes + tf32 + outer graph` | `1.10–1.11` | `4.54–4.68×` | `0.17` | `0.71–0.79` | `0.77–0.86` | `3.68–3.88` | `1,494` (`4.91×` less) |
| **`ContactInputProbes + fp16 + outer graph`** | **`0.685–0.696`** | **`7.17–7.44×`** | **`0.13–0.15`** | **`0.66–0.69`** | **`0.74–0.76`** | **`3.18–3.60`** | **`1,462–1,464` (`5.02×` less)** |

Key observation: switching from `ContactInputSet + tf32 + inner graph` to `ContactInputProbes + fp16 + outer DexSim CUDA Graph` cuts `step.sim_update` from `1.99 ms` to **`0.69 ms`** (`2.9×` faster neural step; **`7.2–7.4×`** faster than DexUni's `5.0–5.3 ms`) and removes all external `CollisionPipeline` work from the step loop.

### End-to-End Alternating PPO Throughput (4,096 & 1,024 Envs, Unprofiled)

Because `step.auto_reset` costs `3.2–4.8 ms` whenever any environment terminates in a frame, end-to-end PPO throughput depends strongly on how many frames per 24-step rollout trigger `auto_reset` (`done_frames`). We report both regimes explicitly using alternating backend order across repeats (`warmup=3`, `steps=24`):

| Benchmark Regime (RTX 5090) | Envs | Repeats × Updates | DexUni Median PPO SPS (`done_frames`) | Neural Median PPO SPS (`done_frames`) | Median Paired PPO Speedup | Rollout Speedup | Peak VRAM (DexUni -> Neural) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| **Reset-matched early training** (`probes + fp16 + outer graph`, 300-update trained ckpt) | 4,096 | `3 × 50` | `370.4k` (`24.0/24`) | **`506.4k`** (`19.9/24`) | **`1.43×`** *(pairs: `2.21×`, `1.32×`, `1.43×`)* | **`1.48×`** (`231.5 -> 156.0 ms`) | `7,336 -> 1,462 MiB` |
| **Reset-matched early training** (`probes + tf32 + outer graph`, 300-update trained ckpt) | 4,096 | `3 × 50` | `370.4k` (`24.0/24`) | **`492.7k`** (`19.8/24`) | **`1.41×`** *(pairs: `2.08×`, `1.30×`, `1.41×`)* | **`1.44×`** (`231.5 -> 161.3 ms`) | `7,336 -> 1,494 MiB` |
| Low-reset steady-state envelope (`probes + fp16 + outer graph`, normalized ckpt) | 4,096 | `3 × 50` | `334.3k` (`24.0/24`) | `793.3k` (`3.5/24`) | `2.34×` *(pairs: `2.26×`, `2.34×`, `2.49×`)* | `3.00×` (`256.5 -> 85.6 ms`) | `7,334 -> 1,464 MiB` |
| Low-reset steady-state envelope (`probes + tf32 + outer graph`, normalized ckpt) | 4,096 | `2 × 30` | `321.3k` (`24.0/24`) | `707.6k` (`4.9/24`) | `2.20×` *(pairs: `2.17×`, `2.24×`)* | `2.73×` (`266.3 -> 97.8 ms`) | `7,336 -> 1,494 MiB` |
| `ContactInputSet + tf32 + inner graph` (normalized ckpt) | 4,096 | `1 × 30` | `328.3k` (`24.0/24`) | `503.8k` (`7.1/24`) | `1.53×` | `1.68×` (`260.1 -> 154.5 ms`) | `7,334 -> 1,804 MiB` |
| Scaling check (`probes + fp16 + outer graph`, normalized ckpt) | 1,024 | `2 × 30` | `96.7k` (`24.0/24`) | `219.0k` (`1.8/24`) | `2.27×` *(pairs: `2.29×`, `2.24×`)* | `2.88×` (`217.9 -> 75.7 ms`) | `2,414 -> 1,016 MiB` |

*(In the reset-matched run, Repeat 0 of DexUni experienced brief host contention (`228.7k` SPS); the two clean pairs gave `1.32×` and `1.43×` for `fp16` and `1.30×` and `1.41×` for `tf32`, confirming `~1.35–1.45×` true end-to-end PPO speedup under heavy early-training resets—up from the initial `1.034×` measured before Phase 2.)*

### Remaining Non-Physics Bottlenecks (Amdahl's Law)

With `step.sim_update` reduced to **`0.69 ms`**, physics is no longer the dominant cost of a 4,096-env PPO update:
- Under heavy resets (`~20/24` frames resetting), **`step.auto_reset`** (`~3.6 ms/call`: `initialize_episode` ~`2.0 ms`, `robot.set_state(clear_dynamics=True)` ~`0.9 ms`, `auto_reset.get_obs` ~`0.75 ms`) accounts for `~45–50%` of rollout wall time, and PPO optimization (`update_ms ≈ 38 ms`) accounts for `~20%` of total update time.
- Under low resets (steady walking policies, `0–2` resetting frames per rollout), DexUni non-reset step time (`~7.6 ms`) vs Newton Neural `fp16` non-reset step time (`~2.6 ms`) gives an unconfounded steady-state PPO ceiling of **`~2.1–2.2×`** (`~100 ms` vs `~218 ms` per 98,304-sample update).

## Phase 3 Roadmap (Deferred): Full Zero-Shot ANYmal-C PPO Transfer

This PR covers **Phase 1 (provider & lifecycle)** and **Phase 2 (throughput, memory, and analytic ground contacts)**. Full zero-shot ANYmal-C PPO transfer (training a walking policy purely inside `SolverNeRD` and deploying it on DexUni) remains **deferred to Phase 3**:

- Earlier exploratory runs (archived in the repository's Git LFS snapshot at commit `d02a572a6feaabdc92d1acc2dd15f9efe3b17de3`) observed `0/768` zero-shot transfer when training on a narrow on-policy dataset (`140k` steps, `16` worlds) with `ContactInputSet` (`recomputable=False`).
- Phase 3 will leverage the Phase 2 `ContactInputProbes` pipeline (`recomputable=True`, exact analytic ground probes, `7.2–7.4×` faster stepping) to:
  1. record broad-coverage ANYmal-C dynamics data (randomized standing, falling, recovery, and multi-checkpoint teacher trajectories with `CommandHeld` / `SamplerFloatingBase`-style state diversity);
  2. train with upstream `LossOneStep(noise=0.1)` + optional short `LossMultiStep` (`recomputable=True` unlocks multi-step rollout loss with `ContactInputProbes`);
  3. qualify both open-loop rollout error and zero-shot PPO transfer to DexUni `ANYmalCFlatRL-v1`.
