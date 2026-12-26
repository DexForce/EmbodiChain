# Newton Neural Evaluation Results (Phase 1, 2, 3.5 & 3)

This record summarizes verified Phase 1 (provider admission, lifecycle, and outer CUDA Graph parity), Phase 2 (4,096-env ANYmal-C PPO throughput, memory, and analytic ground-contact validation), Phase 3.5 (general `auto_reset` and locomotion hot-path optimizations), and Phase 3 (broad-coverage `ContactInputProbes` dynamics training, closed-loop teacher playback gate, and from-scratch neural PPO zero-shot transfer to official DexUni `ANYmalCFlatRL-v1`) against EmbodiChain `0.4.0` and upstream `newton-neural==0.1.0`.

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
- `tests/sim/test_newton_neural.py` passes `8/8` on CPU and RTX 5090 CUDA (`--run-gpu`):
  - local `ImportError` when `newton-neural` is absent;
  - option validation and class-level `NewtonSolverCapabilities` (`reset=True`, `cuda_graph=True`);
  - all-world physics fingerprint validation (rejects heterogeneous worlds such as modifying only world 1's mass, hashes passive `joint_damping` and `joint_limit_{ke,kd}`, and stays batch-size independent);
  - standalone installed-wheel benchmark trial subprocess spec and process-wide `nvidia-smi` VRAM sampling without a source checkout;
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

### Remaining Non-Physics Bottlenecks (Amdahl's Law) & Phase 3.5 Optimizations

With `step.sim_update` reduced to **`0.69 ms`**, physics was no longer the dominant cost of a 4,096-env PPO update: under heavy early-training resets (`~20/24` frames resetting), **`step.auto_reset`** (`3.60–4.47 ms/call`) accounted for `~45–50%` of rollout time.

**Phase 3.5** eliminated four general bottlenecks benefiting both DexUni and Newton Neural without altering public APIs or autograd contracts:
1. **Fused Newton reset under `@torch.no_grad()`** (`embodichain/lab/sim/objects/backends/scene.py`): enter `torch.inference_mode()` around `batch.apply_state(..., clear_dynamics=True)` on Newton when `not torch.is_grad_enabled()` and no input requires grad, unlocking DexSim's fused `_apply_complete_newton_reset()` during PPO rollouts.
2. **Eliminate synchronous CUDA stream sync in `_resample_commands()`** (`_embodichain.py`): guard `single_axis_fraction > 0.0` (avoiding `env_ids[single_axis_mask]` device-to-host sync on every reset) and `forward_fraction > 0.0`.
3. **Unlock Warp `update_heading_commands` under `@torch.no_grad()`** (`_embodichain.py`): relax the `torch.is_inference_mode_enabled()` guard to `not torch.is_grad_enabled() and not self.command.requires_grad`, cache the Warp import, and reuse `_step_root_pose`.
4. **Reuse `_step_robot_state` and cache constant tensors** (`_embodichain.py`, `_anymal_bench.py`): avoid redundant `fetch_state()` in `_common_state()`, and cache `_gravity_vector()` and version-guarded `_soft_joint_limits()`.

#### Phase 3.5 Verified Speedup (Reset-Matched Early Training, 4,096 Envs × 24 Steps, `3 × 50` Alternating Repeats, RTX 5090)

| Metric | Phase 2 Baseline | Phase 3.5 Optimized | Delta |
| --- | ---: | ---: | ---: |
| Official DexUni Median PPO SPS (`24.0/24` resets) | `370.4k` (`231.5 ms` rollout) | **`413.6k`** (`204.2 ms` rollout) | **`+11.7%`** |
| Neural `probes + fp16 + outer graph` Median PPO SPS (`19.9/24` resets) | `506.4k` (`156.0 ms` rollout) | **`652.3k`** (`116.3 ms` rollout, `845k` rollout SPS) | **`+28.8%`** |
| **Median Paired PPO Speedup (Neural vs DexUni)** | `1.43×` | **`1.59×`** *(pairs: `1.62×`, `1.59×`, `1.56×`)* | **`+0.16×`** *(**`1.76×`** vs Phase 2 DexUni)* |
| `step.auto_reset.initialize_episode` (DexUni / Neural) | `1.94 ms` / `1.98 ms` | **`1.18 ms`** / **`1.27 ms`** | **`-39%` / `-36%`** |
| `step.auto_reset` per call (DexUni / Neural) | `4.47 ms` / `3.60 ms` | **`3.44 ms`** / **`2.81 ms`** | **`-23%` / `-22%`** |
| `step.get_obs` (DexUni / Neural) | `0.90 ms` / `0.76 ms` | **`0.63 ms`** / **`0.58 ms`** | **`-30%` / `-24%`** |
| `step.update_sim_state` (DexUni / Neural) | `0.53 ms` / `0.69 ms` | **`0.32 ms`** / **`0.45 ms`** | **`-40%` / `-35%`** |

## Phase 3: ANYmal-C `ContactInputProbes` Dynamics & Zero-Shot DexUni PPO Transfer

Earlier exploratory runs (archived in the repository's Git LFS snapshot at commit `d02a572a6feaabdc92d1acc2dd15f9efe3b17de3`) observed **`0/768` (`0.0%`)** zero-shot transfer when training on a narrow on-policy dataset (`140k` steps, `16` worlds) with `ContactInputSet` (`recomputable=False`).

Phase 3 replaces that pipeline with a stratified 4-regime `ContactInputProbes` (`bodies="*_FOOT"`) dataset and full end-to-end training/verification (`examples/learning/newton_neural/_anymal_transfer.py`):

### Step 3.0 & 3A: Teacher Baseline & Broad-Coverage Dataset

- **Official DexUni Teacher (`anymal-teacher`)**: `500` PPO updates (`4,096` envs, `49.15M` env steps) trained in **`117.0 s`** on RTX 5090; checkpoints saved at updates `100`, `250`, and `500`.
- **Stratified 4-Regime Dataset (`anymal-collect`)**: `1,024` worlds × `2,048` frames (`2,097,152` total frames, **`2,072,818` valid = `98.84%`**) collected in **`17.12 s`** with worlds interleaved by `world % 4` so `~80/10/10` train/validation/test world splits carry balanced regime coverage (`split_worlds(..., group_size=4)` aligns boundaries to multiples of 4, i.e., `824/100/100` at `1,024` worlds; the archived 10k-update run below used `820/102/102`):
  - Regime 0 (`25%`): randomized standing/tilted/airborne drops + OU smooth, held (`5–30` steps), and near-state joint target commands (periodic re-drops every `128` steps);
  - Regime 1 (`25%`): pure Gaussian PPO actions (`std ∈ {0.35, 0.75, 1.5, 2.5}`);
  - Regime 2 (`25%`): early/mid DexUni teachers (updates `100` & `250`) with exploration noise;
  - Regime 3 (`25%`): converged DexUni teacher (update `500`) with action perturbations (`std ∈ {0.0, 0.15, 0.35, 0.7}`).

### Step 3B: `FlashNeRD` Dynamics Accuracy & Closed-Loop Teacher Playback Gate

Trained `FlashNeRD(ContactInputProbes)` for `10,000` updates (`batch_size=512`, `window_length=16`, `LossOneStep(noise=0.1)`, `OptimizerMuon`, `lr=2e-3`, `CosineAnnealingLR`, compiled) in **`130.7 s`** (`1.35M` train windows, `168k` val windows, `119k` test windows):

| Held-Out Test Open-Loop Horizon | NRMSE | Mean `joint_q` Error (rad) | Mean `joint_qd` Error (rad/s) |
| --- | ---: | ---: | ---: |
| `H = 1` (20 ms) | **`0.0729`** | `0.00096` | `0.0430` |
| `H = 16` (0.32 s) | **`0.2346`** | `0.00750` | `0.0873` |
| `H = 64` (1.28 s) | **`1.3607`** | `0.04544` | `0.2222` |

**Closed-Loop Teacher Playback Gate (`anymal-teacher-gate`, 256 balanced 1,000-step / 20 s episodes, `seed=123`)** — running the frozen DexUni teacher policy (`teacher_update_0500.pt`) inside `SolverNeRD` with outer DexSim CUDA Graph capture:

| Rollout Backend | Survived Full 20 s Horizon | Mean Episode Length | Mean Return | Mean Root Height |
| --- | ---: | ---: | ---: | ---: |
| Official DexUni Reference (`4 × 5 ms`) | `244/256` (`95.3%`) | `973.9` | `17.07` | `0.491 m` |
| **`SolverNeRD(tf32 + outer graph)`** | **`243/256` (`94.9%`)** | **`976.3`** | **`17.87`** | **`0.490 m`** |
| **`SolverNeRD(fp16 + outer graph)`** | **`244/256` (`95.3%`)** | **`973.4`** | **`17.83`** | **`0.490 m`** |

`fp16` with outer DexSim CUDA Graph matches both `tf32` and official DexUni (`244/256 = 95.3%`) across 20-second closed-loop rollouts.

### Step 3C: From-Scratch Neural PPO → Zero-Shot Official DexUni Transfer

Trained three fresh ANYmal-C PPO policies completely from scratch (`500` updates, `4,096` envs, `49.15M` steps, zero real physics steps during RL) inside `ANYmalCFlatNeuralBench-v1` (`SolverNeRD` + `ContactInputProbes` + outer CUDA Graph) and evaluated **zero-shot** in official DexUni `ANYmalCFlatRL-v1` (256 balanced 1,000-step / 20 s episodes):

| Policy (`500` updates, `4,096` envs) | Training Wall Time (Speedup vs DexUni) | In-Model Survival (`20 s`) & Return | **DexUni Zero-Shot Survival** (`per-run seed` / `fixed seed=123`) | **DexUni Mean Return** (`seed=123`) | **Episode-Mean Lin Vel Error** (`cmd = 0.760 m/s`) | **Episode-Mean Yaw Error** | `track_lin` / `track_yaw` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Official DexUni Teacher (`seed=42`) | `117.0 s` (`1.00×`) | — | `246/256` (`96.1%`) / `239/256` (`93.4%`) | `16.99` | `0.425 m/s` (`vel=0.446`) | `0.176 rad/s` | `0.574` / `0.881` |
| **Neural PPO `fp16` (`seed=42`)** | **`84.7 s` (`1.38×`)** | `254/256` (`99.2%`), `26.97` | **`241/256` (`94.1%`) / `252/256` (`98.4%`)** | **`24.64`** | **`0.103 m/s`** (`vel=0.737`) | **`0.062 rad/s`** | **`0.950` / `0.975`** |
| **Neural PPO `fp16` (`seed=43`)** | **`83.6 s` (`1.40×`)** | `255/256` (`99.6%`), `27.52` | **`254/256` (`99.2%`) / `253/256` (`98.8%`)** | **`25.74`** | **`0.092 m/s`** (`vel=0.756`) | **`0.059 rad/s`** | **`0.957` / `0.978`** |
| **Neural PPO `tf32` (`seed=42`)** | **`86.7 s` (`1.35×`)** | `252/256` (`98.4%`), `26.76` | **`247/256` (`96.5%`) / `248/256` (`96.9%`)** | **`24.52`** | **`0.116 m/s`** (`vel=0.752`) | **`0.067 rad/s`** | **`0.938` / `0.973`** |

*(Episode-mean velocity tracking errors are averaged across all active steps before terminal reset, avoiding the step-1,000 command-resampling artifact on `resampling_time_range=[20.0, 20.0]`. Both `anymal-teacher` and `anymal-transfer` exclude checkpoint serialization from `train_wall_s` and record `checkpoint_save_s` separately; in the archived teacher run above, saving the three small MLP checkpoints accounted for `< 0.1 s` total, negligible relative to the `30–33 s` wall-time margin.)*

Key conclusions:
- **Zero-shot sim-to-sim transfer**: All three from-scratch `SolverNeRD` policies (`fp16` × 2 seeds and `tf32`) achieve **`94.1%–99.2%`** full 20-second survival and **`0.092–0.116 m/s`** episode-mean linear velocity tracking error (`track_lin_vel_xy_exp = 0.938–0.957`, `track_ang_vel_z_exp = 0.973–0.978`) when deployed zero-shot into official DexUni `ANYmalCFlatRL-v1` — up from `0/768` (`0.0%`) in the pre-Phase 3 exploratory snapshot.
- **End-to-end RL wall-clock speedup**: Full 500-update (`49.15M`-step) PPO training finishes in **`83.6–86.7 s`** (`1.35×–1.40×` faster wall clock than DexUni's `117.0 s` on the same optimized codebase, or **`~1.55×`** vs pre-Phase 3.5 DexUni) using **`5.0×` less GPU VRAM** (`1,462 MiB` vs `7,336 MiB`).
- **One-time dynamics amortization**: Dataset collection (`17.1 s`) + `FlashNeRD` dynamics training (`130.7 s`) costs `~148 s` once, after which each reusable neural PPO run saves `~30–33 s` and `~5.9 GiB` VRAM per 500-update training run (breaking even after ~4–5 policy training/tuning runs).
