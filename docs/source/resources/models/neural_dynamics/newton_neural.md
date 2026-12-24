# Newton Neural: Upstream Learned Newton Solver

Newton Neural integrates the optional upstream [`newton-physics/newton-neural`](https://github.com/newton-physics/newton-neural) package (`SolverNeRD` / `FlashNeRD`) into EmbodiChain's Newton simulation backend as a native solver provider (`solver_type: newton_neural`).

Unlike EmbodiChain's standalone {doc}`NeRD <nerd>` model package, Newton Neural delegates checkpoint architecture, contact encoders (`ContactInputProbes` and `ContactInputSet`), and `SolverNeRD` stepping directly to the upstream `newton-neural` package, while `NewtonNeuralProvider` owns DexSim scene admission, capability declaration, CUDA Graph warmup state preservation, and deterministic teardown.

## Installation and Scope

`newton-neural` is an **optional** dependency that requires **Python 3.12+** and **`torch >= 2.11`**. Core `embodichain` and `embodichain-extensions` install and discover solver providers without importing `newton_neural`.

```bash
python -m pip install -e ".[learning]" -e ./extensions
python -m pip install --no-deps newton-neural
```

*(Include the `learning` extra when running the PPO `anymal-bench` workflow, which imports `wandb` and `tensorboard` via `Trainer`.)*

Current support scope:
- Upstream `PredictionStateIncrement` + `SystemArticulation` checkpoints (`FlashNeRD`).
- Rigid scenes in inference mode (`requires_grad=False`, `particle_count=0`) where all dynamic bodies belong to the bound articulation.
- Both contact-free / `ContactInputProbes` checkpoints (`collision_cfg=None`, no external collision pipeline) and `ContactInputSet` checkpoints (requiring an active external Newton collision pipeline with `reduce_contacts=False`).
- Inference precision selection (`fp32`, `tf32`, `fp16`, `bf16`), optional `torch.compile`, partial-world reset, and DexSim outer CUDA Graph capture (`use_cuda_graph=True`) via in-place recurrent history preservation (`export_history` / `import_history`).
- Does not yet provide contact-force reports, external wrenches, particles/deformables, differentiable gradients, or hybrid multi-object rigid coupling (`SolverNeRDMuJoCo`).

## Solver Configuration

Configure `NewtonPhysicsCfg.solver_cfg` with `solver_type: newton_neural`:

```yaml
physics: newton
physics_config:
  physics_dt: 0.02
  num_substeps: 1
  use_cuda_graph: true
  collision_cfg: null
  solver_cfg:
    solver_type: newton_neural
    options:
      checkpoint: /path/to/anymal_c_probes.pt
      articulation: "*"
      precision: fp16
      compile: true
      use_cuda_graph: false
```

| Option | Default | Meaning |
| --- | --- | --- |
| `checkpoint` | *(required)* | Path to an upstream `newton-neural` `.pt` checkpoint. |
| `articulation` | `"*"` | Articulation label pattern matching one robot per arena. |
| `precision` | `"fp32"` | Inference precision: `fp32`, `tf32`, `fp16`, or `bf16`. |
| `compile` | `false` | Enable `torch.compile` inside `SolverNeRD`. |
| `use_cuda_graph` | `false` | Enable `SolverNeRD`'s internal CUDA Graph cache when DexSim's outer `physics_config.use_cuda_graph` is `false`. |

When `physics_config.use_cuda_graph: true` is used (recommended for `ContactInputProbes` on CUDA), leave `options.use_cuda_graph: false` so DexSim captures a single outer graph over the entire physics step.

## Admission Rules

During `register_custom_attributes()` and `create()`, `NewtonNeuralProvider` enforces:
1. **Control-channel match**: `capabilities.supported_control_fields` is updated from `checkpoint.system.spec.control` (`joint_f`, `joint_target_q`, etc.).
2. **Exact substep duration**: `checkpoint.frame_dt` must match the Newton solver substep `dt` (`physics_dt / num_substeps`).
3. **Physics fingerprint**: when `embodichain_physics_sha256` is recorded in checkpoint metadata, the finalized model's nominal dynamics parameters must match.
4. **Dynamic-body ownership**: all `BodyFlags.DYNAMIC` bodies must belong to the bound articulation.
5. **Contact-buffer contract**: `ContactInputSet` (`reads_contacts=True`) requires `contacts.rigid_contact_max > 0` and `contacts.rigid_contact_body_pair_reduced == False`.

## Examples, Verified Throughput & Zero-Shot PPO Transfer

The [Newton Neural example](https://github.com/DexForce/EmbodiChain/tree/main/examples/learning/newton_neural) provides Cartpole/Ant reference workflows, an isolated ANYmal-C flat-ground PPO benchmark (`ANYmalCFlatNeuralBench-v1` with an exact Warp analytic plane contact kernel), and an end-to-end ANYmal-C `ContactInputProbes` dynamics training and zero-shot DexUni PPO transfer pipeline:

```bash
# Cartpole record -> train -> audit (fp16 + compile + outer DexSim CUDA Graph)
embodichain run-example learning/newton_neural record --robot cartpole --worlds 64 --frames 256 --output outputs/newton_neural/cartpole
embodichain run-example learning/newton_neural train --updates 2000 --batch-size 256 --output outputs/newton_neural/cartpole
embodichain run-example learning/newton_neural audit --worlds 16 --precision fp16 --compile --outer-cuda-graph --output outputs/newton_neural/cartpole

# ANYmal-C 4,096-env alternating PPO benchmark vs DexUni
embodichain run-example learning/newton_neural anymal-bench \
  --envs 4096 --steps 24 --warmup 3 --updates 50 --repeats 3 \
  --contact-mode probes --precision fp16 --train-updates 300 \
  --output outputs/newton_neural/anymal_bench

# ANYmal-C ContactInputProbes dynamics training, teacher gate, and zero-shot DexUni PPO transfer
embodichain run-example learning/newton_neural anymal-teacher --iterations 500 --envs 4096 --output outputs/newton_neural/phase3/teacher
embodichain run-example learning/newton_neural anymal-collect --teacher-dir outputs/newton_neural/phase3/teacher --worlds 1024 --frames 2048 --output outputs/newton_neural/phase3/dynamics
embodichain run-example learning/newton_neural anymal-train-dynamics --updates 10000 --batch-size 512 --output outputs/newton_neural/phase3/dynamics
embodichain run-example learning/newton_neural anymal-teacher-gate --dynamics-checkpoint outputs/newton_neural/phase3/dynamics/model.pt --teacher-checkpoint outputs/newton_neural/phase3/teacher/teacher_update_0500.pt --output outputs/newton_neural/phase3/teacher_gate
embodichain run-example learning/newton_neural anymal-transfer --dynamics-checkpoint outputs/newton_neural/phase3/dynamics/model.pt --precision fp16 --iterations 500 --envs 4096 --output outputs/newton_neural/phase3/transfer_fp16
```

Measured on an **NVIDIA GeForce RTX 5090** (4,096 envs × 24 steps, EmbodiChain `0.4.0`, `newton-neural==0.1.0`, after Phase 3.5 `auto_reset` / locomotion hot-path optimizations):

| Configuration | `step.sim_update` | Peak VRAM | Reset-Matched PPO SPS | Paired Speedup vs DexUni |
| --- | ---: | ---: | ---: | ---: |
| Official DexUni (`4 × 5 ms`) | `4.81 ms` | `7,336 MiB` | `413.6k` (`24.0/24` resets) | `1.00×` |
| `ContactInputProbes + fp16 + outer graph` | `0.685 ms` (`7.0×` faster) | `1,462 MiB` (`5.0×` less) | `652.3k` (`19.9/24` resets) | **`1.59×`** |

### Verified Zero-Shot ANYmal-C Transfer to Official DexUni (`ANYmalCFlatRL-v1`)

Using a broad-coverage stratified 4-regime `ContactInputProbes` dataset (`1,024 worlds × 2,048 frames = 2.07M` valid frames collected in `17.1 s`, trained `10,000` updates in `130.7 s`), frozen teacher playback matches DexUni (`244/256 = 95.3%` 20 s survival in `fp16` vs `244/256` in DexUni), and fresh 500-update (`49.15M`-step) PPO policies trained purely inside `SolverNeRD` transfer zero-shot to official DexUni `ANYmalCFlatRL-v1`:

| Policy (`500` updates, `4,096` envs) | Train Time | DexUni 20 s Survival (fixed `seed=123`) | DexUni Mean Return | Episode-Mean Lin Vel Error (`cmd=0.76 m/s`) | Episode-Mean Yaw Error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Official DexUni Teacher (`seed=42`) | `117.0 s` | `239/256` (`93.4%`) | `16.99` | `0.425 m/s` | `0.176 rad/s` |
| `SolverNeRD(fp16)` (`seed=42`) | **`84.7 s` (`1.38×`)** | **`252/256` (`98.4%`)** | **`24.64`** | **`0.103 m/s`** | **`0.062 rad/s`** |
| `SolverNeRD(fp16)` (`seed=43`) | **`83.6 s` (`1.40×`)** | **`253/256` (`98.8%`)** | **`25.74`** | **`0.092 m/s`** | **`0.059 rad/s`** |
| `SolverNeRD(tf32)` (`seed=42`) | **`86.7 s` (`1.35×`)** | **`248/256` (`96.9%`)** | **`24.52`** | **`0.116 m/s`** | **`0.067 rad/s`** |

See [RESULTS.md](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/newton_neural/RESULTS.md) for the complete profiler breakdown, dataset/training configuration, and per-run seed metrics, and the {doc}`official model API </api_reference/model_catalogs>`.
