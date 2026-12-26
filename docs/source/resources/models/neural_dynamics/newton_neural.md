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

## Examples and Verified Throughput

The [Newton Neural example](https://github.com/DexForce/EmbodiChain/tree/main/examples/learning/newton_neural) provides Cartpole/Ant reference workflows and an isolated ANYmal-C flat-ground PPO benchmark (`ANYmalCFlatNeuralBench-v1` with an exact Warp analytic plane contact kernel):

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
```

Measured on an **NVIDIA GeForce RTX 5090** (4,096 envs × 24 steps, EmbodiChain `0.4.0`, `newton-neural==0.1.0`):

| Configuration | `step.sim_update` | Peak VRAM | Reset-Matched PPO SPS | Paired Speedup vs DexUni |
| --- | ---: | ---: | ---: | ---: |
| Official DexUni (`4 × 5 ms`) | `4.99–5.28 ms` | `7,336 MiB` | `370.4k` (`24.0/24` resets) | `1.00×` |
| `ContactInputProbes + tf32 + outer graph` | `1.10–1.11 ms` (`4.6×` faster) | `1,494 MiB` (`4.9×` less) | `492.7k` (`19.8/24` resets) | `1.41×` |
| `ContactInputProbes + fp16 + outer graph` | `0.685–0.696 ms` (`7.2–7.4×` faster) | `1,462 MiB` (`5.0×` less) | `506.4k` (`19.9/24` resets) | `1.43×` |

Under low termination rates (steady walking policies), non-reset per-step cost (`~2.6 ms` vs DexUni `~7.6 ms`) yields a steady-state PPO throughput ceiling of `~2.1–2.2×` (`793k` SPS measured on a low-reset normalized checkpoint). Full zero-shot ANYmal-C PPO transfer to DexUni requires broad-coverage dynamics training data and remains a separate follow-up milestone; see [RESULTS.md](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/newton_neural/RESULTS.md) and the {doc}`official model API </api_reference/model_catalogs>`.
