# Newton Neural Solver Integration (`newton_neural`)

This example integrates the optional upstream [`newton-physics/newton-neural`](https://github.com/newton-physics/newton-neural) package into EmbodiChain's Newton backend through the `dexsim.newton_solvers` entry point `newton_neural` (`NewtonNeuralProvider`).

Core `embodichain` and `embodichain-extensions` do **not** require `newton-neural` at install or solver-discovery time.

## Prerequisites

Upstream `newton-neural` (`0.1.0+`) requires **Python 3.12+** and **`torch >= 2.11`**.

```bash
python -m pip install -e ".[learning]" -e ./extensions
python -m pip install --no-deps newton-neural
```

*(The `learning` extra installs `wandb` and `tensorboard` required by PPO `Trainer` in `anymal-bench`; `record`/`train`/`audit` only need `-e . -e ./extensions`. Install `newton-neural` with `--no-deps` when you already run EmbodiChain's pinned `dexsim-engine` / `newton` / `warp-lang` / `torch` stack, or `pip install newton-neural` in a clean Python 3.12 CUDA environment.)*

## Native Solver Configuration

Select `solver_type: newton_neural` in `NewtonPhysicsCfg.solver_cfg`.

### Recommended Flat-Ground Configuration (`ContactInputProbes` + `fp16` + Outer CUDA Graph)

`ContactInputProbes` computes analytic foot-to-ground probe features directly inside `SolverNeRD` without an external Newton collision pipeline (`collision_cfg: null`) and runs cleanly inside DexSim's outer CUDA Graph (`use_cuda_graph: true`):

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
      precision: fp16      # fp32 | tf32 | fp16 | bf16
      compile: true
      use_cuda_graph: false # let DexSim own the outer CUDA Graph
```

### General Contact-Set Configuration (`ContactInputSet`)

Checkpoints built with `ContactInputSet` read Newton's rigid contact buffers and require an active external collision pipeline without body-pair contact reduction (`reduce_contacts: false`):

```yaml
physics: newton
physics_config:
  physics_dt: 0.02
  num_substeps: 1
  use_cuda_graph: false
  collision_cfg:
    broad_phase: explicit
    reduce_contacts: false
  solver_cfg:
    solver_type: newton_neural
    options:
      checkpoint: /path/to/model.pt
      precision: tf32
      compile: true
      use_cuda_graph: true
```

`NewtonNeuralProvider` validates at scene creation that:
- `checkpoint` is a `PredictionStateIncrement` + `SystemArticulation` model;
- the scene is rigid and in inference mode (`requires_grad=False`, `particle_count=0`);
- `frame_dt` matches the Newton solver substep `dt`;
- all dynamic bodies in the scene belong to the bound articulation;
- any `embodichain_physics_sha256` stored in checkpoint metadata matches the finalized scene;
- `ContactInputSet` checkpoints receive an active unreduced collision pipeline (`rigid_contact_max > 0` and `rigid_contact_body_pair_reduced == False`).

## Workflows

### 1. Reference Domains (Cartpole / Ant)

Record trajectories from Newton Featherstone, train an upstream `FlashNeRD` checkpoint (`LossOneStep(noise=0.1)` + `CosineAnnealingLR`), and audit open-loop and live native stepping (including `fp16`, `torch.compile`, and DexSim outer CUDA Graph capture):

```bash
embodichain run-example learning/newton_neural record \
  --robot cartpole --worlds 64 --frames 256 --output outputs/newton_neural/cartpole

embodichain run-example learning/newton_neural train \
  --updates 2000 --batch-size 256 --output outputs/newton_neural/cartpole

embodichain run-example learning/newton_neural audit \
  --worlds 16 --precision fp16 --compile --outer-cuda-graph \
  --output outputs/newton_neural/cartpole
```

Pass `--robot ant` for free-base Ant with `ContactInputSet` and `--legacy-checkpoint /path/to/nerd/export` to compare against EmbodiChain's legacy `nerd` provider when physics signatures match.

### 2. ANYmal-C Flat-Ground PPO Throughput Benchmark

Compare official DexUni (`ANYmalCFlatRL-v1`, 4 × 5 ms substeps) against the isolated example-local neural benchmark environment (`ANYmalCFlatNeuralBench-v1`, 1 × 20 ms `SolverNeRD` step + exact Warp analytic plane contact kernel) using alternating multi-repeat PPO updates *(uses `scripts/benchmark/rl/locomotion_ppo.py` in a source checkout and falls back to the built-in standalone trial runner when run from an installed wheel)*:

```bash
# Reset-matched early-training regime (lightweight 300-update ContactInputProbes checkpoint):
embodichain run-example learning/newton_neural anymal-bench \
  --envs 4096 --steps 24 --warmup 3 --updates 50 --repeats 3 \
  --contact-mode probes --precision fp16 --train-updates 300 \
  --output outputs/newton_neural/anymal_bench_matched

# Low-reset steady-state throughput envelope (normalized architecture checkpoint):
embodichain run-example learning/newton_neural anymal-bench \
  --envs 4096 --steps 24 --warmup 3 --updates 50 --repeats 3 \
  --contact-mode probes --precision fp16 \
  --output outputs/newton_neural/anymal_bench_steady

# ContactInputSet + tf32 + inner CUDA Graph comparison:
embodichain run-example learning/newton_neural anymal-bench \
  --envs 4096 --steps 24 --warmup 3 --updates 50 --repeats 1 \
  --contact-mode set --precision tf32 --inner-cuda-graph \
  --output outputs/newton_neural/anymal_bench_set
```

### 3. ANYmal-C Dynamics Training, Teacher Playback Gate & Zero-Shot PPO Transfer

Train a broad-coverage `ContactInputProbes` dynamics model for ANYmal-C, verify closed-loop teacher playback parity across `tf32`/`fp16`, and train fresh PPO policies purely inside `SolverNeRD` before zero-shot evaluation in official DexUni `ANYmalCFlatRL-v1`:

```bash
# 3.0 Train official DexUni ANYmal-C PPO teacher checkpoints (100/250/500 updates)
embodichain run-example learning/newton_neural anymal-teacher \
  --iterations 500 --envs 4096 --eval-episodes 256 --seed 42 \
  --output outputs/newton_neural/phase3/teacher

# 3A Collect stratified 4-regime ContactInputProbes dataset (1,024 worlds × 2,048 frames)
embodichain run-example learning/newton_neural anymal-collect \
  --teacher-dir outputs/newton_neural/phase3/teacher \
  --worlds 1024 --frames 2048 --shard-frames 256 --seed 42 \
  --output outputs/newton_neural/phase3/dynamics

# 3B Fit FlashNeRD dynamics model (LossOneStep(noise=0.1) + OptimizerMuon + CosineAnnealingLR)
embodichain run-example learning/newton_neural anymal-train-dynamics \
  --updates 10000 --batch-size 512 --noise 0.1 --learning-rate 2e-3 --seed 100 \
  --output outputs/newton_neural/phase3/dynamics

# 3B Gate: closed-loop converged teacher playback in SolverNeRD (tf32 & fp16 + outer graph) vs DexUni
embodichain run-example learning/newton_neural anymal-teacher-gate \
  --dynamics-checkpoint outputs/newton_neural/phase3/dynamics/model.pt \
  --teacher-checkpoint outputs/newton_neural/phase3/teacher/teacher_update_0500.pt \
  --precisions tf32 fp16 --eval-episodes 256 --seed 123 \
  --output outputs/newton_neural/phase3/teacher_gate

# 3C Train fresh PPO from scratch inside SolverNeRD and evaluate zero-shot transfer on official DexUni
embodichain run-example learning/newton_neural anymal-transfer \
  --dynamics-checkpoint outputs/newton_neural/phase3/dynamics/model.pt \
  --precision fp16 --iterations 500 --envs 4096 --eval-episodes 256 --seed 42 \
  --output outputs/newton_neural/phase3/transfer_fp16_s42
```

See [RESULTS.md](RESULTS.md) for verified RTX 5090 throughput measurements, Phase 3.5 `auto_reset` optimizations, analytic contact parity, closed-loop teacher gate metrics, and zero-shot DexUni PPO transfer results.
