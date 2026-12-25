# Differentiable Locomotion Benchmark Suite (`Spec v1.0` + `v1.1`)

Self-contained benchmark suite comparing differentiable physics RL (`CG-SHAC`,
`CG-NablaPO*`, `APG`, `SHAC`) and world-model RL (`SuperMimic`) against
gradient-free `PPO` on the DexSim + EmbodiChain Newton/MJWarp backend, with
official `Isaac Lab v3.0.0-GA` (`newton_mjwarp` + RSL-RL PPO) as the external
reference anchor.

All 12 tasks (Batch 1: 7 `ImplicitPD` tasks; Batch 2: 5 explicit actuator tasks)
share a unified concurrency budget ($B = 4{,}096$ parallel environments,
$T_{\max} = 41{,}287{,}680$ control steps, 22 aligned evaluation checkpoints, zero
early stopping) and identical 256-scenario physical evaluation criteria.

- Methodology and formula specification: [SPEC.md](SPEC.md)
- Full benchmark report (`Spec v1.0` + `v1.1`): [REPORT.md](REPORT.md)

## Module Map

| File | Responsibility |
|---|---|
| `robots.py` | 12-task Batch 1 + Batch 2 (and Tier-2) robot registry: asset paths, PD gains, actuator configs, termination bodies, v1.0/v1.1 reward parameters |
| `actuators.py` | Differentiable, CUDA-Graph-safe actuator models (`IdealPD`, `DCMotor`, `DelayedPD`, `RemotizedPD`, `ActuatorNet-MLP`, `ActuatorNet-LSTM`, `CompositeDiffActuator`) |
| `env.py` | Unified differentiable locomotion environment (`IsaacVelocityDiffEnv`): physics stepping, contacts, height scan, `isaac_raw` / `diff_smooth` (v1.0) / `diff_smooth_v2` (v1.1) |
| `rewards_v2.py` | Stateless Spec v1.1 Charbonnier velocity potential and cosine RMS action-step annealing (`annealed_target_step_rms`) |
| `terrain.py` | Deterministic 5-level curriculum rough heightfield (`mjGEOM_HFIELD`) generator and 187-point height scan |
| `fk.py` | Differentiable forward kinematics helper for foot/body height and velocity terms |
| `nablapo.py` | `CG-NablaPO*` policy optimizer (median-relative gradient clipping $\kappa = 3$, RMS action step target with optional cosine annealing, $K = 6$ critic updates) |
| `supermimic_loco.py` | Self-contained SE(2) world-model `SuperMimic` locomotion baseline |
| `train_bench.py` | Main training CLI (`cg_shac`, `cg_nablapo`, `ppo`, `apg`, `shac`, `supermimic`) |
| `run_isaaclab_v3.py` | External baseline runner for official Isaac Lab v3.0.0-GA (`newton_mjwarp` + RSL-RL PPO) with 2-phase isolated clean evaluation |
| `metrics.py` | Shared 256-scenario physical evaluation (`evaluate_velocity_policy`), primary/strict success, slip, mechanical cost of transport, normalized AUC |
| `audit_and_grad.py` | Central-difference FD-VJP gradient cosine & norm-ratio audit across airborne, sustained-contact, and transition regimes |
| `bench_throughput_vram.py` | Batch $\times$ horizon pure-physics forward/backward throughput and peak VRAM scaling sweep |
| `bench_robustness.py` | Zero-shot $\pm 20\%$ body mass and ground friction perturbation evaluator |
| `bench_isaac_fidelity.py` | Cross-engine zero-shot transfer and 0.5 s open-loop drift evaluator in official Isaac Lab v3.0.0-GA |
| `smoke_v5_preflight.py` | Preflight gate: `deterministic=False` alignment A/B, throughput/VRAM check, LSTM hidden-state detach unit verification |
| `record_v5_videos.py`, `dexsim_markers.py` | Studio FastRT rollout video recording and velocity command/actual arrow overlay |

Unit tests for the pure-PyTorch v1.1 reward terms and cosine annealing live at
`tests/benchmark/test_diff_locomotion_rewards_v2.py`.

## Environment Variables

| Variable | Purpose |
|---|---|
| `DIFF_LOCO_ASSET_DIR` | Directory containing cached Isaac Lab USD assets and ActuatorNet checkpoints (`unitree_go1.pt`, `anydrive_3_lstm_jit.pt`) |
| `EMBODICHAIN_DATA_DIR` | EmbodiChain asset cache root (defaults to `~/.cache/embodichain_data`) |
| `DIFF_LOCO_TERRAIN_DIR` | Cache directory for generated heightfield `.png` / `.obj` terrain meshes (defaults to `outputs/diff_locomotion/terrains`) |
| `DIFF_LOCO_STUDIO_DIR` | Optional studio lighting assets directory for `record_v5_videos.py` |

## Quick Commands

### 1. Pure-PyTorch CPU Unit Tests (No GPU Required)

```bash
pytest tests/benchmark/test_diff_locomotion_rewards_v2.py -v
```

### 2. Preflight, Gradient Audit, and Throughput Scaling

```bash
python -m scripts.benchmark.rl.diff_locomotion.smoke_v5_preflight
python -m scripts.benchmark.rl.diff_locomotion.audit_and_grad \
  --tasks go2_flat_implicit h1_flat g1_37dof_flat cassie_flat \
          go2_rough_implicit h1_rough g1_37dof_rough \
          go2_flat go2_rough go1_flat_actnet anymal_d_flat spot_flat \
  --out outputs/diff_locomotion/audit/audit_and_grad.json
python -m scripts.benchmark.rl.diff_locomotion.bench_throughput_vram \
  --out outputs/diff_locomotion/throughput_vram/scaling.json
```

### 3. Training Runs (Spec v1.0 vs Spec v1.1)

Spec v1.0 (`diff_smooth`):

```bash
python -m scripts.benchmark.rl.diff_locomotion.train_bench \
  --task go2_flat_implicit --method cg_nablapo --seed 11 \
  --num-envs 4096 --horizon 16 --total-steps 41287680 \
  --eval-interval 1966080 --no-early-stop \
  --reward-mode diff_smooth \
  --out-dir outputs/diff_locomotion/v1.0
```

Spec v1.1 (`diff_smooth_v2` + cosine RMS step annealing for `cg_nablapo`):

```bash
python -m scripts.benchmark.rl.diff_locomotion.train_bench \
  --task go2_flat_implicit --method cg_nablapo --seed 11 \
  --num-envs 4096 --horizon 16 --total-steps 41287680 \
  --eval-interval 1966080 --no-early-stop \
  --reward-mode diff_smooth_v2 --nablapo-rms-final 0.015 \
  --out-dir outputs/diff_locomotion/v1.1
```

### 4. Zero-Shot Robustness & Cross-Engine Fidelity

```bash
python -m scripts.benchmark.rl.diff_locomotion.bench_robustness \
  --checkpoint outputs/diff_locomotion/v1.1/go2_flat_implicit/cg_nablapo_seed11/latest.pt \
  --task go2_flat_implicit --method cg_nablapo \
  --out outputs/diff_locomotion/v1.1/robustness/go2_flat_implicit_cg_nablapo_s11.json

# Run inside an Isaac Lab v3.0.0-GA environment (direct script invocation avoids importing DexSim):
python scripts/benchmark/rl/diff_locomotion/bench_isaac_fidelity.py \
  --checkpoint outputs/diff_locomotion/v1.1/go2_flat_implicit/cg_nablapo_seed11/latest.pt \
  --out outputs/diff_locomotion/v1.1/fidelity/go2_flat_implicit_cg_nablapo_s11.json
```
