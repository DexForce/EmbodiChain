# Differentiable Locomotion Benchmark (`DexSim × EmbodiChain`)

Unified benchmark suite comparing model-free RL (`PPO`), analytical differentiable
physics RL (`CG-SHAC`, `CG-NablaPO*`, `APG`, `SHAC`), and world-model RL (`SuperMimic`)
on DexSim Newton/MJWarp against official `Isaac Lab v3.0.0-GA` (`newton_mjwarp` + RSL-RL PPO)
across 12 locomotion tasks (7 `ImplicitPD` + 5 explicit actuator models) at unified
$B = 4{,}096$ parallel environments and $41{,}287{,}680$ control steps.

- **Specification & Protocol**: [SPEC.md](SPEC.md)
- **Full Benchmark Report (`Spec v1.0` + `v1.1`)**: [REPORT.md](REPORT.md)

## Package Layout

```text
scripts/benchmark/rl/diff_locomotion/
├── README.md                              # Entry points and reproduction guide
├── SPEC.md                                # Experimental protocol, rewards, alignment disclosures
├── REPORT.md                              # Full benchmark results and analysis (Spec v1.0 + v1.1)
├── config.py                              # Pure-CPU YAML config loader & CLI default resolver
├── configs/
│   ├── algorithms/                        # Exact per-stack hyperparameters
│   │   ├── cg_shac.yaml                   # Upstream EmbodiChain CUDA-Graph SHAC (H=16)
│   │   ├── cg_nablapo.yaml                # Local NablaPO-inspired CUDA-Graph strategy
│   │   ├── ppo.yaml                       # Upstream EmbodiChain PPO (H=24, 5ep x 4MB)
│   │   ├── apg.yaml                       # Critic-free truncated CUDA-Graph APG (H=16)
│   │   ├── supermimic.yaml                # SE(2) residual world model + imagined H=16 APG
│   │   └── isaac_lab.yaml                 # Official Isaac Lab v3.0.0-GA anchor protocol
│   ├── suites/                            # Exact experiment matrices & suite-level overrides
│   │   ├── spec_v1_0.yaml                 # Spec v1.0 (diff_smooth): 12 tasks x 3 seeds
│   │   ├── spec_v1_1.yaml                 # Spec v1.1 (diff_smooth_v2 + annealing): 12 tasks x 3 seeds
│   │   ├── b_scaling.yaml                 # Parallelism ablation: B in {256, 512, 1024, 2048, 4096}
│   │   └── ablations.yaml                 # Mechanistic ablations (reward, actuator, LSTM, CG, H=32, foot)
│   └── tasks/                             # 1:1 declarative task snapshots verified against envs/robots.py
│       ├── batch1_implicit_pd.yaml        # 7 ImplicitPD tasks (Go2, Cassie, H1, G1-37DoF)
│       └── batch2_explicit_actuators.yaml # 5 Explicit-actuator tasks + 2 actuator ablations
├── envs/
│   ├── robots.py                          # Authoritative task registry (PD gains, commands, rewards, DR)
│   ├── rewards.py                         # Pure-PyTorch diff_smooth_v2 potential & cosine RMS annealing
│   ├── actuators.py                       # Differentiable actuators (IdealPD, DCMotor, Delayed/RemotizedPD, MLP/LSTM)
│   ├── terrain.py                         # Procedural 5-level rough heightfield & bilinear height query
│   ├── fk.py                              # Batched differentiable MuJoCo forward kinematics
│   └── env.py                             # IsaacVelocityDiffEnv on DexSim Newton/MJWarp adjoint backend
├── runners/
│   ├── train.py                           # Unified DexSim+EmbodiChain training CLI (supports YAML configs)
│   ├── nablapo.py                         # CUDAGraphNablaPOStrategy built on EmbodiChain's CG runner
│   ├── supermimic.py                      # Self-contained SE(2) world-model SuperMimic trainer
│   └── isaaclab.py                        # Standalone 2-phase official Isaac Lab v3.0.0-GA runner
└── evaluation/
    ├── eval_policy.py                     # One-command 256-scene physical evaluator for portable .pt checkpoints
    ├── metrics.py                         # Unified 256-scene physical evaluator & AUC/summary aggregation
    ├── plot_report.py                     # Pure-CPU figure generator reading results/benchmark_summary.json
    ├── gradient_audit.py                  # Central-difference FD-VJP gradient cosine & norm-ratio audit
    ├── throughput_vram.py                 # Batch x horizon pure-physics throughput & peak VRAM sweep
    ├── robustness.py                      # Zero-shot +/-20% mass & friction perturbation evaluator
    ├── isaac_fidelity.py                  # Cross-engine Isaac Lab v3.0.0 transfer & 0.5 s open-loop drift
    ├── preflight.py                       # Pre-flight gate: deterministic A/B, throughput, LSTM detach test
    ├── record_videos.py                   # Studio FastRT rollout video recorder (rollout + render phases)
    └── markers.py                         # Velocity command and actual-velocity arrow overlay markers
├── results/
│   └── benchmark_summary.json             # Compact aggregated metrics & 22-point curves backing REPORT.md
└── figures/                               # 6 static PNG charts rendered by evaluation/plot_report.py
```

Pure-CPU unit and config-parity tests live in `tests/benchmark/test_diff_locomotion.py`.

## Environment Variables

Asset paths resolve dynamically without machine-specific paths:

| Variable | Purpose |
|---|---|
| `DIFF_LOCO_ASSET_DIR` | Root containing robot USDs (`IsaacLab/...`, `Robots/...`) and `ActuatorNets` (falls back to `EMBODICHAIN_DATA_DIR` and `~/.cache/embodichain_data`) |
| `DIFF_LOCO_TERRAIN_DIR` | Cache directory for generated heightfield `.png` / `.obj` terrain meshes (defaults to `outputs/diff_locomotion/terrains`) |
| `DIFF_LOCO_STUDIO_DIR` | Optional studio lighting assets directory for `evaluation/record_videos.py` |

## Quickstart

### 1. Pure-CPU Unit Tests & Offline Report Figure Regeneration (No GPU / DexSim Required)

```bash
pytest tests/benchmark/test_diff_locomotion.py -v
python scripts/benchmark/rl/diff_locomotion/evaluation/plot_report.py
```

### 2. Pre-Flight Gate, Gradient Audit & Throughput Sweep (DexSim GPU Environment)

```bash
python -m scripts.benchmark.rl.diff_locomotion.evaluation.preflight \
  --out outputs/diff_locomotion/smoke/preflight.json

python -m scripts.benchmark.rl.diff_locomotion.evaluation.gradient_audit \
  --tasks go2_flat_implicit go2_rough_implicit h1_flat h1_rough g1_37dof_flat g1_37dof_rough cassie_flat \
  --precisions fp32_refined --horizon 16 --num-samples 8 \
  --out outputs/diff_locomotion/audit/gradient_audit.json

python -m scripts.benchmark.rl.diff_locomotion.evaluation.throughput_vram \
  --out outputs/diff_locomotion/throughput_vram/scaling.json
```

### 3. Training Runs (Config-Driven or Direct CLI Flags)

`runners/train.py` loads exact benchmark settings directly from `configs/suites/` and
`configs/algorithms/` while preserving 100% compatibility with explicit CLI flags:

```bash
# Spec v1.0 (diff_smooth, B=4096, 41.29M steps, cg_nablapo actor_lr=1e-3, constant rms=0.08)
python -m scripts.benchmark.rl.diff_locomotion.runners.train \
  --suite-config spec_v1_0 --algo-config cg_nablapo \
  --task go2_flat_implicit --seed 11 \
  --out-dir outputs/diff_locomotion/spec_v1_0/tier1

# Spec v1.1 (diff_smooth_v2 + cosine step-radius annealing 0.08 -> 0.015, actor_lr=2e-3)
python -m scripts.benchmark.rl.diff_locomotion.runners.train \
  --suite-config spec_v1_1 --algo-config cg_nablapo \
  --task h1_flat --seed 11 \
  --out-dir outputs/diff_locomotion/spec_v1_1/tier1

# Equivalent explicit CLI invocation (no YAML required)
python -m scripts.benchmark.rl.diff_locomotion.runners.train \
  --task h1_flat --method cg_nablapo --seed 11 \
  --num-envs 4096 --horizon 16 --total-steps 41287680 --eval-interval 1966080 \
  --reward-mode diff_smooth_v2 --nabla-step-rms-final 0.015 --nabla-anneal-start-frac 0.30 \
  --no-early-stop --out-dir outputs/diff_locomotion/spec_v1_1/tier1

# Same-engine PPO / CG-SHAC / Pure APG / SuperMimic controls
python -m scripts.benchmark.rl.diff_locomotion.runners.train \
  --suite-config spec_v1_1 --algo-config ppo --task h1_flat --seed 11
python -m scripts.benchmark.rl.diff_locomotion.runners.train \
  --suite-config spec_v1_1 --algo-config cg_shac --task h1_flat --seed 11
python -m scripts.benchmark.rl.diff_locomotion.runners.train \
  --suite-config spec_v1_1 --algo-config apg --task h1_flat --seed 11
python -m scripts.benchmark.rl.diff_locomotion.runners.train \
  --suite-config spec_v1_0 --algo-config supermimic --task go2_flat_implicit --seed 11
```

### 4. Official Isaac Lab v3.0.0-GA Anchor (Inside Isaac Lab Python Environment)

Run directly as a script so it does not import `dexsim`:

```bash
python scripts/benchmark/rl/diff_locomotion/runners/isaaclab.py \
  --task h1_flat --seed 11 \
  --num-envs 4096 --total-steps 41287680 --eval-interval 1966080 \
  --eval-scenes 256 --no-early-stop \
  --out-dir outputs/diff_locomotion/isaac_lab
```

### 5. Post-Training Policy Eval, Robustness & Cross-Engine Fidelity Evaluation

```bash
# Single/multi-checkpoint 256-scene physical policy evaluation (DexSim environment)
python -m scripts.benchmark.rl.diff_locomotion.evaluation.eval_policy \
  --checkpoints outputs/diff_locomotion/spec_v1_1/tier1/h1_flat/cg_nablapo_seed11/latest.pt \
  --num-scenes 256 --batch-size 256 --eval-seed 9999 \
  --out outputs/diff_locomotion/eval/h1_flat_cg_nablapo_s11.json

# Zero-shot +/-20% mass & friction perturbation (DexSim environment)
python -m scripts.benchmark.rl.diff_locomotion.evaluation.robustness \
  --checkpoints outputs/diff_locomotion/spec_v1_1/tier1/h1_flat/cg_nablapo_seed11/latest.pt \
  --num-scenes 256 --batch-size 256 --eval-seed 9999 \
  --out outputs/diff_locomotion/robustness/h1_flat_cg_nablapo_s11.json

# Cross-engine transfer Stage 1 (DexSim environment) -> Stage 2 (Isaac Lab environment)
python -m scripts.benchmark.rl.diff_locomotion.evaluation.isaac_fidelity \
  --stage dexsim \
  --checkpoint outputs/diff_locomotion/spec_v1_1/tier1/h1_flat/cg_nablapo_seed11/latest.pt \
  --bundle outputs/diff_locomotion/fidelity/h1_bundle.pt \
  --num-scenes 256 --batch-size 256 --eval-seed 9999

python scripts/benchmark/rl/diff_locomotion/evaluation/isaac_fidelity.py \
  --stage isaaclab \
  --bundle outputs/diff_locomotion/fidelity/h1_bundle.pt \
  --isaac-env-id Isaac-Velocity-Flat-H1 \
  --local-usd "$DIFF_LOCO_ASSET_DIR/IsaacLab/Robots/Unitree/H1/h1_minimal.usd" \
  --out outputs/diff_locomotion/fidelity/h1_flat_cg_nablapo_s11.json
```
