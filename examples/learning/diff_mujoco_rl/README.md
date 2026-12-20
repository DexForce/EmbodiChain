# Differentiable MuJoCo RL Benchmark Suite (SHAC / AHAC / CG-SHAC vs PPO)

This example bundles a self-contained GPU differentiable MuJoCo RL benchmark
suite built on EmbodiChain's unified differentiable RL stack (PR #1378:
`DifferentiableTrainer`, `APGActorCritic`, `TruncatedBPTTStrategy`,
`AdaptiveTruncatedBPTTStrategy`, `CheckpointedBPTTStrategy`) and DexSim's
native C++/CUDA `pure_mujoco` GPU analytic adjoint (`PureMuJoCoForestGPUAdjoint`),
together with paired **SHAC / AHAC / CG-SHAC vs PPO** YAML training configs for
every task.

The eighteen Isaac Lab task ports that share this directory, with their own
training and evaluation entry points, are described in
[README_isaaclab_ports.md](README_isaaclab_ports.md).

## Included Tasks & Algorithms

### 1. Core Contact-Rich Differentiable RL Suite (`S1`–`S5` + `S5b`)

| Task | Registered `learning_env` | Domain & Contact Challenge | Config Directory |
| :--- | :--- | :--- | :--- |
| `s1_bimanual_flip` | `DiffMuJoCoBimanualFlip-v1` | Dual-arm coordinated parcel flip (box-plane & tip-box contacts) | `configs/s1_bimanual_flip/` |
| `s2_dex_inhand_cube` | `DiffMuJoCoDexInHandCube-v1` | Multi-finger dexterous in-hand cube rotation (`const-LR`) | `configs/s2_dex_inhand_cube/` |
| `s3_arm_peg_insert` | `DiffMuJoCoArmPegInsert-v1` | 6-DOF compliant square peg-in-hole insertion (4 mm clearance) | `configs/s3_arm_peg_insert/` |
| `s4_quadruped_track` | `DiffMuJoCoQuadrupedTrack-v1` | 18-DOF agile quadruped forward velocity tracking (`1.2 m/s`) | `configs/s4_quadruped_track/` |
| `s5_force_slide` | `DiffMuJoCoForceSlide-v1` | Force-regulated surface sliding under target normal force | `configs/s5_force_slide/` |
| `s5b_grad_advdr_sysid` | *(standalone script)* | Physics-parameter gradients (`Grad-AdvDR`) + sub-second CUDA-Graph Online SysID | `bench-s5b` |

### 2. SuperMimic Manipulation 5-Task ARX5 OmniReset Suite (`T1`–`T5`)

Adapted from [`emoPointer/supermimic_manipulation`](https://github.com/emoPointer/supermimic_manipulation)
with multi-category OmniReset state banks and 3-way comparison (`CG-SHAC` exact
differentiable physics vs `SuperMimic` neural world-model APG vs `PPO`):

| Task | Registered `learning_env` | Reset Categories | Config Directory |
| :--- | :--- | :---: | :--- |
| `box_in_bin` | `DiffMuJoCoARX5BoxInBin-v1` | 4 | `configs/supermimic/box_in_bin/` |
| `lemon` | `DiffMuJoCoARX5Lemon-v1` | 4 | `configs/supermimic/lemon/` |
| `square` | `DiffMuJoCoARX5Square-v1` | 5 | `configs/supermimic/square/` |
| `mug_hang` | `DiffMuJoCoARX5MugHang-v1` | 4 | `configs/supermimic/mug_hang/` |
| `drawer` | `DiffMuJoCoARX5Drawer-v1` | 7 | `configs/supermimic/drawer/` |

### 3. CUDA-Graph SHAC Plugin (`cuda_graph_shac` / `cg_shac`)

`core/cuda_graph_bptt.py` registers `CUDAGraphTruncatedBPTTStrategy` through
PR #1378's `register_bptt_strategy("cuda_graph_shac", aliases=("cg_shac",))`
extension point, capturing both the full `H`-step differentiable rollout +
backward pass and the critic TD($\lambda$) update loop into CUDA Graphs
(`4x–10x` wall-clock speedup over eager Python SHAC while preserving exact
gradient parity).

## Quickstart

### List all paired Differentiable vs PPO YAML configs

```bash
embodichain run-example learning/diff_mujoco_rl list-configs
```

### Train any task via PR #1378's unified YAML trainer (`train_from_config`)

```bash
# Differentiable CG-SHAC (250k-300k steps)
embodichain run-example learning/diff_mujoco_rl train-config \
  --config examples/learning/diff_mujoco_rl/configs/s4_quadruped_track/cg_shac.yaml

# Matched PPO baseline (1.5M steps)
embodichain run-example learning/diff_mujoco_rl train-config \
  --config examples/learning/diff_mujoco_rl/configs/s4_quadruped_track/ppo.yaml

# ARX5 OmniReset task: CG-SHAC (600k) vs PPO (1.8M)
embodichain run-example learning/diff_mujoco_rl train-config \
  --config examples/learning/diff_mujoco_rl/configs/supermimic/box_in_bin/cg_shac.yaml
embodichain run-example learning/diff_mujoco_rl train-config \
  --config examples/learning/diff_mujoco_rl/configs/supermimic/box_in_bin/ppo.yaml
```

### Run full multi-algorithm benchmark suites & gradient verification

```bash
# Verify FD gradients & CG-SHAC throughput across all 10 tasks
embodichain run-example learning/diff_mujoco_rl verify

# S1-S5 multi-algorithm benchmark (SHAC / AHAC / Checkpointed-SHAC / PPO)
embodichain run-example learning/diff_mujoco_rl bench-s1-s5 \
  --tasks s4_quadruped_track,s5_force_slide,s3_arm_peg_insert --algos shac,ahac,ppo --seeds 0,1

# S5b: Grad-AdvDR + Sub-Second Online System ID (Exact Grad CUDA Graph vs CEM)
embodichain run-example learning/diff_mujoco_rl bench-s5b \
  --out outputs/diff_mujoco_rl/s5b_results.json

# SuperMimic 5-task ARX5 3-way suite (CG-SHAC vs SuperMimic vs PPO)
embodichain run-example learning/diff_mujoco_rl bench-supermimic \
  --tasks box_in_bin,lemon,square,mug_hang,drawer --algos cg_shac,supermimic,ppo --seeds 0
```

## Reference Results (DexSim native CUDA adjoint `c4fcd76a2`, RTX PRO 5000 Blackwell)

- **Throughput**: `CG-SHAC` reaches `30k–114k diff steps/s` across `S1`–`S5`
  (`4.6x–10.7x` faster than eager SHAC) and `10.7k–12.8k diff steps/s` on all 5
  ARX5 manipulation tasks with `0` skipped updates.
- **Sample efficiency & wall-clock**: On `S3`/`S4`/`S5`, `CG-SHAC` reaches
  `100%` success in `250k` steps (`10–18s` wall-clock) vs `PPO` requiring
  `1.5M` steps (`28–75s`). On `S5b`, CUDA-Graph exact-gradient Online SysID
  recovers 4 coupled physics parameters to `0.56%` mean error in `~0.66s`
  (vs `1.77%` in `1.81s` for black-box CEM), and `Grad-AdvDR` improves
  worst-corner robustness across 5 physical regimes.
