# DiffShot — Differentiable Humanoid Basketball Simulation

Physical half-court scene, calibrated DexUni (MuJoCo-Warp CUDA) rigid-body
contact environment, regulation hoop scoring tracker, batched differentiable
trajectory optimization, and offline ray-traced showcase for humanoid
basketball shooting in EmbodiChain (inspired by
[AnyShot](https://artixzhang.github.io/anyshot/)).

## Included Components

- **`scene.py`**: Builds the DexUni (`solver_type="dexuni"`, 50 Hz / 4×5 ms
  MuJoCo-Warp CUDA) basketball half-court with:
  - 29-DOF **Unitree G1** (`UnitreeG1Locomotion/g1.usda`, including rubber hand
    collision capsules & palm geometry) with priority-layered contact materials
    (critically damped feet, high-grip damped hands for catching).
  - Regulation **Size 7 basketball** (`r = 0.1213 m`, `m = 0.62 kg`) calibrated
    via MuJoCo `solref`/`solimp` to realistic FIBA/NBA floor & backboard bounce.
  - Regulation **basketball hoop** (`z = 3.05 m`, inner diameter `0.4572 m`)
    built from a **16-segment hollow `CompoundShapeCfg` ring**, rigid acrylic
    backboard, painted court markings, stanchion, and visual net.
  - `ContactSensor`s for `hand_ball`, `foot_ground`, `ball_rim`, and
    `ball_backboard`, plus broadcast, rim close-up, and **G1 onboard head RGB**
    cameras.
- **`scoring.py`**: Vectorized GPU `ShotScoreTracker` (interpolated rim-plane
  crossing, Swish / Rim-In / Bank Shot classification), multi-spot court
  sampler, and closed-form 3D ballistic solvers (swish, backboard bank shot,
  and Catch-and-Shoot pass).
- **`env.py`**: `DiffShotBasketballEnv` supporting parallel multi-spot resets,
  Catch-and-Shoot incoming toss resets, ballistic shot launches, and batched
  telemetry ready for Stage-2/3 RL wrapping.
- **`preview.py`**: Runs the Stage-1 verification suite and generates preview
  PNGs, an MP4 showcase video, or an interactive viewer/Viser session.
- **`humanx_motion.py` & `supermimic_eval.py`**: Converts `wyhuai/HumanX`
  Unitree G1 basketball clips to 50 Hz and evaluates zero-shot `g1-supermimic`
  motion tracking inside the DexUni court.
- **`diff_traj_opt.py`**: Direct differentiable shooting trajectory
  optimization using DexSim MR `!1815` (`pure_mujoco` GPU analytic adjoint with
  per-world static mocap roots + `condim=4` elliptic friction cone) and
  EmbodiChain's `DifferentiableDynamicsView` / `DifferentiableDynamicsSession`. Optimizes
  smooth multi-spot trajectories simultaneously and validates physical swishes
  in the full 16-segment hollow-rim DexUni court (zero scripted ball velocity).
- **`diff_generalization.py`**: 16-spot simultaneous half-court differentiable
  optimization (`2.00 m – 3.55 m`, `-62°` to `+62°`) in a single batched GPU
  adjoint pass, saving physical DexUni snapshot rollouts across optimization
  iterations (`Iter 0, 12, 30, 55, 85, 134`).
- **`diff_overhead_16spot.py`**: 16-spot simultaneous rock-steady single-hand
  overhead jump-shot optimization (`2.00 m – 3.20 m`, `-62°` to `+62°`) with
  hard-pinned upright waist (`uk_0[waist] == q0[waist]`, `waist_roll` mean
  `0.18°`), end-clamped cubic B-spline gooseneck follow-through hold, crisp
  asymmetric right-arm PD authority paired with heavily damped waist PD, and
  multi-seed repair achieving **16/16 (100%) pure SWISH** in the full 16-segment
  hollow-rim DexUni court (`mean dr = 1.29 cm`, `parity <= 0.0006 m/s`).
- **`diff_mpc_shoot.py`**: Closed-loop Unitree G1 humanoid basketball shooting
  verification built on Phase-1 `embodichain.lab.sim.mpc.GradientMPCPlanner`
  (Refs `#1481`). Compares Open-Loop vs. shrinking-horizon `GradientMPCPlanner`
  under an unmodeled early-lift shooting-arm actuator perturbation, recovering
  from a `47.16 cm` open-loop miss back into **2/2 pure SWISH** (`mean dr =
  4.47 cm`, `parity_v = 0.00004 m/s`) in the independent 16-segment hollow-rim
  DexUni court.
- **`arena_assets.py`**: Procedural PBR textures (maple hardwood court planks
  with roughness/normal maps, pebbled leather basketball with recessed black
  seams, courtside LED ribbon banners, digital `24` shot clock) and a 360°
  indoor NBA arena shell (thin-walled `GlassClearSurface` tempered-glass
  backboard, seamless 64×24 3D torus rim, 12-strand 132° hyperboloid catenary
  `CableObject` deformable cotton net for DexUni, hydraulic stanchion, bleachers,
  and firefly-minimized overhead rectangular LED area lighting) tuned for offline
  path tracing (`renderer="rt"` + OptiX denoising + ACES filmic tone mapping).
- **`director_demo.py`**: 5-act Full-HD (`1920×1080 @ 30 fps`) zero-firefly
  offline ray-traced Director's Cut film renderer featuring opening crane reveal,
  4×4 GPU parallel convergence wall, shared-court 16-arc dome convergence,
  0.35×/0.65×/0.22× bullet-time hero swish with live 240 Hz DexUni `CableObject`
  net deformation, and 16-robot stadium wave finale with 16-ball physical net
  ripple replay.

## Usage

```bash
# Run full Stage-1 physics verification + render preview PNGs and MP4 video
python -m examples.sim.diffshot --mode showcase --output outputs/diffshot_stage1

# Fast headless physics verification only (no-render)
python -m examples.sim.diffshot --mode verify

# Interactive native window preview
python -m examples.sim.diffshot --mode interactive --viewer --num-envs 1

# Interactive browser 3D preview via Viser
python -m examples.sim.diffshot --mode interactive --viser --num-envs 1

# Zero-shot G1 SuperMimic rollout on HumanX basketball clips (Pump-Fake & Catch-Throw)
python -m examples.sim.diffshot.supermimic_eval --renderer fast-rt --output outputs/diffshot_supermimic

# Direct differentiable multi-spot shooting trajectory optimization (requires DexSim MR !1815)
python -m examples.sim.diffshot.diff_traj_opt --stage all --iters 130 --renderer fast-rt --output outputs/diffshot_diff_opt

# Re-validate / re-render saved optimized trajectories in full DexUni court without re-optimizing
python -m examples.sim.diffshot.diff_traj_opt --stage validate --renderer fast-rt --output outputs/diffshot_diff_opt

# 16-spot simultaneous half-court differentiable optimization + physical snapshot rollouts (MR !1815)
python -m examples.sim.diffshot.diff_generalization --task level1 --l1-iters 135 --output outputs/diffshot_director_data
python -m examples.sim.diffshot.diff_generalization --task validate --output outputs/diffshot_director_data

# 16-spot rock-steady single-hand overhead jump-shot optimization + validation (v2 form)
python -m examples.sim.diffshot.diff_overhead_16spot --stage all --iters 180 --output outputs/diffshot_overhead_v2_data
python -m examples.sim.diffshot.diff_overhead_16spot --stage repair --iters 140 --output outputs/diffshot_overhead_v2_data

# Closed-loop Unitree G1 humanoid basketball shooting MPC verification (Phase-1 GradientMPC)
python -m examples.sim.diffshot.diff_mpc_shoot --num-spots 2 --output outputs/diffshot_mpc

# Offline ray-traced (renderer="rt" + OptiX + ACES) 1080p 5-Act Director's Cut film (v2 overhead form + live CableObject net)
python -m examples.sim.diffshot.director_demo --pass lookdev --renderer rt --spp 16 --data-dir outputs/diffshot_overhead_v2_data --output outputs/diffshot_overhead_v2_demo
python -m examples.sim.diffshot.director_demo --pass all --renderer rt --spp 16 --wall-spp 12 --width 1920 --height 1080 --data-dir outputs/diffshot_overhead_v2_data --output outputs/diffshot_overhead_v2_demo
```
