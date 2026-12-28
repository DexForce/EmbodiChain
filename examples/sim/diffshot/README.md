# DiffShot — Differentiable Humanoid Basketball Simulation

Physical half-court scene, calibrated DexUni (MuJoCo-Warp CUDA) rigid-body
contact environment, regulation 16-segment hollow-rim scoring & clearance audit,
batched differentiable trajectory optimization, closed-loop GradientMPC recovery,
end-to-end **Differentiable RL** closed-loop policy training, and native offline
ray-traced showcases for humanoid basketball shooting in EmbodiChain (inspired
by [AnyShot](https://artixzhang.github.io/anyshot/)).

Requires CUDA and **`dexsim-engine >= 0.7.1`** (which ships the `pure_mujoco`
GPU analytic adjoint with `deterministic=True`, `condim=4` elliptic friction,
and fixed-base mocap root support).

## Included Components

- **`scene.py`**, **`env.py`**, **`scoring.py`**, **`preview.py`**:
  - Builds the DexUni (`solver_type="dexuni"`, 50 Hz / 4×5 ms MuJoCo-Warp CUDA)
    basketball half-court with a 29-DOF **Unitree G1** (`UnitreeG1Locomotion`),
    regulation Size 7 basketball (`r = 0.1213 m`, `m = 0.62 kg`), **16-segment
    hollow `CompoundShapeCfg` rim** (`z = 3.05 m`), rigid acrylic backboard,
    contact sensors, vectorized GPU `ShotScoreTracker`, and standardized
    torus-clearance auditing (`compute_min_rim_clearance_m`, `audit_ballistic_shot`).
- **`diff_contact_bench.py`** *(zero-asset 3-second contact-adjoint benchmark)*:
  - Procedural 1-DOF two-pad (`±54°`) basketball launch benchmark at `3600 Hz`
    using `DifferentiableDynamicsSession`, `DifferentiableDynamicsView`, and
    `verify_trajectory_parity`.
  - Runs 5 clipped-Newton updates (`5.220 → 5.882 m/s`, height error
    `-1890 mm → +0.025 mm` in `~3.7 s`), verifies analytic adjoint gradients
    against central finite differences (`rel_diff = 0.071%`), confirms
    `5.97e-8 m/s` independent non-differentiable push parity, and validates
    zero-touch swish passage through a 16-segment hollow rim (`38.8 mm` clearance).
- **`diff_overhead_16spot.py`** *(16-spot simultaneous 17-DOF G1 optimization)*:
  - Optimizes 16 half-court rock-steady single-hand overhead jump shots
    (`2.00 m – 3.20 m`, `-62°` to `+62°`) simultaneously via
    `BSplineTrajectoryParam` + `DifferentiableTrajectoryOptimizer` with
    `valid_mask` guardrails, optional `--check-fd` central-FD gradient check,
    multi-seed repair (`--stage repair`), and full 16-segment hollow-rim
    physical replay (`min_rim_clearance_mm` + `verify_trajectory_parity`).
- **`diff_mpc_shoot.py`** *(closed-loop GradientMPC disturbance recovery)*:
  - Closes the feedback loop on 17-DOF Unitree G1 overhead shooting via
    `embodichain.lab.sim.mpc.GradientMPCPlanner` (Refs `#1481`), recovering from
    an unmodeled early-lift shooting-arm actuator perturbation into pure hollow-rim
    swishes with full parity & rim-clearance reporting.
- **`diff_rl_env.py`** & **`diff_rl_train.py`** *(Differentiable RL closed-loop shooting policy)*:
  - Wraps the calibrated 17-DOF Unitree G1 overhead shooting physics in
    EmbodiChain's native `DifferentiableEnv` (`_supports_replay = True`) with a
    73-D pelvis-frame rotationally equivariant observation (using world-frame
    `dynamics_view.body_velocities` for exact frame parity), a smooth
    distance- and azimuth-conditioned overhead shooting prior with early-lift
    residual authority ramp (`step_action_alpha`), and an auxiliary-free
    $C^\infty$ closed-form ballistic terminal reward.
  - Trains a single `[256, 256]` `ActorOnly` MLP policy via
    `DifferentiableTrainer` + `APG` (`FullBPTTStrategy`, `rollout_mode="complete"`,
    or optional `--algo shac` for `APGActorCritic` + `TruncatedBPTTStrategy`)
    over continuous distances (`1.95 m – 3.25 m`), `±10°` heading yaw errors,
    initial ball jitter (`±4 mm`), and early-lift arm disturbances.
  - Independent 16-segment hollow-rim DexUni court verification (300 updates,
    `32` GPU envs, zero skipped updates):
    - **Standard 16 Half-Court Spots**: **`16/16` scored (`16/16` pure SWISH)**,
      `mean_dr = 5.46 cm`, `min_rim_clearance = 10.8–62.4 mm`,
      `parity_v = 0.00021 m/s`, `0.835 ms/step` inference.
    - **Unseen Continuous 32-Spot + `±10°` Yaw Generalization**: **`28/32`
      (`87.5%`, `27/32` pure SWISH)** zero-shot, `mean_dr = 16.13 cm`,
      `0.733 ms/step`.
    - **Early-Lift Arm Disturbance Recovery (`step = (1,)`)**: Open-Loop drops
      from `4/4` SWISH (`6.20 cm`) to `0/4` (`43.13 cm`), while the closed-loop
      DiffRL policy recovers to **`3/4` pure SWISH (`14.83 cm`)** in real time.
- **`diff_hands_studio.py`** *(G1 Native Rubber Hand vs. USD-composed InspireHand flagship studio showcase)*:
  - Non-destructively composes `UnitreeG1Locomotion/g1.usda` with dual
    `InspireLeftHand`/`InspireRightHand` URDFs into OpenUSD (deactivating
    native rubber hands & capsules, preserving all 26 two-tone COLLADA visual
    meshes and attaching 6 real `.stl` `CONVEX_MESH` palm + 5-fingertip contact
    meshes per hand so `shape_collision_filter_pairs = 903 < 1024` stays in
    100% `pure_mujoco` GPU analytic adjoint + CUDA Graph mode).
  - Optimizes both hand variants on the same `R-Elbow (2.25 m, -18°)` spot
    (4 parallel GPU seeds, zero scripted ball velocity), validates both in the
    16-segment hollow-rim full-court replay (`0.45 cm` Native vs. `1.01 cm`
    InspireHand pure swish, `~49.5 mm` rim clearance, `~1e-5 m/s` parity), and
    renders 4-beat `1920×1080 @ 30 fps` Offline RT cuts (`spp=32`, full-res
    OptiX denoising, 4–8 bounces, ACES, live 240 Hz `CableObject` net) plus a
    2×4 side-by-side comparison contact sheet in the sunlit **EmbodiChain
    Performance Studio**.
- **`arena_assets.py`** & **`director_demo.py`** *(native DexSim RT/OptiX film renderer)*:
  - Supports two native EmbodiChain offline path-tracing visual themes:
    - `--theme arena`: dramatic indoor NBA stadium with bleachers, LED ribbons,
      shot clock, and jumbotron;
    - `--theme studio`: bright architectural EmbodiChain training gym with
      varnished maple hardwood, aqua painted key, frosted daylight windows,
      warm cedar end-wall slats, and `EmbodiChain` / `EC` wall branding.
  - Supports both the full 5-act Director's Cut (`--pass all`) and a compact
    ~19-second 4-beat Before/After showcase (`--pass compare`: Iter-0 miss →
    0.40× release close-up → converged arc → 0.22× live 240 Hz DexUni
    `CableObject` 12-loop deformable cotton net swish).

## Quick Start

```bash
# 1. Zero-asset 3-second DexUni contact-adjoint accuracy & parity benchmark
python -m examples.sim.diffshot.diff_contact_bench \
  --output outputs/diffshot_contact_bench

# 2. Stage-1 half-court physics verification + quick preview video
python -m examples.sim.diffshot --renderer fast-rt --save-video \
  --output outputs/diffshot_stage1

# 3. 16-spot simultaneous 17-DOF Unitree G1 overhead jump-shot optimization + validation
python -m examples.sim.diffshot.diff_overhead_16spot --stage all --iters 180 \
  --check-fd --output outputs/diffshot_overhead_v2_data
python -m examples.sim.diffshot.diff_overhead_16spot --stage repair --iters 180 \
  --output outputs/diffshot_overhead_v2_data

# 4. Closed-loop Phase-1 GradientMPC G1 shooting disturbance-recovery benchmark
python -m examples.sim.diffshot.diff_mpc_shoot --num-spots 2 \
  --output outputs/diffshot_mpc_g1

# 4b. Differentiable RL closed-loop shooting policy (APG 300 updates + 3 physical court benchmarks)
python -m examples.sim.diffshot.diff_rl_train --updates 300 --num-envs 32 \
  --unseen-spots 32 --disturb-spots 4 --export-director-data \
  --output outputs/diffshot_rl

# Evaluate an existing DiffRL policy bundle without retraining:
python -m examples.sim.diffshot.diff_rl_train \
  --eval-only outputs/diffshot_rl/best_policy.pt --output outputs/diffshot_rl_eval

# 5a. Compact ~19s Before/After showcase in the bright EmbodiChain studio gym (native RT + live CableObject net)
python -m examples.sim.diffshot.director_demo --pass compare --theme studio \
  --renderer rt --spp 12 --data-dir outputs/diffshot_overhead_v2_data \
  --output outputs/diffshot_compare_studio

# 5b. Full 5-Act 1080p Offline Ray-Traced Director's Cut (arena or studio theme)
python -m examples.sim.diffshot.director_demo --pass all --theme arena \
  --renderer rt --spp 16 --data-dir outputs/diffshot_overhead_v2_data \
  --output outputs/diffshot_director_demo

# 6. Two-hand G1 (Native Rubber Hand vs. USD-composed InspireHand) flagship studio showcase
python -m examples.sim.diffshot.diff_hands_studio --hand both --stage all \
  --width 1920 --height 1080 --spp 32 --output outputs/diffshot_hands_studio
```
