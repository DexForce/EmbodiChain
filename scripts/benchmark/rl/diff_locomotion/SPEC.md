# Benchmark Spec (`v1.0` + `v1.1`): Differentiable Locomotion Evaluation Protocol

- **Baseline Stack**: DexSim Newton/MJWarp differentiable adjoint backend + EmbodiChain `main` (`f49c354c`) vs official `Isaac Lab v3.0.0-GA` (`newton_mjwarp` + RSL-RL PPO)
- **Hardware Reference**: Single-GPU RTX PRO 5000 72GB isolated runs
- **Concurrency & Budget**: $B = 4{,}096$ parallel environments, zero early stopping (`--no-early-stop`), exact LCM budget $T_{\max} = 41{,}287{,}680$ control steps ($105 \times 4096 \times \operatorname{lcm}(16, 24, 32)$: 630 updates at $H=16$, 420 at $H=24$, 315 at $H=32$), evaluation every $1{,}966{,}080$ steps (22 aligned evaluation points including step 0), 3 seeds `[11, 23, 37]`
- **Machine-Readable Configs**: [configs/suites/spec_v1_0.yaml](configs/suites/spec_v1_0.yaml), [configs/suites/spec_v1_1.yaml](configs/suites/spec_v1_1.yaml), [configs/algorithms/](configs/algorithms/), and [configs/tasks/](configs/tasks/)

---

## 1. Two-Tier Comparison Design

1. **Same-Engine Core Comparison (DexSim + EmbodiChain, `runners/train.py`)**:
   - `CG-SHAC` (`configs/algorithms/cg_shac.yaml`): Upstream `APGActorCritic` + `TruncatedBPTTStrategy(use_cuda_graph=True)`, $H=16$, `capture_critic_update=True`, `actor_lr=2e-3`, `critic_lr=5e-3`, `critic_epochs=8`, fixed `adjoint_clip=10.0`.
   - `CG-NablaPO*` (`runners/nablapo.py`, `configs/algorithms/cg_nablapo.yaml`): Same physics + critic CUDA Graph base with median-relative gradient clipping ($\kappa=3$), RMS action step target (`0.08`, constant with `actor_lr=1e-3` in v1.0; cosine-annealed to `0.015` starting at 30% progress with `actor_lr=2e-3` in v1.1), and $K=6$ regression steps per rollout.
   - `PPO` (`configs/algorithms/ppo.yaml`): Upstream `PPO` + `SyncCollector`, $H_{\text{roll}}=24$, $5\text{ epochs} \times 4\text{ MB}$, KL-adaptive lr (`1e-3`), `ent_coef=0.01`.
   - `Pure APG` (`configs/algorithms/apg.yaml`): Critic-free `APG` + `TruncatedBPTTStrategy(use_cuda_graph=True)`, $H=16$ (1:1 ablation of Critic vs `CG-SHAC`).
   - `SuperMimic` (`runners/supermimic.py`, `configs/algorithms/supermimic.yaml`): Learned SE(2) residual world model + analytical FK/reward + imagined $H=16$ APG.
2. **External Ecosystem Anchor (`Isaac Lab v3.0.0-GA`, `runners/isaaclab.py`)**:
   - Unmodified official rewards, terrain curriculum, and RSL-RL PPO settings (`configs/algorithms/isaac_lab.yaml`), evaluated via an isolated 256-environment clean pass (noise, push, DR, and curriculum disabled) using the same 256 scenarios and physical success thresholds.

---

## 2. Task Matrix (12 Core Tasks)

Full per-task physical parameters, PD gains, command bounds, reward weights, and actuator configs are exported 1:1 in `configs/tasks/` and defined authoritatively in `envs/robots.py`.

### Batch 1 — Default `ImplicitPD` (7 Tasks, `configs/tasks/batch1_implicit_pd.yaml`)

| # | Task ID | Official Isaac Lab v3.0.0 ID | Morphology | Terrain | Foot Geometry |
|---|---|---|---|---|---|
| 1 | `go2_flat_implicit` | `Isaac-Velocity-Flat-UnitreeGo2` | Quadruped | Flat | $4\times\text{Sphere}$ |
| 2 | `go2_rough_implicit` | `Isaac-Velocity-Rough-UnitreeGo2` | Quadruped | Rough heightfield | $4\times\text{Sphere}$ |
| 3 | `cassie_flat` | `Isaac-Velocity-Flat-Cassie` | Biped | Flat | $2\times\text{Cylinder}$ |
| 4 | `h1_flat` | `Isaac-Velocity-Flat-H1` | Humanoid | Flat | $2\times\text{Box}$ |
| 5 | `h1_rough` | `Isaac-Velocity-Rough-H1` | Humanoid | Rough heightfield | $2\times\text{Box}$ |
| 6 | `g1_37dof_flat` | `Isaac-Velocity-Flat-G1` | Humanoid (37-DoF) | Flat | $2\times\text{Mesh}$ (`manifold`) |
| 7 | `g1_37dof_rough` | `Isaac-Velocity-Rough-G1` | Humanoid (37-DoF) | Rough heightfield | $2\times\text{Mesh}$ (`manifold`) |

### Batch 2 — Explicit Actuator Models (5 Tasks, `configs/tasks/batch2_explicit_actuators.yaml`)

| # | Task ID | Official Isaac Lab v3.0.0 ID | Explicit Actuator |
|---|---|---|---|
| 8 | `go2_flat` (+ `go2_flat_explicit_pd` ablation) | `Isaac-Velocity-Flat-UnitreeGo2` | `DCMotor` / `Explicit IdealPD` |
| 9 | `go2_rough` | `Isaac-Velocity-Rough-UnitreeGo2` | `DCMotor` |
| 10 | `go1_flat_actnet` | `IsaacContrib-Velocity-Flat-UnitreeGo1` | `ActuatorNet-MLP` (`unitree_go1.pt`) |
| 11 | `anymal_d_flat` (+ `anymal_d_flat_full_bptt` ablation) | `Isaac-Velocity-Flat-AnymalD` | `ActuatorNet-LSTM` (`anydrive_3_lstm_jit.pt`, detached hidden state across substeps) |
| 12 | `spot_flat` | `IsaacContrib-Velocity-Flat-Spot` | `DelayedPD + RemotizedPD` (500 Hz) |

Unsupported tasks recorded explicitly: `digit_flat` / `digit_rough` require closed-chain equality constraints (`mjEQ_CONNECT`), which are not yet differentiated by the MuJoCo adjoint backend.

---

## 3. Reward Specification (`isaac_raw` → `v1.0 diff_smooth` → `v1.1 diff_smooth_v2`)

Every step multiplies total reward by control timestep $\Delta t = 0.02\,\text{s}$: $r_t = \Delta t \cdot R_{\text{total}}(s_t, a_t, s_{t+1})$. All continuous Isaac Lab regularization terms ($v_z$, $\omega_{xy}$, projected gravity, base height, torque, joint acceleration, action rate, joint limits, joint deviation) are preserved unchanged.

1. **Velocity Tracking Potential**:
   - `isaac_raw`: Narrow Gaussian $w_{xy}\exp(-e_{xy}^2/\sigma_{xy}^2) + w_\omega\exp(-e_\psi^2/\sigma_\omega^2)$ (gradient vanishes when $e_{xy} > 1\,\text{m/s}$).
   - `v1.0 (diff_smooth)` (`envs/env.py`): Adds shifted Charbonnier-Softplus potential ($w_{\text{lp}}=2.5, w_{\text{ap}}=0.75, c_0=1.0, \delta=0.1, \tau_v=0.2$; Spot uses $w_{\text{lp}}=3.0, w_{\text{ap}}=1.0$) plus $+0.25$ alive baseline.
   - `v1.1 (diff_smooth_v2)` (`envs/rewards.py`): Replaces nested softplus with stateless Charbonnier potential removing far-field slope decay and balancing yaw tracking weight:
     $$r_{\text{pot}}^{\text{v1.1}} = 2.5 - 1.5\!\left(\sqrt{e_{xy}^2 + 0.25^2} - 0.25\right) - 1.0\!\left(\sqrt{e_\psi^2 + 0.25^2} - 0.25\right)$$
     (Spot uses `alive_bonus=3.0`, same linear/angular weights `1.5` / `1.0`), paired with cosine RMS step annealing (`0.08 -> 0.015` starting at 30% progress) for `CG-NablaPO*`.
2. **Foot Swing Clearance**: Smooth Gaussian target height ($z_{\text{tgt}}=0.08\text{–}0.14\,\text{m}, \sigma_z=0.05\,\text{m}$) weighted by command magnitude and swing speed, using dual-point toe+heel softmin sole height and stance coupling on bipeds; skipped for `spot_flat` in v1.0 and enabled in v1.1.
3. **Foot Slip Penalty**: Smooth height-gated horizontal velocity weighted by lowest sole point.
4. **Termination Safety Barrier**: Smooth softplus penalties on root clearance and uprightness cosine (hard termination remains active for episode truncation and evaluation).
5. **Undesired Body Contact Penalty**: Smooth softplus clearance barrier on non-foot bodies (e.g., thighs/knees on rough terrain).

---

## 4. Physics & Configuration Alignment Disclosure

- **`deterministic=False`**: Official `IsaacLab-3.0.0` `NewtonCfg` defaults to `deterministic_mode="not_guaranteed"`. DexSim is aligned to `deterministic=False` (`deterministic=True` slows pure physics forward by 9.61× and PPO stepping by 3.31×).
- **Zero-Shot Physical DR**: Removing per-substep `trainable_params=("body_mass", "geom_friction")` avoids an 8.1× CUDA Graph forward penalty; initial state, velocity push, and observation noise DR remain active during training, and $\pm 20\%$ mass/friction robustness is evaluated post-training (`evaluation/robustness.py`).
- **Friction Cone & `impratio`**: `ANYmal-B/D` flat tasks match official `cone="elliptic", impratio=100.0`; rough tasks match official `cone="pyramidal", impratio=1.0`.
- **Explicit Actuator Torque Injection**: Implemented via unit-gain position drive (`stiffness=1, damping=0, ctrl = q + tau_act`, `envs/actuators.py`) so forward torque and analytical adjoints cancel $\pm q$ exactly.
- **Documented Asset Deltas**: Go2 Batch 1 (`ImplicitPD`) uses EmbodiChain `go2.usda` (`armature=0.02`) vs official `go2.usd` (`DCMotor`, `armature=None`); Spot official config uses cobblestone terrain (`COBBLESTONE_ROAD_CFG`) and disabled observation noise vs flat terrain with observation noise on DexSim. Both deltas are explicitly evaluated in cross-engine fidelity checks (`evaluation/isaac_fidelity.py`, `REPORT.md` §5).

---

## 5. Unified 256-Scenario Physical Evaluation (`evaluation/metrics.py`)

Across 256 deterministic held-out scenarios ($L_i \le 1{,}000$ control steps = $20\,\text{s}$, noise/push/DR disabled):

- **Primary Success**: $\mathbb{I}[L_i = 1000 \land \text{no\_fall}_i \land \bar{e}_{xy}^{(i)} < 0.5 \land \bar{e}_{\psi}^{(i)} < \theta_\psi]$ ($\theta_\psi = 0.4\,\text{rad/s}$ quadrupeds, $0.8\,\text{rad/s}$ bipeds/humanoids).
- **Strict Success**: $\mathbb{I}[L_i = 1000 \land \text{no\_fall}_i \land \bar{e}_{xy}^{(i)} < 0.25 \land \bar{e}_{\psi}^{(i)} < 0.25]$.
- **Secondary Metrics**: Normalized sample/wall-clock AUC (integrated from $t=0$), contact foot slip ($\text{m/s}$), mechanical cost of transport ($\text{J/m}$), stumble rate ($\|F_{xy}\|_2 > 4|F_z|$), $\pm 20\%$ mass/friction drop, and cross-engine Isaac Lab v3.0.0 transfer success + 0.5 s open-loop drift.
