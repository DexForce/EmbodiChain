(feature-differentiable-simulation)=
# Differentiable Simulation

Propagate PyTorch gradients through robot kinematics, rigid-body dynamics,
learned world models, or 3D Gaussian rendering so policies, trajectories, and
task parameters can optimize directly against physical and task losses.

```mermaid
flowchart LR
    Loss["Task loss / policy objective"]
    Loss --> Layers["Standalone layers<br/>FK · IK · TOPPRA · B-Splines<br/>(no simulator)"]
    Loss --> Session["DifferentiableDynamicsSession<br/>DifferentiableTrajectoryOptimizer · GPU MPC<br/>(Gym-free rollout, TrajOpt, Gradient/DIAL/MPPI)"]
    Loss --> Env["DifferentiableEnv / learning_env<br/>DifferentiableTrainer · APG · SHAC · AHAC"]
    Session --> Dyn
    Env --> Kin["mode: kinematics<br/>Owned Newton FK"]
    Env --> Dyn["mode: dynamics<br/>CUDA DexUni MuJoCo adjoint<br/>+ Grad-AdvDR physics params"]
    Env --> NDM["mode: ndm<br/>Frozen learned dynamics<br/>(RWM · NeRD)"]
    Loss --> GS["Differentiable 3DGS capture<br/>bind_gaussian_capture()"]
```

For an interactive demonstration of differentiating through joint-path
duration without launching a simulator, see the
[differentiable trajectory retiming example](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/differentiable_toppra/README.md). On
CUDA differentiable rigid-body physics tasks (`ForceSlide-v1`,
`DiffQuadrupedTrack-v1`, `DifferentiableHover-v0`),
`TruncatedBPTTStrategy(use_cuda_graph=True)` delivers ~2.4x–2.5x training
speedup over eager segmented BPTT.

## Choose a differentiable path

Pick the entry point that matches where gradients must flow:

| Goal | Path | Backend / hardware | Authoritative reference |
| --- | --- | --- | --- |
| Differentiate pose, IK, or path duration inside any Torch model | `DifferentiableFKLayer`, `DifferentiableIKLayer`, `DifferentiableRetimingLayer` | CPU or CUDA, no simulator | {doc}`/overview/learning/differentiable_kinematics` |
| Prototype analytic policy gradients on kinematic rollouts | `DifferentiableEnv` (`mode: kinematics`) or legacy Warp callbacks | CPU or CUDA + `NewtonPhysicsCfg(requires_grad=True)` (any non-CHA Newton solver) | {doc}`/overview/gym/differentiable_env` |
| Backpropagate through joint drives, frictional contacts, and physics parameters | `DifferentiableEnv` (`mode: dynamics`) + `DifferentiableTrainer` (`APG` / `APGActorCritic`) | CUDA + DexUni `pure_mujoco` analytic adjoint | {doc}`/overview/rl/model_based` |
| Optimize batched open-loop or contact-implicit trajectories without a Gym environment | `DifferentiableDynamicsSession` + `DifferentiableTrajectoryOptimizer` + `BSplineTrajectoryParam` | CUDA + DexUni `pure_mujoco` analytic adjoint (or CPU/CUDA `kinematics`) | {doc}`/api_reference/public_api` & {doc}`/api_reference/embodichain/embodichain.compute` |
| Run closed-loop GPU receding- or shrinking-horizon MPC (Gradient, DIAL-MPC, MPPI) | `GradientMPCPlanner` / `SamplingMPCPlanner` + `BSplineTrajectoryParam.shift()` | CUDA + `DifferentiableDynamicsSession` (`dynamics`, `ndm`, or `kinematics`) | {doc}`/api_reference/embodichain/embodichain.lab.sim.mpc` & {doc}`/api_reference/embodichain/embodichain.compute` |
| Optimize worst-case physical parameters alongside policy updates | `Grad-AdvDR` over bounded `env.differentiation.params` | CUDA + DexUni `pure_mujoco` analytic adjoint | {doc}`/overview/rl/adversarial_dr` |
| Train with analytic gradients through a learned dynamics model | `DifferentiableEnv` (`mode: ndm`) or lightweight `learning_env` (`MotionModelEnv` / `NeRDTransition`) | PyTorch GPU/CPU with exported dynamics model | {doc}`/overview/rl/model_based` |
| Fit object pose or appearance gains from rendered images | `SimulationManager.bind_gaussian_capture()` / `bind_gaussian_poses()` | CUDA + DexSim (`approach="splatting"`) | {doc}`gaussian_splatting` |

## Prerequisites and limitations

- **Simulator-free layers vs. Gym rollouts**: Standalone FK, IK, and TOPPRA
  layers run on CPU or CUDA without DexSim. Simulator-backed differentiable
  RL requires `DifferentiableEnv` (setting `env.differentiation` on a plain
  `EmbodiedEnv` does not make it differentiable).
- **Newton gradient mode**: `NewtonPhysicsCfg(requires_grad=True)` disables
  Newton step-level CUDA Graph capture; use
  `TruncatedBPTTStrategy(use_cuda_graph=True)` for BPTT graph acceleration.
- **Managed transition boundaries**: Managed `DifferentiableEnv` transitions
  own stepping and reset through functional hooks (`_initial_task_state`,
  `_map_action`, `_observe`, `_evaluate_transition`). Ordinary
  `ActionManager`, `ObservationManager`, `EventManager`, `RewardManager`, and
  `DatasetManager` pipelines are unsupported on the managed path.
- **Rigid dynamics.** CUDA DexUni supports dense and sparse rigid solves,
  native MuJoCo contacts and named gravity gradients. Use
  {ref}`dexuni-mujoco-adjoint` for supported equalities, contact dimensions
  and solver settings. Deformables require gradients off.

## Minimal runnable start

### 1. Standalone differentiable FK on CPU (no DexSim required)

Train a small network to predict 7-DoF Panda joint corrections directly from
Cartesian tool position error:

```bash
python -m scripts.tutorials.advanced.fk
```

Or launch the interactive TOPPRA trajectory retiming visualization:

```bash
embodichain run-example learning/differentiable_toppra/view_path_optimization
```

### 2. Differentiable rigid-body dynamics with APG and Grad-AdvDR (CUDA)

With the official extensions installed from source and a DexSim build supporting the
DexUni MuJoCo adjoint:

```bash
HOVER=embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover
embodichain train-rl --config "$HOVER/agents/apg.yaml"
```

Check `train/adv_dr/steps_taken` and episode return in TensorBoard
(`tensorboard --logdir outputs`).

## Where to go next

- **Tutorials**: {doc}`/tutorial/advanced/fk`, {doc}`/tutorial/advanced/dynamics`,
  and {doc}`/tutorial/rl`.
- **Overview & qualification**: {doc}`/overview/gym/differentiable_env`,
  {doc}`/overview/learning/differentiable_kinematics`,
  {doc}`/overview/rl/model_based`, {doc}`/overview/rl/adversarial_dr`, and
  [Newton differentiable qualification](../overview/sim/sim_manager/physics/newton/runtime_qualification.md#differentiable-route).
- **Examples**: `examples/learning/differentiable_fk/`,
  `examples/learning/differentiable_ik/`,
  `examples/learning/differentiable_toppra/`, and
  `examples/learning/differentiable_traj_opt/`.
- **API Reference**: {doc}`/api_reference/embodichain/embodichain.learning`
  and {doc}`/api_reference/embodichain/embodichain.compute`.
