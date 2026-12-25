# Franka lift benchmarks with physics gradients

These state-based tasks follow [Isaac-Lift-Cable-Franka][task] and
[IsaacContrib-Lift-Cube-Franka][cube] from Isaac Lab v3.0.0 (e3f7d9ff).
The cable task uses a coupled VBD solver. The rigid task uses a differentiable
MJWarp implementation of the PhysX scene. The older sphere-chain and
continuous-gripper cube studies have different physics and evaluation rules.

## Setup

Use the DexSim developer JIT package with the GPU MuJoCo forest adjoint.
The cable path requires the updated cable solver in the !1846 worktree.
Our runs use Newton 1.8, Warp 1.17, CUDA and PyTorch. Finger-pad and table
contact detection uses Newton 1.6.1 support maps. For a runtime with a newer version
of Newton, install the geometry implementation in a separate namespace
in an empty directory. Keep the pinned package off the main import path.

```bash
export DEXSIM_NEWTON_ARTIFACT_MODE=jit
support_dir=$(mktemp -d)
python -m pip install --no-deps --target "$support_dir/pinned" newton==1.6.1
mkdir "$support_dir/newton16"
touch "$support_dir/newton16/__init__.py"
ln -s ../pinned/newton/_src "$support_dir/newton16/_src"
export PYTHONPATH="$support_dir${PYTHONPATH:+:$PYTHONPATH}"
```

The cube requires the deterministic MJWarp box SAT overlay paired with
the DexSim feature adjoint (rigid build 2c7023c6). The environment checks
this pairing at startup. The MJCF in `configs/native_lift` contains the
physics parameters derived from NVIDIA 6.2 assets, with original URLs and
hashes in `asset_sources.json`. No render assets are required.

## Matched runs

From the repository root, run each task in its corresponding environment.
Use fresh output roots. Both examples use unbounded policy means so
the absolute joint targets on the cube can reach the table.

```bash
module=examples.learning.diff_mujoco_rl.run_native_cable
common=(--num-envs 256 --eval-envs 256 --steps 4194304 --seed 11
        --horizon 16 --segment-length 16 --linear-actor --bounded-adjoint)
for method in apg no_coupling ppo
do
    python -m "$module" "${common[@]}" --method "$method" --out runs/cable
done
python -m "$module" --compare --out runs/cable --seed 11

xml=examples/learning/diff_mujoco_rl/configs/native_lift/panda_cube_firm_sat.xml
for method in apg no_transfer ppo
do
    python -m "$module" "${common[@]}" --method "$method" --out runs/cube --cube-model "$xml"
done
python -m "$module" --compare --out runs/cube --cube-model "$xml" --seed 11
```

For a launch check replace the budget with `--steps 4096 --horizon 16
--num-envs 64 --eval-envs 32 --eval-steps 12 --intervals 1`. Leave the
legacy `--capture-training` option off. It adds shaping and changes the
action-rate curriculum and evaluation stream.

### Comparing Panda drives

Use the same `--cube-drive` setting for all methods and evaluation. The
default `authored` uses the MJCF actuator definitions. The `v3_resolve`
profile includes the current arm and finger drive response and estimates
the seven joint speed limit reactions before solving contact again from
the same state. Only the corrected step advances time. Its
`legacy_resolve` counterpart uses the older drive settings on the same
geometry for checkpoint compatibility checks. The two `*_split` profiles
apply speed projection after contact and serve as diagnostic controls.
Use `--cube-drive` only with `--cube-model`. Keep results from the old
drive separate from the registered current Panda task.

## Task contracts

| Property | Cable | Cube |
|---|---|---|
| Object | Twelve 30 mm capsules of radius 5 mm, 2.3562 g per rod, with stretch, shear, bend and twist | DexCube with a 48 mm edge and 216 g mass, original hand and pad primitives, tabletop at −3 mm |
| Action | Seven targets q + 0.03 a recomputed at 120 Hz, finger one maps [−1,1] to [0,40] mm with a passive follower | Seven default angles + 0.5 a, negative finger command closes and nonnegative opens to 40 mm per finger |
| Sampling | 69 observations, 150 policy steps at 30 Hz, 16 substeps per step, 10 VBD sweeps per substep | 36 observations, 250 policy steps at 50 Hz, 2 substeps per step |
| Reward before time scaling | Reach ×1, mean height ×5, segment tracking ×5, goal hit ×20, squared action change | Reach ×1, height threshold ×15, gated coarse and fine tracking ×16 and ×5, squared action change and joint speed |
| Training schedule | Gravity ramps from −0.0001 to −9.81 by step 10,000 on reset. Action-rate coefficient changes from −0.001 to −0.1 on the first reset after step 15,000 | Both penalties change from −0.0001 to −0.1 on the first reset after step 10,000 |
| Success | Segment index 6 strictly within 5 cm of goal | Cube center above 4 cm and strictly within 5 cm of goal on the same step |
| Gradient cut | `no_coupling` blocks proxy input and lagged reaction derivatives between the two solvers | `no_transfer` blocks derivatives from the object state output to robot state and control inputs |
| Diagnostics | Simultaneous pad forces over 0.01 N and mean cable height over 5 cm | Height above 4 cm after first reaching or falling below 4 cm, to exclude spawn height |

Each sample uses the old penalty before resets. Reward is integrated using
the policy period. Success is counted once per initial scene at any valid
sample, including the terminal step. Evaluation uses full gravity and
the initial penalty coefficients. The two APG variants have identical
forward physics and observations. Both keep direct objective gradients.
The binary finger threshold has zero derivative almost everywhere.
No straight-through estimator or scripted grasp is used.

## Interpretation and limits

* APG uses a 16-step window, Adam with initial learning rate 0.0007
  and first moment coefficient 0.8, and an action-adjoint norm limit of
  0.25. Cable state adjoints share a per-world scale at each 120 Hz
  boundary. Scaling limits the largest absolute component to 32 divided
  by batch size for a batch mean. Clipping biases gradients when active.
  Check `vbd_scaled`, `vbd_nonfinite`, dropped rows and skipped updates.
* The registered Isaac Lab 3.0 Newton proxy environment runs both solvers
  with the same per-world gravity and zero rigid gravity compensation.
  We follow the runtime values even though the USD spawn configuration
  requests disabled arm gravity. Both solvers use the gravity sampled at
  that row's reset during training and −9.81 m/s² at evaluation.
* The cable arm clamps targets, caps the position component before damping
  every 1/480 s, then limits the summed drive. A hand and two pad proxies
  return wrenches with one substep of lag. The solver preserves the USD
  lengths, masses, inertias, joint anchors and stiffness for each rod.
  It recomputes table and pad contacts every substep. Normal forces act
  at the geometric witness and friction acts at the surface anchor.
  The contact feature, local anchors and normal stay fixed
  during differentiation. Contact changes can invalidate a local derivative.
  A supported height perturbation of ±0.5 µm gave a four-substep derivative
  of 0.73862 versus 0.73854 in independent Newton 1.6.1. A preloaded pad
  velocity probe gave 0.002060 s versus 0.002071 s.
  On 648 GPU states, the 95th percentile of one-step position error was
  0.060 µm. After 5 seconds on the table the mean horizontal disagreement
  across 8 scenes was 17.05 mm. CPU and GPU Newton also differed by
  12.71 mm. Compare closed-loop outcomes separately from local gradients.
* The cube uses a fixed 8 mm torsional friction coefficient in place of
  the PhysX torsional patch model. Integrators, contact impulses and
  follower transients differ. In a 63-position scripted grasp check,
  62 outcomes agreed with CPU PhysX. A single boundary disagreement
  remains. Use the same held-out actors on the reference backend to
  check transfer before interpreting a cross-solver difference.
* The final checkpoint sees an independent 256-scene holdout. Inspect
  `paired_11.json`, `test.npz`, `updates.jsonl` and each `complete.json`.
  Estimate gradient effects with matched APG ablations. A PPO comparison
  also changes the optimization method. One seed cannot measure variation
  across training seeds.

[task]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/lift/config/franka_soft/franka_cable_env_cfg.py
[cube]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/lift/config/franka/joint_pos_env_cfg.py
