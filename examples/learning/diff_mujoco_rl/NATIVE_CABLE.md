# Franka cable lift with differentiable rigid–cable coupling

The `run_native_cable` example ports the joint-control, state-observation
variant of [Isaac-Lift-Cable-Franka][task] from Isaac Lab v3.0.0. The
historical `cable` configuration uses a different object and success
criterion. Keep its checkpoints and results separate.

## Setup

Use the developer JIT build of DexSim containing `CableVBD` (DexSim !1846, based on !1815) and the GPU
MuJoCo forest adjoint. Set `DEXSIM_NEWTON_ARTIFACT_MODE=jit` before
importing DexSim. The development runs used Newton 1.8, MuJoCo 3.17,
Warp 1.17 and PyTorch on CUDA. The rigid and cable models are constructed
from physical constants. No render assets or Isaac Sim process are required.

From the repository root, run the three commands in separate processes.
Use a fresh output root for each study. Use the final command once all
three runs have completed.

```bash
export DEXSIM_NEWTON_ARTIFACT_MODE=jit
module=examples.learning.diff_mujoco_rl.run_native_cable
for method in apg no_coupling ppo
do
    python -m "$module" --method "$method" --out runs/cable \
        --num-envs 256 --seed 11 --steps 4194304 --horizon 16 \
        --segment-length 2 --eval-envs 256
done
python -m "$module" --compare --out runs/cable --seed 11
```

For a launch check set `--steps 512 --horizon 16 --num-envs 16 --eval-envs 8
--eval-steps 5 --intervals 1`. The result records flag this as a smoke run.

## Physical and evaluation contract

| Item | Definition |
|---|---|
| Object | Twelve 30 mm capsule segments of radius 5 mm, with stretch, shear, bend and twist. Each segment has mass 2.3562 g. Initial centers follow a straight line along world X. |
| Control | Seven relative joint targets `q + 0.03 a` and one finger target in [0, 40] mm with a passive follower. Targets refresh four times per 30 Hz policy action, with four 1/480 s solver steps per refresh. |
| Coupling | The palm and two finger proxies participate in ten VBD sweeps. The next rigid step receives cable contact forces and torques. Proxy pose history and lagged wrenches reset per row. |
| Observation | 69 values covering joint positions and velocities, twelve segment centers, target xyz + xyzw and the previous action. |
| Reward | The original reach, mean height, goal tracking, hit and action-rate terms, multiplied by the policy period. Training ramps gravity through step 10,000 and updates the action-rate weight on the first reset after step 15,000. |
| Score | At least one distance strictly below 0.05 m between segment index 6 and the commanded goal within the first episode, including its terminal observation. The episode lasts at most 150 actions. Evaluation uses full gravity. |
| Diagnostics | Per-substep bilateral pad forces over 0.01 N and mean cable height above 5 cm. Report separately from goal success. |
| Comparison | APG and `no_coupling` differ only in the two gradient edges between the articulated arm and the VBD subsystem. Both retain direct reward gradients, observations and the same lagged physical feedback. PPO supplies the model-free comparison. |

All methods share the same budget, actor initialization and reset distribution.
Validation and final evaluation use independent streams. Check `paired_11.json`,
`test.npz`, `updates.jsonl` and each run's `complete.json`. Compare the two
APG variants to isolate the coupling derivatives. An APG–PPO difference alone
does not identify their contribution. One training seed measures one run.

## Validation and limits

The independent reference used Newton 1.6.1, the [Franka soft-object
preset][preset] and the imported USD cable. The task code was checked
against the original observation, termination, reward and hit functions.
The physical port uses analytic contact witnesses. Near-parallel face
manifolds, contact normals and surface moment arms can differ from
Newton's convex narrow phase. The table is finite. Finger box contacts use
its upper surface. The solver supports the specified rod and proxy subset,
without general triangle-mesh, cloth or tetrahedron adjoints.

A segment-six height perturbation of ±0.5 µm under table support gave a
four-substep height derivative of 0.73862, compared with 0.73854 in the
independent CPU solve. On a separate preloaded fixture, the first-substep
derivative of height with respect to common finger vertical velocity was
0.002060 s, versus 0.002071 s. These are local derivatives. A change in
normal damping, the Coulomb projection or contact topology can make a
finite perturbation leave the differentiated branch.

An initial 16-action gradient window produced nonfinite gradients on 4 of
128 preloaded scenes. A four-action window still produced large outliers.
The two-action window retains 32 physical steps and accumulates eight
segments per update. Inspect dropped rows, clipping and skipped updates
alongside the evaluation results.

[task]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/lift/config/franka_soft/franka_cable_env_cfg.py
[preset]: https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/lift/config/franka_soft/franka_soft_env_cfg.py
