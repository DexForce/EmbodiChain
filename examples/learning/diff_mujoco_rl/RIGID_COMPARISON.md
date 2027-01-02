# Rigid manipulation comparison

For the current 15 rigid tasks use the [Gym manipulation suite](../../../extensions/src/embodichain/extensions/benchmarks/model_based_rl/README.md#rigid-manipulation).
It runs APG, SHAC and PPO through the standard trainer. The examples below
retain the older research protocols for archived runs and Isaac Lab comparisons.
Their solver overlays and checkpoints are specific to those protocols.

Historical results and the
older in-engine PPO runs remain separate in [REPRODUCE.md](REPRODUCE.md).
Training uses seed 11 and starts from scratch. Each task and method has a
budget of 4,718,592 transitions, the first multiple of 98,304 and 524,288
above the historical 4,194,304 steps. Report actual counts and elapsed times
from the trainer alongside this budget.

| Arm | Python environment | Objective |
|---|---|---|
| `apg` | EmbodiChain with DexSim | Full differentiable objective |
| `shac` | Same as APG | Same objective with a critic bootstrap |
| `ppo_original` | Isaac Lab 3.0.0 | Registered reward, with the plate exception below |
| `ppo_adapted` | Same as original PPO | Only terms that can be computed from the unchanged task state |

The APG and SHAC runs use the same control settings, including C0 for pin,
FORGE gear and FORGE nut. Both use a fixed update budget. See the engine
and asset preparation in [REPRODUCE.md](REPRODUCE.md). Use a separate
interpreter for Isaac Lab with the registered RL-Games or RSL-RL backend
and the appropriate simulator and asset dependencies installed.

## Run one task

Set `EC_PY` and `LAB_PY` to the two Python executables and `OUTPUT` to a
fresh output root. Run from the repository root. Omit `--run` to inspect
the job arguments without creating a training directory. Each job needs a
single free GPU and its own output directory. The selected device becomes
CUDA device 0 in that process.

```bash
entry=examples/learning/diff_mujoco_rl/run_rigid_comparison.py
CUDA_VISIBLE_DEVICES=1 "$EC_PY" "$entry" gear apg --out "$OUTPUT" --run
CUDA_VISIBLE_DEVICES=1 "$EC_PY" "$entry" gear shac --out "$OUTPUT" --run
CUDA_VISIBLE_DEVICES=2 "$LAB_PY" "$entry" gear ppo_original --out "$OUTPUT" --run
CUDA_VISIBLE_DEVICES=2 "$LAB_PY" "$entry" gear ppo_adapted --out "$OUTPUT" --run
```

The run directory contains `job.json` and the selected trainer's outputs.
Check the final checkpoint and the actual update count before scoring.
A configuration check or a job description alone supplies no scores.

## Scope and interpretation

* [Reward mapping](isaaclab_reward_map.json) lists the source, retained
  terms, omissions and limitations per task. The two PPO jobs share the
  registered environment, observations, physics, reset logic and success
  checks. The adapted run overrides the scalar training reward. The native
  reward implementation still maintains diagnostics and curriculum state.
  Use the reward received by the learner when plotting training return.
* The 15 tasks yield 30 differentiable runs and 46 Isaac Lab jobs. For each
  NIST PPO arm, run `nist` separately with `--part` set to each of
  `rod_insert_{4,8,12,16}mm`, `peg_insert_{4,8,12,16}mm` and
  `nut_thread_m16`. Each preset gets 524,288 transitions. The differentiable
  model uses its existing 12-part mixed batch. Restrict comparisons to the
  nine shared presets and report sample counts for each. Shared and
  separate policies differ in their training distributions.
* The Franka cube already uses the original reward. Both PPO arms test
  consistency. For the plate both use the same custom 68 × 42 × 6 mm, 52 g
  object in Franka Lift. Its reference reward comes from cube lifting.
* AutoMate disassembly uses scripted actions and zero original reward.
  Treat it as a control for the pipeline. The upstream task does not
  measure learned disassembly. Do not label a missing score as zero.
* Keep additional DexSim safety or release tests separate from native
  success checks in Isaac Lab. Cross-engine comparisons also change the
  physical model, controller or state representation. They cannot isolate
  the causal benefit of a force gradient.
