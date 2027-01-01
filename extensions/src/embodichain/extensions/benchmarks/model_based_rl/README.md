# Model-Based RL Benchmark

Standardized evaluation suite for EmbodiChain's **Model-Based RL** architecture across its official transition tracks (`dynamics` differentiable physics solver, `ndm` learned neural dynamics models, and `kinematics`), compared against model-free (`ppo`) baselines on identical physical scenes and acceptance tests.

## Task Taxonomy (Five Families)

Benchmark-specific tasks live inside `tasks/` (registered on demand and via `embodichain.init` so `embodichain train-rl` works directly without cluttering the product `portfolio.yaml`). Official demonstration tasks (`ForceSlide-v1`, `DiffQuadrupedTrack-v1`) remain in `embodichain.extensions.tasks` and are referenced declaratively by `suites/tasks/*.yaml`.

| Task Family | `dynamics` Track Tasks | Ownership |
| :--- | :--- | :--- |
| `balance_flight` | `DiffCartPole-v1`, `DiffCartPoleCamera-v1`, `DiffCartPoleShowcase-v1`, `DiffCartDoublePendulum-v1`, `DiffFourbarPole-v1`, `DiffArlHover-v1`, `DiffArlNav-v1` | `benchmark` |
| `locomotion` | `DiffQuadrupedTrack-v1` (`official_task`), `DiffAnt-v1`, `DiffHumanoid-v1` | mixed |
| `articulated_manipulation` | `DiffOpenArmDrawer-v1`, `DiffFrankaDrawer-v1`, `DiffSo101Keyboard-v1` | `benchmark` |
| `free_object_manipulation` | `ForceSlide-v1` (`official_task`), `DiffDexInHandCube-v1`, `DiffBimanualFlip-v1`, `DiffAllegroReorient-v1`, `DiffShadowReorient-v1`, `DiffShadowReorientCamera-v1`, `DiffShadowHandover-v1`, `DiffKukaAllegroLift-v1`, `DiffKukaAllegroLiftCamera-v1`, `DiffKukaAllegroReorient-v1`, `DiffKukaAllegroReorientCamera-v1` | mixed |
| `assembly` | `DiffPegInsert-v1` | `benchmark` |

## Built-in Suite Tiers (`dynamics` Track)

- `dynamics_smoke`: single-seed fast regression smoke across all 5 families (`32` held-out episodes, `eval_seed=777`).
- `dynamics_standard`: standard PR comparison suite (`256` held-out episodes, `eval_seed=777`, gradient audit + throughput + robustness enabled).
- `dynamics_full`: publication / release suite (`3` seeds `[11, 23, 37]`, `256` held-out episodes, all 7 metric categories enabled).
- `dynamics_isaaclab`: complete 20-task Isaac Lab differentiable physics port suite (including closed-loop four-bar swing-up), with pure-FO `shac` / `apg` recipes separated from `hybrid` (`agents/hybrid.yaml`) and opt-in dense shaping variants (`env.dense.yaml`).

## Quick Start

```bash
# Inspect registered suites, tasks, and orthogonal method specs
embodichain benchmark model-based-rl list

# Validate all suite YAML, env decoding, and paired agent configs
embodichain benchmark model-based-rl validate --suite dynamics_standard

# Run isolated subprocess training, held-out evaluation, and report generation
embodichain benchmark model-based-rl run --suite dynamics_smoke --output outputs/benchmarks/mbrl_smoke

# Run standalone VJP vs finite-difference gradient quality audit
embodichain benchmark model-based-rl audit-grad --suite dynamics_standard

# Run standalone forward / forward+backward throughput & VRAM profile
embodichain benchmark model-based-rl bench-perf --suite dynamics_standard
```

## Rigid manipulation

Run the `manipulation` suite from a source checkout with the
[differentiable manipulation examples](../../../../../../examples/learning/diff_mujoco_rl/)
and their assets installed. Its dedicated executor keeps the same DexSim
physics and control settings for APG, SHAC and PPO. Use one visible GPU
and a fresh output directory per invocation.

```bash
embodichain benchmark model-based-rl validate --suite manipulation
embodichain benchmark model-based-rl run --suite manipulation --tasks gear --methods ppo --output outputs/gear_ppo
embodichain benchmark model-based-rl run --suite manipulation --tasks pin --methods apg --eval-only --checkpoint path/to/final.pt --output outputs/pin_replay
```

Training uses seed 11. Each method runs the same 256 held-out episodes per
task using the streams in [manipulation.yaml](suites/tasks/manipulation.yaml).
Primary and strict scores use the same acceptance test. NIST reports two
populations as described below.

| Task IDs | Acceptance test |
| --- | --- |
| `gear`, `ur10e_140`, `ur10e_85`, `rizon4s`, `nut`, `automate`, `disassemble` | Original sustained assembly or disassembly check recorded at the final step |
| `forge_gear` | Safe assembly and continuous hold through step 250 followed by the full release test through step 350 |
| `forge_pin` | Terminal insertion with no overload during the episode |
| `pin`, `forge_nut` | Reference geometry at control step 149 or 449, respectively |
| `nist` | Terminal assembly check on the nine shared part presets for primary success and on all 12 presets for strict success |
| `cube` | Any hit during the valid part of an episode |
| `openarm`, `sheet` | Opposing grasp, lift and target conditions throughout the final 25 or 15 steps, respectively |

For `nist`, primary success pools 193 episodes across round and rectangular
inserts of 4, 8, 12 and 16 mm and the M16 nut. Strict success covers all 256
episodes, including the smaller nuts. Both rates are weighted by episode count.
The numerators and denominators appear in `results.json` under
`specialist_metrics`. The `forge_gear` return uses 150 controls. Its success score also covers
the hold and physical release through control 350. The reference timeout
for `pin` and `forge_nut` occurs one control before the nominal duration.
Report `reference_step` (149 or 449), `reference_nominal` (success at
150 or 450), `reference_final` (150 or 600) and `both_endpoints_safe`
separately. Earlier checkpoint metadata recorded the nominal length as
`reference_step`. The scoring masks have always used the actual timeout.

The methods match on samples and the simulated task. In particular,
`pin` PPO collects 64 controls per update and uses training-time
exploration floors, validation-based rollback and a lateral trust region.
APG and SHAC use 16 controls per update. Differences in success also
reflect these optimization choices.

The external Isaac Lab reference IDs provide context
for the task definitions. The PPO runs here train on the same DexSim task as
the analytic methods.

Replay requires exactly one task, one method and an explicit checkpoint.
The usual `results.json`, `summary.csv` and `report.md` include replay scores.
The executor reports zero new training steps for replay. The Gym-only
gradient and throughput workers do not support these tasks.

## Extending With New Tasks

1. Place new benchmark-only `DifferentiableEnv` tasks under `tasks/<family>/<task>.py` and their configs/URDFs under `tasks/configs/<family>/<task>/` (with `gym_config: ../env.yaml` in every agent recipe).
2. Add the module path to `_TASK_MODULES` in `tasks/__init__.py`.
3. Declare the task's `TaskSpec`, primary/strict physical criteria, specialist metrics, and prerequisites in `suites/tasks/<family>.yaml`.
4. Run `embodichain benchmark model-based-rl validate --suite <suite>` to verify full contract compliance.
