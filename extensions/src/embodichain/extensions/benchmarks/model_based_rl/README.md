# Model-Based RL Benchmark

Standardized evaluation suite for EmbodiChain's **Model-Based RL** architecture across its official transition tracks (`dynamics` differentiable physics solver, `ndm` learned neural dynamics models, and `kinematics`), compared against model-free (`ppo`) baselines on identical physical scenes and acceptance tests.

## Task Taxonomy (Five Families)

Benchmark-specific tasks live inside `tasks/` (registered on demand and via `embodichain.init` so `embodichain train-rl` works directly without cluttering the product `portfolio.yaml`). Official demonstration tasks (`ForceSlide-v1`, `DiffQuadrupedTrack-v1`) remain in `embodichain.extensions.tasks` and are referenced declaratively by `suites/tasks/*.yaml`.

| Task Family | Initial `dynamics` Track Tasks | Ownership |
| :--- | :--- | :--- |
| `balance_flight` | `DiffCartPole-v1` | `benchmark` |
| `locomotion` | `DiffQuadrupedTrack-v1` | `official_task` |
| `articulated_manipulation` | `DiffOpenArmDrawer-v1` | `benchmark` |
| `free_object_manipulation` | `ForceSlide-v1` (`official_task`), `DiffDexInHandCube-v1`, `DiffBimanualFlip-v1` | mixed |
| `assembly` | `DiffPegInsert-v1` | `benchmark` |

## Built-in Suite Tiers (`dynamics` Track)

- `dynamics_smoke`: single-seed fast regression smoke across all 5 families (`32` held-out episodes, `eval_seed=777`).
- `dynamics_standard`: standard PR comparison suite (`256` held-out episodes, `eval_seed=777`, gradient audit + throughput + robustness enabled).
- `dynamics_full`: publication / release suite (`3` seeds `[11, 23, 37]`, `256` held-out episodes, all 7 metric categories enabled).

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

The suite fixes training seed 11 and scores 256 held-out episodes per task.
The task declarations in [manipulation.yaml](suites/tasks/manipulation.yaml)
specify the evaluation seeds. Primary and strict scores use the same task
criterion. Gear, nut and AutoMate use the original terminal assembly check.
Pin uses the reference timeout check at control step 149. Cube counts any
hit during the valid part of an episode. Reference geometry metrics, when
available, appear separately under `specialist_metrics`.

Replay requires exactly one task, one method and an explicit checkpoint.
The usual `results.json`, `summary.csv` and `report.md` include replay scores.
The executor reports zero new training steps for replay. The Gym-only
gradient and throughput workers do not support these tasks.

## Extending With New Tasks

1. Place new benchmark-only `DifferentiableEnv` tasks under `tasks/<family>/<task>.py` and their configs/URDFs under `tasks/configs/<family>/<task>/` (with `gym_config: ../env.yaml` in every agent recipe).
2. Add the module path to `_TASK_MODULES` in `tasks/__init__.py`.
3. Declare the task's `TaskSpec`, primary/strict physical criteria, specialist metrics, and prerequisites in `suites/tasks/<family>.yaml`.
4. Run `embodichain benchmark model-based-rl validate --suite <suite>` to verify full contract compliance.
