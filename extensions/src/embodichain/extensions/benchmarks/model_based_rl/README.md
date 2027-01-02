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

## Extending With New Tasks

1. Place new benchmark-only `DifferentiableEnv` tasks under `tasks/<family>/<task>.py` and their configs/URDFs under `tasks/configs/<family>/<task>/` (with `gym_config: ../env.yaml` in every agent recipe).
2. Add the module path to `_TASK_MODULES` in `tasks/__init__.py`.
3. Declare the task's `TaskSpec`, primary/strict physical criteria, specialist metrics, and prerequisites in `suites/tasks/<family>.yaml`.
4. Run `embodichain benchmark model-based-rl validate --suite <suite>` to verify full contract compliance.

## Plot saved learning curves

```bash
embodichain benchmark model-based-rl plot --input outputs/benchmarks/mbrl_smoke/results.json
```

Install Matplotlib for this subcommand (`python -m pip install matplotlib`).
The plotter reads `runs[].eval_history` offline. Each task gets one figure
in the adjacent `curves/` directory. Use `--output DIR` and
`--format png|pdf|svg` to change the destination or file format.

Each line represents a method and seed. The two panels use the same success
scale and show training transitions and elapsed training seconds respectively.
A dashed line marks a shared threshold when recorded. A diamond marks an
explicit validation stop. Every line ends at its last measured checkpoint.
A missing timestamp leaves a gap. A missing history contributes no line.
Final held-out scores stay in the report and never extend the validation curve.
