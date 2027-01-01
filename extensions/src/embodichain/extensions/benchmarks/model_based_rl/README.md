# Model-Based RL Benchmark

Standardized evaluation suite for EmbodiChain's **Model-Based RL** architecture across its official transition tracks (`dynamics` differentiable physics solver, `ndm` learned neural dynamics models, and `kinematics`), compared against model-free (`ppo`) baselines on identical physical scenes and acceptance tests.

## Task Taxonomy (Five Families)

Benchmark-specific tasks live inside `tasks/` (registered on demand and via `embodichain.init` so `embodichain train-rl` works directly without cluttering the product `portfolio.yaml`). Official demonstration tasks (`ForceSlide-v1`, `DiffQuadrupedTrack-v1`) remain in `embodichain.extensions.tasks` and are referenced declaratively by `suites/tasks/*.yaml`.

| Task Family | `dynamics` Track Tasks | Ownership |
| :--- | :--- | :--- |
| `balance_flight` | `DiffCartPole-v1`, `DiffCartPoleCamera-v1`, `DiffCartPoleShowcase-v1`, `DiffCartDoublePendulum-v1`, `DiffFourbarPole-v1`, `DiffArlHover-v1`, `DiffArlNav-v1` | `benchmark` |
| `locomotion` | `DiffQuadrupedTrack-v1` (`official_task`), `DiffAnt-v1`, `DiffHumanoid-v1` | mixed |
| `articulated_manipulation` | `DiffOpenArmDrawer-v1`, `DiffFrankaDrawer-v1`, `DiffSo101Keyboard-v1` | `benchmark` |
| `free_object_manipulation` | `ForceSlide-v1` (`official_task`), `DiffDexInHandCube-v1`, `DiffBimanualFlip-v1`, `DiffAllegroReorient-v1`, `DiffShadowReorient-v1`, `DiffShadowReorientCamera-v1`, `DiffShadowHandover-v1`, `DiffKukaAllegroLift-v1`, `DiffKukaAllegroLiftCamera-v1`, `DiffKukaAllegroReorient-v1`, `DiffKukaAllegroReorientCamera-v1`, `DiffOpenarm-v1`, `DiffSheet-v1`, `DiffCube-v1` | mixed |
| `assembly` | `DiffPegInsert-v1`, `DiffGear-v1`, `DiffUr10e85-v1`, `DiffUr10e140-v1`, `DiffRizon4s-v1`, `DiffForgePin-v1`, `DiffAutomate-v1`, `DiffDisassemble-v1`, `DiffPin-v1`, `DiffNut-v1`, `DiffForgeNut-v1`, `DiffNist-v1`, `DiffForgeGear-v1` | `benchmark` |

## Built-in Suite Tiers (`dynamics` Track)

- `dynamics_smoke`: single-seed fast regression smoke across all 5 families (`32` held-out episodes, `eval_seed=777`).
- `dynamics_standard`: standard PR comparison suite (`256` held-out episodes, `eval_seed=777`, gradient audit + throughput + robustness enabled).
- `dynamics_full`: publication / release suite (`3` seeds `[11, 23, 37]`, `256` held-out episodes, all 7 metric categories enabled).
- `dynamics_isaaclab`: complete 20-task Isaac Lab differentiable physics port suite (including closed-loop four-bar swing-up), with pure-FO `shac` / `apg` recipes separated from `hybrid` (`agents/hybrid.yaml`) and opt-in dense shaping variants (`env.dense.yaml`).
- `manipulation` covers fifteen rigid assembly and lifting tasks with paired evaluation streams.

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

The [manipulation suite](suites/manipulation.yaml) uses the same [Gym environments](../../../../../../docs/source/api_reference/rigid_manipulation_benchmark.rst)
and agent recipes as `embodichain train-rl`. Each default method (`apg`, `shac`,
`ppo`) trains for 4,718,592 interactions with seed 11. Use `--methods ahac`
for adaptive truncation. The `shac` and `shac_eager` methods share the SHAC
recipe. The former runs with CUDA graphs and the latter runs eagerly.

The lift and pin tasks use assets bundled in the extension. The gear, nut,
NIST and AutoMate tasks also need licensed, preprocessed contact packs. Install each
pack once per user from the matching local CAD directory. The installer checks
every file against [the manifest](tasks/assembly/contact_manifest.json) and
stores verified files under `~/.cache/embodichain/model_based_rl/assembly/v1`.
No training worker needs an examples checkout. To prepare the packs from
Isaac assets in a source checkout, run `prepare_assembly.py` under
`examples/learning/diff_mujoco_rl` with the asset root containing `nist/`
and `automate/`. Then run `prepare_p0_automate.py` and `prepare_p1_surface.py`
with the same root. Set `CONTACT` to its `contact/` directory.

```bash
installer=embodichain.extensions.benchmarks.model_based_rl.tasks.assembly._contact_assets
python -m "$installer" --source "$CONTACT" --family gear
python -m "$installer" --source "$CONTACT" --family automate
python -m "$installer" --source "$CONTACT" --family nut
python -m "$installer" --source "$CONTACT" --family nist

embodichain benchmark model-based-rl validate --suite manipulation
embodichain benchmark model-based-rl run --suite manipulation --tasks gear --methods shac shac_eager --output outputs/gear
embodichain benchmark model-based-rl audit-grad --suite manipulation --tasks gear
embodichain benchmark model-based-rl bench-perf --suite manipulation --tasks gear
```

Each `run` command writes one report bundle to `--output`. Give concurrent
commands distinct output directories. Inside each bundle, runs are grouped
by task, method, seed and training fingerprint. The standard recipes evaluate
every 589,824 interactions on the validation stream. Held-out evaluation
defaults to the final checkpoint.

For a standalone Gym run from the repository root, use the same recipe for
training and checkpoint evaluation. Gym training creates a timestamped run
under `outputs/` in the working directory.

```bash
recipe=extensions/src/embodichain/extensions/benchmarks/model_based_rl/tasks/configs/assembly/diff_gear/agents/apg.yaml
embodichain train-rl --config "$recipe"
embodichain eval-policy --config "$recipe" --checkpoint path/to/checkpoint.pt --seed 810036 --num-envs 256 --episodes 256 --episode-allocation balanced
```

Use `--eval-only` to rescore existing runs under `--output`. Add `--checkpoint`
to evaluate a separate Gym checkpoint with its matching task and method recipe.
Select exactly one task, method and seed for that file. External evaluations
record zero new training steps in the standard results and leave the local
training checkpoints intact.

```bash
embodichain benchmark model-based-rl run --suite manipulation --tasks gear --methods apg --eval-only --checkpoint path/to/checkpoint.pt --output outputs/gear_replay
```

Each method scores one held-out episode per environment in a single batch of
256. Changing `--eval-envs` or `--eval-episodes` can change the sampled cases.
A task's `eval_seed` and `val_seed` in the [registry](suites/tasks/manipulation.yaml)
override the suite defaults for held-out and in-training evaluation, respectively.
Validation uses 610034 except for Cube, which uses 1500100. Evaluation runs
with the full task difficulty on environments with a training curriculum.

| Task IDs | Held-out seed | Acceptance test |
| --- | ---: | --- |
| `gear`, `ur10e_140`, `ur10e_85`, `rizon4s` | 810036 | Sustained assembly through the final step with the absolute angle check |
| `forge_pin` | 810036 | Terminal insertion with no overload during the episode |
| `automate`, `disassemble` | 2100122 | Sustained assembly or disassembly through the final step |
| `openarm`, `sheet` | 810036 | Opposing grasp, lift and target conditions throughout the final 25 or 15 steps, respectively |
| `cube` | 1500128 | Any valid hit during the episode |
| `pin` | 2600122 | Shaft base inside the Factory tolerance at step 149 of 150 |
| `nut` | 2100122 | Final eight steps of seated engagement |
| `forge_nut` | 2600122 | Factory alignment and yaw at step 449, with extended hold reported separately |
| `nist` | 810036 | Final eight steps of seated engagement across all 12 part types |
| `forge_gear` | 1400127 | Load-limited hold through step 250 followed by 100 steps of released seating |

The pin task randomizes sliding friction during training and evaluates at
nominal friction. A lip contact estimate uses the location and normal of the
contact point. It does not enter the Factory criterion. FORGE gear integrates
at 1 ms throughout. Training includes the first 100 ms of opening. Evaluation
checks the full second of release, including finger separation, load support,
alignment and stability. The legacy example's finer opening substeps are not
part of this solver configuration.

The primary rate uses the terminal `info["success"]` flag for each scored
episode. The strict rate checks the registered criterion on the corresponding
trace. Both rates use the same physical acceptance test in this suite.
Gear phase equivalence and reference criteria are separate diagnostics.

## Extending With New Tasks

1. Place new benchmark-only `DifferentiableEnv` tasks under `tasks/<family>/<task>.py` and their configs/URDFs under `tasks/configs/<family>/<task>/` (with `gym_config: ../env.yaml` in every agent recipe).
2. Add the module path to `_TASK_MODULES` in `tasks/__init__.py`.
3. Declare the task's `TaskSpec`, primary/strict physical criteria, specialist metrics, and prerequisites in `suites/tasks/<family>.yaml`.
4. Run `embodichain benchmark model-based-rl validate --suite <suite>` to verify full contract compliance.
