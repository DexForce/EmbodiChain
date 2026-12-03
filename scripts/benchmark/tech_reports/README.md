# EmbodiChain technical report benchmarks

This directory groups technical-report assets, comparison experiment scaffolds,
and shared execution/reporting designs. For existing runnable benchmarks and
CLI usage, start with the [benchmark guide](../README.md).

## Technical report comparison layout

The L/R/P/G/D families follow
[issue #679](https://github.com/DexForce/EmbodiChain/issues/679). This directory
contains the runnable R-04 and 3D Gaussian Splatting experiments,
demonstration scripts, and the layout for incremental technical-report experiments.

```text
scripts/benchmark/tech_reports/
  assets/
    README.md                 # asset ownership and publication guide
    DOWNLOAD_DESIGN.md         # proposed input download protocol
    index.json                # empty Hugging Face bootstrap index
    shared/                   # small shared inputs and asset references
    loading/                  # L-series input definitions
    rendering/                # R-series input definitions
    physics/                  # P-series input definitions
    expert_generation/        # G-series input definitions
    demonstrations/           # D-series input/evidence references
  core/                       # planned shared execution and measurement
  reporting/                  # planned offline analysis and report building
  loading/                    # L: loading, rebuild, reset comparisons
    experiments/
    platforms/
  rendering/                  # R: rendering and observation comparisons
    experiments/
    platforms/
  physics/                    # P: physical quality and qualified performance
    experiments/
    platforms/
  expert_generation/          # G: expert trajectory/data-production comparisons
    experiments/
    platforms/
  demonstrations/             # D: end-to-end evidence and result assembly
    experiments/
    platforms/
```

| Series | Comparison script owner | Input owner | Initial work |
| --- | --- | --- | --- |
| L | [loading](loading/README.md) | `assets/loading/` | One representative loading experiment. |
| R | [rendering](rendering/README.md) | `assets/rendering/` | R-04 batched camera rendering and 3D Gaussian Splatting, HLOD, and relighting. |
| P | [physics](physics/README.md) | `assets/physics/` | One representative physics experiment. |
| G | [expert_generation](expert_generation/README.md) | `assets/expert_generation/` | G-03 expert trajectory generation, then G-04. |
| D | [demonstrations](demonstrations/README.md) | `assets/demonstrations/` | D-03 assembly from existing results and evidence. |

Each family's `experiments/` holds experiment definitions, parameter matrices,
and comparison orchestration. `platforms/` holds platform-specific execution
adapters. Preserve the issue's experiment IDs in configurations and records;
use Python-compatible names for future script modules. Each platform runs in
its own process and Python environment with frozen versions, matched inputs,
and explicit comparison conditions.

The planned [core](core/README.md) owns shared run and measurement contracts.
The planned [reporting](reporting/README.md) owns simulator-free result
rebuilding. R-04 has its own isolated runner and offline report rebuilding.
Empty directories reserve space for incremental experiments.

Existing `../motion_generation/`, `../atomic_skill/`, `../rl/`,
`../task_program/`, [offscreen rendering](../rendering/README.md), and other
benchmarks keep their entry points and outputs. Reuse their domain
execution and adapt legacy results as the shared framework is implemented.
Future report templates and benchmark-skill updates belong to that work;
the existing three-table report contracts remain unchanged here.

Keep small authored input descriptions and asset references under `assets/`.
Large binary inputs live in Hugging Face or the existing asset repositories;
downloads use an external cache. Run records, images, episodes, and reports go
under `outputs/benchmarks/`, not into the source asset directories.

## Technical report assets

The [report asset guide](assets/README.md) describes the public
[DexForceAI/embodichain_reports dataset](https://huggingface.co/datasets/DexForceAI/embodichain_reports),
its directory conventions, publishing process, and empty bootstrap index.
The [download design](assets/DOWNLOAD_DESIGN.md) defines future shared
benchmark input preparation, revision pinning, cache behavior, and provenance.

R-04 prepares its pinned bundle in the experiment entry point. The asset guide
also describes the proposed general download helper and asset CLI.
