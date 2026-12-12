# 3D Gaussian Splatting benchmark

The suite compares DexShop3 splatting, University of Opole splatting and
hierarchical LOD (HLOD), and five Garden relighting cases. DexSim and Genesis/Nyx
participate in splatting, with gsplat as the image reference. The Garden
comparison uses four DexSim configurations and Isaac Sim. The full matrix uses
1, 4, 16, and 32 cameras for batch rendering, with Isaac Sim capped at 16 by
default. Garden batch measurements use 640×360, and its matched visual captures
use 1920×1080. The University preview renders 32 more views for the report.

## Runtime environments

Use Linux with a supported NVIDIA driver and explicit interpreter paths.
The reference environments used gsplat 1.4.0, Genesis 1.4.5 with the Nyx plugins,
and Isaac Sim 6.2. Give DexSim (with Torch and gsplat), Genesis/Nyx, and Isaac Sim
their own environments. Install the required [tool dependencies](requirements-tools.txt)
in the controller environment selected by `DEXSIM_PYTHON`. The controller
uses NumPy and Pillow for HTML rebuilding, and the Hub SDK for asset retrieval.
See [Genesis/Nyx setup](GENESIS_RUNTIME.md) and [Isaac Sim setup](ISAACSIM_RUNTIME.md).

From the checkout root:

```bash
bench=scripts/benchmark/tech_reports/rendering/experiments/gaussian_splatting
export DEXSIM_PYTHON=/path/to/dexsim/bin/python
export GENESIS_PYTHON=/path/to/genesis-nyx/bin/python
export ISAACSIM_PYTHON=/path/to/isaacsim/bin/python

"$bench/run_all.sh" --dry-run
"$bench/run_all.sh" --no-relighting
"$bench/run_all.sh" --quick --preview-views
```

The full run and the quick run shown above include Garden by default. Authenticate
with Hugging Face for the Garden dataset and configure Isaac Sim as described
in its runtime guide. Use `--skip-isaac` to run the four DexSim relighting cases.
The launchers can also be called by absolute path from any working directory.
Explicit relative paths are resolved from the directory where you call them.
On headless hosts where DexSim's SDL video initialization needs a driver,
set `SDL_VIDEODRIVER=offscreen` for a build that supports SDL's offscreen driver.

## Assets and reports

The [asset manifest and dataset guide](../../../assets/rendering/gaussian_splatting/ASSETS.md)
describe the public splatting and private Garden bundles, input hashes, and local
overrides. The launchers resolve and verify only the inputs required by the
selected stages before launching workers.

```bash
"$bench/run_tool.sh" assets --list
"$bench/run_tool.sh" assets --asset dexshop3 opole-sh0 opole-bhatt-sh0-dynamic
"$bench/run_tool.sh" assets --verify-only
"$bench/run_all.sh" --offline
"$bench/build_report.sh" --session-dir /path/to/suite_directory
```

Runs default to `outputs/benchmarks/3dgs/` in the checkout. Set
`BENCH_OUTPUT_ROOT` to change it, or pass `--session-dir` to select a suite
directory. Each suite records `session.json`, stage `comparison.json` files,
logs, camera captures, and a self-contained `comparison.html`. The HTML builder
reads saved JSON and available captures with a CPU Python environment, including
legacy and partially completed runs. Pass `--help` to any of the five launchers
for single-stage runs, camera preparation, report merging and HTML options.
Optional OVRTX runs through the standalone Python adapter with installed bindings
or an explicit `OVRTX_SOURCE_ROOT`.
