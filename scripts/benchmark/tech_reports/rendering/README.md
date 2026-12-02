# Rendering comparisons (R-series)

The [technical report layout](../README.md) assigns experiment orchestration to
`experiments/`, engine adapters to `platforms/`, and input definitions to
`../assets/rendering/`. The [offscreen denoising benchmark](../../rendering/README.md)
covers within-engine comparisons.

## R-04 batched camera rendering

R-04 compares the native DexSim FastRT/DLSS RR SDK and Isaac Lab RTX/DLSS RR.
Both engines render on the same NVIDIA GPU in separate worker processes.

### Set up the Python environments

Use an installed DexSim SDK and an Isaac Lab EA environment with the batched
cloner, Isaac RTX renderer, and GPU PhysX interfaces. The reproducibility runs
used DexSim 0.6.1, Isaac Lab 17.0.2, Isaac Lab PhysX 6.0.0, and Isaac Sim 6.1.0.0.
Configure Isaac Sim for noninteractive, headless startup. If your Isaac Sim
installation uses this environment variable, export `OMNI_KIT_ACCEPT_EULA=YES`
after accepting the NVIDIA license terms.

From the EmbodiChain checkout root, create a Python 3.12 controller environment
or reuse one with the packages below. Replace the two SDK interpreter paths
with the paths from your installations. Run the examples in the same Bash shell.

```bash
python3.12 -m venv "$HOME/.venvs/embodichain-r04"
r04_python="$HOME/.venvs/embodichain-r04/bin/python"
"$r04_python" -m pip install numpy opencv-python-headless pillow psutil nvidia-ml-py huggingface_hub

r04_dexsim_python=/path/to/dexsim-env/bin/python
r04_isaaclab_python=/path/to/isaaclab-env/bin/python
r04=( "$r04_python" -m scripts.benchmark.tech_reports.rendering.experiments.r04_batch_rendering )
```

### Run a smoke comparison

The smoke run exercises both engines and both modes at one arena and Q2.
The first run downloads and verifies the pinned asset bundle.

```bash
r04_smoke_dir="outputs/benchmarks/r04-smoke-$(date +%Y%m%d_%H%M%S)"
"${r04[@]}" run \
  --dexsim-python "$r04_dexsim_python" \
  --isaaclab-python "$r04_isaaclab_python" \
  --arenas 1 --qualities 2 --warmup 4 --frames 16 --repeats 1 \
  --output-dir "$r04_smoke_dir"
```

A successful smoke run writes two matched pairs to `comparison.json`, one for
each mode. The same directory contains the Markdown report and worker logs.

### Run the default matrix

```bash
"${r04[@]}" run \
  --dexsim-python "$r04_dexsim_python" \
  --isaaclab-python "$r04_isaaclab_python"
```

The defaults are 1024 arenas, one 128×128 RGBD camera per arena, Q2 and Q3,
120 warmup frames, 300 timed frames, and 3 independent repeats per engine and
mode. Both the render-only and simulation modes use the same scene and physics
initialization. Simulation advances one 1/240 s PhysX step per exposure after
initialization. RR uses a 1/30 s frame interval. The single Isaac Lab atlas
admits up to 4096 cameras. Use `--scene-profile baseline` for the 35-object
control or the default `enriched` for the 39-object material scene. Use
`--gpu-id` to select the physical GPU by NVML index. The controller alternates
engine order across repeats and waits for an idle device between workers.
Each worker runs at least one untimed warmup frame. `--warmup 0` requests that
minimum, and the actual count is recorded in the worker's `result.json`.

### Inputs

The default bundle is `simulation-report-2026-10-28-r-04`. The
[input manifest](../assets/rendering/r04_preview_v4.json) pins the dataset
commit and the exact Preview V4 scene and 11 mesh digests. The runner fetches
only the indexed runtime inputs from the chosen commit, and verifies byte
sizes and SHA256 values before starting either engine.
[Published Preview V4 bundle](https://huggingface.co/datasets/DexForceAI/embodichain_reports/tree/41751f71c9d8e6f860a2b7710aa5113fd945ab2b/reports/simulation-report-2026-10-28/inputs/r-04)

Use `--offline` after populating the Hub cache at
`~/.cache/embodichain/report-assets`. If you set `--cache-dir` when downloading,
pass the same directory for the offline run. To reproduce from local inputs,
pass the directory containing `franka_workstation/` to `--asset-root` or the
pinned Preview V4 ZIP to `--asset-archive`. Both use the same digest checks.

### Measurement and evidence

One batch completes one RGBD exposure per arena. The timed stages cover
physics, render through GPU completion, and their combined frame latency.
The Isaac Lab render stage also includes CUDA conversion from linear UNORM8 to
display sRGB. Both engines take a final untimed exposure at the same physics
step for the RGBD and calibration evidence. Runtime RR checks use DexSim's
feature-ready log and Isaac Lab's renderer setting readback with completed
exposures and fallback diagnostics. Material, light, and internal shading
differences are part of the native renderer configurations.

Each execution writes `comparison.json`, per-worker configuration, raw timing,
telemetry, logs and frame arrays, matched-view images, and a Markdown report
under `outputs/benchmarks/` by default. Successful pairs require matching scene
and view identities, camera calibration and rigid body poses. The report
computes a throughput ratio for a cell after at least three complete, qualified
repeats. Short runs may provide too few samples for sampled device memory or
process RSS. A failed run retains completed samples, logs and pending cells.

The report command uses the saved run directory and works without a GPU or
either SDK. Use the smoke directory from above or the path printed by a full
run.

```bash
"${r04[@]}" report --run-dir "$r04_smoke_dir"
```

## 3D Gaussian Splatting

The [3DGS benchmark](experiments/gaussian_splatting/README.md) compares DexShop3
splatting, University of Opole splatting and HLOD, and Garden relighting. The
[pinned assets](../assets/rendering/gaussian_splatting/ASSETS.md) are hosted on
Hugging Face. The public splatting stages can run with `--no-relighting`.

From the checkout root, inspect the full matrix or run a short check with the
configured [renderer environments](experiments/gaussian_splatting/README.md#runtime-environments):

```bash
scripts/benchmark/tech_reports/rendering/experiments/gaussian_splatting/run_all.sh --dry-run
scripts/benchmark/tech_reports/rendering/experiments/gaussian_splatting/run_all.sh --quick --preview-views
```
