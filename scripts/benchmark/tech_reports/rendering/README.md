# Rendering comparisons (R-series)

The [technical report layout](../README.md) assigns experiment orchestration to
`experiments/`, engine adapters to `platforms/`, and input definitions to
`../assets/rendering/`. The [offscreen denoising benchmark](../../rendering/README.md)
covers within-engine comparisons.

## R-04 batched camera rendering

R-04 compares the native DexSim FastRT/DLSS RR SDK and Isaac Lab RTX/DLSS RR.
The controller and the two engine workers use separate Python environments.
The controller needs NumPy, OpenCV, Pillow, psutil, the NVML bindings
(`nvidia-ml-py`), and `huggingface_hub`. Use an independently installed DexSim SDK
and an Isaac Lab EA environment with the batched cloner, Isaac RTX renderer,
and GPU PhysX interfaces. The local qualification used DexSim 0.6.1, Isaac Lab
17.0.2, Isaac Lab PhysX 6.0.0, and Isaac Sim 6.1.0.0.

Run the source default matrix from the EmbodiChain checkout with the Isaac
Sim installation configured for headless use.

```bash
python -m scripts.benchmark.tech_reports.rendering.experiments.r04_batch_rendering run \
  --dexsim-python /path/to/dexsim-env/bin/python \
  --isaaclab-python /path/to/isaaclab-env/bin/python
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

### Inputs

The default bundle is `simulation-report-2026-10-28-r-04`. The
[input manifest](../assets/rendering/r04_preview_v4.json) pins the dataset
commit and the exact Preview V4 scene and 11 mesh digests. The runner fetches
only the indexed runtime inputs from the chosen commit, and verifies byte
sizes and SHA256 values before starting either engine.
[Published Preview V4 bundle](https://huggingface.co/datasets/DexForceAI/embodichain_reports/tree/41751f71c9d8e6f860a2b7710aa5113fd945ab2b/reports/simulation-report-2026-10-28/inputs/r-04)

Use `--offline` after populating the Hub cache, or select a cache with
`--cache-dir`. To reproduce from the original data, pass `--asset-root` pointing
to a directory containing `franka_workstation/` or pass the pinned Preview V4
ZIP to `--asset-archive`. Local inputs use the same digest checks.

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

Use the controller Python environment to rebuild the Markdown report from a
saved run directory.

```bash
python -m scripts.benchmark.tech_reports.rendering.experiments.r04_batch_rendering report \
  --run-dir outputs/benchmarks/<r04-run-directory>
```
