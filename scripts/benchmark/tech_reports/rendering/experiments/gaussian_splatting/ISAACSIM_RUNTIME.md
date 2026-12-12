# Isaac Sim runtime for the 3DGS benchmark

Use Isaac Sim **6.2.0.0** with **Python 3.12**. This is the Isaac Sim version
required by Isaac Lab 3.0. The benchmark uses `SimulationApp` and the native
RTX ParticleField renderer; EmbodiChain and Isaac Lab are not imported.

IsaacSim uses its full native GI and emissive mesh-lighting profile beside
Hybrid-Raytracing and Raytrace with/without Gaussian indirect lighting. It is
excluded from splatting comparisons.
All five relighting cases use DLSS-RR/DLAA and native display sRGB output.
Shadow controls stay enabled; only Gaussian indirect lighting varies in DexSim.

Launch with `run_benchmark.sh --comparison relighting`. The bundled
`GardenSHDiffuse.mdl` supplies diffuse shading and the rig's shared 0.1 ambient
fill, independently of traced GI. `--isaac-relighting-mdl PATH` (or
`ISAAC_RELIGHTING_MDL`) can override this shader; a legacy
`ParticleFieldSHDiffuse.mdl` override requires zero ambient in the rig.
The default generated Garden uses the shared
foliage lights and eight moving/rotating material props. Both workers apply the
same asset transform and animation timestamps.

The camera pose/lens and two light transforms come from the loaded Blender 5.3
scene, with the approved fixed bush-light displacement. IsaacSim retains scene
intensities 90/54; all DexSim cases now use 25/25. These native numeric inputs
have not been physically calibrated across engines.
OmniPBR emission is authored as π times the shared radiance intensity to convert
to MDL diffuse radiant exitance. Earlier linear-output captures use different
lighting/output conventions and remain separate from the current preset.

The worker requests native display-encoded `LdrColor`, as in the working OVRTX
reference. It validates RGBA8 and saves RGB bytes without another sRGB transfer.
It explicitly sets `/rtx/post/tonemap/op=3` (Modified Reinhard) and
`/rtx/post/tonemap/enableSrgbToGamma=True`. RenderProduct USD attributes use
`omni:rtx:post:tonemap:operator="modifiedReinhard"`, `enableSrgbToGamma=True` and
`colorMode="sRGBLinear"`, matching the native schema bundled with OVRTX.
Native curve defaults are white scale 40.2 and max white luminance 10.
The archived sRGB check used Linear (operator 1); operator 0 bypassed the display
transfer even when the annotator was `LdrColor`. Old captures are preserved.
The controls are documented in the [NVIDIA renderer settings](https://docs.omniverse.nvidia.com/kit/docs/omni_replicator/1.12.16/source/extensions/omni.replicator.core/docs/API.html).
Camera exposure is explicitly neutral (EV 0, f/1, ISO 100, time 1, responsivity 1),
as in the working Garden reference. Kit's default f/5 and 1/50 s strongly attenuate
linear HDR readback. These parameters are recorded; no per-image fitting is used.

Next-run RTPT defaults use eight path bounces, no extra specular/transmissive bounces and
`rtpt:ris:meshLights=True`, with one sample per pixel and DLSS-RR/DLAA. The normal
radiance and many-light caches remain enabled. The old two-bounce cap disabled
indirect diffuse; old direct-only captures are retained under their own profile
and are not resumed as full-effects IsaacSim results. Lights request shadows and the Gaussian
field sets `primvars:doNotCastShadows=False`, enabling casting onto other scene
geometry and itself. Native tiled batches
and the independent-RenderProduct diagnostic remain
available. Measured unsupported/failed cases and capacity skips are retained;
32 cameras remain excluded on this host unless explicitly overridden.
Memory prediction and free-VRAM admission checks apply only to IsaacSim.

An optional `--verify-isaac-emissive-transport` check uses fresh independent
renderer processes after the benchmark. Point lights, ambient fill, bloom and
lighting caches are disabled, with final mesh poses fixed. Only emission changes
between native `HdrColor`/`LdrColor` controls. The HDR signal is measured on
Gaussian grass outside conservative mesh bounds, distinguishing surface
illumination from a glowing mesh or post-processing bloom. Fresh scenes avoid
the lighting carryover seen in the earlier same-session toggle check.

The current verification report retains the already-started six-bounce run.
It measured mean linear grass luminance from 0.0000153 (emission off) to 0.03645
(on), with all 4,466 selected grass pixels brightening. The new 8-bounce defaults
and separate 1920×1080 unmeasured quality pass are saved for the next requested run.

Set `ISAACSIM_PYTHON` to the Python 3.12 interpreter in an isolated Isaac Sim
environment:

```bash
uv venv --python 3.12 --seed ~/.cache/3dgs-benchmark/isaacsim-6.2
uv pip install --python ~/.cache/3dgs-benchmark/isaacsim-6.2/bin/python \
  'isaacsim==6.2.0.0' nvidia-ml-py \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
```

For the minimal renderer environment, add the official core and app extension
bundles without their unrelated robotics Python dependencies:

```bash
uv pip install --python ~/.cache/3dgs-benchmark/isaacsim-6.2/bin/python \
  --no-deps isaacsim-core==6.2.0.0 isaacsim-app==6.2.0.0 \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
```

This intentionally provides a rendering environment rather than the full core
physics/robotics dependency closure. To use those APIs, install the full
`isaacsim[all,extscache]==6.2.0.0` distribution instead.

`isaacsim_render.kit` enables only the Isaac SimulationApp launcher, USD, RTX,
viewport, and Replicator render-product dependencies. It avoids unrelated
robotics/physics Python packages. Kit resolves its compatible extensions through
NVIDIA's extension registry and reuses the standard Omniverse extension cache.
The experience disables registry cache pruning to preserve other installed
runtimes' cached extensions.
The full `isaacsim[all,extscache]` distribution can provide these dependencies
offline. The worker records the experience SHA and enabled extension identifiers.

The worker accepts a raw Gaussian PLY and authors a native
`ParticleField3DGaussianSplat` in memory. Isaac Sim 6.2 registers this through
its native `omni.usd.schema.usd_particle_field` resource schema (USD 25.11), so
the worker authors its registered typed attributes rather than assuming a
Python `UsdVol` wrapper is available. It uses the PLY's SH degree,
activated scale/opacity, and normalized quaternion attributes. USD camera poses
and apertures are computed from the same viewport JSON used by DexSim.

For batches, use `--batch-api tiled`: the public
`rep.create.render_product_tiled` packs the ordered cameras into one render
product. At 32 cameras, its atlas is 3840 × 2262 (6 × 6 tiles, with 4 padding
tiles excluded from captures and quality metrics). `--batch-api render-products`
retains the separately measured independent-product diagnostic. Every row records
`batch_api_mode`, the native API, product count, and actual tile layout.

One blocking `rep.orchestrator.step` renders the attached product(s). The samples
exclude PLY decoding, startup, USD authoring, warmup, and CPU RGB readback.
Those setup costs are recorded separately.
Multi-tick rendering is disabled for this plain USD benchmark: there is no
physics simulation publishing `/ExternalSimulationTime`, and all views must
render on the same tick. Annotators retain CUDA buffers during timing; a single CPU readback occurs
afterward. All camera RGB layers are captured after timing and validated for shape,
finiteness and scene signal, then embedded for visual review.

The RTX row is labelled `engine-composition`: `RealTimePathTracing` uses native
resolution DLAA and mandatory DLSS Ray Reconstruction. Frame generation and eco
mode are disabled, and the background is explicitly black. Relit ParticleField output uses the scene-light color path. Linear HDR readback
bypasses display encoding in the exported data. The selected output settings and material hash
are recorded alongside FPS, batch latency and peak VRAM. No reference-image
quality score is reported.

References:

- [Isaac Lab 3.0 installation](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/setup/installation/index.html)
- [Isaac Sim Python environment installation](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html)
- [Native ParticleField rendering and color semantics](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/particle-fields.html)
- [RTX real-time rendering and DLAA](https://docs.omniverse.nvidia.com/materials-and-rendering/latest/rtx-renderer_rt.html)

After extensions have been installed once, use `--offline-extensions` or set
`ISAACSIM_OFFLINE_EXTENSIONS=1` to forbid registry downloads during the benchmark.
The worker writes JSON before `SimulationApp.close()` because Isaac Sim 6.2
fast shutdown terminates the process; failures retain a nonzero exit status.

Noninteractive runs require `OMNI_KIT_ACCEPT_EULA=YES` after accepting NVIDIA's
Isaac Sim terms. The parent benchmark passes this environment variable through.

Historical emissive reports (not relighting measurements) use `dexshop3.ply`, SH3, the shared viewport JSON,
640 × 377 pixels, 64 warmup frames, 120 measured frames, and three independent
process repeats for 1, 4, 16, and 32 cameras. Both native API modes completed
all 24 gsplat/Isaac Sim cells. The recommended tiled report is
`results/isaac-tiled-20261027/comparison.html`; the independent-product diagnostic
is `results/isaac-final-20261027/comparison.html`. The tiled report retains
per-camera PSNR/SSIM, raw timing samples, sampled process VRAM peaks, exact
package/extension versions, camera/PLY hashes, and atlas layout.
