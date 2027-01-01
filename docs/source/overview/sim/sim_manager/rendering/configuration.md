# Rendering Configuration

The {class}`~embodichain.lab.sim.cfg.RenderCfg` class controls the renderer,
ray-tracing sample count, scoped denoising/reconstruction, tone mapping, DLSS,
path-depth limits, and NRD settings used by
{class}`~embodichain.lab.sim.sim_manager.SimulationManager`.

## Core options

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `renderer` | `str` | `"auto"` | Startup renderer. Choose `auto`, `no-render`, `hybrid`, `fast-rt`, or `rt`. |
| `offline_lobe_sampling` | `str` | `"legacy"` | Select `legacy`, `energy` or `mixture` on eligible opaque glTF surfaces in OfflineRT RAW or OptiX mode. |
| `optix_temporal_mode` | `str` | `"disabled"` | OfflineRT OptiX temporal denoising motion guide mode (`disabled`, `camera`, or `surface`; requires DexSim 0.7.1+ and one offscreen camera per group). |
| `offscreen_renderer` | `str` or `None` | `None` | Start cameras with `fast-rt` or `rt` independently of the window. Omit to follow the window. |
| `pipeline_residency` | `str` or `None` | `None` | Unified pipeline policy for `fast-rt` and `rt`. See {doc}`pipelines`. |
| `spp` | `int` | `1` | Samples per pixel for ray-traced rendering. Must be at least `1`. |
| `min_bounces` | `int` | `4` | Path depth at which Russian Roulette may start terminating rays. Must be non-negative. |
| `max_bounces` | `int` | `8` | Maximum traced path depth, counting the primary segment. Must be positive and at least `min_bounces`. |
| `denoising` | `DenoisingCfg` | `DenoisingCfg()` | Independent `window`/`offscreen` choices: `off`, `optix`, `dlss`, or `nrd`. |
| `tone_mapping_enabled` | `bool` | `False` | Apply the selected tone curve to RGB output. |
| `tone_mapping_type` | `str` | `"modified-reinhard"` | Choose `modified-reinhard`, `aces`, `agx`, or `agx-medium-high-contrast` for HDR RGB (`agx*` requires DexSim 0.7.1+; bypassed by standalone NRD). |
| `tone_mapping_exposure` | `float` | `1.0` | Fixed linear exposure multiplier used before tone mapping. |
| `dlss` | `DLSSCfg` | `DLSSCfg()` | NVIDIA DLSS settings. See {doc}`dlss`. |
| `nrd` | `NRDCfg` | `NRDCfg()` | NVIDIA NRD settings for the public `nrd` path. |
| `gaussian` | `GaussianRenderCfg` | `GaussianRenderCfg()` | Native Gaussian composition. Enable it before World construction. |

The public `dlss` path maps to DexSim `DLSS_RR`; the public `nrd` path maps to
standalone DexSim `NRD_RELAX`. Tone mapping affects RGB output only; depth,
segmentation masks, normals, and position buffers remain unchanged.

Bounce limits are validated at construction and again before conversion to
DexSim's `WorldConfig`, including after mutable config edits. A ray can end on
a miss or absorption before `min_bounces`; that setting controls the start of
random path termination rather than guaranteeing a path length. The primary
segment has depth zero. The defaults preserve DexSim's existing path budget.

NRD's indirect-lighting budget remains controlled by
{attr}`~embodichain.lab.sim.cfg.NRDCfg.max_indirect_bounces`; `max_bounces`
also bounds NRD transparent continuations. Matching the two general bounce
limits across denoising modes does not make their light-transport budgets
identical.

## Renderer selection

For state-based RL, use `RenderCfg(renderer="no-render")` with
`SimulationManagerCfg(headless=True)`. This selects DexSim's `Renderer.NORENDER`
backend. EmbodiChain skips background, light and visual-material creation,
retains physical ground, and skips Newton render-state publication.
Native cameras and windows require `hybrid`, `fast-rt`, or `rt`.
`headless=True` with a native renderer keeps offscreen rendering available.

All native renderers (including offscreen camera rendering with
`headless=True`) initialize DexSim's Vulkan backend and require a native Linux
NVIDIA Vulkan 1.3+ ICD matching the visible CUDA device UUID. WSL2 and Docker
Desktop on Windows do not satisfy this requirement and are limited to
`renderer="no-render"`; see {ref}`vulkan-and-wsl2` for the full Vulkan device
matching and extension requirements.

Policy evaluation accepts `--renderer no-render`. For visual evaluation of a
NoRender checkpoint, `--viewer` selects Hybrid by default.

With `renderer="auto"`, a headless Gym environment can select NoRender when
it has no cameras, visualization, recording, or other declared native render
demand. When a fresh `run-task` launch needs native rendering, its automatic
preference is FastRT. Standalone simulations default to the GPU-based choices
below when selecting a native renderer for a fresh process.

| GPU class | Examples | Selected renderer |
| :--- | :--- | :--- |
| RTX-series consumer/workstation GPUs | RTX 4090, RTX 6000 Ada | `hybrid` |
| Datacenter accelerators | A100, A800, H100, H800, H200, H20 | `fast-rt` |
| No CUDA device or unknown GPU | — | `hybrid` |

An explicit renderer takes precedence over automatic selection. Set a default
for `auto` with `SimulationManager.set_default_renderer()` before constructing
the first manager. In an initialized process, `auto` normally reuses the
native startup renderer. To change the process renderer, start a fresh
Python process.

```python
from embodichain.lab.sim import SimulationManager

SimulationManager.set_default_renderer("auto")
SimulationManager.set_default_renderer("fast-rt")
```

## Configuration example

```python
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, DenoisingCfg, RenderCfg

sim_config = SimulationManagerCfg(
    physics_cfg=NewtonPhysicsCfg(),
    render_cfg=RenderCfg(
        renderer="fast-rt",
        spp=4,
        min_bounces=1,
        max_bounces=4,
        denoising=DenoisingCfg(window="dlss", offscreen="nrd"),
        tone_mapping_enabled=True,
        tone_mapping_exposure=1.0,
    )
)
```

For DLSS-specific settings, see {doc}`dlss`.

## Gaussian composition

Use `RenderCfg.for_gaussian()` in Python or `render_cfg.preset: gaussian` in
Gym YAML to enable native Gaussian rendering before loading assets.
{class}`~embodichain.lab.sim.cfg.GaussianRenderCfg` selects:

- `approach`: `"splatting"` (CUDA Gaussian rasterization, default),
  `"hybrid_ray_tracing"` (rasterized primary splats with OptiX secondary
  proxies), or `"ray_tracing"` (volume ray-traced Gaussian emission/extinction).
- `shading_mode`: `"captured_sh"` (default) or `"approximate_lambert"` (RTX
  direct-light relighting, optionally paired with `indirect_lighting_enabled=True`
  and `relighting_*` / `proxy_*` / bounce controls).
- `depth_opacity_threshold`: cumulative opacity threshold in `(0, 1 - 1e-4]`
  (default `0.5`) selecting published Gaussian view-Z depth, world-space
  normals, and Entity IDs.
- `min_projected_radius_px`: non-negative screen-space radius culling threshold
  in pixels for small splats.
- `capture_memory_limit_bytes`: per-device native budget for differentiable
  CUDA Gaussian capture via `SimulationManager.bind_gaussian_capture()` and
  `bind_gaussian_poses()` (`approach="splatting"`).

```python
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import DefaultPhysicsCfg, GaussianRenderCfg, RenderCfg

# Hybrid RTX relighting with indirect lighting and FastRT + DLSS RR defaults
sim_config = SimulationManagerCfg(
    physics_cfg=DefaultPhysicsCfg(),  # USD Gaussian references require Default.
    render_cfg=RenderCfg.for_gaussian(
        spp=16,
        gaussian=GaussianRenderCfg(
            enabled=True,
            approach="hybrid_ray_tracing",
            shading_mode="approximate_lambert",
            indirect_lighting_enabled=True,
        ),
    )
)
```

For `approach="splatting"`, the preset selects Hybrid with `off` denoising for
the window and `optix` for offscreen targets. For RTX approaches
(`"hybrid_ray_tracing"` / `"ray_tracing"`), the preset selects FastRT with
`off` window denoising and `dlss` offscreen Ray Reconstruction; RTX approaches
require flat uncompressed `.ply` assets with `lod_mode="disabled"`, reject
standalone NRD, and reject `optix` on Hybrid. Native USD Gaussian
references work on Hybrid, FastRT, and OfflineRT with Default physics.

For display-referred captures such as SuperSplat or Inria PLYs, set
`gaussian.apply_display_srgb: false` to avoid a second sRGB transfer. The
transfer covers the whole ray-traced RGB frame, including meshes, when
Gaussian composition is enabled. Choose the HDR tone curve independently.
Run `examples/sim/gaussian_rendering_showcase.py` for an end-to-end visual
walkthrough of RTX relighting, geometry outputs, sort modes, and differentiable
capture. See {doc}`../../sim_visual_object` for scene loading, camera sort
modes, and supported camera outputs.

## Native window capture

When a native window opens, `SimulationManager` registers the **C** hotkey by
default. It saves one PNG under `outputs/images` using the current viewer
pose. Configure the control next to the recording and camera-pose settings:

```python
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, WindowCaptureCfg

sim_config = SimulationManagerCfg(
    physics_cfg=NewtonPhysicsCfg(),
    window_capture=WindowCaptureCfg(
        enable_hotkey=True,
        hotkey="c",
        save_path="outputs/images/debug_view.png",
    )
)
```

The programmatic `sim.capture_window(save_path=...)` method returns an owned
`uint8` image array. DexSim's native frame is used when available; Hybrid and
Fast-RT builds without native CPU readback use an offscreen camera at the
current window pose. Closed windows and empty readbacks return `None` and do
not create a file.
