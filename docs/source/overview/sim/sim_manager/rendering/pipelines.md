# Unified Render Pipelines

DexSim's unified renderer lets a native window and offscreen camera groups
use FastRT, OfflineRT, or Raster independently. Set `RenderCfg.renderer` to
`"fast-rt"` or `"rt"` for the window. Cameras inherit it unless you set
`offscreen_renderer`. Choose `pipeline_residency` before creating
`SimulationManager`.

| `pipeline_residency` | Startup and runtime behavior |
| :--- | :--- |
| `None` | Use the legacy renderer in a fresh process, or inherit the initialized unified policy when using that process's startup renderer. |
| `"fixed"` | Keep only the selected startup pass. Use this for a task that records with one pass for its full run. |
| `"lazy"` | Start with the selected pass and initialize alternate passes as targets request them. The first switch can include initialization time. |
| `"prewarm"` | Prepare FastRT, OfflineRT, and Raster at startup so those resources are ready for the first switch. |

`hybrid` and `no-render` use their existing backends. With a unified pipeline,
`render_cfg.denoising.window` and `render_cfg.denoising.offscreen` configure
their respective FastRT and OfflineRT paths. Read the target's effective
reconstruction after rendering to check support and fallback.

DexSim shares the startup layout, reconstruction settings, and DLSS quality
across Worlds in the process. `renderer="auto"` normally reuses the initialized
native startup renderer. Use a fresh process to change the process policy.
For the pass running now, read `get_render_pipeline_state()` on the target.
The World renderer identifies the process backend.

## Start the window and cameras with different passes

Configure `RenderCfg(renderer="fast-rt", offscreen_renderer="rt",
pipeline_residency="lazy", offline_lobe_sampling="energy")` on the first
World. Mixed startup uses lazy residency by default. Prewarming also
supports it. Fixed residency requires identical passes. Keep the startup
layout consistent across Worlds in the same process.

## Fixed OfflineRT for task cameras

The W1 material-point tasks use this profile. Keep `--headless` for offscreen
capture with a native renderer. Window size and camera resolution belong to
their own configurations.

```yaml
render_cfg:
  renderer: rt
  pipeline_residency: fixed
  spp: 16
  denoising:
    window: 'off'
    offscreen: optix
```

The same profile enables OfflineRT density-surface rendering for the
dough-rolling task. See {doc}`../physics/newton/material_points` for particle
and surface rendering and Viser point clouds.

## Switch a native target

For interactive work, start with `"lazy"` or `"prewarm"`. On the application
thread, call `set_render_pipeline()` on the native window, a managed
{class}`~embodichain.lab.sim.sensors.Camera` (with optional `gaussians=True|False`
toggle), or a DexSim `SpawnedCameraGroup`. The switch waits for the first frame
in the requested pass and returns whether it succeeded. A camera group switch
applies to all views on its shared framebuffer. To retrieve a group created
through the DexSim Scene API, use `Scene.get_camera_group(path)`.

The window example requires a display that supports Vulkan presentation from
the selected render GPU.

```python
from dexsim.types import Renderer

from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, DenoisingCfg, RenderCfg

with SimulationManager(
    SimulationManagerCfg(
        physics_cfg=NewtonPhysicsCfg(),
        headless=True,
        render_cfg=RenderCfg(
            renderer="fast-rt",
            pipeline_residency="lazy",
            denoising=DenoisingCfg(window="optix", offscreen="optix"),
        ),
    )
) as sim:
    sim.prepare()
    if not sim.open_window():
        raise RuntimeError("The native window could not open.")
    window = sim.viewer
    if not window.set_render_pipeline(Renderer.OFFLINERT):
        raise RuntimeError("The window could not switch to OfflineRT.")
    print(window.get_render_pipeline_state()["mode"])
```

Use `Renderer.FASTRT`, `Renderer.OFFLINERT`, or `Renderer.RASTER` with this
API. The target's state reports the active mode, effective reconstruction,
residency, and prepared resources. Confirm the resulting camera outputs after
switching when a task depends on a specific render buffer.

## Rendering benchmarks

The R-04 benchmark compares batched cameras in DexSim and Isaac Lab. The 3D
Gaussian Splatting benchmark covers matched viewpoints and relighting
experiments. Use their documented workloads and output metadata for
comparisons. [Rendering benchmark entry points](https://github.com/DexForce/EmbodiChain/tree/main/scripts/benchmark/tech_reports/rendering)
