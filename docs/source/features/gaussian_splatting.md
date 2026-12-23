(feature-gaussian-splatting)=
# Gaussian Splatting (3DGS)

Combine photorealistic 3D Gaussian Splatting scenes and assets with physical
simulation, multi-camera RGB-D/normal/mask sensing, ray-traced relighting,
per-environment visual randomization, and differentiable CUDA capture.

```{raw} html
<video controls playsinline preload="none" style="width:100%;max-width:860px"
       poster="../_static/examples/featured/gaussian.jpg" aria-label="Physical Franka pick-and-place inside a 3D Gaussian Splatting office scene">
  <source src="../_static/examples/featured/gaussian.mp4" type="video/mp4">
  <a href="../_static/examples/featured/gaussian.mp4">Open the 3DGS pick-and-place demo recording</a>
</video>
```

*Physical Franka pick-and-place rendered from a fixed third-person camera and
a wrist-mounted camera inside a registered 3DGS office scan
({doc}`/examples/gaussian`).*

## How Gaussian appearance connects to physics

EmbodiChain separates **rendered Gaussian appearance** from **physical
geometry**:

- **Physical interaction** (contact, friction, mass, inertia, and joint
  control) stays owned by standard rigid bodies, articulations, or static
  support colliders. Gaussian opacity is never treated as physical density.
- **Visual composition** attaches `GaussianSplatCfg` elements to
  `VisualObjectCfg.visuals`, `RigidObjectCfg.visuals`, or
  `ArticulationCfg.link_visuals`, or imports USD-authored Gaussian scenes via
  `sim.add_usd()` / `UsdSourceCfg`.
- **Semantic meshes** remain available through `get_semantic_mesh()` (or an
  explicit `semantic_shape` proxy) so layout and antipodal-grasp tools keep
  working when triangle appearance is replaced by Gaussians.

## Choose a rendering and workflow mode

Enable Gaussian rendering before World creation with
`RenderCfg.for_gaussian()` (Python) or `render_cfg.preset: gaussian` (Gym YAML).

| Capability | Configuration | What it delivers |
| --- | --- | --- |
| Fast Gaussian + mesh rasterization | `approach="splatting"`, `shading_mode="captured_sh"` (default) | Hybrid + OptiX offscreen denoising; supports `.ply`, `.gsq`, optional `.dgslod`, and per-camera `"depth"` / `"radial"` sort modes. |
| Ray-traced Gaussian–mesh relighting & reflections | `approach="hybrid_ray_tracing"` or `"ray_tracing"` with `shading_mode="approximate_lambert"` | FastRT + DLSS Ray Reconstruction, dynamic shadows, secondary reflections, and optional `indirect_lighting_enabled=True` (DexSim 0.7.0+). |
| Multimodal sensor outputs | `CameraCfg` with `enable_rgb`, `enable_depth`, `enable_normal`, `enable_mask` | Pinhole RGB, cumulative-opacity view-Z depth (`depth_opacity_threshold`), world-space normals, and Entity ID masks matching `get_render_ids()` (DexSim 0.7.0+). |
| Per-environment appearance variation | `set_gaussian_visual_state()` or immutable `point_opacities` / `sh_coefficients` variants | Per-arena `color_gain`, `opacity_gain`, uniform `scale`, and `visible` toggles sharing source point buffers across environments. |
| Differentiable CUDA capture | `sim.bind_gaussian_capture()` / `sim.bind_gaussian_poses()` | PyTorch autograd through `approach="splatting"` rendering on physics-free `VisualObject` targets (DexSim 0.7.0+). |

## Prerequisites and limitations

- **Runtime & hardware**: Requires a qualified DexSim build with Gaussian
  composition enabled (DexSim 0.7.0+ for RTX relighting, normals, Entity ID
  masks, per-camera sort modes, and differentiable CUDA capture) and a
  supported NVIDIA GPU. FFmpeg is needed for video export.
- **Physics backend**: Use **Default physics** (`DefaultPhysicsCfg`) for
  USD-authored Gaussian references and for Gaussian replacements on physical
  objects. Render-only `VisualObjectCfg` with explicit `GaussianSplatCfg`
  elements also works with Newton.
- **RTX approach constraints**: `hybrid_ray_tracing` and `ray_tracing`
  require flat uncompressed `.ply` assets with `lod_mode="disabled"`; they
  reject `.gsq`/`.dgslod`, standalone NRD, OptiX on Hybrid, and `radial`
  sorting.
- **Current unsupported combinations**: Native viewer video recording (use a
  managed `Camera` recorder instead), `StereoCamera` Gaussian metadata,
  Gaussian `position`/motion outputs, browser visual-composition rendering,
  `RigidObjectGroup` composition, and whole-scene `add_usd(robot_cfgs=...)`
  appearance overrides.

## Minimal runnable start

### 1. Official 3DGS pick-and-place deployment (`office`, `discoverse`, or `robosimgs`)

Requires `embodichain[extensions]`, a Gaussian-capable GPU, and FFmpeg:

```bash
embodichain run-example gym/gaussian_pick_place/run --scene office --output outputs/office
```

Or run the registered Task Program deployment directly without the example
recorder:

```bash
embodichain show-task gaussian_pick_place
embodichain run-task \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/gaussian_pick_place/task.office.yaml \
  --headless --seed 42 --max_episodes 2
```

### 2. Self-contained 4-panel rendering & differentiable capture showcase

Generates procedural 3DGS assets (no external downloads required) on DexSim
0.7.0+:

```bash
python examples/sim/gaussian_rendering_showcase.py --output outputs/gaussian_showcase
```

## Where to go next

- **Rendering & camera contracts**:
  [Gaussian composition configuration](../overview/sim/sim_manager/rendering/configuration.md#gaussian-composition),
  [Visual Object Gaussian appearance](../overview/sim/sim_visual_object.md#usd-and-gaussian-appearance),
  and [Camera Gaussian & render pipeline controls](../overview/sim/sensors/camera.md#gaussian--render-pipeline-controls).
- **Demo & examples**: {doc}`/examples/gaussian`,
  [Gaussian pick-and-place guide](https://github.com/DexForce/EmbodiChain/blob/main/examples/gym/gaussian_pick_place/README.md),
  `examples/sim/gaussian_rendering_showcase.py`, and
  `examples/sim/gaussian_visuals.py`.
- **Related features**: {doc}`differentiable_simulation` for differentiable
  kinematics and dynamics, and {doc}`/tutorial/data/camera` for RGB-D camera
  setup.
- **API Reference**: {doc}`/api_reference/embodichain/embodichain.lab.sim.cfg`
  (`GaussianRenderCfg`, `GaussianSplatCfg`, `VisualElementCfg`, `RenderCfg`).
