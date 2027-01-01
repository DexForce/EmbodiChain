(feature-gaussian-splatting)=
# Gaussian Splatting

Combine photorealistic 3D Gaussian Splatting scenes and assets with physical
simulation, multi-camera RGB-D/normal/mask sensing, RTX ray-traced relighting
and reflections, multi-environment appearance randomization, and differentiable
CUDA capture.

```{raw} html
<div class="tutorial-recording" style="--recording-aspect: 1920 / 576;">
  <video controls loop muted playsinline preload="metadata"
         poster="../_static/examples/featured/gaussian.jpg" aria-label="Physical Franka pick-and-place inside a 3D Gaussian Splatting office scene">
    <source src="../_static/examples/featured/gaussian.mp4" type="video/mp4">
    <a href="../_static/examples/featured/gaussian.mp4">Open the 3DGS pick-and-place demo recording</a>
  </video>
</div>
```

*Physical Franka FR3 pick-and-place rendered from a fixed third-person camera
and a wrist-mounted camera inside a registered 3DGS office scan
([gaussian_pick_place](https://github.com/DexForce/EmbodiChain/blob/main/examples/gym/gaussian_pick_place/README.md)).*

## Architecture overview

EmbodiChain keeps **rendered Gaussian appearance** cleanly decoupled from
**physical collision and kinematics**, while sharing source point buffers
across batched arenas:

```mermaid
flowchart LR
    Src["3DGS & USD Sources<br/>.ply · .gsq · .dgslod · USD"] --> Bind["Visual Composition<br/>VisualObject · RigidObject<br/>Articulation links · add_usd()"]
    Phys["Physics & Semantics<br/>Colliders · Rigid/Articulated dynamics<br/>get_semantic_mesh()"] --> Bind
    Bind --> Raster["approach: splatting<br/>Hybrid + OptiX · LoD<br/>depth/radial sort · AOVs"]
    Bind --> RTX["hybrid_ray_tracing / ray_tracing<br/>FastRT + DLSS RR · Relighting<br/>GI · shadows · reflections"]
    Bind --> Diff["bind_gaussian_capture()<br/>bind_gaussian_poses()<br/>Differentiable CUDA autograd"]
    Raster --> Apps["Multi-camera IL/RL data<br/>Per-arena DR"]
    RTX --> Apps
    Diff --> Fit["6-DoF pose & color-gain<br/>inverse fitting"]
```

- **Physical interaction** (contact, friction, mass, inertia, and joint
  control) stays owned by standard rigid bodies, articulations, or static
  support colliders. Gaussian opacity is never treated as physical density.
- **Four attachment paths**:
  1. `VisualObjectCfg.visuals` for static or movable visual-only 3DGS
     backgrounds and objects (works on both **Default** and **Newton/DexUni**
     physics).
  2. `RigidObjectCfg.visuals` to replace or augment a physical rigid body's
     appearance with `GaussianSplatCfg`.
  3. `ArticulationCfg.link_visuals` to attach Gaussian representations to
     individual robot or articulated links.
  4. `sim.add_usd()` / `UsdSourceCfg` for USD-authored Gaussian scenes and
     companions, preserving authored transforms (such as Z-up rotations) and
     cloning shared point resources across arenas.
- **Semantic geometry preserved**: `get_semantic_mesh()` (or an explicit
  `semantic_shape` proxy) stays available when triangle appearance is replaced
  by Gaussians, so scene layout and antipodal grasp pipelines continue to work.

## Core capabilities

Enable Gaussian composition before World creation with
`RenderCfg.for_gaussian()` (Python) or `render_cfg.preset: gaussian` (Gym YAML).

### 1. Rendering pipelines, RTX relighting, and LoD

Choose between fast rasterized splatting and ray-traced Gaussian–mesh transport
depending on whether you prioritize throughput/LoD or dynamic scene lighting:

| Approach | Shading & lighting | Renderer & denoiser defaults | Asset formats & controls |
| --- | --- | --- | --- |
| `approach="splatting"` *(default)* | `captured_sh` (original spherical-harmonics radiance; no scene relighting or 3DGS reflections) | Hybrid + OptiX offscreen denoising | `.ply`, compressed `.gsq`, optional `.dgslod` with `lod_mode="dynamic_hierarchy"` (`lod_target_pixel_size`, `lod_max_nodes_per_camera`), `min_projected_radius_px`, memory budgets (`resource_attribute_budget_mb`, `workspace_memory_budget_mb`), and per-camera `"depth"` / `"radial"` sort modes. |
| `approach="hybrid_ray_tracing"` | `captured_sh` or `approximate_lambert` + optional `indirect_lighting_enabled=True` (primary raster + OptiX secondary proxies for shadows, mirror reflections, and GI) | FastRT + DLSS Ray Reconstruction | Flat uncompressed `.ply` (`lod_mode="disabled"`), relighting gains (`relighting_intensity`, `relighting_ambient`, `relighting_blend`), authored normal-confidence weighting (`use_normal_confidence`, `relighting_min_confidence`), and secondary proxy controls (`proxy_sigma_scale`, `raster_proxy_fraction`, `proxy_min_opacity`). |
| `approach="ray_tracing"` | `captured_sh` or `approximate_lambert` + optional `indirect_lighting_enabled=True` (full volumetric 3DGS ray transport) | FastRT + DLSS Ray Reconstruction | Same flat `.ply` + relighting controls as `hybrid_ray_tracing`, plus `split_glass_paths` (separate reflection/refraction glass branches), `use_first_splat_ray_origin`, and traversal cutoffs (`num_primary_bounce`, `num_secondary_bounce`, `num_shadow_bounce`). |

> **Color transfer note**: For display-referred captures such as SuperSplat or
> Inria PLYs, set `GaussianRenderCfg(apply_display_srgb=False)` to avoid
> encoding sRGB colors twice.

![Comparison of splatting, hybrid ray tracing, and full ray tracing with relighting, global illumination, shadows, and mirror reflections](../_static/gaussian_splatting/panel_approaches_relighting.webp)

*Panel 1 from `examples/sim/gaussian_rendering_showcase.py`: comparing
`splatting` (`captured_sh`), `hybrid_ray_tracing` (`captured_sh` vs
`approximate_lambert` + GI), and full `ray_tracing` (`approximate_lambert` + GI)
under dual-tone lighting in front of a chrome mirror wall.*

```python
from embodichain.lab.sim import SimulationManagerCfg
from embodichain.lab.sim.cfg import DefaultPhysicsCfg, GaussianRenderCfg, RenderCfg

sim_cfg = SimulationManagerCfg(
    physics_cfg=DefaultPhysicsCfg(),
    render_cfg=RenderCfg.for_gaussian(
        spp=16,
        gaussian=GaussianRenderCfg(
            enabled=True,
            approach="hybrid_ray_tracing",
            shading_mode="approximate_lambert",
            indirect_lighting_enabled=True,
            apply_display_srgb=False,  # preserve display-referred scan colors
        ),
    ),
)
```

### 2. Multimodal sensor outputs & runtime camera controls

`CameraCfg` exposes synchronized multimodal buffers across Gaussian and mesh
geometry:

- **RGBA color (`enable_color`)**: Pinhole color composited seamlessly across
  meshes and Gaussians.
- **Cumulative-opacity view-Z depth (`enable_depth`)**: Tunable via
  `GaussianRenderCfg.depth_opacity_threshold` (default `0.5`, in `(0, 1 - 1e-4]`).
  Lowering the threshold locks depth onto translucent foreground layers, while
  higher values punch cleanly through translucent veils to opaque geometry behind.
- **World-space surface normals (`enable_normal`)**: Uses authored 3DGS normals
  composited with triangle mesh normals (falling back to camera-facing /
  covariance proxies when node normals are absent).
- **Entity ID segmentation masks (`enable_mask`)**: Returns per-pixel render
  entity IDs aligned with `VisualObject.get_render_ids()` and
  `RigidObject.get_render_ids()`, including USD-authored 3DGS companions.

![Multimodal 3DGS camera outputs showing RGB, world-space normals, Entity ID masks, and depth opacity threshold comparison](../_static/gaussian_splatting/panel_geometry_depth_threshold.webp)

*Panel 2 from `examples/sim/gaussian_rendering_showcase.py`: composited RGB,
world-space normals, Entity ID mask (matching `get_render_ids()`), and depth
response at `depth_opacity_threshold=0.10` vs `0.50` through a translucent
foreground Gaussian veil.*

Cameras also expose runtime controls without rebuilding the scene:

- **Per-camera splat sorting** (`approach="splatting"`): configure
  `CameraCfg(gaussian_sort_mode="depth" | "radial")` or switch live with
  `camera.set_gaussian_sort_mode("radial", env_ids=...)`. `"radial"` sorts by
  Euclidean distance from the camera center rather than view-Z, reducing
  popping artifacts under wide camera rotations (`camera.reset()` restores the
  configured default).
- **Live render-pipeline switching**: on multi-pipeline Worlds
  (`RenderCfg.pipeline_residency="lazy"` or `"prewarm"`), call
  `camera.set_render_pipeline(renderer, gaussians=True | False | None)` to
  switch native renderers or toggle Gaussian transport in place, and inspect
  with `camera.get_render_pipeline_state()`.
- **Capability inspection**: call `camera.get_gaussian_capabilities()` to query
  available AOVs (`gaussian_normals`, `gaussian_instance_ids`) and capture
  limits after `sim.prepare()`.

![Per-camera GaussianSortMode comparison between view-Z depth sort and Euclidean radial sort](../_static/gaussian_splatting/panel_sort_mode.webp)

*Panel 3 from `examples/sim/gaussian_rendering_showcase.py`: switching live
between `depth` (view-Z) and `radial` (Euclidean) splat ordering on off-axis
overlapping Gaussians.*

### 3. Multi-environment sharing & visual randomization

Multiple parallel arenas share one immutable Gaussian point buffer in GPU memory
while maintaining independent per-arena transforms, visibility, and appearance
gains. Two tiers of visual randomization are supported:

- **Zero-rebuild runtime randomization**: call `set_gaussian_visual_state()` on
  `VisualObject`, `RigidObject`, or `Articulation` (with `link_name=...`) to
  update per-arena `color_gain`, `opacity_gain`, uniform `scale`, and `visible`
  flags on selected `env_ids`. Calling `reset(env_ids=...)` restores the
  initial state.
- **Immutable per-point flat-PLY variants**: pass `point_opacities` `(N,)` or
  basis-major `sh_coefficients` `(N, K, 3)` (`K in {1, 4, 9, 16}`) on
  `GaussianSplatCfg` for authored appearance variants on flat `.ply` assets.

```python
# Randomize arena 1 independently without rebuilding or affecting other arenas
rigid_obj.set_gaussian_visual_state(
    "appearance",
    env_ids=[1],
    color_gain=(0.5, 1.3, 0.7),
    opacity_gain=0.75,
    scale=0.85,
)
robot.set_gaussian_visual_state(
    "scan",
    env_ids=[1],
    link_name="tool",
    color_gain=(1.3, 0.5, 0.5),
)
```

### 4. Differentiable CUDA capture & inverse fitting

For inverse graphics, camera calibration, or appearance/pose alignment directly
from rendered pixels, bind physics-free `VisualObject` Gaussian targets (or
pass `targets=()` for camera-only optimization) under `approach="splatting"`:

- `SimulationManager.bind_gaussian_capture(targets, ...)`: returns a managed
  `GaussianCaptureBinding` supporting CUDA autograd through camera intrinsics
  (`K`), extrinsics (`world_to_optical`), 6-DoF object poses (`object_to_world`),
  local transforms (`visual_to_object`), `object_scale`, `color_gain`,
  `opacity_gain`, `sh`, and `opacities` (with optional
  `capture_memory_limit_bytes` budgeting). Accepts EmbodiChain `VisualObject`
  instances/UIDs and `GaussianCameras` (constructed via
  `GaussianCameras.from_look_at(...)` or directly from a prepared `Camera`
  sensor via `GaussianCameras.from_camera(cam)`).
- `SimulationManager.bind_gaussian_poses(targets, ...)`: returns a managed
  `GaussianPoseBinding` whose `apply_object_poses(...)` writes fitted detached
  transforms back to the owning `VisualObject` and synchronizes native render
  state for subsequent frames.

![Differentiable CUDA 3DGS joint 6-DoF pose and RGB color-gain fitting convergence](../_static/gaussian_splatting/panel_differentiable_fitting.webp)

*Panel 4 from `examples/sim/gaussian_rendering_showcase.py`: joint 2-view CUDA
autograd optimization via `bind_gaussian_capture()`, reducing L1 loss from
`0.1235` to `0.00017`, translation error from `158.4 mm` to `0.17 mm`, and
rotation error from `31.6°` to `0.00°` while recovering the true RGB color gain.*

```python
import torch
from embodichain.lab.sim.diff import (
    GaussianAttributeOverride,
    GaussianCameras,
    se3_exp,
)

binding = sim.bind_gaussian_capture([visual_obj])
cameras = GaussianCameras.from_look_at(
    K=intrinsics,
    eye=[(0.0, -1.25, 0.65), (0.95, -0.85, 0.95)],
    target=[(0.0, 0.0, 0.55), (0.0, 0.0, 0.55)],
    width=320,
    height=240,
)  # or GaussianCameras.from_camera(camera_sensor)
base_pose = binding.initial_object_to_world(device="cuda").detach().clone()

twist = torch.zeros((1, 6), device="cuda", requires_grad=True)
color_gain = torch.tensor([0.6, 1.3, 0.7], device="cuda", requires_grad=True)
optimizer = torch.optim.Adam([twist, color_gain], lr=0.05)

for _ in range(120):
    optimizer.zero_grad()
    pose = se3_exp(twist) @ base_pose
    cap = binding.capture(
        cameras=cameras,
        object_to_world=pose,
        attributes=(
            GaussianAttributeOverride(target=visual_obj, color_gain=color_gain),
        ),
    )
    loss = (cap.rgb - target_rgb).abs().mean()
    loss.backward()
    optimizer.step()
```

## Supported use cases & runnable examples

EmbodiChain ships five ready-to-run 3DGS workflows covering real-scan robotic
manipulation, cross-physics-backend deployment, rendering benchmarks, asset
composition, and large-scale scene loading.

### 1. Dual-camera physical Pick & Place in three registered 3DGS scan scenes

Three standardized, on-demand-downloadable 3DGS scene packages are registered
in `embodichain.data.assets` and bound to official Task Program deployments
(Default physics + Franka FR3 + parallel hand + fixed third-person and wrist
960×540 RGB cameras, with no task Python subclass needed):

| Deployment | Gym Task ID | Registered 3DGS asset | Scene |
| --- | --- | --- | --- |
| `task.office.yaml` | `FrankaGSPickPlace-Office-v1` | `RoboSplatterOfficeGS` (`asset.usda`) | RoboSplatter office scan |
| `task.discoverse.yaml` | `FrankaGSPickPlace-Discoverse-v1` | `DiscoverseLab3GS` (`asset.usda`) | DISCOVERSE lab3 scan |
| `task.robosimgs.yaml` | `FrankaGSPickPlace-Robosimgs-v1` | `RoboSimGSTabletopGS` (`asset.usda`) | RoboSimGS tabletop scan |

Run a single scene with paired video recording, run all three scenes with
offline audit/export, collect batched trajectories directly through
`embodichain run-task`, or verify 4-environment parallel arena isolation:

```bash
# 1) Single-scene dual-camera recording (office | discoverse | robosimgs)
embodichain run-example gym/gaussian_pick_place/run --scene office --output outputs/office

# 2) Run all three scenes in isolated processes, audit artifacts, and export videos
embodichain run-example gym/gaussian_pick_place/run_all --gpu 0 --seed 42

# 3) Batched trajectory collection directly via Task Program CLI
embodichain show-task gaussian_pick_place
embodichain run-task \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/gaussian_pick_place/task.office.yaml \
  --headless --seed 42 --num_envs 4 --max_episodes 4 --record_trajectory \
  --trajectory_save_dir outputs/gaussian_pick_place/office

# 4) Verify batched multi-arena RGB rendering & cross-arena background isolation
python examples/gym/gaussian_pick_place/verify_parallel.py --output outputs/gs_parallel
```

![Parallel 4-environment dual-camera RGB captures across Office, DISCOVERSE, and RoboSimGS 3DGS scenes](../_static/gaussian_splatting/parallel_three_scenes.webp)

*Batched 4-arena dual-camera captures (`cam_third` and `cam_wrist`) across all
three registered USD 3DGS environments (`RoboSplatterOfficeGS`,
`DiscoverseLab3GS`, and `RoboSimGSTabletopGS`) sharing source point buffers
with isolated per-arena instance state.*

### 2. Newton / DexUni physics with UR5 inside a 3DGS office scan

`gaussian_pick_place` also includes a **Newton/DexUni** deployment
(`TaskProgramOfficeUR5-DexUni-v1`, `task.office.dexuni.yaml`) that drives a
**UR5 + DH PGI-140-80** gripper with native DexUni rigid contacts inside the
`RoboSplatterOfficeGS` 3DGS office scan (`VisualObjectCfg` with
`GaussianSplatCfg` + `apply_display_srgb: false`):

```bash
embodichain run-task \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/gaussian_pick_place/task.office.dexuni.yaml \
  --headless --seed 42 --max_episodes 1
```

This pattern shows how Newton/DexUni robotic tasks can pair physically simulated
articulations and contacts with a render-only 3DGS background scan.

### 3. Self-contained 4-panel rendering & differentiable fitting showcase

Generates dense procedural 3DGS assets with authored surface normals (zero
external downloads required) and reproduces all four showcase panels above plus
a structured `report.json`:

```bash
python examples/sim/gaussian_rendering_showcase.py --output outputs/gaussian_showcase
```

### 4. Mixed mesh + 3DGS asset composition (background, rigid body, and robot link)

Demonstrates combining a scanned or synthetic 3DGS background (`VisualObjectCfg`),
a Gaussian-skinned dynamic rigid body (`RigidObjectCfg.visuals`), and a
Gaussian-skinned robot link (`ArticulationCfg.link_visuals`) alongside standard
triangle meshes, semantic geometry, and per-arena `set_gaussian_visual_state()`:

```bash
# Self-contained synthetic Gaussian cube + articulated arm
python examples/sim/gaussian_visuals.py

# Or load an external display-referred PLY room scan
python examples/sim/gaussian_visuals.py --background /path/to/room.ply --no-apply-display-srgb
```

### 5. Large-scale public PLY and USD 3DGS scan loading

Downloads (with SHA256 verification and caching under `EMBODICHAIN_DATA_ROOT`)
and renders multi-million-point 3DGS captures such as the 4.3M-point `garden`
PLY scene or USD Gaussian acceptance packages, illustrating `apply_display_srgb`
and group transform alignment (`apply_group_transform`):

```bash
python examples/sim/gaussian_scenes.py --scene garden
```

## Prerequisites and limitations

- **Runtime & hardware**: Requires a qualified DexSim build with Gaussian
  composition enabled (including RTX relighting, normals, Entity ID masks,
  per-camera sort modes, and differentiable CUDA capture) and a supported
  NVIDIA GPU. FFmpeg is needed for video export.
- **Physics backend**: Use **Default physics** (`DefaultPhysicsCfg`) for
  USD-authored Gaussian references and for Gaussian replacements on physical
  objects (`RigidObjectCfg.visuals` / `ArticulationCfg.link_visuals`).
  Render-only `VisualObjectCfg` backgrounds/objects with explicit
  `GaussianSplatCfg` elements also work with **Newton / DexUni**
  (`NewtonPhysicsCfg`).
- **RTX approach constraints**: `hybrid_ray_tracing` and `ray_tracing` require
  flat uncompressed `.ply` assets with `lod_mode="disabled"`; they reject
  `.gsq`/`.dgslod`, standalone NRD, OptiX on Hybrid, and `radial` sorting.
- **Scanned geometry & lighting boundaries**: Scanned 3DGS background packages
  are visual-only (they do not auto-generate collision meshes for background
  furniture), and metric Gaussian depth is task-dependent when using
  translucent scans.
- **Current unsupported combinations**: Native viewer video recording (use a
  managed `Camera` recorder instead), `StereoCamera` Gaussian metadata,
  Gaussian `position`/motion outputs, browser visual-composition rendering,
  `RigidObjectGroup` composition, and whole-scene `add_usd(robot_cfgs=...)`
  appearance overrides.

## Where to go next

- **Rendering & camera contracts**:
  [Gaussian composition configuration](../overview/sim/sim_manager/rendering/configuration.md#gaussian-composition),
  [Visual Object Gaussian appearance](../overview/sim/sim_visual_object.md#usd-and-gaussian-appearance),
  and [Camera Gaussian & render pipeline controls](../overview/sim/sensors/camera.md#gaussian--render-pipeline-controls).
- **Demos & examples**: [Gaussian pick-and-place guide](https://github.com/DexForce/EmbodiChain/blob/main/examples/gym/gaussian_pick_place/README.md),
  `examples/sim/gaussian_rendering_showcase.py`,
  `examples/sim/gaussian_visuals.py`, and
  `examples/sim/gaussian_scenes.py`.
- **Related features**: {doc}`differentiable_simulation` for differentiable
  kinematics and dynamics, and {doc}`/tutorial/data/camera` for RGB-D camera
  setup.
- **API Reference**: {doc}`/api_reference/embodichain/embodichain.lab.sim.cfg`
  (`GaussianRenderCfg`, `GaussianSplatCfg`, `VisualElementCfg`, `RenderCfg`) and
  {doc}`/api_reference/public_api` (`embodichain.lab.sim.diff.gaussian_capture`).

## GS-World: observe, fit, then explicitly apply

The engine-independent 4-layer contracts (`WorldState`, `RigidBodyState`,
`ArticulationState`, `DeformableEntityState`, `LightState`, `CameraViews`,
`RenderOptions`, `RenderCapabilities`, `RenderImages`, `DifferentiableDenoiser`,
`MeshRenderState`, `HybridRenderState`), multi-modal scene bundle schemas,
numerical Gaussian geometry kernels, point-table builder, and pose-fitting
algorithms live in the shared
[`gs-world-core`](https://github.com/gs-world/gs-world-core) package
(`import gs_world`), which EmbodiChain depends on and re-exports lazily under
`embodichain.lab.gs_world` alongside its DexSim-backed adapters. Importing the
public contracts does not construct a World or load `dexsim` or `torch`. Motion
and Physics advance state explicitly; rendering and pose fitting do not advance
physics.

After `sim.prepare()`, select managed physics-free visual roots with
`GaussianTarget(object_uid, env_id)` and call
`sim.create_gaussian_renderer(targets, state_mode="live")`. Supply
`StateFrame[GaussianRenderState]` and `GaussianViews`; every camera row carries
its environment, calibration, clipping distances and optional view ID.
`views.select(indices)` preserves interleaved and duplicate rows and their
parameter gradients. Root matrices are world-space; environment placement must
be applied exactly once. `GaussianRigidBinding` validates fixed rigid mounts
and incoming body poses while preserving autograd gradients.

A live adapter observes published instance state. `renderer.snapshot()` asks the
manager to finish staged visual publication, then freezes poses, visibility and
appearance baselines while sharing scene-owned geometry. Keep the scene alive.
Closure, replacement, topology changes or incompatible element-offset changes
invalidate bindings. Binding-time initial poses remain initial poses; use an
explicit state frame for current or predicted poses. Returned image tensors and
retained snapshots have separate lifetimes from subsequent captures.

`SceneToPointConverter(renderer)` snapshots its instance baseline, qualifies
flat-PLY leaf geometry against DexSim native leaf buffers (no LOD parents, SH0
only, positive uniform fixed scale), and delegates caching, per-attribute
parameter sharing, and single (`to_points`) or dense batched
(`to_batched_points`) placement to `gs_world.PointTableBuilder`. Conversion
retains point order, per-environment row ranges and asset/object/element
provenance while preserving supplied pose, scale and appearance gradients. Base
parameters are independent per visual by default; explicit per-attribute sharing
groups use the first visual's parameter tensor. Supplied per-frame color and
opacity gains multiply the frozen instance gains, matching Scene capture and
preserving their gradients. Conversion freezes the combined object and element
visibility per environment, so hidden contributors retain zero opacity even if
the live object is subsequently shown again.

Point tables (`GaussianPointState` or dense `BatchedGaussianPointState`) can be
rendered with either point backend discovered via `gs_world.renderers`:

- **DexSim backend (`dexsim`)**: `TensorGaussianRenderer(world, budget_bytes=...)`
  (or `create_point_renderer("dexsim", world=...)`) borrows the supplied World
  and owns one Gaussian Session. Use it as a context manager, and keep the World
  and inputs alive through the final backward call, including after Session
  close. Native Session storage counters and its budget exclude Torch
  allocation.
- **Open-source batched backend (`gsplat`)**: install `gs-world-core[gsplat]`
  and call `create_point_renderer("gsplat", device="cuda:0")` for single-launch
  batched differentiable rendering across parallel environments or hypotheses
  without needing a DexSim Session (note that `gsplat` does not declare
  `"intrinsics"` gradients).

Both `GaussianRenderer.render` and `TensorGaussianRenderer.render` accept an
optional keyword-only `options: RenderOptions | None = None` while remaining
fully compatible with 3-argument calls; deterministic splatting rejects
non-default `spp != 1`, ReSTIR flags, dual-seed `adjoint_seed`, and non-pinhole
or rolling-shutter `CameraViews`. `GaussianRenderer.capabilities` reports
`input_representation="managed_scene"`, and `TensorGaussianRenderer.capabilities`
reports `input_representation="gaussian_points"` and
`supports_deformable_refit=True` while preserving `"intrinsics"` in
`differentiable_fields`.

Both point renderers return premultiplied RGB/alpha in the authored numeric
domain plus `weighted_depth` (sum of camera-axis Z times compositing weight)
and `expected_depth` (that sum divided by accumulated weight when
`alpha > 1e-6`). Image `channel_info` records definitions, units and frames;
`validity` contains depth masks. Check `capabilities` and
`require(outputs=..., gradients=...)` before dispatch. Appearance derivatives
require RGB. Unsupported depth definitions are rejected rather than mapped to
another channel; the existing Camera depth API is unchanged.

`fit_object_pose` and `fit_object_poses_batched` fit only local-frame SE(3)
increments against fixed RGB/alpha observations. A pure `make_state` callback
converts candidate poses for a point renderer; an unbound fit carries no
managed write access. `fit_rows` keeps other contributors fixed.
`PoseEstimate.to_dict()` exports diagnostics and source identity without
serializing binding access. Photometric convergence alone does not establish
geometric accuracy.

Call `apply_visual_poses(sim, estimate, targets=...)` separately with an
explicit selection of logical roots. `GaussianRenderer` implements
`VisualPoseApplier` and enforces **`state_mode == "live"`**, explicitly
rejecting pose writeback from snapshot bindings. Live writeback validates the
originating binding, owning `SimulationManager`, and detached rigid matrices,
preserves element offsets, and uses managed pose publication. Per-call
scale/appearance overrides are not committed. Partial native failures raise
`VisualPoseApplicationError` with per-element accepted/uncertain/unapplied
outcomes and managed reconciliation status; global rollback is not implied.
Rebind before continuing after a changed element relationship.

### Ingesting calibrated `SceneBundle` assets (`load_scene_bundle`) & exporting `WorldState`

To bring an upstream multi-modal `gs_world.scene.SceneBundle` (from
`LocalSceneProvider` or an external generative/reconstruction provider) into
`SimulationManager`, call
`embodichain.lab.gs_world.load_scene_bundle(sim, bundle, ...)`:

- **R1 frame & scale guardrail**: requires
  `bundle.calibration.target_convention == "z_up_right_handed"` and verifies
  SHA-256 digests for all referenced PLY layers, visual meshes, and collision
  meshes before mutating `SimulationManager`. When
  `bundle.calibration.scale_status == "arbitrary_up_to_scale"` and static
  colliders (`load_colliders=True` with non-empty `bundle.colliders`),
  `bundle.movable_objects`, or any `dynamic_class == "deformable"` asset are
  present, `load_scene_bundle` raises `ValueError` by default; calibrate the
  bundle first or explicitly opt in with `allow_approximate_physics=True`.
- **Atomic multi-modal calibration**: applies `bundle.calibration` (uniform
  scale and rigid rotation/translation) identically across static background
  `VisualObject` 3DGS `layers`, static PBR `MeshCfg` `visual_meshes` (skipping
  duplicate UIDs already claimed), optional static kinematic `RigidObject`
  collision proxies (`render_enabled=False`), and calibrated `movable_objects`
  supporting 3DGS-only, Mesh-only (`layer=None, visual_mesh=...`), or
  3DGS+Mesh representations.
- Returns a `LoadedSceneBundle` exposing `background_targets`,
  `movable_targets`, `visual_targets`, `collider_uids`, `visual_mesh_uids`,
  `visual_objects`, and `rigid_objects`, ready to pass directly into
  `sim.create_gaussian_renderer(...)`.

To snapshot simulator poses, joint states, and deformable geometry without
stepping physics, call `embodichain.lab.gs_world.export_world_state(sim, ...)`
to extract a canonical `StateFrame[WorldState]` (`RigidBodyState`,
`ArticulationState`, and `DeformableEntityState`).

The conversion profile currently qualifies configured flat-PLY SH0 assets and
positive uniform fixed/instance scales. It explicitly rejects unsupported
higher-order SH rotation and native USD transform reconstruction. Tensor
rendering uses CUDA FP32 first-order gradients and the standard profile. See
the [stereo example](https://github.com/DexForce/EmbodiChain/tree/main/examples/sim/gs_world/stereo_pose)
(`--tensor-backend dexsim|gsplat`) for reproducible two-environment fits and
selected-A writeback, and the [API reference](../api_reference/gs_world.rst)
for the value contracts.
