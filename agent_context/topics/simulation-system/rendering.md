# Rendering, attachment and startup diagnostics

Read this for physics/render synchronization, native-window/offscreen image
processing and readiness reporting. Return to the
[simulation overview](simulation-system.md).

## Rigid file appearance

`RigidObjectCfg.visuals` remains the appearance owner. SDK 0.6 cannot combine
multiple file-backed render segments on one actor, so Spawn imports each segment
through a separate visual object and tracks the physical owner's pose on Default
and Newton. This also covers a compound physical shape whose default appearance
mixes files and primitives. Physical collision pieces and semantic geometry stay
independent; imported file materials and UVs use the native file importer.
Camera foreground segmentation matches `RigidObject.get_render_ids()` and
`VisualObject.get_render_ids()`, including mesh and Gaussian companion Entity
IDs (as well as USD-native Gaussian visuals on DexSim 0.7.0+) in each selected
environment. `get_user_ids()` retains only physical body IDs for physics
consumers.
Without a companion, file-batch semantic queries still decode the physical shape
or explicit proxy, including on NoRender; empty native render buffers are not a
semantic source. Existing local files resolve before data-root or registry paths.
Unresolved file-like references remain deferred until materialization, while
failures from registered catalog assets propagate. Multi-segment file appearance with `env_variants` rejects
before declaration; use array geometry or separate logical objects for that case.
Group members requiring this companion composition also reject before declaration;
declare separate rigid objects. Single-mesh projective UV mapping uses each row's effective configuration, preserving
a replacement row that does not request projection.

## NoRender initialization

`RenderCfg(renderer="no-render")` selects `Renderer.NORENDER` and requires
headless mode. Task environments preflight native render demand before World
construction: enabled Camera/StereoCamera subclasses, built-in recording or
nonempty validation cameras, the original window intent, Viser, forced Newton
render synchronization, and custom environment demand hooks reserve
rendering. Existing sensor/visual filters run before preflight; disabled dataset
managers do not contribute demand. Contact-only environments do not require it.
Camera demand includes `RobotCfg.sensors` from the selected backend preset,
even when the independent Gym `sensor` list is empty. This selection and
disabled-sensor filtering run before the World is constructed.

`BaseEnv._requires_native_renderer()` is the extension hook. Its result reaches
`SimulationManager(..., requires_native_renderer=...)` before Gym temporarily
sets headless for scene setup. With auto, no global default override and demand
explicitly false, the manager selects NoRender without probing the GPU. Explicit
renderer selections and global defaults retain precedence. The default demand
`None` preserves standalone GPU selection. The run-task launcher scopes
its native auto preference through `utility/render_utils.py`; this preference is
consulted only after NoRender demand selection and explicit global overrides,
and is restored on launcher exit. Custom camera/visual code, including
cameras added after startup, must reserve native rendering before construction.

DexSim keeps its process renderer after World cleanup. Subsequent auto Worlds
reuse an initialized native renderer, including camera-free Worlds. A process
initialized with NoRender cannot later create native render consumers: the
manager rejects that combination before constructing another World and asks
for a new process with rendering reserved from its first environment. Process
configuration, rather than the per-World requested renderer, owns this check.

Native-renderer scene-node reservations may exceed NoRender's 131,071-node
limit. The manager caps the effective NoRender World capacity at that limit
while preserving the authored native-renderer reservation. This also applies
to explicit NoRender selections and global defaults. Smaller reservations are
retained, and physical replication must still fit the effective capacity.

The manager skips native background, light and visual-material setup, keeps
physical ground, and skips Newton render-state publication. Gym additionally
skips configured lights/IBL and built-in native visual effects; background
objects and collision geometry remain. Render-only `VisualObject` declarations
stay in the registry without native handles; visual pose events must skip
native writes in this mode. DexSim uses its existing package and
device-free NoRender engine. Native camera, light creation and window operations
require a native renderer. Standalone scene helpers skip optional light
declarations when `has_native_renderer` is false. Viser retains native rendering
because its current exporter reads visual meshes. Checkpoint evaluation with `--viewer` defaults to Hybrid
when the saved training configuration uses NoRender.

DexSim 0.6 still processes Spawn's visual material table on NoRender native
add/finalize calls. `SpawnScene` temporarily excludes that table during those
calls so texture binding is never attempted without a renderer, then restores
the authored definitions for metadata and later declarations.

Explicit task render selections must be preserved during physical qualification.
For example, the `pour_water` deployment is calibrated for the native glTF
loader's axis conversion and owns `renderer: hybrid`. Forcing NoRender is not
an equivalent qualification of that scene even when cameras are disabled.
Headless native rendering still requires the host's offscreen display setup.

## Unified native render pipelines

`RenderCfg.pipeline_residency` selects a DexSim unified pipeline for `fast-rt`
and `rt`. The window and cameras share a pass unless
`offscreen_renderer` selects another one. Mixed startup defaults to lazy
residency. `offline_lobe_sampling` is passed to the OfflineRT world config. A fixed pipeline reserves
that pass, lazy initialization allows on-demand switching, and prewarm
initializes all three passes at startup. Native targets own their current
FastRT, OfflineRT or Raster selection. RenderCfg lowers its per-target
denoising to both available ray-tracing paths using DexSim's OfflineRT override.
Omitted residency and older SDKs use the existing explicit renderer.

The first unified World owns its startup layout, reconstruction choices and
DLSS quality for the process lifetime. Auto renderer selection reuses the
process startup pass. Worlds using that renderer inherit the process policy
when they omit residency. Use a fresh process to change these settings. The
World renderer identifies the process backend. Read the window or camera
group's `get_render_pipeline_state()` to identify the active pass.

## WebRTC observation view

`visualization.backend="dexsim-web"` reserves native rendering before World
construction and forces the local window closed. A dedicated observation camera
is rendered from `render_frame()` without adding sensor renders. Paused callers
pump `capture_visualization()` on the World creator thread. WebRTC application
closure precedes sensor/scene teardown; its listener is released with World
cleanup. Follow [visualization](../sim-visualization/sim-visualization.md) for
the shared viewport API, interactions and native video-catalog limitations.

## Default scene presentation

`SimulationManager.set_default_background()` authors the native ground material
before Spawn declares the plane, using the bundled `PlaneDark` color and
roughness textures. Viser owns its separate browser grid and does not mirror
native lights or PBR materials.

`set_default_global_lighting()` initializes only environment emission; it does
not create direct lights or change existing scene lights. Standalone callers
declare direct lights through `SimulationManager.add_light()`. Task deployments
own them through `light.direct`; `light.indirect` can override the initial
environment emission or select IBL. Each explicitly declared light controls
its own shadows through `LightCfg.enable_shadow`. NoRender skips native visual
setup while retaining physical ground.

`RenderCfg` owns final RGB tone mapping and fixed exposure for native windows
and offscreen cameras. Tone mapping is disabled by default; explicit
`tone_mapping_enabled=True` enables the tone-mapping curve (`modified-reinhard`,
`aces`, and on DexSim 0.7.1+ `agx` / `agx-medium-high-contrast`; standalone NRD
bypasses tone mapping). `RenderCfg.optix_temporal_mode` (`disabled`, `camera`,
`surface`) configures OfflineRT OptiX temporal motion guides for single-camera
offscreen groups on DexSim 0.7.1+, paired with `Camera.reset_history()` for
explicit camera cuts.

## Rendering does not advance physics

`SimulationManager.render_frame()` owns a read-only consumption phase after
physics, interval events or reset writes. An open native window, nonempty camera
groups, due simulation-time recording and due Viser captures share one state
publication in that phase. Empty camera groups alone are not consumers; an open
window remains a consumer even with `NewtonPhysicsCfg.sync_to_renderer=False`.
Window publication stages transforms and marker updates without waiting for
native render completion. Scenes containing fluids retain completion waits to
prevent bounded native staging from discarding newer particle updates.
Camera reads and due captures complete those uploads
before consumption, sharing one completion wait within the frame. Explicit
`sync_render_state()` always publishes and waits for native completion.
Viser decides whether a frame is due before invoking its publication callback.

`update()` renders after each substep by default. Gym uses
`update(render_final_step=False)` and enters `render_frame()` around observations
after interval events, so the final camera, recording and Viser reads share the
post-event state. Standalone callers combining those consumers can use the same
sequence. Reset completes all writes before a new frame with forced Viser capture.
An independent camera/capture call still publishes fresh state. No publication
cache survives a frame, so paused edits and direct writes between frames do not
need mutation counters. State edits inside a read-only frame require an explicit
`sync_render_state()` before further reads; that API always publishes.
Default publishes native transforms with `World.update(0.0)`, without advancing
physics. Pose-editing tools and display initialization use this publication
boundary; they must not use positive-duration updates merely to refresh a view.

The Newton backend step hook suppresses automatic DexSim publication during
manager-owned updates to avoid publishing twice. The manager honors explicit
`sync_to_renderer=True` even without consumers; `None`/`False` publish only for
consumers. Raw DexSim `World.update()` retains its configured automatic policy.
When fluids are present, publication orders Newton and Torch work before the
native CUDA staging copy and waits for that copy before a camera reads the frame.
After an explicit fluid-state write, it first drains prior staged updates so a
busy native double buffer cannot silently discard the newer state.
Render-thread recording only consumes already-published state and must never
call the blocking physics-to-render bridge. Marker publication while paused uses
`capture_visualization(force=True)` without advancing physics.

Viser forces headless mode and is mutually exclusive with the native window.
An empty server may start before assets are declared; it must not finalize
Spawn. Closed windows do not imply disabled offscreen cameras. Browser export
and native controls have their own owners:
[visualization](../sim-visualization/sim-visualization.md) and
[native gizmos](../sim-visualization/native-gizmos.md).

Native single-frame captures are configured by ``SimulationManagerCfg.window_capture``
and use the **C** hotkey by default. Input callbacks enqueue requests; the next
`render_frame()` consumes them on its caller's thread after state publication,
including frames entered by `update()`. DexSim's synchronous window readback
cannot run on its render owner. Closing a window discards pending requests;
late callbacks from its old control cannot capture a reopened window.
The manager copies a non-empty
``Windows.get_picture()`` frame when DexSim provides one; renderers without
native CPU readback may use the legacy missing/empty-frame offscreen fallback
at the current window pose. A native readback exception returns no image and
must not enter that fallback: an OS-closed window shell can outlive its camera.
Unavailable captures never create an empty output file.

## Parented cameras

`sensors/attachment.py:resolve_parent_nodes()` accepts an unambiguous link name
or `<asset_uid>/<link_name>`, using the articulation's public render-node query.
The manager owns CameraGroup plus one native camera view per Arena; attachment
reparents those views and extrinsics remain local to the link. Lights have no
corresponding parent-attachment contract.

`prepare()` detaches cameras before rebuilt parents are destroyed, then
reattaches every configured camera once per committed topology revision.
Completion is marked only after all attachments succeed, so partial failures
retry. The camera registry is the sole attachment-intent store. Detailed
sensor behavior belongs to [sensors](../sensor-system/sensor-system.md).

## Renderer, denoising and reconstruction configuration

`cfg/rendering.py:RenderCfg.apply_to_dexsim_config()` translates rendering,
`DenoisingCfg`, `DLSSCfg` and `NRDCfg` into WorldConfig after automatic renderer
resolution. `DenoisingCfg` independently selects the window and offscreen
pipelines from `off`, `optix`, `dlss` and `nrd`; `dlss` maps to DLSS Ray
Reconstruction and `nrd` maps to standalone NRD RELAX. Native SR/REBLUR
variants are not part of the EmbodiChain public contract. Retain the
complete configuration during headless startup for offscreen cameras or a later
window.

`RenderCfg` owns the general ray-tracing bounce limits, including the depth
at which Russian Roulette termination is permitted. `NRDCfg` separately owns
the indirect continuation budget for NRD; matching general bounce limits
does not imply matching light-transport budgets across denoising modes.

The actual camera/window owns output dimensions; compatibility target fields
must not resize it. Internal dimensions/upsample ratio affect FastRT/OfflineRT
windows; hybrid/offscreen sizes derive from output size and quality.
`frame_time_delta_ms` is render cadence, not physics/control cadence.
`gym/utils/gym_utils.py:config_to_cfg()` decodes all three nested mappings.
Scalar validation runs at construction and conversion after mutable edits.
Configuration tests do not prove GPU/NGX/NRD runtime support, which initializes
on a rendered frame. Read exact renderer and algorithm defaults in the config
source.

Optical settings use `VisualMaterialCfg.parameters` for direct and shape-owned
materials. Resource definitions and their reset baselines are owned by the
[material system](materials.md).

## Gaussian composition

`RenderCfg.gaussian` (`GaussianRenderCfg`) configures native Gaussian rendering
before World construction, selecting `approach` (`splatting`,
`hybrid_ray_tracing`, or `ray_tracing`), `shading_mode` (`captured_sh` or
RTX-only `approximate_lambert`), `indirect_lighting_enabled`,
`depth_opacity_threshold`, `min_projected_radius_px`,
`capture_memory_limit_bytes`, and RTX relighting/proxy/traversal controls.
`RenderCfg.for_gaussian()` composes a native renderer and compatible denoising
(Hybrid + `off`/`optix` for `splatting`; FastRT + `off`/`dlss` for RTX
approaches); `RenderCfg.from_dict()` also resolves `preset: gaussian` for Gym
YAML/JSON. RTX approaches require flat uncompressed `.ply` assets with
`lod_mode="disabled"`, reject standalone NRD, and reject OptiX on Hybrid.
`GaussianRenderCfg.apply_display_srgb` sets DexSim's
`raytrace_config.output_srgb` when Gaussian rendering is enabled. Set False
before World construction for display-referred SuperSplat/Inria captures. The
transfer applies to the complete ray-traced frame, including meshes,
backgrounds and overlays. Tone mapping remains a separate setting.
The scanned-scene example defaults to False; the synthetic/mixed example keeps
True and exposes `--no-apply-display-srgb` for scanned inputs. Both expose the
positive CLI spelling as an override and record the selected setting.
Explicit overrides remain authoritative; conflicting preset choices fail
instead of silently disabling rendering or changing denoising. The preset is
resolved to ordinary typed settings, and configuration writes need not retain
the preset name. Existing configs without a preset keep their defaults.
Gaussian resources enter through Spawn, and `SpawnScene.sync_visuals()` runs
after physics publication and before CameraGroups consume the state. Each
binding retains only instance transforms/visibility and immutable references;
resource residency and cloning remain native-owned. Rebind on topology changes,
retain reset baselines, and do not assume native batch failures roll back.
Window-only publication stages Gaussian companions without a completion wait.
Failed staging or completion invalidates Gaussian capture identities; a failed
completion can retry the staged publication before another camera read.

USD visual Xforms may reference an external Gaussian PLY through DexSim's
native parser. This produces a Gaussian render on its original USD rigid or
visual owner, with USD collision and mass left independent. EmbodiChain binds
that source through `add_usd()` or `UsdSourceCfg` with Default physics and a
supported ray-tracing renderer (Hybrid, FastRT, or OfflineRT on DexSim 0.7.0+;
Hybrid only on older SDKs). Qualified DexSim builds clone the parent and its
Gaussian companions across Arenas, share immutable resources and retain
independent transforms and visibility. EmbodiChain checks the public
`get_gaussian_resource_ids()` capability before multi-Arena declaration; older
SDKs retain singleton support. Native USD Gaussian appearance cannot be
replaced by an explicit `visuals` list. The standalone `GaussianSplatCfg` path
retains its per-instance randomization API.
A render-only `VisualObjectCfg` can use explicit Gaussian elements with
Newton physics. Spawn borrows the finalized Scene to create and replicate
the render handles, independently of Newton's physics model. Declaring the
owner reserves companion names for the lifetime of the declaration. Camera
views and lights check their generated Scene paths before native allocation.
Declaring a companion also checks paths already occupied in the live Scene.
The binding reuses and removes only the handles it created. Gaussian replacements
on physical objects still require Default.
NoRender omits the USD Gaussian render resource but keeps its authored physics
and collision descriptions, including replicated bodies. Type queries retain
the authored visual reference without allocating Gaussian points.

Gaussian cameras on DexSim 0.7.0+ support pinhole color, cumulative-opacity
threshold view-Z depth (`depth_opacity_threshold`), world-space `normal`
(camera-facing/covariance proxy fallback when node normals are absent), and
Entity ID `mask` outputs across `splatting`, `hybrid_ray_tracing`, and
`ray_tracing`. Public Gaussian `position`, `motion`, Hybrid standalone NRD, and
`StereoCamera` metadata remain rejected. `CameraCfg.gaussian_sort_mode` and
`Camera.set_gaussian_sort_mode()` / `get_gaussian_sort_mode()` configure
per-camera `depth` or `radial` splat ordering (`splatting` only; RTX approaches
reject `radial`). `Camera.set_render_pipeline(..., gaussians=...)`,
`get_render_pipeline_state()`, and `get_gaussian_capabilities()` expose
per-target unified pipeline switching and native capability queries.
Completed CameraGroups retain their own status/calibration snapshot (with
active target renderer, canonical `gaussian_approach`, `gaussian_shading_mode`,
`depth_opacity_threshold`, and `gaussian_sort_modes`) before another group can
overwrite native last-frame status; failures prevent successful observations.
Depth/alpha/normal/mask meanings come from the native output contract, not mesh
assumptions.

`SimulationManager.bind_gaussian_capture()` and `bind_gaussian_poses()` wrap
DexSim 0.7.0+'s differentiable CUDA capture and pose-fitting bindings for
physics-free `VisualObject` targets (or empty targets for camera-only fitting)
when `approach="splatting"` is active, syncing staged visual transforms before
binding.


## Startup summaries

`sim/_startup_summary.py` collects read-only rows. Manager engine output follows
construction; one scene snapshot follows successful update/render/window-open
with a prepared scene. Pending Newton graph capture defers that snapshot until
an update resolves capture. `prepare()` itself does not print; diagnostics must
not step or finalize to manufacture readiness. `_ready_spawn_topology_revision`
is invalidated at preparation entry and published only after full success.

Gym defers manager output and emits one combined summary at initialization
completion. `startup_summary` controls verbosity; `dexsim_startup_info` controls
native startup information independently of Newton Warp-log suppression.
Scene asset counts use manager-registered UIDs across the scene. Both modes
show sensor details. Full mode also lists object UIDs and shows each registered
direct light's UID, type, and scope.
Warnings/errors remain visible. Device names reuse existing Warp metadata;
diagnostics must not initialize PyTorch CUDA. Requested/resolved Newton solver
and graph status are separate; pending must never be reported as captured.

## Change sites and validation

Use `sim_manager.py` for synchronization/readiness and window sequencing,
`physics/newton.py` for render bridging, `cfg/rendering.py` for conversion,
`sensors/attachment.py` for parent lookup, and `_startup_summary.py` for reporting.
Focused tests: `tests/sim/test_sim_manager.py`, `tests/sim/test_startup_summary.py`,
`tests/sim/test_cfg.py`, `tests/sim/sensors/test_attachment.py`, and
`tests/gym/utils/test_gym_utils.py`.
