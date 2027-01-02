# GS-World

Engine-independent 4-layer contracts (`StateFrame`, `PinholeViews`,
`CameraViews`, `RenderOptions`, `DifferentiableDenoiser`, `Motion`, `Physics`,
`Renderer`, `StateDecoder`, `VisualPoseApplier`, `RenderCapabilities`,
`RenderImages`, `WorldState`, `RigidBodyState`, `ArticulationState`,
`DeformableEntityState`, `LightState`, `MeshRenderState`, `HybridRenderState`,
`Gaussian*` value types, `PointTableBuilder`, `SceneBundle`, `create_renderer`,
and `pose_fit`) live in `gs-world-core` (`import gs_world`).
`embodichain/lab/gs_world/` re-exports those contracts lazily (without
importing `dexsim` or `torch` when loading protocols) and owns the
EmbodiChain/DexSim adapters. `SimulationManager.create_gaussian_renderer`
uses current managed capture; World, target resolution, publication and writes
remain owned by [the simulation system](../simulation-system/simulation-system.md).

Scene rendering (`GaussianRenderer`, `input_representation="managed_scene"`)
consumes logical world poses and renderer-local visual keys and implements
`VisualPoseApplier`. Point-table rendering (`TensorGaussianRenderer`,
`input_representation="gaussian_points"`, `supports_deformable_refit=True`,
preserving `"intrinsics"` gradients) consumes `GaussianPointState` or dense
`BatchedGaussianPointState` either through DexSim (registered as the `dexsim`
plugin under `gs_world.renderers`) or the optional open-source `gsplat` batched
backend (`create_renderer("gsplat")` / `create_point_renderer("gsplat")`).
Both `render(..., *, options=None)` adapters accept optional `RenderOptions`,
explicitly rejecting unsupported stochastic/ReSTIR/dual-seed flags and
non-pinhole or rolling-shutter `CameraViews`. Camera selection preserves IDs,
calibration, clipping and duplicates together. Returned images preserve source
identity and describe channel units/validity. Weighted and expected optical
depth are distinct; Camera's existing depth API is separate.

`SceneToPointConverter` is a DexSim Scene qualification shell that snapshots
its instance baseline, verifies original flat-PLY leaf geometry against native
leaf buffers (no LOD parents, SH0 only, positive uniform fixed scale), and
delegates PLY reading, caching, sharing, `to_points`, and `to_batched_points`
to `gs_world.PointTableBuilder`. Per-call gains multiply the frozen instance
gains; baseline visibility combines owner and element visibility per
environment. Include every intended contributor explicitly. Numerical rigid
placement (`transform_gaussian_geometry`, `batched_transform_gaussian_geometry`)
and `se3_exp` in `embodichain/compute/geometry/` re-export `gs_world.geometry`
without sim imports.

Pose fitting (`fit_object_pose`, `fit_object_poses_batched`) is read-only and
optimizes only selected rigid pose rows. Applying an estimate via
`apply_visual_poses` is separate, delegates to `VisualPoseApplier`, and
**rejects snapshot bindings (`state_mode != "live"`)** as well as unbound or
mismatched-manager estimates. Logical-root writes preserve visual-element
offsets. Native partial failures retain per-element outcomes and reconcile
managed readback where possible; they do not imply rollback. Rebind after
topology, replacement or fixed-offset changes.

`load_scene_bundle(sim, bundle, ...)` in `embodichain/lab/gs_world/scene_ingest.py`
ingests calibrated multi-modal `SceneBundle` assets with R1–R4 guards: it
requires `target_convention == "z_up_right_handed"`, verifies SHA-256 digests
across 3DGS `layers`, PBR `visual_meshes`, `colliders`, and `movable_objects`
before mutating `SimulationManager`, refuses to spawn colliders, movable
objects, or `dynamic_class == "deformable"` assets from
`arbitrary_up_to_scale` bundles unless `allow_approximate_physics=True`,
applies `bundle.calibration` consistently across 3DGS layers, PBR visual
meshes, kinematic colliders, and 3DGS-only / Mesh-only / 3DGS+Mesh movable
objects, and returns `LoadedSceneBundle` (including `visual_mesh_uids` and
`GaussianTarget`s ready for `sim.create_gaussian_renderer(...)`).
`export_world_state(sim, ...)` provides a read-only bridge extracting
`RigidBodyState`, `ArticulationState`, and `DeformableEntityState` into a
canonical `StateFrame[WorldState]` without advancing simulator stepping.

Use the owning [Gaussian guide](../../../docs/source/features/gaussian_splatting.md)
and stereo example (`--tensor-backend dexsim|gsplat`) for the concrete workflow.
Focused contracts are in `tests/lab/gs_world/`, numerical checks in
`tests/compute/geometry/test_gaussian.py`, and native integration in
`tests/sim/test_gaussian_visuals_e2e.py`. Reuse `gs_world.conformance` for
cross-backend rendering verification instead of duplicating assertions.
