# Generation, ingest and UI details

[Topic overview](gen-sim.md). Read this for the selected detailed flow.

### Lifecycle and configuration path

1. `scene-engine` CLI validates that an input image exists and has an accepted suffix, and
   that edit-only mode has an existing output root (`scene_engine/cli/start.py`). With both
   image and edit prompt it generates first, then edits.
2. Generation borrows or owns a `GenSimServices` run. Its role-bound facades create
   only required services, health-check once and release owned transports when the
   run ends. Explicit staged-API clients take precedence and remain caller-owned.
   Configuration and adapter ownership live under `services/`, not the pipelines.
3. Scene understanding produces the table/object model and scene graph; geometry and optional
   articulation stages materialize assets; refinement updates placement.
   `SceneExporter.export()` is the durable generation boundary.
   The staged API in `scene_engine/pipeline/api.py` also persists versioned
   blueprints before materialization. Articulated generation delegates to
   `asset_engine/pipeline/articulation.py`; the shared environment parser accepts
   legacy Scene Engine articulation keys through the Asset Engine loader.
4. Editing imports `scene_export` or restores it from an editable
   `scene_package.zip`. It validates the scene and graph, asks the VLM for a
   typed edit plan, generates assets only for additions, applies layout changes,
   then exports over the same portable directory (`edit.py`).
5. The editable export is `scene_export/` with `scene.json`, `scene_config.json`,
   `scene_graph.json`, `mesh_assets/`, and `articulated_assets/`. Generation and
   editing also build standard `scene_usd/scene.usda`, relocatable `scene.usdz`
   and a DexSim AssetRevision ZIP. Lab owns `preview-scene --usd-file`; preview
   consumes the USD file without GenSim manifests or private state restoration.
   Runtime staging assets are removed after export. These files represent a
   scene, not a complete `EmbodiedEnv` deployment.
6. `asset_engine/pipeline/_generation.py` calls `geometry_reconstruction` for
   `asset-engine generate-mesh` and `articulated_generation` for
   `asset-engine generate-articulation`. After the configured service run,
   `asset_engine/pipeline/_delivery.py` prepares the staged local outputs. It
   uses DexSim `convert_asset` for rigid `usd/asset.usda` and its relative
   dependencies. That USD keeps the GLB's Y-up metre frame and adds a static
   approximate box collider. Articulation publishes validated, self-contained
   `asset.usdc`. For either command, `--package` adds `asset_package.zip`
   with canonical `asset.usda` and AssetRevision metadata. The run manifest
   records input hashes, service selection, the available `request_id`, terminal
   outcome, and output paths. For rigid assets it also records provider pose
   and scale. Failure retains records and available `asset.request.json` evidence.
7. `asset_engine/cli/start.py` sets `PYOPENGL_PLATFORM=egl` for asset ingest,
   builds `JsonStore` and `ParserManager`, then calls `ingest_one_asset()`.
   Ingest accepts mesh formats for canonicalization and `.urdf`/`.usd` for direct copy. Both
   branches hash and archive the source in a UUID asset directory. The direct-copy branch
   copies raw input and saves immediately; only the unified mesh branch normalizes the mesh,
   injects semantic/user extras, runs parser capabilities, and then saves asset/registry JSON
   (`ingest.py`).
   `GeometryParser` measures the canonical OBJ; `PhysicsParser._simready_process`
   separately rereads the archived `identity.source_file` for final normalization.
   Source topology statistics therefore do not describe the final exported mesh.
8. Gradio copies only existing uploaded files into a UUID run root using basename-safe
   destinations. A session-token-owned subprocess performs conversion; its merged output is
   streamed through a queue; success requires exit code zero and a produced
   `asset_simready.glb` or `.obj` (`app_asset_engine.py`).

### Invariants to preserve

- Portable export node IDs must exactly equal scene object IDs. Both importer and exporter
  reject missing or extra graph nodes.
- Editable scene state is Y-up; portable runtime output is Z-up. Export converts world
  position/rotation only. `body_scale` stays on the object instead of being baked into the
  GLB.
- Generation turns the finished scene about world z (`scene_z_rotation_degrees`, 180 from
  the CLI and provider) before `SceneExporter` runs, which puts the photograph's camera on
  +Y. Export-time image comparisons, such as the articulation orientation review, must look
  from that turned side; `generate.py` passes the turn to the exporter.
- Every generated scene must contain a rigid table. Export gives articulated objects a runtime
  USDC plus a GLB edit proxy.
- Export validates and writes the new scene before removing stale assets during overwrite. Do
  not make deletion the first mutation.
- The Scene Engine's internal SimReady processor fixes table physics as kinematic and object
  physics as dynamic; it is distinct from the general asset-ingest pipeline. Rigid assets
  take mass and friction from the `asset_physics` inference the asset parser also uses
  (`asset_engine/parser/_physics_inference.py`), given the description and the generated
  bounding box; the role resolves through the `services` the generation entry point
  passes down, never through the vision client. The mass applies whatever mode the
  answer names, friction only when it is given. Without services or a usable mass an
  asset keeps the light default, and `debug/asset_physics.json` records each outcome.
- Parser capabilities should be idempotent. `ParserManager` runs the selected sequence
  and records `status.parsed` after completion; it does not skip recorded stages.
  The CLI creates a new UUID for each invocation rather than resuming by source hash.
- Gradio remote access requires complete basic auth. Allowed paths are explicit; `.git` and
  dotenv files are blocked; the artifact root cannot be the repository or its ancestor
  (`app_env.py`).
- One `SessionProcessRegistry` slot belongs to one session. Starting a replacement terminates
  the previous process; reset affects only that session. App shutdown terminates process
  groups and discovered descendants (`app_processes.py`).
- Service configuration has explicit legacy and opt-in paths. Without the JSON
  `model_services` section, previous per-owner selection rules remain. Explicit
  profiles resolve only their environment references, with process values before
  `EMBODICHAIN_ENV_FILE`/default dotenv. See the [service guide](../../../embodichain/gen_sim/services/README.md).
- Generation submission timeouts with unknown acceptance are not resubmitted.
  Transport/polling budgets belong to adapters; semantic repair belongs to callers.
  Service audit sidecars remain outside sealed deployment bundles.

### Common failures and recommended change sites

| Symptom | Likely cause / change site |
|---|---|
| Image/edit command rejected before provider calls | CLI mode, input path, or suffix validation in `scene_engine/cli/start.py`. |
| Import says graph IDs differ from scene IDs | Repair the portable producer or edit plan; do not weaken `SceneExportImporter`/`SceneExporter` set equality. |
| Asset looks rotated or scaled twice | Coordinate conversion belongs in exporter/importer world pose handling; GLB geometry and `body_scale` have separate ownership. |
| Articulated asset works while generating but not after import | Check both exported USDC runtime asset and GLB edit proxy creation/copy. |
| Ingest reports a supported file but no canonical asset | Inspect `ingest.py` format branch and the selected parser capability; direct-copy and normalized meshes follow different paths. |
| Gradio conversion finishes without an artifact | Treat nonzero exit or absent `asset_simready.{glb,obj}` as failure; inspect the session's streamed subprocess output. |
| Remote UI exposes or cannot serve a path | Change `app_env.py` allowed/blocked-root policy, not component callbacks. |
| A new run kills an older run | Expected only within the same session token; otherwise inspect session-token propagation into `SessionProcessRegistry`. |

## Grouped layouts

Grouped randomization consumes a rigid-GLB table export and explicit support
graph. Default SLSQP repair and opt-in CPU/CUDA rejection sampling have distinct
proposal distributions. UID-addressed streams, logical ordinals and whole-attempt
accounting preserve prefixes across batch sizes. GenSim owns group/member
transforms, source/config snapshots and persisted canonical CPU-float64 poses.
For authored Scene Engine tabletops, v4 converts the selected table-local
height to arena Z and validates the safe rectangle already stored in arena XY.
If the rectangle is rotated, v4 samples inside a conservative arena-aligned
rectangle within it without reselecting the tabletop. Axis-aligned inputs keep
the standard detector path; legacy baselines require an axis-aligned declaration.

Versioned intra-group policies add explicit non-root XY/yaw targets and fixed
roots; empty targets preserve the group path. Numeric postorder subtree proposals
use dynamic envelopes. Materialized layouts still validate whole footprints,
source identity and grouping assumptions. Candidate geometry does not prove
stability or task acceptance; shared Scene services retain their own check and
restore contracts.

Baseline cache, persistence and loading modules own saved-run identity and
pose-only playback. Restoring display evidence does not advance physics or turn
rendered poses into a physical reset. Keep generation and replay artifact
ownership separate from source exports and collection receipts.
