# Generative simulation

GenSim owns image/text understanding, asset generation, editable scene graphs
and portable outputs. Generated scenes are not complete Gym deployments.

## Entry points and resolution

Paths are relative to `embodichain/gen_sim/` unless qualified.

| Request | Owner |
|---|---|
| Model service configuration, adapters and ownership | `services/`; [service guide](../../../embodichain/gen_sim/services/README.md) |
| External scene-provider lifecycle | `scene_providers.py`: request/job/cancellation contracts and selected entry-point loading. [Integration guide](../../../docs/source/features/generative_sim/scene_providers.md) |
| Public staged workflow | `workflow.py`: Task Plan loading, provider job operations, generated-scene validation, qualification and deterministic deployment preparation |
| Unified command dispatch | `embodichain/cli/gensim.py`: `gensim asset ingest`, `scene generate/edit/expand/preview`, `task plan`, `run`, `ui`; legacy top-level commands remain in `embodichain/cli/main.py` |
| Remove robot hardware from a dual-arm head-camera frame | `scene_engine/cli/robot_cleanup.py` and `_robot_cleanup.py`: `gensim image clean-robot`, scoped masks, image-to-image edit, RGB audit |
| Image to native execution | `_workflow.py`, `_run_config.py`, `_run_binding.py`, `_run_execution.py`; [command and run guide](../../../embodichain/gen_sim/README.md) |
| Generate/edit CLI modes | `scene_engine/cli/start.py` |
| Image → scene | `scene_engine/pipeline/generate.py`: `generate_scene_from_image()` |
| Edit portable scene | `scene_engine/pipeline/edit.py`: `edit_scene()` |
| Audited image/edit stages | `scene_engine/pipeline/api.py`: `analyze_image()`, `analyze_edit()`, and their materialization functions |
| Prepare source GLB geometry before publication | `scene_engine/asset_normalization.py`: `normalize_source_scene_assets()`; owned declarations and content-addressed output, no simulator |
| Portable scene contract | `scene_engine/pipeline/utils/scene_exporter.py`, `scene_importer.py` |
| Grouped layouts from an existing export | `scene_engine/cli/randomization.py`, `scene_engine/randomization/generation.py` |
| Baseline cache, saved runs and pose playback | `scene_engine/randomization/baseline.py`, `persistence.py`, `loading.py` |
| Whole-scene USD package | `scene_engine/pipeline/utils/scene_usd.py`: `build_scene_usd()`, direct preview loading; `usd_scene.py`: entity index |
| DexSim AssetRevision delivery | `scene_engine/pipeline/utils/scene_package.py`: SDK packaging, semantic package validation and workspace recovery; [output contract](../../../embodichain/gen_sim/README.md#relocate-and-reopen-a-scene-engine-package) |
| General asset ingest | `asset_engine/pipeline/ingest.py`: `ingest_one_asset()` |
| Standalone asset generation | `asset_engine/cli/start.py` dispatches to `asset_engine/pipeline/_generation.py`; `asset_engine/pipeline/_delivery.py` prepares local USD and optional packages. [Usage](../../../embodichain/gen_sim/README.md#generate-one-rigid-mesh) |
| Asset orientation and scaling orchestration | `asset_engine/utils/_simready_pipeline.py`; `simready_utils.py` and `full_blender.py` retain geometry/render/export adapters and entry points |
| Articulated asset materialization for Scene Engine | `asset_engine/pipeline/articulation.py`; provider transport under `services/` |
| Web app launch/configuration | `gensim ui` replaces its process with `gradio_ui/gradio_app.py`; `app_env.py` retains auth and allowed-root rules |
| Shared dotenv syntax | `env.py`; environment and service readers retain key selection, missing-file and precedence policies |
| Session-owned subprocesses | `gradio_ui/app_processes.py`: `SessionProcessRegistry` |
| Frozen placement declaration → normative evidence binding | `task_engine/evidence.py` → [TaskSpec evidence boundary](../task-spec/task-spec.md#physical-evidence-boundary) |

Generation validates input, understands the scene, materializes geometry and
articulation, refines placement and exports. Editing imports an existing scene,
validates a typed plan, generates additions and overwrites the export. Combined
image/edit mode generates first. [Pipeline details](pipeline-details.md) own
stage, ingest, resume, UI and grouped-randomization contracts.

Full scene providers are separate from model-service roles. The selected
`embodichain.gensim_scene_providers` adapter owns its external job transport and
materialization, while GenSim owns task requirements, qualification and deployment
validity. Task plans, generated scenes, qualification reports and prepared
deployments use separate immutable manifests. Expected scene incompatibility is a
structured qualification result; artifact corruption and transport failure remain
errors. These operations reserve the durable identity and feedback boundary needed
by a later bounded agent loop, but do not implement an agent runtime, MCP transport
or automatic retry loop.

Run configuration forwards provider options into the hashed request and records
the job reference before waiting. The command guide covers timeouts, completed
scene reuse and optional native grasp-label preparation. The
[RoboHome cup-on-tray example](../../../examples/gensim/robohome_pick_place/README.md)
exercises the external-provider workflow through native task execution.

Owned transports close when the run exits; explicit legacy clients and supplied
service runs remain caller-owned. Chat requests own their stateless transport.
Edit: import export → validate graph/typed edit plan → generate additions
→ change layout → overwrite export. Combined image/edit mode generates first.

`gensim run` binds a generated scene to a trusted embodiment/execution policy,
preflights Task Program and uses ordinary Gym demo execution. Placement,
relative placement, axis alignment and held-transport targets bind from measured
rigid geometry; optional calibration, room, recording and arm-anchor fields are in
the command guide. A run whose embodiment declares no hand-over pose can opt in to
one at the arm-root midpoint (`binding.handover_pose`). An authoring-only hybrid plan is lowered first by
`task_engine/intent_lowering.py`: each intent step becomes the closest bindable
call, `intent_lowering.json` reports approximations and missing calls, and a
plan with a step that has no bindable call stops before deployment. Lowered
placements may carry a region of their support or container. They measure a
floor that a generated mesh splits into near-coplanar pieces as one, leave out
floor under raised parts such as handles, leave room for objects set down there
later, and turn an object that does not fit unless the plan aligns it. An object
a container cannot hold on a measured floor is let go over its top and checked to
end inside it, not where it was let go. With opt-in
`binding.lowest_reachable_release`, `_run_release.py` plans the program's first
pick before execution at increasing release heights with live container
collision checks. It stops at the first feasible height and uses the same grasp
label limit for execution. Opt-in `binding.reject_open_contact` makes every
bound antipodal grasp label exclude physical trials in which an open pad
touches the target before the hand closes; it keys its own label cache. Held
moves continue from the last held pose and
orientation, relative placements keep it, and pointed parts use per-object
AxisAlign target axes (a later turn toward another direction is made held).
Returning the arms parks each arm whose embodiment defines a parked posture. Press,
hinge and slide steps bind to the operated link and joint of a generated
articulated asset (`_articulated_parts.py`); two-arm holds and pours bind through
`simulation.coordinated_transport` and `simulation.pour` from measured geometry. Its
source graph stays unbound; bound graph/deployment have
separate run-owned paths. Ambiguous
references reject and failures retain stage artifacts. Native success and
normative TaskSpec certification remain distinct. See the
[command guide](../../../embodichain/gen_sim/README.md) and provider-free
[scripted reproduction](../../../examples/gensim/scripted_pick_place/README.md).

Automatic placements default to 0.02 m release clearance above their measured
resting target and a 0.4 s open-command hold on the native control grid. Explicit
clearance/Place timing declarations keep their ownership. Opening, terminal
separation, resting-position and stability evidence are unchanged; clearance
and actuation time are planning behavior, not weaker acceptance thresholds.

`_run_image.py` owns the optional head-frame preprocessing handoff. A verified
`input_camera` declaration pins the raw head frame by hash. Task Engine and
scene generation consume a single effective image. Task Plan reuse copies the
previous run's effective image and checks its input provenance and pixel audit.

Articulated USDC admission allows absent `gen_sim:closedPosition` metadata;
present declarations must identify a finite joint-limit endpoint. Missing
endpoint semantics remain unknown. Operation-specific target qualification
belongs to the [source control bindings](../scene-services/scene-services.md).

One `GenSimServices` run lazily resolves selected model capabilities and closes
owned transports; injected clients/runs remain borrowed. Python configuration
overrides external-file discovery, then environment/user/bundled/legacy sources
follow their declared priority. Invalid selected files fail instead of falling
through. Only the selected installed adapter entry point loads. `services validate`
constructs without provider requests; `doctor` also initializes roles and health
checks. The [service guide](../../../embodichain/gen_sim/services/README.md) owns
configuration, adapter and wire contracts. Dotenv syntax is shared; caller
selection and process-environment precedence stay separate.

One-shot TaskSpec generation uses the verified image snapshot for scene
understanding and geometry generation. Its heading audit records the original
image path and the digest of the verified bytes, not the temporary snapshot path.
Staged analysis also uses a snapshot; it rechecks the original inputs before
publishing a versioned blueprint.
Materialization checks source/mask hashes, copies supplied
scene/graph state and closes only owned clients. Move/delete-only edits need no
generation client. Blueprint audit documents are not runnable deployments.
Whole-scene rotation also rotates graph relations/table regions; directional
vocabularies require quarter turns.
[Task Engine](../task-engine/task-engine.md) owns unbound instruction planning.

## Durable scene boundary

- `scene_export/` contains scene/config/graph JSON and mesh/articulation assets;
  imported/exported graph node IDs must equal object IDs.
- Rigid exports carry conservatively measured uniform GLB color properties and
  content-bound provenance. Opacity uses authored GLB floating-point alpha and
  material mode before library color quantization. Material extensions and
  external buffers withhold GLB-only color proofs, including on replay. Authored
  base-color texture declarations remain ineligible even if their image is missing. Unsupported
  geometry, textures and mixed appearance leave the measurement unverified.
  Role checks verify measured proofs against the mesh the deployment consumes,
  including the legacy `shape.fpath` selection. Proxy GLB proofs cannot certify
  the appearance of packaged USD prims; a runtime-material measurement is required.
- Editable state is Y-up and runtime output Z-up. Preserve `body_scale` separately.
  Native execution bakes scale/axis conversion into run-owned OBJ vertices and
  isolated material sidecars; GLB node transforms alone are insufficient.
- Every generated scene contains a rigid table. Articulations retain runtime
  USDC plus edit-proxy GLB, with distinct native-root and proxy placement.
  Articulations with mesh colliders and unsupported visual primitives keep
  legacy height fitting rather than baking the proxy fit. Existing Z-up USD with
  local sublayers or references also keeps that fit. Delivery flattens composed
  USD into a private runtime copy after checking local dependencies, without
  changing the editable layers.
- Generation, editing and staged materialization produce `scene_usd/` with
  provenance-bearing `scene.usda`, relocatable `scene.usdz` and `scene_package.zip`.
  DexSim owns canonical `/Asset` packaging, AssetRevision `2.0-draft` validation,
  dependency digests and provenance. The private processed-USD exporter is isolated
  in `scene_package.py`. Packaging grants no capability or certification;
  unmeasured quality stays unknown. Delivery failures propagate and stale delivery
  files are invalidated when editable exports are replaced. Scene Engine owns
  the static layout, semantic graph projection and package-local asset
  references in `_scene_package_metadata.py`. Edit and rigid randomization can
  restore an inventoried v1 workspace from a ZIP after checking semantic
  agreement with the included config and graph.
- Lab-owned `preview-scene --usd-file` loads standard USD through
  `SimulationManager.add_usd` without interpreting producer identity/joint tags.
  Manifest and native-asset preview adapters are removed.
- USD texture copies bake image-origin conversion while retaining authored UVs;
  native glTF textures keep original pixels. Use ordinary USD texture nodes.
- Overwrite validates/writes before stale deletion. Scene Engine's internal
  SimReady and general asset ingest remain separate flows.

## Shared scene services

GenSim adapters retain Y-up conversion, hierarchy traversal and edit propagation.
`sim.scene` owns shared support/group/layout/state operations and their CPU
strategies; `compute.geometry` owns pure tensor proposals. Shapely/Trimesh/SLSQP
remain CPU algorithms. `GravitySettler` owns its temporary simulator and optional
convergence checks. General services consume explicit UID/geometry, not GenSim
models, masks or output directories.

Grouped layouts retain explicit support graphs, source snapshots, logical
proposal identity and attempt accounting. Rejection sampling differs from SLSQP
repair; CUDA selection is explicit and batch boundaries cannot change prefixes.
See [pipeline details](pipeline-details.md#grouped-layouts) for hierarchy,
canonicalization and pose-only playback boundaries.

## Runtime and extension boundaries

GenSim can consume precision assembly through the reusable
`embodichain/toolkits/assembly/` API; see
[assembly assets and precision](../assembly-assets/assembly-assets.md)
for pinned mjfit adaptation, portable manifests and native/USD construction.
It does not use Scene Engine inference or the general SimReady decomposition
pipeline, because approximate recooking can consume an assembly's clearance.

Live generation/execution share a process and retain `hybrid`: renderer
selection is process-wide and closing a temporary World does not reset it.

`EMBODICHAIN_BLENDER_EXECUTABLE` selects the Blender application for Eevee
graphics initialization; otherwise `EMBODICHAIN_BLENDER_PYTHON` selects the
isolated interpreter. Both follow shared-dotenv/process precedence.
Blender operations run through `_blender_runtime.py` in the separately selected
worker environment. The worker loads operations/direct dependencies, without
Torch, DexSim or business-framework initialization. Files cross the boundary;
Blender objects and business native-library paths do not. Runtime profiles belong
to [docker](../../../docker/README.md).

Gradio owns allowed roots, auth, UUID artifacts and session-owned subprocesses.
Replacement runs terminate the prior process for that session. Remote access
requires complete basic auth; existing process env values retain priority.
Asset/source registry and task composition remain owned by their existing
subsystems. Frozen placement/control evidence normalizes through Task Program;
TaskSpec separately applies normative criteria.

## Focused validation

| Boundary | Coverage |
|---|---|
| Scene/graph/pose/overwrite and staged API | `tests/gen_sim/scene_engine/` |
| Asset ingest and standalone mesh generation | `tests/gen_sim/asset_engine/` |
| Service discovery, parsing and lifetime | `tests/gen_sim/services/`, `tests/gen_sim/test_gen_sim_env.py` |
| UI roots, auth and process ownership | `tests/gen_sim/gradio_ui/` |
| CLI and execution handoff | `tests/cli/test_gensim.py`, `tests/test_main.py`, `tests/gen_sim/test_workflow.py` |
| DexSim package schema, bytes, dependency closure and namespace preservation | `tests/gen_sim/scene_engine/test_scene_package.py` |

Choose provider/simulator tests for the changed boundary; unit checks alone do
not establish remote model quality or native task success.
