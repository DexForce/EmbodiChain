# Asset Engine

**Asset Engine** owns asset preparation and articulated-asset generation. Its
SimReady pipeline converts an existing mesh into an asset with normalized
geometry, generated semantic and physical metadata, and mesh/USD outputs.
The implementation lives in `embodichain.gen_sim.asset_engine`; mesh conversion
uses the `embodichain asset-engine` command.

The former `embodichain simready` command has been renamed to
`embodichain asset-engine`; update existing scripts to use the new entry point.

Use the SimReady pipeline when you already have a mesh to prepare for scene
construction. [Scene Engine](scene_engine.md) owns image-based scene generation,
editing, support relationships, and export. [Scene Services](../sim/scene/index.md)
compose configurations and prepare physical layouts after asset preparation.

## Place in the architecture

The asset package contains several entry points with different inputs and
configuration owners:

| Entry point | Input and output | Owner under `embodichain/gen_sim/` |
| --- | --- | --- |
| [`embodichain gensim asset from-blender`](#blender-to-simready-usd) | Blender project or GLB selection → one physical USD and local GLB | `asset_engine/cli/blender.py`, `asset_engine/pipeline/_blender.py` |
| `embodichain asset-engine` | One local asset directory → UUID asset directory and registry entry | `asset_engine/cli/start.py`, `asset_engine/pipeline/ingest.py` |
| SimReady browser workflow | Uploaded mesh/material files → the same CLI conversion and a downloadable mesh | `gradio_ui/app_asset_engine.py` |
| Scene Engine asset preparation | Generated meshes and graph-conditioned placement inputs → scene-owned prepared assets | `scene_engine/pipeline/utils/simready_processor.py` |
| Articulated asset generation | Image/text observations and scale metadata → validated articulated USDC | `asset_engine/pipeline/articulation.py`, `asset_engine/clients/articulated_generation.py` |

The general CLI and Scene Engine's internal processor are separate processing
flows. The general CLI does not generate a scene graph, choose task roles, or
build a runnable Gym deployment. A physics-mode annotation of `articulation`
also does not synthesize links or joints; use the separate generation service
under [articulated asset generation](#articulated-asset-generation).

## Blender to SimReady USD

Use `embodichain gensim asset from-blender` to prepare **one rigid asset**
offline. The converter snapshots the active scene at its saved frame. You can
group a cup and its handle, or export a fixed room as one static object.
Convert independently moving objects separately. The command does not infer
joints or task roles, call model services, or register the result in a catalog.

Use the GenSim installation with DexSim's SimReady USD auditor and a Blender
worker with USD and glTF support. Blender 4.5 LTS was tested. Select the
application with `EMBODICHAIN_BLENDER_EXECUTABLE` or the isolated bpy interpreter
with `EMBODICHAIN_BLENDER_PYTHON`. The application takes precedence.
Only open trusted assets. The worker disables embedded script execution on
open but can still read linked project resources. Keep external dependencies
available or pack them in Blender. A GLB input must be self-contained.

```bash
export EMBODICHAIN_BLENDER_EXECUTABLE=/opt/blender/blender
embodichain gensim asset from-blender --input kitchen.blend --list-objects

# Adapt the exact names to the listing. Supply the measured mass in kilograms.
embodichain gensim asset from-blender --input kitchen.blend \
    --object "Cup" --object "Handle" --body dynamic --mass-kg 0.1 \
    --output outputs/cup --package

embodichain gensim asset from-blender --input kitchen.glb \
    --object "Tray" --object "Rim" --output outputs/tray
```

| Choice | Effect |
| --- | --- |
| `--object NAME` | Repeat for each part. Omit to snapshot all visible geometry. Meshes, curves, text and surfaces are evaluated as meshes. Hidden, missing or faceless requested parts fail conversion. Lights and cameras are excluded. |
| `--origin center` (default) | Subtract the combined axis-aligned bounds center. Add `selection.pivot_m` in Z-up meters to restore the original scaled placement. Use `--origin world` to keep world coordinates. |
| `--scale` | Positive uniform multiplier after Blender units are converted to meters. Defaults to 1. Parent transforms and scale are baked once. |
| `--body static` (default) | Uses `--collision triangle_mesh` per mesh to retain cavities. You can explicitly choose `convex_hull` for volumetric meshes. |
| `--body dynamic` | Requires positive `--mass-kg` for the whole body. Uses one convex hull per mesh. Split hollow objects into volumetric parts to avoid closing openings. Planar parts cannot provide a hull. |
| `--friction`, `--restitution` | Static and dynamic friction share a nonnegative value (default 0.5). Restitution ranges from 0 to 1 (default 0). |

Choose a fresh output directory. Publication follows a geometry check, local
dependency check and DexSim source audit. If packaging is requested it must
also succeed. Move the directory together to keep texture references valid.

| File | Use |
| --- | --- |
| `usd/asset.usda` | Z-up meters, default prim `/Asset`, physical colliders and USD Preview Surface materials. |
| `asset.glb` | Y-up, metric, geometry-only mesh for measurement. Do not use this proxy to verify color or other visual properties. |
| `manifest.json` | Input file digest, selected names, Blender version and frame, bounds, pivot, physics, material substitutions and output hashes. The source digest covers the main file only. |
| `audit.json` | DexSim source checks and parser warnings. Runtime contacts, task success and certification require separate evaluation. |
| `asset_package.zip` | Optional validated DexSim AssetRevision archive from `--package`. |

Review `selection.default_material_objects` and `selection.fallback_surfaces`
in the manifest. Missing slots receive a default material. A material with
no exported Preview Surface receives neutral gray. Bake procedural materials
before conversion when their appearance matters.

Load the asset using the regular [rigid object](../sim/sim_rigid_object.md)
configuration in an existing simulation. The example assumes the centered
cup export above.

```python
from embodichain.lab.sim.cfg import RigidObjectCfg, UsdSourceCfg

cup = sim.add_rigid_object(
    RigidObjectCfg(
        uid="cup",
        source=UsdSourceCfg(
            file_path="outputs/cup/usd/asset.usda", source_prim_path="/Asset"
        ),
        asset_physics_mode="preserve",
        source_pose_mode="config",
        init_pos=[0.45, 0.02, 0.85],
    )
)
sim.prepare()
```

For a task-conditioned scene, a [scene provider](../../guides/scene_providers.md)
must additionally compose the rigid assets, identify their roles and publish
a scene manifest and runtime USDZ.

## Model-service ownership

Asset annotation can select separate orientation, dimension, semantic and physics
roles through [Model services](model_services.md). For setup, follow
[Configure GenSim model services](../../guides/gensim_model_services.md).
`ParserManager` and ingestion accept a caller-owned `GenSimServices` run.
Model clients are created on demand. The legacy environment and JSON settings
below apply when explicit profiles are absent.

## Prerequisites

Install EmbodiChain with the `gensim` extra and configure the isolated Blender
worker using [Installation](../../quick_start/install.md#optional-generative-simulation-gensim).
Keep the main EmbodiChain environment active; Blender jobs use the interpreter
selected by `EMBODICHAIN_BLENDER_PYTHON`.

The full mesh workflow uses Trimesh, offscreen rendering through Pyrender/EGL,
USD conversion dependencies, and a multimodal model endpoint compatible with
chat completions. Configure these values before starting the CLI:

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_MODEL="your-multimodal-model"
export OPENAI_BASE_URL="https://your-provider.example/v1"
export EMBODICHAIN_BLENDER_PYTHON="/absolute/path/to/.venv-blender/bin/python"
```

Nonempty `OPENAI_API_KEY`, `OPENAI_MODEL`, and `OPENAI_BASE_URL` environment
values override `llm.openai_compatible` in
`embodichain/gen_sim/asset_engine/configs/gen_config.json`. All three resolved
fields are required, including the base URL. Model responses must include the
JSON content expected by classification, dimension, semantic, and physics
processing. General mesh conversion reads these environment variables and JSON
settings; articulation-service settings have a separate dotenv loader.

## Quick start

Put one asset and its sidecars in a directory. Mesh discovery checks files
directly inside that directory; it does not unpack archives or recursively
choose meshes from subdirectories.

```text
raw_cup/
  cup.obj
  cup.mtl
  textures/
  config.json       # Optional semantic and dimension hints
```

Run one conversion:

```bash
embodichain asset-engine \
  --input_dir /path/to/raw_cup \
  --output_root /path/to/prepared_assets \
  --category cup
```

The module entry point accepts the same arguments:

```bash
python -m embodichain.gen_sim.asset_engine.cli.start \
  --input_dir /path/to/raw_cup \
  --output_root /path/to/prepared_assets \
  --category cup
```

| Argument | Meaning |
| --- | --- |
| `--input_dir` | Required directory containing one asset and its material/texture sidecars |
| `--output_root` | Required root for UUID asset directories and `registry.json` |
| `--category` | Required category stored in the asset's identity |

Each invocation creates a new UUID. The source folder hash records provenance;
it does not deduplicate repeated runs or automatically resume an earlier asset.
Select pipeline settings in `gen_config.json`; the CLI exposes the three
arguments above.

## Input selection and processing

The configured mesh preference is `.glb`, `.gltf`, `.obj`, `.ply`, then `.stl`.
Within the first available format, ingest chooses the first filename in sorted
order. Put only the intended source asset in the input directory.

With the shipped configuration, a top-level `.urdf` or `.usd` file selects
**direct-copy mode**, even when mesh files are also present. This mode archives
and copies the directory, saves its metadata, and returns without running the
parser sequence. It does not produce a normalized SimReady mesh or newly
inferred physics. Other USD extensions are not in the default ingest format list.

```mermaid
flowchart TD
    input["One input directory"] --> archive["Hash source, allocate UUID, archive input"]
    archive --> kind{"Configured input branch"}
    kind -->|"URDF or USD"| copy["Copy raw files to asset_source"]
    copy --> save["Save asset.json and registry.json"]
    kind -->|"Mesh"| source["Prepare canonical asset_source/asset.obj"]
    source --> inspector["Inspect asset and measure canonical geometry"]
    inspector --> physics["Normalize archived source mesh and infer physics"]
    physics --> outputs["Export mesh, USD, and browsing thumbnail"]
    outputs --> save
```

For mesh inputs, `ParserManager.DEFAULT_PIPELINE` runs these stages in order:

| Stage | Current behavior and output |
| --- | --- |
| Ingest and source preparation | Archive original files; create a canonical OBJ and material sidecars under `asset_source/` |
| `inspector` | Populate `asset_data` with the selected type, format, and source path |
| `geometry` | Optionally clean/decimate the canonical mesh with Blender; record topology, bounds, and counts in `parsed.geometry` |
| `physics` | Render the archived selected source, infer orientation/dimensions, uniformly scale and export the final mesh, generate semantics, and infer physical parameters |
| `usd` | Convert the final OBJ, when present, into a USD package using the resolved physical parameters |
| `internal` | Render a browsing thumbnail and record its path or rendering error |

The geometry parser measures the canonical source OBJ. The physics stage
separately reads the archived `identity.source_file` for final normalization;
its generated mesh is not necessarily the geometry measured by the geometry
parser. Inspect the final artifact when validating dimensions or topology.
Final mesh export places the bottom-face bounding-box center at the origin.

## Configuration

The source of truth is
{download}`gen_config.json <../../../../embodichain/gen_sim/asset_engine/configs/gen_config.json>`.
The following table distinguishes shipped defaults from optional modes:

| Setting | Shipped value | Effect |
| --- | --- | --- |
| `ingest.source_preparation.mode` | `"trimesh"` | Canonical OBJ conversion; `"blender"` enables ingest remesh, UV unwrap, and texture baking |
| `mesh_processing.trimesh_ingest.scene_mesh_strategy` | `"first"` | Source conversion selects the first geometry in a Trimesh scene; `"concatenate"` combines its geometries |
| `mesh_processing.trimesh_ingest.visual.pbr_base_color_only` | `true` | Source conversion retains the PBR base-color texture rather than every PBR material channel |
| `mesh_processing.blender_cleanup_decimate.enabled` | `true` | Enables Blender cleanup and decimation in the later geometry stage |
| `mesh_processing.simready_finalize.render_resolution` | `1024` | Resolution used for finalization views |

Choosing `trimesh` changes ingest source preparation only. The default geometry
stage still calls Blender, and later stages still need rendering and model
services. To skip the geometry stage's Blender operations as well, set:

```json
{
  "ingest": {
    "source_preparation": {"mode": "trimesh"}
  },
  "mesh_processing": {
    "blender_cleanup_decimate": {"enabled": false}
  }
}
```

These are selected fields to edit in the existing configuration, not a
replacement for the full file. `mesh_processing.blender_remesh_bake` controls
remesh resolution, decimation, UV layout, and diffuse/normal baking for Blender
ingest. `blender_cleanup_decimate.cleanup` and `.simplify` control the separate
geometry stage.

### Model settings

`llm.openai_compatible` accepts `api_key`, `model`, `base_url`, and
`default_query`. For endpoints requiring an API-version query parameter, set
`default_query` in the JSON configuration according to that endpoint's contract.
Changing the ingest mode does not disable model inference.

### Per-asset hints

An optional `config.json` beside the input mesh can provide authored semantics
and text supplied to finalization:

```json
{
  "semantic": {
    "tags": ["cup", "tableware"],
    "description": "A ceramic cup."
  },
  "extra_info": {
    "simready_info": "The cup is approximately 0.10 m tall."
  }
}
```

The mesh branch imports semantic tags/description and passes
`extra_info.simready_info` to the model as a hint. Direct-copy mode returns
before these injection steps. Hints do not constrain dimensions as a measured
calibration would.

## Outputs and simulation use

A completed mesh run has this layout; sidecars and thumbnails depend on the
corresponding stage results:

```text
prepared_assets/
  registry.json
  <asset_id>/
    asset_archive/<input-name>/    # Original files and sidecars
    asset_source/                 # Canonical OBJ, MTL, and textures
      asset.obj
    asset_simready/
      asset_simready.glb
      asset_simready.obj
    asset_usd/
      asset_simready_inst.usdc
      ...                         # Base USD, USDZ, and texture resources
    <asset_id>.png                 # Browsing thumbnail, when rendered
    asset.json
```

`registry.json` maps asset IDs to directories and categories. Within `asset.json`:

- `identity` records the source, ingest mode, and preparation mode; the top-level
  `ingest_sha256` identifies source contents and relative paths.
- `asset_data` describes the inspected source. Final mesh and USD locations are
  recorded separately under `simulation.sim_ready.sim_ready_path` and
  `usd.usd_path`.
- `parsed.geometry`, `semantics`, and `physics` contain measured source geometry,
  authored/generated semantics, and resolved physical properties. A failed
  physics inference can fall back to defaults, with `physics.source="default"`
  and zero confidence.
- `status` records processing state. `parsed=true` means the manager completed
  its sequence; it does not set `validated=true` or certify physical/task success.
  Inspect stage-specific errors such as `parsed.geometry.error` and `internal.error`.

Preview the final mesh, or the concrete USD file:

```bash
embodichain preview-asset \
  --asset_path "/path/to/prepared_assets/<asset_id>/asset_simready/asset_simready.glb" \
  --asset_type rigid --viser

embodichain preview-asset \
  --asset_path "/path/to/prepared_assets/<asset_id>/asset_usd/asset_simready_inst.usdc" \
  --asset_type rigid --viser
```

Replace `<asset_id>` with the generated directory name. Keep USD package
resources together. Use the owning [object configuration](../sim/sim_assets.md)
when declaring the asset in a simulation; choose source-physics preservation
or an explicit typed overlay there. [Scene Services](../sim/scene/workflows.md)
then provide layout, settling, and measured preparation checks.

## Browser workflow

Launch the existing engine workspace:

```bash
python -m embodichain.gen_sim.gradio_ui.gradio_app
```

In **Asset engine → SimReady**, upload the mesh and required material/texture
sidecars, enter a category, inspect the input preview, and run SimReady. The
panel copies uploads to a session run directory and invokes the same CLI in a
subprocess. It streams logs and reports success only after a zero exit code and
an existing `asset_simready.glb` or `.obj`. Reset/replacement stops that session's
previous run. The panel also contains a separate articulation-generation workflow.

## Articulated asset generation

`generate_articulated_usdcs` accepts explicit asset records, image observations,
coarse scales, and an `ArticulatedGenerationClient`. It generates and normalizes
USDC assets and updates record paths/scales; Scene Engine continues to own scene
layout and export.

This client reads `ASSET_ENGINE_ARTICULATED_GENERATION_*` service settings from
the shared `embodichain/gen_sim/.env`, with legacy
`SCENE_ENGINE_ARTICULATED_GENERATION_*` aliases. Those keys configure service
URL, timeout, retry budget, and endpoints, independently of the general mesh
pipeline's `OPENAI_*` settings. See the
{ref}`asset API reference <simready_asset_api>`
for client and generation entry points.

## Diagnose a run

| Symptom | Check |
| --- | --- |
| Missing model configuration | Resolve all three `OPENAI_*` fields before starting the process; verify chat-completions content includes the expected JSON |
| No final mesh after a successful ingest | Inspect `identity.ingest_mode`; direct-copy inputs only preserve raw files |
| An unexpected source mesh was selected | Check top-level input files, format preference, and same-format filename ordering |
| Blender errors in `trimesh` mode | Inspect the separate geometry cleanup setting and `EMBODICHAIN_BLENDER_PYTHON` |
| Rendering or thumbnail failure | Inspect EGL/offscreen rendering support and the recorded stage error; source conversion mode does not configure the renderer |

For preview modes and asset loading, see [Previewing Assets](../../guides/preview_asset.md).
For mesh preparation utilities outside this workflow, see
{doc}`/features/toolkits/index`.
