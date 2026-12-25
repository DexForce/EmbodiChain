# Model services

GenSim workflows depend on model capabilities. `GenSimServices` selects adapters
by role, creates them only when needed, records calls, and releases owned
resources when a run ends. Task interpretation, scene processing and physical
acceptance remain with their respective owners. The service layer provides no
agent loop and does not establish physical success.

```mermaid
flowchart TB
    entry["CLI / Python / Gradio"] --> engines["Task / Scene / Asset workflows"]
    engines --> facade["Compatibility facades and typed requests"]
    facade --> run["GenSimServices: one run"]
    config["Explicit configuration or legacy settings"] -.-> run
    registry["ServiceRegistry: adapter factories"] -.-> run
    run --> adapter["Role-bound adapters"]
    adapter --> providers["Model / generation services"]
    run --> records["Safe selections and call records"]
    contracts["Capability Protocols"] -.-> facade
    contracts -.-> adapter
```

## Select a role

| Roles | Capability and responsibility |
|---|---|
| `task_interpretation` | Structured instruction interpretation |
| `task_image_grounding`, `task_semantic_planning` | Image evidence and catalog-constrained graph planning |
| `graph_localization` | Explicit display translation |
| `scene_understanding`, `scene_edit` | Scene/image interpretation and edit plans |
| `scene_asset_orientation`, `scene_asset_dimensions` | Scene-owned asset orientation and size queries |
| `asset_orientation`, `asset_dimensions`, `asset_semantics`, `asset_physics` | General SimReady asset annotation |
| `image_generation`, `image_segmentation` | Image artifacts and prompted RLE masks |
| `geometry_reconstruction` | Meshes with coarse layout |
| `articulated_generation` | Validated USDC delivery |
| `articulation_jobs` | Optional Gradio submit/status/cancel/download management |

Roles can share a profile or select different models and endpoints. The image
Task Engine requires no geometry, segmentation or articulated-generation server.
Use `embodichain asset-engine` for general mesh ingestion, as described in
[Asset Engine](asset_engine.md).

To choose endpoints, inject a Python run or add an adapter, follow
[Configure GenSim model services](../../guides/gensim_model_services.md).
An [external scene provider](../../guides/scene_providers.md) supplies a whole
scene package through a separate job interface.

## Errors and audit records

Structured chat preserves the original user-message boundary, sorted schema text
and JSON-mode parsing. Invalid model content remains eligible for the owner's
bounded diagnostic repair. Transport/timeout failures are separate. Adapters own
HTTP retries and polling; accepted jobs are not resubmitted after polling errors,
and uncertain generation submissions raise `SubmissionUnknown`.

`selections()` exposes used role/adapter/model/source identities. `records()` adds
operation, elapsed time, status, attempts and artifact references, plus numeric
usage when supplied. Keys, prompts and provider error bodies are excluded. CLI
runs publish `service_calls.json`; Python users can call `write_records(path)`.
Audit sidecars must stay outside sealed bundles.

For offline checks, run `tests/gen_sim/services` and the relevant engine tests.
The explicit `scripts/validation/task_engine_images.py` harness separately runs
the pinned 20-image cohort with configured model access. Passing its semantic
acceptance does not qualify simulator execution, physical success or arbitrary
future model outputs.

See the [public service API](../../api_reference/public_api.rst) for exported
contracts, configuration, registry and classified exceptions.
