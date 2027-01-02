# External Scene Providers

Use this integration when your generator can deliver a complete scene for
a [Task Engine plan](../overview/generative_sim/task_engine.md).
The provider owns generation jobs and converts their
results into a GenSim scene package. GenSim binds the task roles to scene
objects, qualifies the scene against the plan, and prepares a deployment for
the selected robot and execution policy.

```mermaid
flowchart LR
    plan["Task Engine<br/>Task Plan and scene requirements"]
    request["SceneGenerationRequest"]
    provider["External provider<br/>Generation job"]
    package["Generated scene<br/>Manifest, USDZ, and GLBs"]
    qualify["GenSim<br/>Scene qualification and deployment"]
    execute["Task Program<br/>Native Gym execution"]
    plan --> request --> provider --> package --> qualify --> execute
    plan --> qualify
```

The default provider ID, `legacy_scene_engine`, selects the built-in Scene
Engine. Set `scene_provider.id` to select a third-party generator. For model
capabilities such as segmentation or mesh reconstruction, see
[Configure Model Services](gensim_model_services.md). The
[GenSim overview](../overview/generative_sim/index.rst) shows where either
choice enters the workflow.

## Register and implement a provider

Start with the [RoboHome example](#reproduce-the-cup-on-tray-example) to
try a packaged provider. To integrate your own, implement the following
job lifecycle and publish a scene package.

Install an adapter distribution in the same Python environment as GenSim.
Declare its factory as an entry point in the adapter's `pyproject.toml`.

```toml
[project.entry-points."embodichain.gensim_scene_providers"]
my_generator = "my_scene_provider:MySceneProvider"
```

GenSim passes `scene_provider.profile` to the factory as a mapping. The returned
provider implements `SceneGenerationProvider` from
`embodichain.gen_sim.scene_providers`, and its `provider_id` matches the entry
point name. Each selected ID must resolve to exactly one installed entry point.

`SceneGenerationRequest` carries the task ID, effective input image,
`scene_requirements.json`, and an optional TaskSpec, with SHA-256 digests for each
file supplied. `scene_provider.options` passes JSON-compatible generation options
into the request and its content hash. Use the requirements to distinguish
objects and relationships needed at the start from effects the robot should
produce later.

| Method | Return value and responsibility |
| --- | --- |
| `submit(request, *, idempotency_key)` | Return a durable `SceneJobRef` containing the provider ID, job ID, and request hash. Retrying the same submission key and inputs should recover the existing job. |
| `inspect(job)` | Return a `SceneJobStatus` for the same job identity. The supported states are `queued`, `running`, `succeeded`, `failed`, `cancelled`, and `unknown`. A successful status includes a candidate ID. |
| `resume(job)` | Reconcile a saved reference with the provider's job store and return its observed status. |
| `cancel(job)` | Return a `CancellationReport` with the acknowledged state and whether partial effects are possible. |
| `materialize(job, output)` | Publish a successful candidate to the requested output directory and return its path. |

The public helpers in `embodichain.gen_sim.workflow` expose these lifecycle
operations for Python callers. `gensim run` records `scene_job_ref.json` before
polling and updates `scene_job.json` with the observed status.
`scene_wait_timeout_s` defaults to 7200 seconds. A timeout ends the wait and
leaves the job reference available for inspection, resumption, or cancellation.

## Publish a scene and pass it to execution

Publish `generated_scene.json` with schema
`embodichain.generated-scene/v1`. The publication identifies the source image
and requirements by SHA-256 and declares editable Y-up and runtime Z-up
coordinates in meters.

| Manifest content | How GenSim uses it |
| --- | --- |
| `runtime_asset` | Relative path and SHA-256 of the relocatable USDZ loaded in simulation. |
| `objects` | Rigid objects with unique IDs and USD prim paths, names, descriptions, categories, poses, physics metadata, and hashed local GLB meshes for geometry measurements. |
| `graph.nodes` | One node for each published object ID. |
| `artifacts` | Relative paths and SHA-256 digests for the files in the publication. |

Use `load_generated_scene` to check the publication. `qualify_task_scene`
matches the plan's image and requirements digests, binds the logical roles
to actual objects, and checks role requirements and placement geometry.
[`prepare_task_deployment`](../overview/generative_sim/task_engine.md#continue-to-execution) uses an accepted qualification and the matching
runtime and execution policy to prepare a Task Program. The native runner
records physical outcomes in `execution_report.json`. A previously published
candidate can reenter this workflow with `gensim run --scene /path/to/candidate`
and the matching task inputs.

## Integrated third-party generators

| Repository | Provider ID | Available integration |
| --- | --- | --- |
| [Roboparty/RoboHome](https://github.com/Roboparty/RoboHome) | `robohome` | The optional `embodichain-robohome` adapter calls RoboHome's CLI in a local worker and publishes rigid scenes. The `shell` workflow has a verified dual-UR5 example. The `furnished` workflow requires a matching external asset release. |
| [3DCodeFactory/3DCodeFactory](https://github.com/3DCodeFactory/3DCodeFactory) | `blender` | Packed local Blender projects, GLBs, or a user-supplied sample adapter. Optional physical feedback for a single placement. |

### Blender and 3DCodeFactory

Install the optional Blender provider on Linux, in the GenSim environment.
The offline example builds its own tray and cube, uses scripted model responses,
and exercises real robot simulation. Use a fresh output directory.

```bash
python -m pip install ./tools/blender_provider
export EMBODICHAIN_BLENDER_EXECUTABLE=/opt/blender/blender
python -m examples.gensim.blender_pick_place --output outputs/tray-repair
```

#### Select assets and pin a job

Create a worker YAML file. Its paths resolve relative to that file. Keep the
job store private on a local filesystem with POSIX locking.

```yaml
jobs_root: jobs
recipe: recipe.yaml
```

Use [the asset converter](../overview/generative_sim/asset_engine.md#blender-to-simready-usd)
with `--list-objects` to find exact names. This sample recipe keeps the original
layout. Use your own part names, measured masses and verified source image.

```yaml
sources:
  desk: scene.blend
objects:
  - uid: table
    source: desk
    members: ["Table"]
    body: static
  - uid: cup
    source: desk
    members: ["Cup body", "Cup handle"]
    body: dynamic
    mass_kg: 0.10
    category: cup
    affordances: [graspable, placeable]
  - uid: tray
    source: desk
    members: ["Tray", "Rim"]
    body: static
    collision: triangle_mesh
```

Use packed Blender projects without linked libraries or self-contained GLBs.
Source paths must be relative to the recipe, without symlinks or parent
traversal. Each part can belong to one body. Only listed parts are included.
Each body gets a unique ASCII identifier, an independent USD prim, one local
measurement GLB and a physics declaration. Optional `description`, `category`
and `affordances` describe the object. The converter applies `friction`,
`restitution` and `collision`. The provider uses the measured center unless
`position_m` overrides it. Positions and `rotation_euler_xyz_degrees` are in
the Z-up runtime frame. World transforms have already been baked into the
local vertices. Leave rotation at zero to retain source orientation.

Run `python -m embodichain_blender /absolute/path/worker.yaml` and copy the
printed options into your [GenSim run](../overview/generative_sim/task_engine.md#continue-to-execution).
Use a reference image that corresponds to the requested scene and task.
Recompute pins when the recipe, files or installed converter change.

```yaml
scene_provider:
  id: blender
  profile:
    worker_config: /absolute/path/worker.yaml
  options:
    mode: local
    recipe_sha256: "<printed digest>"
    source_bundle_sha256: "<printed digest>"
    converter_profile_sha256: "<printed digest>"
    seed: 42
scene_wait_timeout_s: 900
```

Submit with `embodichain gensim run --config run.yaml`. Completed jobs retain
an immutable scene with a USDZ, hashed GLBs and per-object provenance.
An identical submission reopens its job. Inspect the job's `worker.log` on failure.
Cancellation is cooperative at stage boundaries. Resume reconnects to a running
worker or restarts an interrupted worker from checked cached assets.
Failed and cancelled submissions keep their keys. Change the seed for a new job.

#### Supply generated geometry

To call a trusted [3DCodeFactory sample adapter](https://github.com/3DCodeFactory/3DCodeFactory/blob/0782d245449231eb74358cf941eb15c30ff1e38c/docs/adapters.md),
use one recipe source named `scene.glb` and add the following fields to the
**worker** YAML. Recompute pins, including `mode: generator`.

```yaml
command: [/opt/scene-service/sample-adapter]
generator_revision: "deployment-v1"
timeout_s: 600
max_bytes: 536870912
```

The executable receives `--job PATH` with a protocol v1 `sample` request.
The input includes a read-only reference path, `backend: blender`, and a
JSON task prompt containing the scene requirements, recipe, seed and delivery
instruction. The adapter must write the requested result file with an absolute
`artifact` directory inside the job output and a self-contained `scene.glb`
there. Model and harness IDs are optional. Generated Python is never executed
by GenSim. The worker passes only path and locale environment variables.
Configure model endpoints, credentials, paid-call quotas, sandboxing and
disk limits in the trusted launcher. The worker checks the returned file size
and limits the launcher runtime. Generated geometry is cached across corrections
to avoid paying for the same sample twice.

#### Enable physical feedback

Add this optional section at the top level of a Blender run config. Omit it
for the ordinary single pass. Feedback requires a new provider request and
a single environment with one E1 pick and place **on** a static support.
Select a verified policy and either prepare the grasp cache or specify a
calibrated pickup pose. Other goals, moving targets and unsupported evidence
cannot receive an acceptance certificate from this controller.

```yaml
feedback:
  max_attempts: 4
  timeout_s: 1800
  stable_steps: 4
  support_gap_m: 0.004
  resume: false
```

The first attempt counts toward the limit. The time budget controls admission
of new attempts and scene waits. Active simulation and model calls retain
their own timeouts. The task, bindings, runtime settings, declared thresholds
and execution policy remain fixed. The controller verifies that the payload
starts at rest away from the goal, is lifted by more than 1 cm, acquired and
released in order, and remains inside the target footprint with native support.
The final window must cover consecutive post-release steps. A missing or
inconsistent observation leaves acceptance unavailable.

When a convex support fills a cavity and the measured height gap fails, the
controller can rebuild just the static support with triangle collision.
For a failed pickup, optionally supply `feedback.pick_poses`, a prioritized
list of **calibrated** row-major 4 × 4 object-to-TCP transforms, each flattened
into 16 numbers. A grasp-only revision reuses the previous scene. For binding,
layout and planning failures, authorize exact replacements in
`feedback.alternatives`. Always include the old value. For example, if the
recipe explicitly declares the original tray center, a permitted move is

```yaml
feedback:
  alternatives:
    - operation: set_position
      uid: tray
      expected: [0.60, 0.18, 0.758]
      value: [0.55, 0.18, 0.758]
```

Use `set_members` with two lists of exact part names for an approved part
regrouping. These changes must respect the frozen task and source image.
Scale, mass and verification limits are never correction actions.
Unrecognized failures and exhausted alternatives stop the loop.

Read the **outer** `run_manifest.json` first. It lists attempts, content
digests, corrections and the accepted directory, if any. Each attempt
retains the native report, available `physical_report.json` with contact and
pose samples, and `decision.json`. A successful native episode can still fail
the independent physical check. Use `resume: true` with the same output to
verify recorded attempts and continue a pre-execution interruption. Review
any unsealed attempt that may already have executed before starting a new run.

### RoboHome configuration

The adapter lives under `tools/robohome_provider`. It takes a separate
RoboHome checkout and launches its Python supervisor and Blender. `shell`
builds rooms from a metric floorplan library and can add task assets from a local
recipe. `furnished` also runs RoboHome's furniture selection, layout, and audit,
using the configured release of the furniture library, runtime template,
annotation index, prepared asset pool, and collision mappings.

To select RoboHome in an existing `embodichain.gensim-run/v1` configuration,
add the following fields.

```yaml
scene_provider:
  id: robohome
  profile:
    worker_config: /absolute/path/to/robohome-worker.yaml
  options:
    mode: shell
    floorplan_id: demo_1br
    seed: 42
scene_wait_timeout_s: 7200
```

The worker file describes the local installation.

```yaml
checkout: /absolute/path/to/RoboHome
revision: efcdac134940671bcfcd8675af619d88aa3fbc87
jobs_root: /absolute/path/to/robohome-jobs
python: /usr/bin/python3.10
blender: /absolute/path/to/blender
```

The adapter checks the checkout's Git SHA against `revision`. Start the
configured workflow with `embodichain gensim run --config /path/to/run.yaml`.
In `furnished` mode, provide `runtime_env` and `release_lock` in the worker file
and pass the lock's SHA-256 as `scene_provider.options.release_sha256`.
Use `runtime_env` to set `RHG_ROOTFS`, `RHG_LIBRARY_ROOT`,
`RHG_RUNTIME_TEMPLATE`, `RHG_PREPARED_ASSET_POOL`, and
`RHG_COLLISION_FRAME_MAPPINGS`. The release lock records the SHA-256 digests of
the template, annotation index, asset pool and receipt, and collision mappings.
`home_semantics.json` records the metric plan, source connectivity,
entity mapping, and coordinate translation alongside the packaged scene.
In v1, the housing and furniture are immobile and doors use fixed pose proxies.

### Reproduce the cup-on-tray example

Use a Linux x86-64 machine and an EmbodiChain environment that supports
headless DexSim OfflineRT and OptiX on an NVIDIA GPU. Follow the
[EmbodiChain installation guide](../quick_start/install.md#optional-generative-simulation-gensim)
to install the `gensim` extra and include the `geometry` extra for `trimesh`.
RoboHome needs `python3.10` with pip and `blender` on `PATH`. The recorded
example used Python 3.12 for EmbodiChain, DexSim OfflineRT and Blender 5.2.2 LTS.

Prepare RoboHome at the validated revision in a writable checkout.

```bash
git clone https://github.com/Roboparty/RoboHome.git /path/to/RoboHome
git -C /path/to/RoboHome checkout --detach efcdac134940671bcfcd8675af619d88aa3fbc87
/path/to/RoboHome/scripts/setup_env.sh python3.10
```

Run from the EmbodiChain checkout in the active environment and pick a new
output directory.

```bash
python -m pip install ./tools/robohome_provider
embodichain run-example gensim/robohome_pick_place outputs/robohome-cup-tray \
    --embodichain "$PWD" \
    --robohome /path/to/RoboHome
```

The example writes `run.yaml` with the RoboHome worker profile inline. It uses
the bundled `demo_1br` floorplan and seed 42, builds local table, cup, and tray
GLBs, and renders the task view and instance masks. Task Engine receives scripted
responses, and the validated default uses a calibrated top-down cup grasp.
The standard EmbodiChain asset resolver loads the dual UR5 and its grippers.

Inspect `preview/task-view.png`, `run/scene/generated_scene.json`, and
`run/qualification/scene_qualification.json` for the rendered input, scene,
and binding verdict. The recorded run completed Pick and Place in 697
control steps. In `run/execution_report.json`, look for `status: succeeded`,
`effect_assurance: verified`, and successful `pick_cup` and `place_cup`
segments. Validation of automatic furniture selection with the official
external asset release is pending.
