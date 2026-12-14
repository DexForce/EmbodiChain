# GenSim commands

Use the unified namespace; every command also works with `python -m embodichain`.

```bash
embodichain gensim --help
embodichain gensim asset ingest --input raw_asset --category cup --output outputs/assets
embodichain gensim image clean-robot --image head.png --output outputs/clean-head
embodichain gensim scene generate --image table.png --output outputs/scene
embodichain gensim scene edit --scene outputs/scene --prompt "Move the cup to the left"
embodichain gensim scene expand --scene outputs/scene --config layouts.yaml
embodichain gensim scene preview --usd-file outputs/scene/scene_usd/scene.usda --viser
embodichain gensim task plan --image table.png --instruction "Put the cup on the tray" --output outputs/task
embodichain gensim services validate --config model_services.json --env-file services.env
embodichain gensim services doctor --config model_services.json --env-file services.env
embodichain gensim ui --host 127.0.0.1 --port 7860
```

Domain operations share their application implementation with the existing
`asset-engine`, `scene-engine`, `scene-randomization`, `preview-scene`, and
`task-engine` commands. Preview uses the Lab-owned standard USD file interface;
the old workspace/manifest preview arguments have been removed. New commands
use `--input`, `--output`, `--scene`, `--prompt`, and hyphenated option names.
The new scene operation is named `expand`; the legacy top-level command remains
`scene-randomization`.

For `scene generate`, optionally pass `--task-spec task_spec_v1.json` for the
same input image. Matched objects use the TaskSpec IDs and articulation flags.
Generation can also reconstruct a full table from a visible tabletop when
analysis classifies the table as incomplete.

Scene editing modifies the selected workspace in place. Task planning requires a
fresh output directory and ends with an unbound semantic graph and offline HTML
viewer. Its output alone does not construct a robot or execute a task.

Scene generation, editing and staged materialization produce an editable
`scene_export/`, a Z-up/metre/kilogram `scene_usd/scene.usda`, a relocatable
`scene_usd/scene.usdz`, and **`scene_package.zip`** for DexSim AssetRevision
`2.0-draft` interchange. The ZIP contains a canonical `asset.usda` entry with
default prim `/Asset`, its USD/texture dependency closure, `asset.json`, and
`reports/dexsim-packaging.json` / `reports/dexsim-registry.json`. DexSim's
packager validates the JSON schema, byte digests and cross-object references.
Its processed-USD packaging support is required; an export failure fails the
operation while retaining the editable workspace for diagnosis.

### Relocate and reopen a Scene Engine package

A package with an editable graph contains `scene_export/scene_config.json`,
`scene_export/scene_graph.json`, and the referenced GLB, USDC and dependency
files. `asset.json` uses the AssetRevision schema snapshot recorded in
[#1158](https://github.com/DexForce/EmbodiChain/issues/1158). Its schema ID is
`urn:dexsim:databank:asset-schema:2.0-draft` and its SHA-256 is
`493eb3c1e4c0649d9e95ada8ff851c01f3e1667cb5f75b1223379243f7299a03`.

| Field | Scene Engine mapping |
| --- | --- |
| `scene_layout` | Configured scene ID and a content-derived layout revision. Each object contributes its UID and runtime pose in the metre, Z-up stage frame with an xyzw quaternion. Source-local scale is reordered when the asset is Y-up. |
| `scene_layout.instances[].asset_ref` | A package-local UUID derived from the primary artifact digest, a revision digest covering the runtime file, editable proxy and dependencies, and the SHA-256 of the primary GLB or USDC. |
| `semantics` | Category labels and descriptions from the scene objects. Support and planar relations, tabletop regions and pose descriptions come from the editable graph. The v1 graph has no source-evidence field, so `origin` is `unknown`. |
| `extensions["embodichain:scene_export"]` | Version 1 maps instance IDs to original UIDs and inventoried representations. It identifies the v1 config and graph used to reopen the scene. Generated IDs that fall outside Dextrove's stable-ID syntax have deterministic aliases. |

Asset references resolve within the package through the extension. The v1
config carries edit-specific values such as the GLB proxy pose for an
articulation. The ZIP's world placement stays in the runtime USD. Instance
usage is `unspecified` until foreground or background intent and binding IDs
are available.

Copy only the ZIP to a new workspace. The editor and rigid scene expansion
restore `scene_export/` after checking the SDK inventory and agreement between
the manifest and the editable config and graph. Existing v1 workspaces are
read directly. Older USD-only packages remain compatible with simulation
import. Editing an older package requires the original editable workspace.

```bash
mkdir -p outputs/restored
cp outputs/scene/scene_package.zip outputs/restored/
embodichain gensim scene edit --scene outputs/restored --prompt "Move the cup to the left"
# Expand a rigid scene using your existing layout policy file.
embodichain gensim scene expand --scene outputs/restored --config layouts.yaml
```

Use the shared USD preview after exporting or editing the scene.

```bash
embodichain preview-scene --usd-file outputs/restored/scene_usd/scene.usda \
  --headless --renderer hybrid --screenshot outputs/restored/preview.png
```

### USD package scope

The AssetRevision describes packaging provenance. A scene with multiple
independent bodies is not automatically one rigidbody or articulation:
`asset_kind` remains unknown until classified. Unmeasured quality facts stay
null, the quality summary is `incomplete`, and no runtime capabilities or
certification are granted by packaging. Preview consumes the standard USD file
without interpreting GenSim UID or
initial-state tags. No scene manifest or copied native-asset preview package is
produced. The import owner resolves the USD-authored state; old custom metadata
is not restored by preview.

The UI launcher uses the active Python interpreter, preserves the selected SDK
import root, and retains the existing UI's process cleanup and authentication.
Install the `embodichain[gensim]` extra for its optional dependencies.
Model implementations and serving frameworks remain operator-selected; see the
[deployment and BYOS guide](services/DEPLOYMENT.md) and the versioned
[HTTP protocol](services/spec/v1/README.md).

### Generate one rigid mesh

Supply one PNG or JPEG image and a single-channel binary mask aligned to the
image at its original pixel dimensions. Both paths must name regular files.
8-bit and 16-bit grayscale masks use 0 for background and 1 or 255 for object
pixels. The mask must contain foreground.

```bash
embodichain asset-engine generate-mesh \
  --image image.png --mask object-mask.png --output-root outputs/mesh-001
```

The command uses the configured `geometry_reconstruction` capability. Set
`EMBODICHAIN_MODEL_SERVICES_CONFIG` to a model-service configuration file, or
use the existing discovery and environment settings in the
[GenSim service guide](services/README.md).

Choose a new output directory. The command waits for the provider's GLB,
validates it, and calls DexSim's `convert_asset` to create a USD asset. It
prints the paths to `usd/asset.usda`, `run_manifest.json`, and
`service_calls.json`. Keep the `usd/` directory together when moving the
asset so that its relative dependencies resolve.

The USD preserves the GLB's Y-up coordinates and metre units. DexSim authors
a static, approximate bounding-box collider. The manifest records the provider's
placement pose and scale separately from the USD geometry, along with input
paths and SHA-256 hashes, service selection, and the available `request_id`.
Both standalone commands record filenames containing non-UTF-8 bytes as
percent-encoded `file:` URIs.

Invalid inputs and existing destinations fail before service contact. A
generation or conversion failure exits nonzero and retains diagnostics in the
new run directory. The USD is published after successful validation and conversion.

### Generate one articulated asset

Use `--prompt` for a nonblank description of the object and its movable parts.
The optional `--image` takes a PNG or JPEG reference image. Pass a fresh
directory to `--output-root` for each run.

```bash
embodichain asset-engine generate-articulation \
  --prompt "A wooden cabinet with a hinged door and a vertical handle" \
  --output-root outputs/articulation-text-001

python -m embodichain asset-engine generate-articulation \
  --prompt "A desk lamp with a swiveling base and an adjustable head" \
  --image lamp.png --output-root outputs/articulation-image-001
```

The command uses the existing `articulated_generation` role through GenSim
service discovery. Configure the role through
`EMBODICHAIN_MODEL_SERVICES_CONFIG` or the existing environment settings.
See the [articulation service deployment guide](services/DEPLOYMENT.md).

The command waits for the provider and publishes `asset.usdc` after validating
it as a self-contained articulated asset. It prints the asset path and the
paths to `run_manifest.json`, `service_calls.json`, and `asset.request.json`
when request evidence is available. The manifest records the prompt hash,
the optional image path and hash, the selected service, and the provider's
`request_id` when available. `service_calls.json` contains calls for this run.
Use the request ID to identify the provider job when diagnosing a run.

Invalid inputs and existing destinations fail before service contact. A service
or validation failure exits nonzero and retains the run records and available
request evidence. The final USDC is published only after successful validation.

### Package a generated asset for DexTrove

Add `--package` to either generation command to also publish
`asset_package.zip` beside the run records. The manifest lists the ZIP in
`outputs.package`. The DexSim packager supplies AssetRevision metadata in
`asset.json`, the canonical `asset.usda` entry point, and its dependencies.
Rigid mesh packages include the provider GLB at `source/original.glb`.
Package reports record runtime readiness as unevaluated.

### Clean a tabletop reference frame

`gensim image clean-robot` accepts a dual-arm head-camera RGB frame with the
two arms at opposite sides and a visible camera plate at the bottom center.
It uses the regular [GenSim service configuration](services/README.md) for
`image_segmentation` and an `image_generation` adapter with image-to-image
editing. For the built-in `image_http` adapter, the `generate_image_by_image_path`
option defaults to `/generate_image_by_image`. The endpoint accepts multipart
`image`, `prompt`, `width`, `height`, and `seed` fields and returns a PNG.

The output directory must be new. It contains `input.png`, the original RGB
frame, the per-part and combined masks, the editor response, and a
`preparation.json` pixel audit. The cleaned PNG keeps the input dimensions
and every decoded RGB pixel outside `robot-mask.png`. The camera support
must resolve to an unambiguous bottom-edge component. An edit that leaves all
detected robot pixels unchanged fails without publishing `input.png`.

[External whole-scene generators](../../docs/source/features/generative_sim/scene_providers.md)
use the independent `embodichain.gensim_scene_providers` contract. Public
operations in `embodichain.gen_sim.workflow` publish a Task Plan and scene
requirements, retain durable provider job identities, validate a provider-neutral generated scene,
publish a structured qualification report, and prepare an execution-ready
deployment. The default remains the in-package Scene Engine; an external provider
must be selected explicitly and never silently falls back. Simulation execution
continues through the ordinary task runner.

For an external provider, `scene_provider.profile` configures its installation and
`scene_provider.options` supplies JSON request options (included in the request
hash). Pin generation inputs by content. GenSim writes `scene_job_ref.json` on
submission and polls queued/running jobs until completion or
`scene_wait_timeout_s` (default 7200). A timeout leaves the provider job
available for inspection, resumption or explicit cancellation. `--scene` also
accepts a validated provider publication containing `generated_scene.json`.

Set `prepare_grasps: true` to run the native affordance precomputation against
the prepared deployment before execution. Inspect `grasp_preparation.log` for
the number of physically validated candidates. An empty pool can still prevent
execution.

The optional [RoboHome provider](../../tools/robohome_provider/README.md)
runs an externally installed generator. The
[RoboHome cup-on-tray example](../../examples/gensim/robohome_pick_place/README.md)
uses it for scene generation and native task execution.

## Generate, bind and execute

For a self-contained input fixture, see the
[scripted pick/place reproduction](../../examples/gensim/scripted_pick_place/README.md):

```bash
embodichain run-example gensim/scripted_pick_place --output outputs/gensim-scripted-a
```

It uses scripted model responses and a procedural scene, then real native
binding, Task Program preflight and verified execution. Each attempt saves the
graph frontend, reports and wall-clock timing. The observed placement failure
retains a nonzero exit status. Its timing does not qualify live image/asset
generation. For real inputs, configure the model services and use `gensim run`:

```bash
embodichain gensim run --config examples/gensim/run.yaml \
  --image /absolute/path/to/table.png --output outputs/gensim-run-001
```

The [example configuration](../../examples/gensim/README.md) selects a trusted
robot embodiment, a file-owned physics backend, and a verified execution policy.
Configuration paths resolve relative to their owning file; explicit CLI path
overrides resolve relative to the caller's working directory. Model services
retain the discovery and credential rules in [services/README.md](services/README.md).
The workflow borrows one service run across task planning, scene generation and
runtime entity grounding. It uses the existing `task_image_grounding` role to
match logical references to the generated inventory and declared robot resources.

A run performs image task planning, scene generation (or read-only reuse through
`--scene`), native entity/resource binding, strict configured deployment
composition and catalog preflight, then one batched demonstration episode through
the ordinary Gym/Task Program execution owner. It does not use the removed
action-agent pipeline. Native physical execution and its result are required;
a graph-only run cannot produce workflow success.

Automatic geometry binding covers observed rigid objects, antipodal pickup and
placement on a measured near-level support or planar container floor. Placement
reuses the shared landing-region selector, including footprint and occupied-space
checks. A run-owned Z-up OBJ copy bakes the exported Y-up scale and coordinate
conversion directly into the vertices, with isolated material/texture sidecars.
This avoids renderer-dependent GLB up-axis conversion while preserving the
original scene export.

Measured geometry also binds the registered `simulation.place_relative`,
`simulation.axis_align` and `simulation.move_held_object` calls when the run
configuration does not supply their lowerers; a configured lowerer keeps its own
targets and receives no synthesized validators. Relative placement offsets follow
the shared world axes, or the photographed view when `source_calibration` is set.
An aligned or upright-carried object's local +Z is re-framed to its length axis,
toward the narrower end, without changing world geometry. A held transport keeps
the object's initial orientation (or the upright one) and centers its contact end,
the wider end of an elongated tool, over the reference; relative to a support the
object already rests on, it lifts in place. A held transport without a reference
is validated against its world target pose. Action-option and effect-monitor
templates named after a skill (for example `axis_align`) seed the registered call
IDs that use that skill.

Registered calls require compatible configured lowerers and runtime services.
The optional `binding` mapping supplies task-owned `profile`, `runtime_services`,
`scene_binding` additions and `segments` post-policy/validator declarations
through the existing closed decoders. `binding.resource_anchors` maps declared
resources to planar `[x, y]` anchors: a single-arm call without a resource then
uses the arm already holding its object, or the arm anchored nearest to it, and
a placement on a support prefers its robot-side region. `binding.release_clearance`
(metres, default 0.02) releases placements above their resting pose so fingers
can open without wedging against the support. An explicit zero keeps contact
placement. Ordinary generated Place calls also hold the final open command for
0.4 physical seconds before the unchanged release gate; the native planner
rounds this duration upward to the actual control grid. Explicit
`release_settle_duration` values, including zero, are retained; declaring
`release_settle_steps` suppresses that generated duration default. When both
options are explicitly supplied, the longer hold applies. External nominal
sources retain their authored timing. The gate measures opening before retract,
terminal verification measures separation, and the original resting-position
and stability validators remain unchanged. `binding.park_idle_arms: true`
(off by default) inserts a `simulation.park` call for an arm that a placement or
hand-over leaves free when another arm acts next, so the idle arm does not stay
in the workspace; the embodiment must define a `park` posture for that arm. A
plan that contains `simulation.park` gets the park lowerer without further
configuration. `binding.collision_world: true` (off by default) declares the
table and every scene object the plan does not use as static planner obstacles,
so a collision-aware planner such as cuRobo avoids them. Objects that a call
grasps or places against stay out of the planner world, because they move or
are touched during that call. Two further options need `collision_world`.
`binding.reference_obstacles: true` keeps a plan object as a static obstacle when
every call names it only as the reference of a side placement (`left_of`,
`right_of`, ...), so the hand does not press on an object it never touches.
`binding.used_object_obstacles: true` declares the plan's other rigid objects as
dynamic obstacles whose poses are updated for every plan; each call leaves out the
objects it holds or refers to. It requires the execution policy's
`motion.exclude_touched_obstacles`, otherwise every call would plan around the
objects it handles. Because the scene then has dynamic collision entities, a
`safe` execution policy also needs `motion_gen` for every `skill_motion` entry;
a policy that plans contact skills with `ik_interp` uses another preset ID.
`binding.lowest_reachable_release: true` (off by default, needs
`used_object_obstacles`, so that the container is an obstacle of the pick) lets an
object that an authoring-only plan puts in a container be let go higher above the
container floor when the hand cannot follow it down. The binder lands the object on
the floor and lets it go `release_clearance` above that landing, as before, and
lists how much higher it may be let go, in 2 cm steps up to where it clears the
container top, in `release_heights.json` beside the deployment. After grasp
preparation, a `release_selection` stage (its output in `release_selection.log`)
builds the environment as execution does, in a process of its own, and plans the
program's first pick in ascending order from the floor landing until a height
succeeds. Higher targets may be unreachable even after the hand clears the rim.
The effective pick must use `motion_gen`, `exclude_touched_obstacles` and live
collision checks that include the container. Each probe screens
the pick's own `max_screened_labels`, or else at most the first 100 ranked grasp
labels along each approach direction, and plans without the policy's
`dynamic_obstacle_fallback`, so a height counts only when the hand keeps clear of
the container.
The object is let go at the lowest height a pick can be planned to. Raised, it is
checked to end inside the container, as an object let go over the container top
is, the deployment's picks screen the same grasp labels as the probe, and
`intent_lowering.json` notes both. Without that limit the executed pick goes on
screening every label for more candidates: the can of `place_can_basket` has
18,732, about two hours of screening when only a few reach the raised target. If
no listed height can be planned, the run stops before execution and says why.
An object the hand can set on the floor keeps an unchanged deployment. Only the
first call of a program is probed, because only its start state is known before
execution, and only a pick that screens the place approach
(`screen_downstream_approach`) is probed, because any other would plan at every
height.
`binding.reject_open_contact: true` (off by default) asks the physical grasp
validation of every bound antipodal grasp to fail a trial in which either open
pad touches the target before the hand closes. An open pad can push the target,
or knock out what it holds, and still lift it. The option keys its own grasp
label cache, so labels prepared without it stay valid.
`binding.handover_pose:
arm_root_midpoint` (off by default) covers a planned hand-over when neither the
embodiment nor the run declares a hand-over pose provider: GenSim then declares one
at the midpoint of the two arms' root links, located through fixed joints in the
robot's initial pose. A GenSim hand-over leaves the receiver holding the object, so
HandOver takes only a minimum exchange height from this pose and places the
exchange between the arm roots itself.
`binding.accept_settled_hold`
(default false) lets the declared effect monitors accept a held object that
shifted in the hand and came to rest: its pose error lies between the monitor's
attached and detached thresholds, it moves slower than 0.03 m/s and 0.2 rad/s,
and the grasp evidence still reports the hold. Without it such a hold stays
unresolved until the skill times out.

Further optional run fields: `task` reuses a published task-plan directory instead
of planning, after verifying its artifacts and that it planned the same instruction
and image; `planning_repairs` (default 1) bounds diagnostic re-planning;
`source_calibration` names a JSON camera/tabletop calibration of the input image,
which rescales and places each rigid object so its projection matches its image
mask; an articulated asset keeps its generated size, at which its joints are
authored, and its native root follows its proxy mesh, fitted on its scene-graph
support: the table, or the calibrated top of a rigid object (another support, or
a scene whose table does not stay world-axis aligned under the calibrated yaw, is
rejected). A
floor-supported object, which the image border often cuts off, stands on the
ground plane and is rescaled and placed to match the sides of its mask's
bounding box that the border leaves; when the border cuts more than one side,
no placement in front of the camera reproduces those sides within 10%, or it
has no mask, it keeps its generated size and its place beside the table edges.
A rigid object whose generated heading cannot reproduce its mask's
bounding box within 10% is turned about the vertical to the heading that
overlaps the mask best; one that no heading matches keeps its generated heading
and raises a warning. `reference_layout.json` records `heading_offset_deg` and
`matches_mask` for every rigid tabletop object. The calibrated table is decomposed
with V-HACD, so objects rest at the calibrated surface height;
`room` adds a scene asset room (for example `WoodLab`) as a visual shell with its
authored floor collider; `recording` streams every camera frame and per-step state
(robot joints, object positions and the joint positions of articulated assets)
to `recording/` during execution. Missing native parts, hidden or ambiguous
references, unsupported geometry and incompatible capabilities reject rather
than selecting a substitute or claiming execution readiness. Model grounding
never creates capabilities, rewrites control-part names or chooses physics.

A reused hybrid plan whose stage is authoring only names intents
(`task_engine.intent.pick`, `place`, `move_held`, `orient`, `handover`, ...)
rather than calls. Binding a legacy scene export lowers each intent step to the
closest call it can bind: a pick becomes `pick`, or `simulation.axis_align` when
the next step stands the object up or points one of its parts, or when its
placement asks for a standing or leaning posture (an object a deployment already
aligns toward another direction is picked plainly and turned while held); a
placement becomes `place` or `simulation.place_relative`; held moves and held
orientations become `simulation.move_held_object`; returning the arms becomes
`simulation.park` for each arm whose embodiment defines a parked posture. A press
becomes `simulation.press`, and opening or
closing a hinged or sliding part becomes `simulation.open_door` or
`simulation.articulation_link_slide`: the binder reads the generated asset's USD
joints, takes the one joint of the operated mechanism (or asks the task model to
match the part to one of several), declares its link, and presses where the part
gives way, along the motion the push drives, as far as it moves. A placement
inside such a part, such as an opened drawer, lands on the part's link. The
slides of one plan share one pull or push direction, so a plan that both opens
and closes sliding parts stops at lowering. A
two-arm pick becomes `simulation.coordinated_transport` to the object's next
placement, or back where it started when the plan keeps holding it; a pour
becomes `simulation.pour` from the held source's top opening into the
receiver's, both measured from their meshes. `intent_lowering.json` in the run
lists, per step, the calls it became, what they only approximate (such as
hanging an object on a hook, set down on the hook's owner instead, a joint call
that lets go of a part the plan keeps holding, a two-arm hold set back down, a
hand opening that no neighbouring call makes, such as after a press, or a turn
whose starting direction is unknown, left out) and, for a step with no
call at all, why; such a plan stops before deployment. A placement on a support or
inside a container keeps the region its plan states: centred on it, near its centre, a third of it along
the view's left-right or near-far axis, beside a located point, or farther from
or closer to one than at the start. A generated mesh splits a flat floor into many near-coplanar
pieces, so the floor is every upward face within 2 mm of the height of its largest piece, except
where a part of the support or container, such as a basket handle, is higher than the release
height above it: an object lowered from above cannot land there. An object set down without a
region keeps the largest margin from the floor edge and from earlier landings, up to 2 cm, at which
the objects set down there later still fit. An object that does not fit at its heading is turned
about the vertical, first to square it with the support or container, unless the plan aligns or
points it; the turn is reported. An object put inside a container that cannot hold it on a measured floor,
such as a bin whose liner covers its floor, is let go over the top and falls in. Its check is then that it
ends inside the container, in a box within the region its plan states, and lower than it could rest on the
container top whichever way it lies, so an object left on a rim or a handle fails, standing or tipped over. A
relative placement sets the object down as it is held, turned by an earlier step or not, rather than in the
orientation of the object it is placed beside, and measures its offset in that orientation; a held move
keeps the latest turn, so an object laid flat after a pick stood it up is carried flat. Pointing a part needs its starting direction, from the instruction or,
when the instruction omits it, from `image_observations.json`, which `gensim task
plan` writes by asking the image model where each such part points.

### Automatic cleanup for verified head-camera inputs

For a verified RoboDojo dual-arm head frame, add its camera view and the
SHA-256 from the reference episode's `cam_head.first_png_sha256`:

```yaml
input_camera:
  view: robodojo_dual_arm_head
  sha256: <64 lowercase hex digits>
```

`image` must be that exact raw 640 × 480 frame. Other views and already cleaned
images use the ordinary configuration without `input_camera`. GenSim uses its
shared service configuration to clean the verified raw frame before Task Engine
and scene generation. Both stages consume the same cleaned PNG. If cleanup
fails, the run stops at `image_preprocessing`.

To reuse a plan on the same raw frame, keep the previous run directory with
`run_manifest.json`, `image_preprocessing/`, and `task/`. Run with the same
`input_camera` declaration and `--task PREVIOUS_RUN/task`. GenSim checks the
raw image, the Task Plan digest, and the previously grounded PNG and mask.
It copies the cleanup artifacts without requesting a new image edit. For an
independent published Task Plan, supply its exact grounded image as `image`
and omit `input_camera`.

## Outputs and verdicts

For a route comparison and the path from specification to physical evidence, see the
[Task Engine guide](../../docs/source/features/generative_sim/task_engine.md) and
[paired 20-task evaluation](../../scripts/benchmark/task_engine/README.md).
Standalone `gensim task plan` defaults to hybrid. Its published stage distinguishes
authoring only, pending visual binding and readiness for scene qualification.

The explicit template route’s v2 task-plan manifest publishes `task_spec_v1.json` and the selected
semantic graph. The v0.1 normative source remains available as `task_spec.json`.
Use `load_task_plan` to verify the publication. Scene providers receive
`scene_requirements.json`; an agent provider can consume the associated
`scene_agent_messages.json`. Expansion clients read `expansion_requirements.json`
or project a frozen document against supported dimensions in Python.

Open `task/semantic_task_graph.html` for the plan and `task_review.html` beside
the run manifest for measured call evidence. Click an action in the canvas
to inspect its step interval and recorded failure events. Existing runs can
publish a fresh offline view with
`embodichain gensim task view --plan RUN/task --run RUN --output review.html`.
Omit `--run` to review only the frozen task and graph.

To revise template graph calls against a published spec and its original grounding:

```bash
embodichain gensim task revise --parent outputs/task --proposal proposed_nodes.json \
  --expected-spec-digest "$SPEC_DIGEST" --expected-graph-digest "$GRAPH_DIGEST" \
  --expected-plan-digest "$PLAN_DIGEST" \
  --output outputs/task-revision-2
```

The proposal uses the semantic planner response fields `nodes` and
`requirements`. Each accepted revision publishes a new immutable plan
directory and records the parent manifest digest.
`load_task_plan` returns `plan_digest` (the SHA-256 of `task_plan_manifest.json`)
for the complete publication, including
semantic annotations and binding requests. Revision requests and native attempt
evidence bind this identity as well as the spec and graph digests.

Frozen clauses can carry structured `constraint` declarations for role properties,
return-to-origin and orientation restoration. Coverage checks their target, calls
and required bindings; unsupported meanings remain visibly unverified and block
revision and deployment. Both scene routes enforce explicit role properties.
An absent property measurement is unverified. Existing `generated-scene/v1`
providers may omit optional affordance metadata; those capabilities stay pending
while qualification continues to geometry checks. Explicit incompatible metadata
still rejects the scene.

A new run directory contains:

- `source_image.*`: the raw input frozen as `source_image_sha256`;
- `image_preprocessing/`: when enabled, both images, masks and the pixel audit.
  The manifest's `image_sha256` identifies the effective image used downstream;
- `task/`: source semantic graph, TaskSpec, image grounding and offline viewer;
- `scene/`: generated workspace, unless an existing workspace was selected;
- `deployment/`: robot/policy snapshots, native mesh copies, integration,
  bound graph, program and runnable `task.yaml`;
- `binding_report.json`, `preflight_report.json`, `execution_report.json`;
- `run_manifest.json` and `service_calls.json`.

Existing run directories are never overwritten. Failed runs retain completed
artifacts and stage/error information. The execution report retains the native
demo segment outcomes and measured-effect verdict; truncation and failed
execution produce a nonzero CLI exit status. Exceptions and interrupts retain
their failure status and release owned runtime resources.

The source task graph stays unbound. The bound graph and explicit deployment are
separate artifacts. The workflow records `task_spec_verdict: not_evaluated`:
a measured Task Program execution result is not a separate normative TaskSpec
certificate.

The standalone planning frontend does not automatically display native execution
results. Its elapsed-time field covers semantic planning only. The scripted
example's `process_timing.json` covers the complete measured worker lifetime;
its `comparison.json` separates matching semantic artifacts/step spans from
floating-point trajectory reproducibility.
