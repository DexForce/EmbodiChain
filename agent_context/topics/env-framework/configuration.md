# Environment configuration and registration

Read this when the request needs these details. [Topic overview](env-framework.md).

## Task Registration

### Decorator

```python
from embodichain.lab.gym.utils.registration import register_env

@register_env("MyTask-v1", max_episode_steps=600)
class MyTaskEnv(EmbodiedEnv):
    ...
```

### Mechanics

1. `register_env(uid)` is a class decorator defined in `registration.py`.
2. It calls `register()` which stores an `EnvSpec` in the module-level
   `REGISTERED_ENVS` dict, keyed by `uid`.
3. It also calls `gym.register()` so the env is available via
   `gym.make(uid)`.
4. Simulator tasks with a supported RL training config declare
   `supports_rl=True`; this is stored on `EnvSpec` and is not forwarded to the
   environment constructor.
5. `kwargs` passed to `@register_env` must be **JSON-serialisable** (no
   classes/types). A `RuntimeError` is raised otherwise.
6. Use `override=True` to re-register an existing uid (useful in scripts/tests).

The official task package is `embodichain.extensions.tasks`. Task modules and the
`configs` package share the same directory in source checkouts and installed
wheels. The `embodichain.tasks` entry point runs automatic task registration.

### Gym ID convention

Format: `<TaskName>-v<N>` (e.g. `PourWater-v1`, `PushCubeRL`).
RL tasks sometimes drop the `-v<N>` suffix (`CartPoleRL`, `PushCubeRL`).

### Render-only scene objects

`visual_object` lists `VisualObjectCfg` declarations in inline configs or the
physical environment component. The production loader resolves mesh assets and
`EmbodiedEnv` declares them alongside background objects. Their state participates
in selected-environment reset, while physical background/collision semantics stay
with `background` and `rigid_object`. See the [simulation object boundary](../simulation-system/simulation-system.md).

Configured Task Program deployments may select a named rule library with
`evaluation.component`. Resolve it relative to the runnable deployment or
from its supplied component snapshot. See
[named evaluation rules](../task-programs/configuration.md#named-evaluation-rules).

### Component ownership

A deployment may supply the complete `env` block when its physical environment
component leaves it out. Exactly one of the two owns this field. The component
always owns the physical backend and solver configuration. It may supply
`headless`, `renderer`, `device` and `scene_node_capacity` defaults that
the deployment can override independently of physics. Use the resolved
launch settings in online workers. A worker defaults to headless only when
both files omit that setting. Use `ResolvedGymComponents.env_owner_dir` for
relative resources declared inside `env`. A selected symlink retains its
filename and directory.

| File / component | Owns | Must not own |
|---|---|---|
| Reusable physical `env.yaml` | Exactly one `physics: default|newton` backend, its optional matching `physics_config`, scene entities, and ordinary environment values; `environment_id` identifies the environment | Runnable `id`, robot, sensor or Task Program fields |
| Runnable `task.<embodiment>.yaml` | Gym `id`, component selections, task-local run/deployment settings | Duplicate inline fields owned by selected components |
| `configs/components/embodiments/*.yaml` | One robot, its sensors, optional Task Program-facing `skill_profile` | Task-local semantic scene binding |
| `task_program/program.yaml` | Embodiment-independent program | Trusted runtime provider implementations |
| `task_program/integration.yaml` | Nested semantic `scene_binding` and allowlisted service declarations | Physical scene assets |
| `configs/components/execution_policies/*.yaml` | Reusable execution policy | Physical environment/embodiment ownership |
| `<task>/agents/<algorithm>.{json,yaml}` | Optional RL training configuration | Task identity or Python registration ownership |
| `<task>/catalog.yaml` | Logical task key, presentation metadata and named deployment references | Gym registration or duplicated runtime settings |
| Optional `evaluation.component` | Shared measured predicates and final/process rule selections | Scene setup, actions, or a second evaluator |
| Optional `objective.component` | Independent physical evaluation declaration | Program completion, segment acceptance or persistence authority |

A native joint replay declares `simulation.replay` with
`kind: native_joint_positions`, a source ID, trajectory path, SHA-256 and FPS in
the physical environment. Gym reads the authored positions once into its own
snapshot; `replay_surface` qualifies the associated mesh and robot assets.
Final particle-centroid criteria use the ordinary `evaluation.component` path.
Public component composition, static inspection and runtime therefore receive
the same compiled rules and registration identity. Mesh SHA and canonical
particle groups remain part of observation identity. The
[shared policy and outcome contract](../task-programs/configuration.md)
owns capture, completion qualification and terminal evidence.

Component files do not use compatibility `version` fields. Inline runnable
Gym configs remain supported when no conflicting component selector is used.

### Whole-scene USD environments

An environment's `simulation.usd_scene` (inline: `usd_scene`) supplies one
`UsdImportCfg`, alongside any ordinary physical declarations. Its file resolves
from the declaring environment file. Task-bound imported resources need explicit
`asset_cfgs` UIDs; `integration.yaml.scene_binding` retains logical/native mapping
and affordance ownership. The embodiment supplies the robot: source scenes must
already omit robots, and this route rejects USD robot configuration bindings.
The source importer does not identify robots from names or generate task semantics.

Component resolution statically compiles the scene without a World or facades,
using the file's physics and effective solver selection. The detached
`usd_scene_inventory` includes relationship resources as well as physical
objects. See [deformable attachments](../simulation-system/deformables.md#deformable-attachments)
for solver requirements and the USD CHA seam override. Binding validation includes imported
resource types and link names. Environment construction rechecks source bytes and
the actual import mapping, declares the whole scene once, then uses the ordinary
prepare/reset/Task Program lifecycle. The deployment inspector prints source prim,
native UID and logical entity mappings. Use the
[USD pick/place example](../../../examples/gym/usd_scene_pick_place/README.md)
for the existing `run-task` entry and measured qualification.

`enable_ground_plane` is an optional physical environment setting. With a USD scene,
omission disables the added plane; ordinary environments retain their existing
default. Backend and world gravity remain environment-owned, and an explicitly
authored USD gravity must agree after source-convention and scene-pose conversion.
Package admission and dependency lifetime belong to the
[simulation importer](../simulation-system/simulation-system.md).

### Reusable Gym deployment components

`resolve_gym_components()` in `lab.gym.utils.composition` exposes physical
component expansion without Gym registration or simulator construction. Its
`ResolvedGymComponents` owns independent config/profile/scene mappings for each
call. Task Program selectors remain declarations. Pass both
`embodiment_skill_profile` and `evaluation` from the resolved components to
the public Task Program deployment composer for semantic preflight.
This is not complete runtime-config validation.

Both `resolve_gym_components` and `config_to_cfg` accept optional
`component_sources`: a complete mapping of selected physical-component paths to
owned declarations. Snapshot mode reads no component files and rejects missing
or duplicate resolved selections; relative asset paths retain their component
owner. Callers verify snapshot provenance and external assets separately.
`ResolvedGymComponents.validate_scene_bindings` checks semantic native roots
against the expanded physical scene without runtime construction.

`config_to_cfg()` resolves optional `environment`,
`embodiment.component`, and `scene.component` selections before ordinary Gym
parsing. This is not
coupled to Task Program: an import-registered handwritten-demo task can reuse
an embodiment's simulation robot and sensor suite while keeping its events,
observations, objects, and Python demo logic task-local. Ordinary component
paths resolve relative to the runnable config that declares them
(conventionally `task.<embodiment>.yaml`). References starting with
`embodichain/extensions/tasks/configs/` resolve to the official task configs
from the matching [local extension project](../../../extensions/README.md).
The imported SDK's package search path also covers an extension wheel installed
alongside an editable core. Same-named CWD files do not override these selections.
Both component resolvers reuse
`resolve_config_path(..., base_dir=owner_directory)`. Calling that public helper
without `base_dir` retains its ordinary filesystem/CWD behavior.
Component-owned fields and their
inline counterparts are mutually exclusive; without a selector, the original
inline `robot`, `sensor`, and scene fields continue to parse unchanged.

A component can declare named `variants` that replace the entire `simulation`
or `skill_profile` section, or both. Use YAML anchors within that file to
share unchanged fields. A deployment selects a name with `embodiment.variant`,
then applies the usual bounded overrides. Omit the name to use the component's
base sections. The sensor suite and gripper declarations stay shared.
Grasp expansion applies generator overrides to the selected skill profile,
including the inherited base profile of a simulation-only variant.

An embodiment selector permits robot installation `overrides` (`uid`,
`init_pos`, `init_rot`, `init_qpos`, `init_qpos_joint_names`) and bounded
calibration in the same mapping. A deployment can append task-owned
`urdf_attachments` and add named `link_attrs` groups. Link groups use
the articulation's ordinary link matching rules and must have distinct names.
Newton embodiments can enable follower-drive stabilization for existing mimic
joints through `root_props.newton_mimic_stabilizer`.
Calibration may replace finite, nonnegative `joint_drive_props.stiffness` or
`damping` values for entries named in the component. Overrides of existing
`max_effort` and `max_velocity` entries require strictly positive finite
values. A motion command preset can declare `park: init_qpos`. Composition
resolves it after deployment overrides by matching the control part's joint
names to the unique `init_qpos_joint_names`. Missing joints fail composition.
When the component declares named
`target_mode` or `passive_damping` rules, a task can extend or replace those
rules. A declared hand's `grippers.<instance>.commands.open` or `grasp` may be
replaced with positions for every native hand joint within the hand limits.

For an independent `simulation.robots` list, each `grippers.<instance>`
declares its own `robot_uid`. The native `motion_part` and `control_part`
remain local to that robot. The gripper instance key is the calibrated
logical hand ID and the control part for the grasp endpoint. Use matching
motion and grasp owners on the resource. See the
[calibrated pick embodiment](../../../examples/sim/task_program/calibrated_pick/embodiment.yaml).

The separate `camera_overrides` mapping is keyed by camera UID. It selects
ordinary `Camera` entries explicitly declared in the component's independent
`sensor` or mounted `simulation.sensors` list. It changes only
`intrinsics: [fx, fy, cx, cy]` and
`extrinsics`; it cannot add sensors, change type, parent, resolution or outputs,
or implicitly materialize model-owned sensor defaults. Unknown/duplicate UIDs
and non-camera targets fail during physical component expansion, including
file-free snapshot composition.

Calibration numbers must be finite, focal lengths positive, and explicit XYZW
quaternions unit length. Extrinsics use either `pos`/`quat` or
`eye`/`target`/`up`; look-at direction and up must be nonzero and nonparallel.
Partial edits retain unspecified values within the same representation.
Switching representation requires complete `pos`/`quat` or `eye`/`target`
(`up` defaults to +Z in the camera's reference frame), clears the other pose
fields and retains parent.
The resolver copies nested declarations; subsequent deployments retain their
base calibration. Sensor membership and model hardware defaults stay with the
embodiment. See the shared GS embodiment and its three thin deployments for
scene-specific third-person calibration.

`build_env_cfg_from_args()` expands the selected environment before applying
launcher arguments so environment-owned run controls such as `max_episodes`
remain visible to the run loop while explicit CLI values retain precedence.
New offline collection configs should use `collection.target_episodes`; the
legacy field and `--max_episodes` option map to that committed-row target.

Source-bound tabletop collection can declare `real2sim: {profile: profile.yaml}`
in the runnable deployment. This closed launcher binding is resolved relative
to that deployment, retained in the returned launch metadata and removed before
`EnvCfg` parsing. `--real2sim-profile` overrides it. Its exclusive synchronous
recorder owns `--dataset-dir`; ordinary dataset-manager path rewriting is skipped.
Execution and receipt limits belong to [Real2Sim motion](../data-pipeline/real2sim.md).
The official `carton_stocking` deployment uses fixed real-source asset references
and needs no example-generated configuration. Catalog commands include its
required dataset destination without initializing source assets during browsing.

An inline runnable config must declare exactly one
`physics: default|newton` backend. A reusable environment component also owns
exactly one backend and its optional `physics_config`; the thin deployment
cannot repeat either field. `config_to_cfg()` constructs the backend-specific
typed physics config and rejects fields from the other backend.

`simulation.deformable_object` declares a volume or surface before simulation
preparation. An MPM declaration keeps `deformable_type: volume` and selects
`model.kind: material_point`. Its sampling and per-particle physics belong to
the model, while the object owns its UID and initial pose. See
[material-point volumes](../simulation-system/deformables.md#material-point-volumes)
for solver and reset behavior.
An explicit `./` or `../` path in `source.file_path` resolves from the file
that declares the deformable.

Gym loads `rigid_constraint` alongside physical objects, including
`simulation.rigid_constraint` in scene and environment components. Resolve
endpoints after USD import, before preparation. Named events reuse the binding.
See [constraint ownership](../simulation-system/physics-configuration.md).

The physical environment may also declare `simulation.deformable_attachment`,
`simulation.particle_seam_release` and `simulation.particle_curve_drive`.
Gym declares these after all configured and imported endpoints are available
and before scene preparation. Control UIDs address independent per-arena commands.
See [deformable attachments](../simulation-system/deformables.md#deformable-attachments).

The physical environment also owns `enable_ground_plane`. It controls
creation of the default physical/render plane and can be disabled for
contact-free scenes; a deployment cannot repeat or override the field.

An `environment` selection may name one `component`, or declare separate
`default` / `newton` component paths (also accepted inside `variants`). These
forms are mutually exclusive. `build_env_cfg_from_args()` first uses
`--physics` to select a declared variant, defaulting to `default` when omitted.
It then loads that concrete file and checks the CLI value against its owned
backend. With an explicit `environment.component` or inline config, the CLI
only confirms the declared backend; it cannot rewrite it. Each variant still
owns exactly one backend in a separate environment file. Backend selection
does not rename the deployment's Gym `id`.

For configured Task Program and RL deployments, the environment's declared
`max_episode_steps` sets the registered time limit. An `expansion.runtime.max_episode_steps`
override applies to the launched instance. Pass the keyword arguments returned
by `build_env_cfg_from_args()` to `gymnasium.make()` so its `TimeLimit` wrapper
uses the same limit as the instance.

`renderer: auto` resolves from environment render demand before World creation.
For cameras or native visual resources created by custom Python code, select
an explicit native renderer or extend `BaseEnv._requires_native_renderer()`
before constructing the environment. See the owning
[render selection contract](../simulation-system/rendering.md#norender-initialization).

The deployment-owned top-level `ground_plane_visible` controls native default
ground rendering through `EmbodiedEnvCfg`; `expansion.runtime` may override it
without duplicating physical environment fields. Explicit booleans take precedence.
Omission/`null` hides the ground for a configured HDR
`randomize_indirect_lighting` event that survives visual-randomization filtering,
and shows it otherwise. Emissive randomization and fixed environment maps do
not trigger this default. `EmbodiedEnv` resolves its own config copy before scene
preparation and applies the native setting before camera creation; collisions,
custom floor objects and the Viser grid retain their existing behavior.
`SimulationManager.set_ground_plane_visibility()` also retains settings for
deferred plane binding and avoids native visual calls under NoRender.

Device selection is one shared runtime value. The typed physics config supplies
the backend default (`cpu` for Default, `cuda:0` for Newton), an optional
top-level Gym `device` overrides it, and an explicitly supplied CLI `--device`
wins last. Config-backed launchers leave `--device` unset by default, so
omission preserves the authored/backend value. `BaseEnv` tensors use the
manager's resolved device; there is no separate environment-device setting.

The component boundary is implemented in
`gym/utils/_component_composition.py`. An embodiment's optional `skill_profile`
is consumed only by a configured Task Program deployment. Scene components are
always physical-only; semantic entity mappings and affordances live in the
task integration's nested `scene_binding`. The shared
`cobotmagic.yaml` component owns a top-view RGB camera and a skill profile with
the right arm as primary and the left arm as a secondary resource. Its selected
`CobotMagicCfg` owns the two mounted wrist cameras. Tableware Task Program
deployments reuse the combined suite.
The dual-UR5 and Marvin embodiments also own the shared `cam_high`
view; Marvin retains its robot-owned wrist cameras. Their `left` / `right`
resources expose primary/secondary manipulator aliases as composite resources
with the same physical leaves, so both program naming conventions retain
physical conflict detection. See `extensions/src/embodichain/extensions/tasks/README.md` for
the supported task/deployment matrix and qualification boundaries.

Gym copies the selected robot configuration
and overrides its
`enable_sensor` with the environment-wide switch. `cfg.sensor` retains
independent declarations; effective sensors combine those with
`cfg.robot.sensors` and reject duplicate UIDs before resource creation.
The runnable Gym config may set `enable_sensor: false` while selecting an
embodiment with cameras. Both declaration sources remain available, but
`EmbodiedEnv` skips their creation and sensor observations; the run launcher
provides `--disable_sensor` / `--disable-sensor` as a one-run override. The
shared online-data rollout buffer also omits image allocation for a disabled
sensor suite. Online buffer allocation uses the same robot decoder and combined
declarations, including default mounted cameras. Sensor-dependent event and
observation functors are removed before their managers are constructed, including nested
`SceneEntityCfg` references, `all_sensors` selectors, sensor output paths and
camera-keyed observation descriptors.

### Configuration-owned Task Program environment

A simple supported Task Program does not require a task subclass. Its thin Gym
deployment selects a reusable environment and embodiment and declares all
three Task Program component paths. The environment component owns the
physical scene, one physics backend and its settings, and ordinary environment
values. After the generic resolver
lowers the environment, robot, and sensors into the existing
`EmbodiedEnvCfg` fields, it checks every semantic root's `simulation_uid`
against the physical scene. The Task Program layer then checks
scene/embodiment contracts, composes the immutable catalog, preflights the
deployment-bound program, and calls
`register_env_function(EmbodiedEnv, config["id"], ...)`.

The ID is selected by the config and may be any free valid Gym ID. Loading the
same ID with the same integration and episode limit is idempotent. Reusing it
for a different class, integration declaration, or limit fails closed; the
loader does not use `override=True`. Registration is process-local, so callers
must load the Gym config before calling `gym.make(id)`. Such an ID is not
present merely because task-package discovery ran.

The integration has no task-level kind. It composes a typed scene and robot
profile with optional allowlisted live-service declarations. The built-in service
leaves currently cover antipodal parallel-jaw grasp generation, configured
hand-over poses, articulation-link Slide lowering, and joint-position
constraint evidence. New executable provider families require a core
allowlisted implementation and decoder entry; never serialize dotted imports
or arbitrary callables into this config boundary. The official Task Program
examples use this path and have no task environment subclass.

### Configuration-owned manipulation RL

A runnable deployment with root `rl_task` uses `EmbodiedEnv` and needs no
Python task registration module. `config_to_cfg` decodes `RLTaskCfg`, reuses the
ordinary manager and physical-component configuration, and registers the common
host with explicit RL capability. Conditions are grouped as success, failure
and truncation; their `func`/`params` use the manager registry and entity binding.
A deployment may combine `rl_task` and `task_program` only with explicit
`task_program.execution: policy` and `action_owners` assigning every declared
robot resource to `policy`. The default `expert` execution remains exclusive
with RL. Policy mode loads declarations and integration metadata without
creating an expert adapter. Its supported subset and consumer bindings are
owned by [policy stage progress](../task-programs/execution.md#policy-stage-progress).

The registration signature preserves manager ordering, measured conditions,
physical declarations and episode limits while excluding runtime device, batch
size and seed. Identical loads are idempotent; a conflicting ID fails without
overriding an existing task. Load the configuration before `gym.make(id)`.

The lifecycle and recorded target restoration are owned by
[environment execution](execution.md#configured-manipulation-rl-outcomes).
See the [configuration guide](../../../docs/source/guides/configured_manipulation_rl.md)
and the PushCube `env.configured_rl.yaml` deployment for authoring examples.

### Instantiation

```python
from embodichain.lab.gym.utils.registration import make
env = make("MyTask-v1", cfg=my_cfg)
```

Or via gymnasium: `gym.make("MyTask-v1")`.

### External task packages

Declare an `embodichain.tasks` entry point in the external project's
`pyproject.toml` and point it to the package that imports its task registrations.
Place runnable resources under that package's `configs/tasks/` tree and
declare them as package data for catalog discovery. The isolated wheel
test in `tests/test_task_program_package_data.py` uses `tests/fixtures/external_task/`
to verify discovery and config decoding without official extensions.

### Listing registered tasks

`embodichain list-task` calls `discover_task_packages()` and prints a stable
table whose `Task` column is a directory tree derived from task-first modules
and packaged `configs/tasks/` paths. Deployments for the same logical task are
kept together, with one divider between task groups; the title reports both
logical-task and environment counts. The other columns show the environment ID,
selected embodiment, supported use, and runnable config filename:

- the embodiment is the selected component filename without its extension, or
  an inline robot's `robot_type` with `uid` as the fallback;
- `Config` lists every top-level runnable config that declares the environment
  ID; `-` means that metadata does not come from a Gym deployment config;

- `[Expert Demo: Task Program]` comes from a task-local Gym config declaring
  the `task_program` component mapping;
- `[Expert Demo: Handwritten Trajectory]` uses an explicit per-registration
  `supports_handwritten_demo` value when provided, otherwise it checks whether
  the task class overrides `create_demo_segments()` or `create_demo_action_list()`.
  Shared classes can disable this label on deployments without a configured expert;
- `[RL]` comes from explicit simulator `supports_rl`, a training configuration
  whose `trainer.gym_config` resolves to that deployment (or equivalent
  JSON/YAML environment entry), or a registered lightweight learning environment;
- `[Environment Only]` means none of those supported execution paths is
  currently declared.

Configuration-owned Task Program IDs are included from their packaged task
configs without eagerly building or registering the integration. Duplicate
JSON/YAML variants and registry entries merge case-insensitively into one task
leaf. Discovery is schema-driven: it scans top-level JSON/YAML resources in a
task directory and treats only mappings with a non-empty `id` as runnable
deployments. A pure `env.yaml` component has `environment_id` but no `id`, so
it is not listed and deployment filenames do not need an `env*` prefix. The
framework-level `EmbodiedEnv-v1` registration is omitted because it
is a reusable base environment rather than an installed task-package entry.

An optional task-local `catalog.yaml` names logical tasks and deployments without
registering an environment. The shared catalog powers `show-task`, category
filtering and `list-task --export-html`. `--config-root PACKAGE=PATH` selects
explicit config roots for static browsing without simulation imports; it cannot
infer Python-only handwritten capabilities. Uncataloged tasks retain inferred
records. Metadata must point to existing runnable configs and a valid default;
capabilities remain deployment-specific. An optional `group` inserts a browsing
subdomain. Runtime registration matches the original module path, which stays
independent of that browsing subdomain. A single-deployment catalog may use
`variant_of` to publish its deployment under another primary task in the same
package. Runtime registrations from the variant module join the primary task.
The variant key still selects its declared deployment in `show-task`. A
deployment can also declare an `alias` for a previously inferred task key. Package-owned `configs/tasks/portfolio.yaml` assigns
browsing purposes by logical key, with deployment overrides and featured
selections. Runtime discovery applies these after merging registered and packaged
deployments. Static discovery shows only config-backed or inferred agent entries
and defers validation of runtime-only deployment names. `list-task --purpose` and `--featured` use these selections.
The default CLI keeps full discovery; HTML export selects featured deployments
unless a category, purpose or `--all` was requested. Deployment `note` describes
scope and prerequisites independently of the validation report. A catalog's optional validation report
is provenance, not a replacement for measured runtime results.

`objective: {component: objective.yaml}` is a deployment-owned, optional selector
resolved relative to its declaring Gym config. The strict decoder and tensor
evaluator live under `gym/envs/objectives/`. It observes ordered stable regions
for a declared physical rigid object and does not depend on Task Program bindings.
See [execution](execution.md) for the separate result authority and reset contract.

---

## Creating a New Task

Use the `/add-task-env` skill. It first selects one of two registration paths:

1. Import-backed handwritten or RL tasks add a task-named module at
   `extensions/src/embodichain/extensions/tasks/<category-path>/<task>.py`, keep
   `@register_env("<GymId>")` and `__all__` there, and add a runnable config.
2. Supported configuration-defined manipulation RL deployments omit the Python
   module and declare `rl_task`; see the configuration-owned RL contract above.
3. Supported configuration-defined Task Programs omit the Python module. They
   add a reusable physical `env.yaml`, one or more runnable
   `task.<embodiment>.yaml` deployments, and
   `task_program/{program,integration}.yaml`; semantic scene bindings are
   nested under `integration.yaml.scene_binding`.

Both paths add focused tests. A componentized import-backed task may also reuse
the same environment and embodiment owners while omitting `task_program`.

The category path starts with a top-level task family and may include a
subdomain. Tableware tasks use `manipulation/tableware`; general manipulation
tasks can stay directly under `manipulation`.

Do not organize task ownership around a solution method such as `rl` or
`task_program`. Keep registration in the task-named module and do not create
a same-named Python package for a task that has only one Python entry point.


## Explicit local resource paths

Mesh `fpath`, `urdf_path`, and `xml_path` values prefixed with `./` or `../`
resolve from the physical environment, scene, or embodiment component that
declares them. Inline resources resolve from the deployment file. Bare dataset
identifiers retain the existing data registry behavior and are not probed against
the current working directory. Asset-batch materialization uses this boundary;
see [asset generalization](../asset-generalization/asset-generalization.md).
