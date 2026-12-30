# Sensor System

## Find the owner

| Change or question | Start here |
|---|---|
| Sensor config decoding and buffer interface | `embodichain/lab/sim/sensors/base_sensor.py` → `SensorCfg`, `BaseSensor` |
| Registration, package discovery and construction contracts | `embodichain/lab/sim/sensors/registry.py` |
| Explicit clock and joint-state service | `embodichain/lab/sim/sensors/context.py` → `SensorContext` |
| Exported sensor/config names | `embodichain/lab/sim/sensors/__init__.py` |
| Joint encoder and relative frame transforms | `embodichain/lab/sim/sensors/state.py` |
| PVA and IMU, including opt-in native acceleration | `embodichain/lab/sim/sensors/inertial.py` |
| Six-axis parent reaction at a child link | `embodichain/lab/sim/sensors/joint_wrench.py` |
| Collision/visual ray provider, terrain scan, geometric LiDAR and ray depth | `embodichain/lab/sim/sensors/ray.py` |
| Curved pad geometry and indentation depth | `embodichain/lab/sim/sensors/tactile_indentation.py` |
| Official VLP-16 preset | `extensions/src/embodichain/extensions/sensors/vlp16.py` and the `embodichain.sensors` entry point |
| Image configuration, data flags, extrinsics | `embodichain/lab/sim/sensors/camera.py` → `CameraCfg`, `Camera` |
| UID-scoped deployment calibration | `embodichain/lab/gym/utils/_component_composition.py`; [configuration ownership](../env-framework/configuration.md#reusable-gym-deployment-components) |
| Two-eye transforms and attachment | `embodichain/lab/sim/sensors/stereo.py` → `StereoCameraCfg`, `StereoCamera` |
| Parent-name resolution | `embodichain/lab/sim/sensors/attachment.py` → `resolve_parent_nodes` |
| Creation, preparation and attachment coordination | `embodichain/lab/sim/sim_manager.py` → `add_sensor`, `prepare` |
| Contact query adaptation and actor metadata | `embodichain/lab/sim/sensors/contact/sensor.py` |
| Planar contact array and measurement validity | `embodichain/lab/sim/sensors/contact_grid.py` |
| Contact resultant reference sensor | `embodichain/lab/sim/sensors/contact_resultant.py` |
| Joint and contact acquisition windows | `embodichain/lab/sim/sensors/contact/observation.py` |
| Native support observations and pair ownership | `embodichain/lab/sim/sensors/support_observation.py` |
| Fixed contact-buffer scatter | `embodichain/lab/sim/sensors/contact/_warp/scatter.py` |
| Private native geometry-pair net forces | `embodichain/lab/sim/sensors/contact/_geometry_contact_sensor.py` |

Sensors inherit `BaseSensor`/`BatchEntity` and expose per-environment data through
a TensorDict buffer. `SensorCfg.from_dict()` and `SimulationManager.add_sensor()`
resolve the same case-sensitive `SensorRegistration`. Read concrete config
classes for image dimensions, enabled outputs, intrinsics and filter defaults;
these are source-owned values.

## External sensor packages

Use `register_sensor()` for explicit registration, or an `embodichain.sensors`
entry point whose name is the sensor type and whose value exports a
`SensorRegistration`. Discovery checks duplicate identifiers before importing
implementations; only the selected plugin is loaded. Names/configuration
classes/factories share one owner in `registry.py`. Installed packages are
discovered once per process; errors name the offending entry point and retain
the original cause. Do not combine explicit and installed registration for the
same identifier. Version 1 is the supported extension API.

Concurrent resolutions share one in-flight load and its result or failure;
same-thread recursive imports and cycles of registry waits across loading
threads fail explicitly. Python module import locks are outside this wait
graph; plugin modules must avoid cyclic module imports. Legacy factory overrides are
selected before importing any installed implementation with the same name.

Gym renderer-demand prediction and USD mounted-camera preflight use the same
factory resolution, including legacy overrides; registering a Camera subclass
must not require a second dictionary mutation. A CameraCfg declaration reserves
rendering and permits mounted-camera preflight for callable factories without
constructing them. Typed nested configclasses are
decoded from annotations, including required and nullable fields.
Inherited annotations resolve in their declaring module. Partial nested
overrides retain calibrated defaults through default-aware decoders; non-nullable
nested configurations reject explicit null during decoding.
Other nested inputs must be mappings or compatible constructed config objects;
invalid scalars and sequences fail at the decode boundary.
Custom `from_dict()` methods receive only authored keys, preserving preset and
alias semantics. A decoder may explicitly implement `from_dict_with_defaults`
to receive its owning default separately; sensor mount offsets use this hook.
Overriding `from_dict()` disables a less-specific inherited defaults hook unless
the subclass explicitly opts in again.

New factories accept `factory(cfg, *, context)`. `SensorContext` supplies the
device, instance count, manager clock and public joint-state snapshots; external
sensors must not inspect private manager/backend objects. The state provider
returns owned `qpos`/`qvel` tensors, in articulation joint order and physical
joint units. State lookup uses physical robot/articulation ownership so a
same-named sensor or light cannot shadow the source. Context-backed `BaseSensor` construction never discovers arena
counts through a singleton. Runtime providers hold weak manager ownership and
reject use once destruction has been requested.

Builtin camera/contact constructors retain their owner adapters. Existing
`SUPPORTED_SENSOR_TYPES` overrides and explicitly registered
`legacy_factory=True` factories retain the old calling convention; new plugins
use the registry. Context factories returning Camera instances also use manager
parent binding and cleanup on attachment failure. StereoCamera subclasses and
aliases remain unsupported for Gaussian capture, regardless of creation order.
USD-mounted context-backed sensors and cameras using callable factories remain
queued until explicit `prepare()`, allowing multiple USD declarations before
finalization. Pending names are reserved; factory failures retain declarations
for retry and removal cancels them. Query constructed sensor handles after
preparation. Robot removal cancels pending sensors whose qualified parent
belongs to that robot. A canceled sensor UID may be reused by a different owner.

Context-backed sensors can declare a physical `mount` and read the current
arena-relative transform through `BaseSensor.get_mount_pose()`. Allocate
topology-scoped resources in `on_bind()` and release them in `on_unbind()`.
The manager calls these around scene changes and removal.

Context-backed sensors can opt into completed physics or camera-group render
sampling with `sample_phase` and `sample_period`. Read the most recent sample
and per-row validity from `get_sample_metadata()`. Reading does not advance
sampling. A camera advances only after its own groups render. A failed
acquisition invalidates the current output and leaves the boundary retryable.
Legacy Gym-driven camera and contact acquisition keeps its existing ordering.

`BaseSensor.supports_restored_state_sampling` declares whether a zero-duration
acquisition can read a restored scene without stepping physics. Cameras, joint
encoders, frame transforms and the geometric `TerrainScan` family (including
`RayDepthCamera` and `RayLidar`) opt in. Plugins may opt in only when their update
reads current state without solver outputs or interval history. Replay rearms
all scheduled clocks, acquires supported physics-phase sensors immediately and
keeps other measurements invalid until the first completed sampling boundary.

Default and Newton frame state includes the current body-local center-of-mass
offset as `linear_velocity_offset` for moving rigid bodies and articulation
links. PVA and IMU transport the reported linear velocity to the configured
sensor point before taking finite differences.

The independently installable example and usage instructions
live in
[external joint encoder](../../../examples/sim/sensors/external_joint_encoder/README.md).

## Ownership and resolution

Create sensors through `SimulationManager.add_sensor()`. The explicit manager
owns the World, ordered Arenas, preparation and semantic parent resolution;
sensors must not rediscover a singleton manager. Cameras are render features
on both physics backends. Contact availability is a backend capability checked
before preparation and again after DexUni's scene-based dispatch.

`Camera.set_overlay_selection` targets native framebuffers. Use
`CameraCfg.independent_selection` for per-environment or per-eye output.
The pool then creates one target per view. `StereoCamera` expands rows in
left-then-right order. Shared training buffers reject partial selections.
Invalidate captures by group membership. Gaussian capture tracks one group
per camera and rejects independent per-arena targets in multi-arena scenes.

Camera/StereoCamera intrinsics and local pose writes use Scene camera batches,
preserving CPU/CUDA selection order, negative indices and last-write-wins
duplicate rows. Look-at and extrinsics reset use the same local pose path.
Ordered capture observes these writes on the next frame. Scalar view setters
have no such ordering guarantee. StereoCamera expands center poses into one
batch of left views followed by right views. Pose reads remain per instance.

Robot-mounted sensors are declared in `RobotCfg.sensors` with robot-local
parent links. Cameras use their existing extrinsics; context-backed nonvisual
sensors use `mount`. `SimulationManager.add_robot()` initializes them only when the
robot's sensor switch is enabled, qualifies parents using the final robot UID,
and registers them through `add_sensor()`. Sensor UIDs remain scene-wide;
multiple robots need distinct sensor UIDs. Camera creation and rebuilds retain
the same manager-owned lifecycle. Removing a robot destroys its automatically
initialized mounted sensors before rebuilding the physical scene.

For a configured Gym deployment, the manager plans Scene-owned groups before
creating robot-mounted and independent cameras. Cameras with matching
resolution, enabled outputs and visual-overlay policy share a target; individual
intrinsics, poses and ground visibility remain view-owned. FastRT and offline RT
use one group per compatible set with DexSim 0.6.0rc2, while Hybrid
packs at most 32 views per group. Sensors added after startup keep independent
targets. The manager owns group lifetime, and each sensor reads only its leased
slots in Arena/eye order. Gym and recording consumers render each unique group
once; direct sensor captures include all groups in its shared set. A partial
group render cannot publish a complete capture-metadata snapshot.
Gaussian-enabled render configurations keep independent groups so each camera
retains its own capture identity.

Componentized Gym deployments select the robot and independent sensors through
an embodiment component. The component/inline exclusion rules, Gym acquisition
switch and effective suite belong to
[environment configuration](../env-framework/configuration.md), not sensor
classes. Use
[add-embodiment-component](../../../.agents/skills/add-embodiment-component/SKILL.md)
when changing embodiment selection or independent sensor declarations; change
the robot configuration for a reusable mounted camera suite.

Shared pose and backend contracts belong to
[simulation](../simulation-system/simulation-system.md). Camera offsets are
parent-relative; `parent=None` leaves manager-created views in arena space.
The camera's extrinsics decoder owns look-at versus explicit-pose precedence.
For explicit camera poses, `Camera.reset()` passes parent-mounted transforms
to the native OpenGL view unchanged (-Z forward, +Y up). Unparented explicit
poses are converted from optical axes (+Z forward, +Y down) by flipping Y/Z.
Convert optical-frame mount calibration before storing a parented `pos/quat`;
do not infer image direction from `get_arena_pose()` without this conversion.

For Gaussian scenes, `Camera.capture_metadata` retains completed-frame identity,
calibration and output semantics separately from image tensors. Gym exposes the
snapshot through `sensor_capture_metadata`. Capability checks and publication
ordering follow [Gaussian composition](../simulation-system/rendering.md#gaussian-composition).
USD-native Gaussian PLY references use the same capture-status path; source prim
and local visual transform appear in `gaussian_instances`. The separate
`get_capture_metadata()` method also includes the ground visibility policy.

## Camera ground visibility

`CameraCfg.ground_plane_visible` and `Camera.set_ground_plane_visibility(...,
env_ids=...)` filter the manager-owned shared Mesh ground per camera instance;
stereo applies the same policy to both eyes. The global manager switch remains
a master gate. Collision, picking, Viser grids and floor embedded in scanned
assets are separate. The manager reserves category bit 1 for its default plane.

Filtering requires the DexSim Mesh-category/camera-exclusion APIs; the default
visible configuration remains usable with older SDKs. Camera reset restores the
configured policy for selected environments. Parent reattachment resets only
extrinsics, preserving runtime visibility through topology changes. The ground
category belongs to the Spawn descriptor, so rematerialization retains it.

`render_camera_group` snapshots policy after rendering; `Camera.update` publishes
that metadata only after successful image reads. Direct camera updates snapshot
their own render. `get_capture_metadata()` returns a copy, separately from image
TensorDict values. A policy change invalidates the camera's published metadata;
a failed render/read cannot be presented as a new successful capture. Callers
using `fetch_only=True` should render through the manager to obtain metadata.

## Camera attachment boundary

`resolve_parent_nodes()` parses a canonical link name or
`<asset_uid>/<link_name>`, disambiguates registered assets, and checks instance
counts. It queries public `Articulation.get_link_render_nodes()`; neither the
resolver nor camera should inspect private entity lists, guess clone suffixes,
or search global native nodes.

Cameras attach only to concrete per-environment render nodes and report success
after applying parent-relative extrinsics. Stereo attachment covers both eyes.
Direct camera construction requires explicit attachment. A manager topology
rebuild must detach old views before native skeletons are removed, then resolve
and attach the new nodes after binding. See
[sensor lifecycle contracts](lifecycle.md#camera-rebuilds) when changing rebuild
ordering or supporting another parent type.

## Contact boundary

`ContactSensor` consumes one Spawn `ContactQuery` after manager preparation.
It uses arena-frame positions, explicit environment IDs and a per-environment
quota; native actor ordering does not determine environment assignment.
`user_ids` are query actor identities, resolved through `get_actor_info()`;
render user IDs are not interchangeable. Consumers must honor `is_valid` and
per-environment counts because unused fixed-buffer values are unspecified.

For cooperative grasp measurements, `contact/_pad_resultants.py` preserves
each point's signed force and moment on the payload. Friction is on actor
zero and the normal points toward actor one. Check both quantity masks
before reduction and use the reported impulse duration.

For substep histories and control-interval accumulation, read
[contact history](contact-history.md).

Read [contact lifecycle and capabilities](lifecycle.md#contact-queries) before
changing filtering, force assumptions, topology handling or actor metadata.
Geometry-only contacts and multiple backend-emitted rows per actor pair are
valid; sensor adaptation does not synthesize a common contact manifold.

`ContactPermissionChecker` consumes complete native samples with explicit
actor/frame permissions, returning owned per-row device summaries. It does not
choose the host's sampling frequency or relax unavailable-impulse/loss gates.
Eager checks wait for the latest sensor sample on their CUDA stream without
refreshing contacts or advancing histories.
Global static actors retain their explicit row memberships. Rebind after query
topology changes. Default CUDA dynamics use Direct GPU reporting; its static
actor identity limitations remain explicit admission constraints.

The contact scatter kernel remains sensor-owned because its columns, IDs and
quota are integration contracts. Generic image tiling belongs to
`embodichain/compute/image/_warp/tiling.py`; compatibility exports under
`utils.warp.kernels` do not change those owners.

ContactGrid bins native contact rows on the mount-local XY plane. Its count
and impulse vectors are per cell. Read component validity, report completeness
and the native impulse duration before consuming or normalizing a sample.
The contact query owns topology and loss semantics. The fixed grid scatter
kernel is private to the sensor adapter.

## Focused validation

TactileIndentation uses the ray provider's topology and owner poses, with
two outward-facing exit tests on each closed, consistently wound target. Its optional
conservative pad-sphere/local-AABB gate has one candidate flag per environment
and target and no truncated queue. Probe normals, distances and shape IDs
describe geometric overlap. Profile the full sensing step before choosing
candidate screening for workloads with all rows active.

Set `TactileIndentationCfg.rgb` to publish normalized RGB on the depth grid.
Calibrate the background and the two slope-to-RGB gains for the device. The
gains follow increasing probe columns and rows. Planar, spherical-cap, and
explicit row-major grids use the physical distance between neighboring
probes for each directional slope. A no-contact pixel and a reset row return their calibrated
background. RGB shares the depth sample and consumes no native render pass.
Gym's `preview_sensor_data(name, data_type="rgb")` reads the latest valid
scheduled sample for the chosen environment. Legacy camera preview still
refreshes explicitly.

Set `TactileIndentationCfg.shear` to estimate per-cell compressive and shear
forces in newtons and elastic displacement in meters. It drives the elastic
state from completed-sample relative probe motion against the winning collider,
caps shear at the Coulomb limit, and clears state on a miss, collider change,
or reset. Carry stored deformation into the current tangent axes before applying
relative probe travel. With shear enabled, the scheduler updates all fields and the shear
history at the same sample boundary. Direct `update()` retains the completed
sample. The first sample of a contact supplies normal force and starts with
zero shear. The tangent axes are mount +X projected onto the probe plane
(+Y when close to the normal) and the cross product of the normal and that
tangent. Ordered `marker_indices` expose a sparse subset of the same relative
gel displacement. These estimates share the clipped geometric depth and
are independent from the native impulse reported by ContactGrid.

Set `TactileIndentationCfg.surface` to project the last external Newton
hydroelastic collision pass onto the same probes. It requires a DexSim build
with `Scene.get_hydroelastic_contact_capabilities()` and surface output enabled in
the solver's collision pipeline. Mount on a physical pad body or articulation
link in every arena. `target_uids` identify the opposing collision actors.
The provider binds shape IDs for the current topology and uses the
collision-input pad pose from the owned device snapshot. Regular layouts bin face
centroids in pad XY and check normal clearance. Explicit layouts select the
nearest probe within `surface.max_distance`.

The surface grid reports face count and minimum signed, margin-relative
separation per cell. `surface_complete` distinguishes recorded empty cells
from a missing or capacity-truncated snapshot. `surface_generation` and
`surface_substep` identify the solver collision pass. Model rebuilds clear the
output and rebind shapes before the next completed sample. Geometric depth,
RGB, and the elastic load model keep their existing sampling contracts.
Pads sampled together share one full-capacity Scene copy per completed step.

Ray queries default to cooked collision shapes. Select `geometry_source: visual`
for authored procedural or array-backed render geometry of rigid and visual
objects. Visual queries use authored surfaces with no renderer or shading
dependency. Meshes and static poses are cached per scene topology revision.
Use kinematic targets for movable geometry. Target mesh topology, vertex data
and scale must be shared across replicas. VLP16 adds the nominal firing-order
elevation table through the bundled entry point. Replace an asset to change cached
geometry. Each dynamic instance supplies its current arena-frame pose.
On CUDA, dynamic rigid ray targets convert packed position and quaternion
poses to matrices in one launch on the caller's stream. Collision offsets and
topology checks stay in the ray provider.

| Changed boundary | Existing coverage |
|---|---|
| Explicit/discovered registration, nested decoding, context ownership and installed wheel | `tests/sim/sensors/test_sensor_registry.py` |
| Parent parsing and instance validation | `tests/sim/sensors/test_attachment.py` |
| Native render-node query | `tests/sim/objects/test_articulation.py` |
| Camera/stereo attachment and buffers | `tests/sim/sensors/test_camera.py`, `test_stereo.py` in that directory |
| Manager coordination and rebuilds | `tests/sim/test_sim_manager.py` |
| Query IDs, frames, quota and scatter | `tests/sim/sensors/test_contact_query_sensor.py`, `test_contact_kernels.py` in that directory |
| Backend contact behavior | `tests/sim/sensors/test_contact_default_e2e.py`, `test_contact_newton_e2e.py` in that directory |

For missing camera output, inspect enabled fields and `ViewFlags` together.
Camera and stereo images exclude visual markers by default. Set
`include_visual_overlays=True` for an explicit preview camera.
For missing contacts, inspect backend capabilities, the query filter and quota
before changing buffer allocation. Pure resolver tests do not require a renderer.
