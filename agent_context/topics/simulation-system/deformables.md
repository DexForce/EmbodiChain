# Deformable topology and state

Read this for Newton volume/surface declaration, particle mutation and render
binding. Return to the [simulation overview](simulation-system.md).

## Owners and supported boundary

`cfg/deformable.py` owns the discriminated `DeformableObjectCfg` hierarchy:
`VolumeDeformableObjectCfg` and `SurfaceDeformableObjectCfg`.
`objects/deformable/` supplies their shared `DeformableObject` and concrete
`DeformableObjectData` contract. `SimulationManager.add_deformable_object()`
uses one registry and backend dispatch for both families.

Volume models use `TetrahedralModelCfg` or `MaterialPointModelCfg`. Surface
models use `TriangleSurfaceModelCfg`. `deformable_type` identifies the object
family and `model.kind` identifies the physical representation. Explicit models
own their geometry and material settings. Older flat mesh configs use the same
descriptor paths and accept their original fields when `model` is omitted.

The supported path is Newton on CUDA, without gradient mode. Declarations
accept DexUni composed, DexUniCHA, or an explicit supported particle solver
(`xpbd`, `semi_implicit`, `vbd`); they reject unsupported backends/solvers and
post-finalization additions. Default soft/cloth compatibility is absent.
Future backend support belongs at dispatch, not inside a monolithic config.

`UsdImportCfg` whole-scene loading and a deformable config's optional `source`
bind authored soft-body/cloth descriptors through these same facades. Keep the
source simulation/render topology when overriding identity, pose, or particle
flags and radius. CHA cloth also accepts explicit panel material.

`spawn/descriptors.py` translates tetrahedra and surfaces to
`TetrahedralBodyDesc` and `TriangleSurfaceBodyDesc`. Meshing uses
`TetrahedralMeshingDesc`. Optional `attrs.plasticity` preserves explicit
zero thresholds and simulation element order. `DeformableObject.reset`
uses `Scene.reset_objects` for plastic materials. Merely writing a pose
cannot clear retained solver history. Keep initial binding separate from
object resets. The manager uses `Scene.reset(reset_clock=False)` for
whole plastic worlds. Runtime mutation
uses `Scene.create_particle_set_batch()`, not renderer buffers or legacy native
SoftBody/ClothBody objects. Consumers use `data.nodal_pos_w`, `nodal_vel_w` and
`nodal_state_w`. Models with `has_fixed_surface_topology` also provide
`get_surface_vertices()` and `get_surface_triangles()`.

## Deformable attachments

A triangle surface or tetrahedral model can supply ordered `particle_selections`
(local simulation nodes) and per-node `particle_masses`. Read the bound order
through `DeformableObject.get_particle_selection()`. Declare both endpoints
before `SimulationManager.add_deformable_attachment()`. The same
`DeformableAttachmentCfg` describes a finite body/link mount or, with
`target_particles`, an ordered row of pair springs for each pair of nodes.
DexUni computes implicit body-local anchors after initial joint poses and FK.
Dynamic MuJoCo targets require two-way coupling. Stiffness and damping are
distributed over the attachment's rows.

For authored relationships, use `add_usd()` to declare the endpoints together.
The compiler rebinds attachments, filters and cable weld targets after UID
overrides. Resolve articulation links with `get_link_desc()` so qualified
paths survive repeated leaf names. Relationships without prim provenance
use SDK names, including the namespace, as inventory keys.
Deformable collision filters require composed MJVBD point contacts.
CHA supports paired-particle attachments with zero damping and positive rest
length. USD point attachments parse with zero rest length. Supply explicit SI
values keyed by the SDK attachment name in `UsdImportCfg.attachment_rest_lengths`
when importing these seams with CHA.

Before `prepare()`, register a `ParticleSeamReleaseCfg` or
`ParticleCurveDriveCfg` with `add_deformable_control()`. Select handles by
control UID and environment with `get_deformable_controls()`. Whole named
seams and explicit subsets within one particle set use the native monotone
release control. A curve drive applies force per guide to a standalone dynamic
VBD body and its material curves. Commands are set between physics updates.
Episode reset restores selected worlds and control history together.
The pocket and zipper examples under `examples/sim/attachments/` exercise both.

## DexUniCHA cloth

Set `attrs.newton_cha` on a triangle-surface model, or on a USD cloth prim's
`asset_cfgs` entry. Provide developed 2D panel vertices in metres, one panel
triangle per simulation face in matching order, and the stretch and bending
triples in weft, warp and shear order. The explicit panels own stretch and
bend material. Author `omniphysics:restBendAnglesDefault=restShape` on the USD simulation
mesh and retain its density, topology and initial state. Mixed CHA rigid and
deformable scenes are qualified in a single Arena on the current SDK.

## Material-point volumes

A volume with `model=MaterialPointModelCfg(...)` uses the same UID and
`add_deformable_object()` path. The model owns a local lattice, explicit
points, or a named array from a registered asset, and per-particle physics.
Spawn lowers it to `MaterialPointSetDesc`, and DexUni selects
MJMPM from scene content. The installed SDK must support DexUni MJMPM before
the declaration is admitted. The solver grid belongs to
`solver_cfg.particle_options.mpm_options`. Published AOT wheels require a
compiled combination of grid type, strain basis, collider basis, and particle
transfer. AOT requires a positive `max_active_cell_count` and
`separate_worlds: true`. Sparse grids also require zero `grid_padding`.
Read world-space nodes through
`data.nodal_pos_w` or `data.nodal_state_w`. Viser publishes these nodes as
point clouds. The resolved native MJMPM solver restores material history for
the selected arenas while preserving the global clock. EmbodiChain
then restores authored articulation poses and drive commands for those arenas.
Partial reset follows the SDK's world-isolation constraints.

The model's `render` settings select particle glyphs or a density surface.
`cohesion` binds a uniform material lattice to the cutting edge on a
named articulation link. A `partitioned_mesh` binds authored USD surface
patches to the material points and chooses visible patches from the live
fragment count. Episode reset restores the cohesion and damage buffers
together with the particle solver state.

## Physical topology is distinct from visual topology

The tetrahedral or triangle-surface model's `shape` owns the physical mesh.
`particle_flags` follows simulation-particle order. Runtime node selections
address this order.
For surfaces requiring stable authored node indices, array-backed `MeshCfg`
preserves the supplied order; native file importers can reorder vertices.
Volume voxelization creates tetrahedral particles whose indices do not match
the source mesh vertices. When stable volume node ids matter (material lines,
benchmarks), set `TetrahedralModelCfg.tetrahedra` with an array-backed
`shape`: its vertices become the particles in order, meshing is skipped, and
`shape.triangles` is the optional boundary (derived from the tets if omitted).
`set_nodal_state()` writes world `[position, velocity]` nodes, the inverse of
`data.nodal_state_w`, without changing the rest shape.

A surface's optional `visual_shape` can have independent indexing and UV seams;
`visual_binding_mode` controls mapping from particles. Visual material/UVs
belong on `visual_shape` when present. Volumes likewise keep collision topology
from the typed particle handle separate from their visualization surface.
Do not infer physical node identity from a render mesh or write render vertices
to mutate simulation. Browser export belongs to
[visualization](../sim-visualization/sim-visualization.md).

Physics groups use deformable `attrs`, not the rigid `ObjectBaseCfg.attrs`
parser. Volume-only `meshing` and common `surface_props` preserve topology
ownership. Volume elasticity uses Young's modulus/Poisson's ratio, translated
to Lamé coefficients at Spawn; density units differ (kg/m³ volume, kg/m²
surface). Exact fields and defaults stay in the typed config source.
Optional `attrs.contact_material` sets DexUni stiffness, damping and dynamic
friction per soft or cloth object; it is separate from element elasticity and
replaces removed flat solver-level soft-contact coefficients in examples.

Surface cloth can author a constant signed rest dihedral angle through
`attrs.edge_rest_angle`; omitting it preserves the mesh-inferred rest geometry.
The surface descriptor compiler validates and forwards it to native cloth
physics. This is a rest-shape choice separate from bending stiffness and is not
a volume-surface material field.

The contact material lowers to the native cloth/soft-body physics descriptor.
Native validation and pair-material mixing remain DexSim-owned. An explicit
block requires the native per-object material API.

Surface `attrs.pneumatic` optionally lowers a mapping to native
`PneumaticPhysicsDesc`. Closed-surface topology, pressure-law validation and
solver compatibility remain DexSim-owned. A closed cloth mesh alone has no
gas pressure; callers must author this block for an inflatable cavity. Omission
keeps ordinary cloth compatible with older wheels; explicit cavities fail
before declaration if the installed descriptor API cannot represent them.

## Kinematic node controls

Clear the Newton `ACTIVE` bit for all driven nodes in `particle_flags` before
model construction. Register through
`SimulationManager.register_kinematic_nodal_trajectory()` after declaration
and before `prepare()`. Offsets are relative to finalized initial world
positions; runtime initialization resolves and validates the particle set.
Host-side writes disable graph replay. See [runtime controls](lifecycle.md#newton-controls-before-preparation)
for layouts, interpolation and related material schedules.

If a replicated file-backed volume fails render upload, compare cloned render
vertex counts with template embedding topology before changing particle state
code; physical and render meshes need compatible binding, not identical indices.

## Change sites and validation

Use `cfg/deformable.py` for parsing, `spawn/descriptors.py` for typed topology,
`objects/deformable/base.py` and `data.py` for shared state, and `volume.py` or
`surface.py` for specialization. Manager declarations/capability checks remain
in `sim_manager.py`; nodal motion is in `_runtime_controls.py`.

Focused coverage: `tests/sim/test_deformable_cfg.py`,
`tests/sim/objects/test_deformable_object.py`, `test_soft_object.py`,
`test_cloth_object.py`, `tests/sim/spawn/test_descriptors.py`, and
`tests/sim/test_runtime_controls.py`.

## Cable objects

`CableObjectCfg` and `CableObject(BatchEntity)` are independent of particle-set
deformables. `SimulationManager.add_cable_object()` lowers through
`spawn/descriptors.py` into `CableDesc`, declares in the existing `SpawnScene`,
and binds the same facade in place during `prepare()`. `add_usd(UsdImportCfg)`
also returns a `CableObject` per imported cable under its source resource key,
with the same UID lookup, segment state and reset as a procedural declaration.
Cable geometry, placement and visuals come from the parsed `CableDesc`.
A sparse `asset_cfgs` entry keyed by the simulation curve prim can override
the UID, `fixed_segments`, `collision_filter_span` and individual `attrs` physics and
contact fields before declaration. Omitted fields retain the parsed values.
Cable declarations require DexUni on CUDA with gradient mode disabled.
With this backend, an arena containing a cable cannot also contain fluid,
cloth or soft-body particles: cable episode reset does not support those
particles. Spawn checks the native cable and particle descriptors for direct
declarations and USD imports, including mixtures within a single USD source.
It checks topology and UIDs before publishing declaration materials.

`CableObjectData` uses `Scene.create_cable_batch()` and exposes independent
world snapshots for equal-topology replicated segments. Public poses are
`xyz + xyzw`; the adapter permutes DexSim's quaternion-first batch output
without adding Arena offsets again. Authoring material quaternions are likewise
xyzw and convert once to CableDesc's wxyz. Defaults come from the engine's
immutable creation state, not a live observation at binding.

External force/torque and pending-load clearing use public `SpawnedCable`
methods. `write_segment_state_to_sim()` accepts world states in the same public
layout and uses `CableBatch.apply_state()` for both engine buffers. This teleport
clears history for each owning world, including other cables, while preserving
controls and loads. `CableObject.reset` uses `Scene.reset_objects` to
clear only its own loads and Dahl history. An incompatible fixed weld rejects
the selection before mutation. Per-cable `attrs.plasticity` overrides the
scene's Dahl parameters.

`EmbodiedEnvCfg.cable_object` declares Gym cables before preparation and belongs
to the physical environment component. Cable recordings and replay restrictions
are owned by [Gym execution](../env-framework/execution.md).

Newton's pre-build backend hook preflights cable attachment compatibility and
registers nonempty `init_qpos` through public model-initialization and batch-target
hooks before engine creation defaults are frozen. Input vectors are copied to
finite host float32 values, including CUDA tensors. The initializer does not
overwrite runtime commands; episode reset restores nonzero poses and targets.
When preparation is retried with a changed declaration, the initializer uses
the current articulation targets and joint values.
Mimic followers use the same state-order mapping and projection as articulation
reset. The opt-in MuJoCo mimic stabilizer retains authored positions; unsupported
solver paths project them before creation defaults are captured.
Permanent attachment to an articulation with nonzero `init_qpos` is rejected
before commit: the current engine resolves attachments before model-initialization
hooks. Supporting that combination requires an engine authoring API that applies
initial joint poses before attachment construction.
Zero authoring vectors whose mimic offsets produce a nonzero pose are rejected
when the initialization hook resolves source mimic metadata, before writing that pose.

Newton's scene-reset backend hook uses one public `Scene.reset_arenas()` call for all physical assets,
targets, loads and supported controls in selected environments. The manager then
resets selected visual objects, lights and sensors once, honoring their exclusions. Resolve Arena
indices by name: the Scene's default Arena means environment IDs are not Arena
indices. If replay excludes the other physical actors, the manager can
reset just the remaining material objects in one SDK call. Other unsupported
physical exclusions fail before mutation. Runtime property edits
are outside this reset contract. Engine preflight rejects unsupported controls,
selected particles and unsupported solver modes. Global time remains monotonic;
contact queries need another update. For seeded initialization, reset the manager
then write caller-owned perturbed default segment states, preserving attachment
anchors. Finalized physical topology and individual removal remain unsupported.
Do not access backend arrays to implement missing engine operations.

Focused coverage: `tests/sim/test_cable_cfg.py`,
`tests/sim/objects/test_cable_object.py`, and
`tests/sim/objects/test_cable_object_cuda.py` (explicit serial CUDA run).
