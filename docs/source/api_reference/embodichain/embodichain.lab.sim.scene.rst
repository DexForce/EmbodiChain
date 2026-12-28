embodichain.lab.sim.scene
=========================

Scene services share composition, geometric layout, physical state operations
and measured validation between GenSim, explicit recipes and execution hosts.
They consume existing entity configurations and UIDs; Spawn and
``SimulationManager`` remain the owners of native resources and topology.

For architecture, runnable workflows, and production callers, start with
:doc:`/overview/sim/scene/index`, :doc:`/overview/sim/scene/workflows`, and
:doc:`/overview/sim/scene/integrations`.

Public poses are arena-local Z-up transforms in metres. Seven-component
physical poses use position followed by ``xyzw`` quaternion. Layout array geometry
already includes asset scale and orientation. Input-mesh snapshots retain scaled
owning-frame vertices until their separately observed poses are projected.
GenSim adapts its Y-up editing
model at its existing boundary; shared services never load prompts or assets
from generation directories.

Observed geometry and collision sources
---------------------------------------

Geometry capture accepts plain logical/native UID maps and explicit link bindings.
Rigid visual envelopes and articulation collision-input components remain distinct,
with ordered topology, neutral role metadata and explicit unavailable results.
The capture reads no live poses. ``NONE`` planner metadata does not remove a
selected collider input. These are materialization/input envelopes, not native
cooked-shape or contact evidence.

``snapshot_collision_sources`` projects explicitly supplied shape/pose values
through one ``world_to_frame`` transform. Its owned providers reuse
``CollisionShapeDesc`` and can be passed to ``CuroboWorldCfg.rigid_objects``.
The link-box reader preserves separate connected components and applies scale once.

.. currentmodule:: embodichain.lab.sim.scene

.. autosummary::

   SceneMeshComponent
   SceneMeshSnapshot
   capture_scene_meshes
   iter_scene_components
   CollisionObjectSnapshot
   read_articulation_link_boxes
   snapshot_collision_sources

.. autoclass:: SceneMeshComponent
   :members:

.. autoclass:: SceneMeshSnapshot
   :members:

.. autoclass:: CollisionObjectSnapshot
   :members:

.. autofunction:: capture_scene_meshes

.. autofunction:: iter_scene_components

.. autofunction:: read_articulation_link_boxes

.. autofunction:: snapshot_collision_sources

Robot-aware workspace proposals
-------------------------------

The reusable workspace adapter combines Robot cache sampling with object-local
grasp geometry. ``sample_object_poses`` returns proposed object poses and joint
seeds; ``check_object_pose`` independently checks actual pose IK, joint limits
and complete FK position/orientation residuals. It returns ``SceneCheckReport``.
These checks do not establish support, collision-free motion or task success.
The legacy Task Program import converts reports to ``ValidationResult``.

.. currentmodule:: embodichain.lab.sim.scene

.. autosummary::

   RobotSceneWorkspace
   SceneWorkspaceCandidate

.. autoclass:: RobotSceneWorkspace
   :members:

.. autoclass:: SceneWorkspaceCandidate
   :members:

Implementation module: ``embodichain.lab.sim.scene.workspace``

.. currentmodule:: embodichain.lab.sim.scene.workspace

.. autosummary::

   RobotSceneWorkspace
   SceneWorkspaceCandidate

The implemented layout is fixed-orientation XY placement using AABB proxies.
It does not establish exact mesh collision freedom, vertical support, robot
reachability or task success. Basic physical state services support explicit,
ordered environment selections with fixed topology. The separate Task Program
scene expansion host remains B=1.

Installation and runnable recipe
--------------------------------

Use the normal EmbodiChain installation, then run the model-free example.
DexSim supplies SciPy and Trimesh; EmbodiChain requires Shapely 2 or newer:

.. code-block:: bash

   pip install -e .
   PYTHONPATH=. python scripts/tutorials/scene/tabletop_recipe.py --seed 7

The example declares a workbench, two containers built from five panels each,
six parts and a keep-out region. It generates a proposal, prepares the existing
manager, settles through the caller-owned physics loop, checks measured layout
and restores a physical snapshot. It requires a working native simulator.
Browser visualization is explicitly disabled with
``VisualizationCfg(backend="none")``, and the renderer is ``"no-render"``.
Use ``--output /path/to/report.json`` to save the measured checks. Successful
execution reports ``layout_status="solved"``, ``stable=true``,
``measured_xy_layout_valid=true`` and ``state_restored=true``. These checks
qualify this tabletop preparation; they do not establish robot reachability
or task success.

GenSim integration and current scope
------------------------------------

GenSim's established entry points adapt the shared services while retaining
their editing conventions and lifecycle. The following capabilities already
use a single shared implementation:

.. list-table::
   :header-rows: 1
   :widths: 28 35 37

   * - Capability
     - GenSim entry point
     - Shared implementation
   * - Main horizontal support detection
     - ``TableSupportSurfaceDetector``
     - Scene CPU support detection, also used by ``detect_support_region``.
   * - Group height alignment and planar placement
     - ``AssetsGroupTableAligner`` and ``AssetsGroupSupportClamp``
     - Scene CPU group-offset and support-containment strategies.
   * - Independent AABB separation
     - ``AssetsSupportLayoutOptimizer``
     - Scene CPU packing strategy, also used by ``separate_aabbs``.
   * - Tabletop and parent-surface constraints
     - ``TableSurfaceLayoutOptimizer`` and ``ParentSurfaceLayoutOptimizer``
     - ``LayoutProblem`` and ``solve_layout`` with the existing GenSim policy.
   * - Physical settling and pose readback
     - ``GravitySettler``
     - ``settle_scene`` and ``SceneView.pose``; convergence is explicit opt-in.

See :doc:`embodichain.gen_sim.scene_adapters` for the adapter APIs.
GenSim owns image/text understanding, model clients, asset preparation, visual
orientation decisions, the editable scene graph, hierarchy traversal, Y-up
conversion, diagnostics and export. Its temporary simulation remains
caller-owned. ``SceneFragment`` and ``SceneRecipe`` provide a separate explicit
construction path; the existing image/edit pipelines do not run through that
recipe interface or use the physical snapshot-restoration workflow.

Physical capture, restoration and rigid pose changes support selected rows with
fixed topology. ``apply_changes`` broadcasts one change set;
``apply_changes_batch`` takes one change set per selected environment ID.
Settling requires the full physical entity set and every environment row because
the host callback advances the whole world. A group subset cannot certify world
stability. Mesh support detection selects a main horizontal contour, optionally
preserving holes, and layout uses fixed-orientation XY AABBs. Changed orientations
require measured footprints for post-settle layout checks. These services do not
provide general room construction, exact mesh collision, or full solver checkpoints.

CPU strategies and tensor kernels
---------------------------------

Scene layout, support selection and placement retain their CPU algorithms and
Shapely/Trimesh/SciPy dependencies. They call reusable Torch geometry kernels;
this does not move SLSQP, polygon search or physical hosts to GPU.

Kernel batching distinguishes independent leading layouts ``B`` from the
objects ``N`` within each layout. For example, ``(B, N, 2, 3)`` contains B sets
of N 3D boxes. Object masks belong to that object axis; masking padding does not
select simulation environments. Physical row selection and host execution have
separate contracts; see :doc:`/overview/sim/scene/index`.

See :doc:`embodichain.compute.scene_geometry` for tensor shape, mask, dtype and
device contracts. The :download:`geometry kernel benchmark
<../../../../scripts/benchmark/scene/geometry_kernels.py>` measures kernels
separately from CPU strategy solving and simulator execution. Its results must
be reported with the actual device, shapes and synchronization policy.

Public facade
-------------

The facade resolves implemented services lazily. Expansion contracts have a
separate ``scene.expansion`` namespace. Importing through ``lab.sim`` retains
that package's normal simulation dependency requirements.

.. currentmodule:: embodichain.lab.sim.scene

.. autosummary::
   :nosignatures:

   SceneFragment
   compose
   declare_fragment
   SceneRecipe
   GeneratedScene
   generate
   check_layout
   SupportSurfaceConfig
   SupportRegion
   detect_support_region
   AABBLayoutConfig
   GroupSupportClampConfig
   clamp_group
   separate_aabbs
   align_group_height
   LayoutCfg
   PlanarRelation
   LayoutProblem
   LayoutSolution
   solve_layout
   SceneView
   EntityState
   SceneState
   capture_state
   restore_state
   restore_render_state
   SceneChangeSet
   SceneChangeResult
   apply_changes
   apply_changes_batch
   apply_group_transform
   SceneCheck
   SceneCheckReport
   SettlingCfg
   validate_scene
   compare_states
   settle_scene
   SceneArtifactStatus
   PreparedSceneArtifacts
   SceneBuildOptions
   SceneTerrainData
   SceneBuildResult
   SceneProvider
   ProceduralSceneProvider
   ExpandableSceneProvider
   GenSimEditableSceneProvider
   resolve_scene_provider
   clear_scene_provider_cache
   apply_scene_entity_filters
   export_fragment_to_gensim
   UsdSceneProvider
   GenSimSceneProvider
   default_scene_lights
   load_gensim_scene_spec
   ResolvedGymScene
   resolve_scene_for_gym
   SceneExpansionBundle
   SceneExpansionCandidateSource
   prepare_scene_expansion

embodichain.lab.sim.scene.composition
-------------------------------------

Fragments copy rigid, visual and articulation configurations and optional anchor transforms. Composition transforms poses and namespaces UIDs without changing body scales, entity types or physics ownership. ``declare_fragment`` preflights UIDs and required add methods before declaring through the existing manager; the caller still invokes ``prepare()``. Robots remain embodiment-owned. Native declaration failures do not promise rollback.

.. currentmodule:: embodichain.lab.sim.scene.composition

.. autosummary::
   :nosignatures:

   SceneFragment
   compose
   declare_fragment

.. automodule:: embodichain.lab.sim.scene.composition
   :members:
   :imported-members:

embodichain.lab.sim.scene.procedural
------------------------------------

Recipes consume resolved assets, a versioned recipe identity and explicit geometry. ``generate`` derives candidates from seed and logical ordinal, independently of physical slots. Failed attempts return no fragment or variant. ``check_layout`` remeasures XY constraints from actual poses. Callers may supply ``actual_aabbs_xy_by_uid`` measured in arena coordinates to update proxies after rotation. Without updated geometry, changed orientation is unverified; changed support remains unverified. Moving a fixed entity fails validation.

.. currentmodule:: embodichain.lab.sim.scene.procedural

.. autosummary::
   :nosignatures:

   SceneRecipe
   GeneratedScene
   generate
   check_layout

.. automodule:: embodichain.lab.sim.scene.procedural
   :members:
   :imported-members:

embodichain.lab.sim.scene.geometry
----------------------------------

Support regions identify a supporting entity and its arena-local polygon. Direct polygon inputs may include holes and disconnected components. Mesh detection selects one main horizontal contour and its inscribed optimization rectangle. The default retains the legacy outer-contour policy; ``SupportSurfaceConfig.preserve_holes`` retains openings, and shared scene expansion enables it during preparation.

.. currentmodule:: embodichain.lab.sim.scene.geometry

.. autosummary::
   :nosignatures:

   SupportSurfaceConfig
   SupportRegion
   detect_support_region

.. automodule:: embodichain.lab.sim.scene.geometry
   :members:
   :imported-members:

embodichain.lab.sim.scene.placement
-----------------------------------

Group clamping preserves relative positions; AABB separation moves entities independently; height alignment returns one shared Z offset. These operations only propose numeric changes. A failed bounded search is not a proof of infeasibility.

.. currentmodule:: embodichain.lab.sim.scene.placement

.. autosummary::
   :nosignatures:

   AABBLayoutConfig
   GroupSupportClampConfig
   clamp_group
   separate_aabbs
   align_group_height

.. automodule:: embodichain.lab.sim.scene.placement
   :members:
   :imported-members:

embodichain.lab.sim.scene.layout
--------------------------------

Layout problems name fixed and movable entities, full-box bounds, displacement preferences and arena-frame planar relations. Solutions distinguish solved, no_solution, budget_exhausted and unsupported. Residuals describe the checked linear, fixed-position and AABB constraints; failed proposals must not be applied.

.. currentmodule:: embodichain.lab.sim.scene.layout

.. autosummary::
   :nosignatures:

   LayoutCfg
   PlanarRelation
   LayoutProblem
   LayoutSolution
   solve_layout

.. automodule:: embodichain.lab.sim.scene.layout
   :members:
   :imported-members:

embodichain.lab.sim.scene.query
-------------------------------

A view reads existing bindings and cloned poses while retaining the environment dimension. The default selects the whole supported physical scene. ``entity_uids`` selects an explicit ordered group and may include pure visual objects. ``members()`` exposes the complete group; ``entities()`` retains only physical members for existing state services. Selected bindings and environment capacity are checked before reads or writes. Unselected entities do not become group members. The view owns no simulator resources or additional registry.

.. currentmodule:: embodichain.lab.sim.scene.query

.. autosummary::
   :nosignatures:

   SceneView

.. automodule:: embodichain.lab.sim.scene.query
   :members:
   :imported-members:

embodichain.lab.sim.scene.state
-------------------------------

Snapshots own immutable arena-local physical state, including velocities, joints, controller targets and efforts. Pure visual group members are excluded from the snapshot and remain unchanged by physical restoration. Restore preflights ownership, backend, binding, topology and current joint limits before writes. By default saved joint positions or targets outside those limits are rejected. Callers may explicitly pass ``qpos_tolerance`` to allow small measured-position excursions to be clipped and then verify the actual round trip; controller targets remain strict. Restore does not step and cannot be used as a full backend checkpoint. Native failures may leave partial writes.

.. currentmodule:: embodichain.lab.sim.scene.state

.. autosummary::
   :nosignatures:

   EntityState
   SceneState
   capture_state
   restore_state
   restore_render_state

.. automodule:: embodichain.lab.sim.scene.state
   :members:
   :imported-members:

embodichain.lab.sim.scene.operations
------------------------------------

Change sets require an explicit movable-entity allowlist. Application preflights all rigid/visual changes, clears dynamics only for rigid bodies and publishes render state. ``apply_changes`` applies the same poses to every selected row; ``apply_changes_batch`` takes distinct change sets keyed by exactly the selected environment IDs and preserves the view's entity selection while preflighting every row before writes. Returned invalidations must be handled by the host; observations and planner bindings cannot be reused solely because simulation time is unchanged.

``apply_group_transform`` applies one proper arena-local delta to every member of an explicit visual/static-rigid group. Targets are ``delta @ current_pose``, preserving relative transforms and entity types in all selected rows. To relocate a known root from A to B, use ``B @ inverse(A)``. Dynamic, kinematic and articulated members are rejected; no automatic attachment or physical merging is inferred. Native failures may leave partial writes, matching the existing scene-operation contract.

For a USD scene whose visual and collision prims are separate entities::

   assets = sim.add_usd("library", usd_path)
   sim.prepare()
   library = SceneView(sim, entity_uids=tuple(obj.uid for obj in assets.values()))
   apply_group_transform(library, delta, movable_uids=library.entity_uids)

.. currentmodule:: embodichain.lab.sim.scene.operations

.. autosummary::
   :nosignatures:

   SceneChangeSet
   SceneChangeResult
   apply_changes
   apply_changes_batch
   apply_group_transform

.. automodule:: embodichain.lab.sim.scene.operations
   :members:
   :imported-members:

embodichain.lab.sim.scene.validation
------------------------------------

A report passes only when its nonempty required checks all pass. Fixed-step settling returns unverified stability; optional convergence mode measures velocity thresholds over consecutive samples. The caller owns stepping and advances the entire world, so settling requires a full-world view and measures every row. State comparison treats quaternion signs equivalently and retains the existing restore tolerances.

.. currentmodule:: embodichain.lab.sim.scene.validation

.. autosummary::
   :nosignatures:

   SceneCheck
   SceneCheckReport
   SettlingCfg
   validate_scene
   compare_states
   settle_scene

.. automodule:: embodichain.lab.sim.scene.validation
   :members:
   :imported-members:

embodichain.lab.sim.scene.provider
----------------------------------

Policy-free scene provider protocols, build contracts, entity filter helpers,
and portable GenSim fragment export utilities shared by Playground, Gym,
Expansion Engine, and GenSim hosts.

.. currentmodule:: embodichain.lab.sim.scene.provider

.. autosummary::
   :nosignatures:

   SceneArtifactStatus
   PreparedSceneArtifacts
   SceneBuildOptions
   SceneTerrainData
   SceneBuildResult
   SceneProvider
   ProceduralSceneProvider
   ExpandableSceneProvider
   GenSimEditableSceneProvider
   resolve_scene_provider
   clear_scene_provider_cache
   apply_scene_entity_filters
   export_fragment_to_gensim

.. automodule:: embodichain.lab.sim.scene.provider
   :members:
   :imported-members:

embodichain.lab.sim.scene.providers
-----------------------------------

Generic core providers for USD scenes and bidirectional GenSim exports.

.. currentmodule:: embodichain.lab.sim.scene.providers

.. autosummary::
   :nosignatures:

   UsdSceneProvider
   GenSimSceneProvider
   default_scene_lights
   load_gensim_scene_spec

.. automodule:: embodichain.lab.sim.scene.providers
   :members:
   :imported-members:

embodichain.lab.sim.scene.gym_adapter
-------------------------------------

Direct adapter bridging registered scenes from ``embodichain.scene_registry``
into Gym ``EnvCfg`` scene dictionaries and named anchor bindings.

.. currentmodule:: embodichain.lab.sim.scene.gym_adapter

.. autosummary::
   :nosignatures:

   ResolvedGymScene
   resolve_scene_for_gym

.. automodule:: embodichain.lab.sim.scene.gym_adapter
   :members:
   :imported-members:

embodichain.lab.sim.scene.expansion_bridge
------------------------------------------

Bridge converting registered scene expansion presets and recipes into bounded
candidate sources for ``SimulationSceneExpansionHost`` and ``ExpansionEngine``.

.. currentmodule:: embodichain.lab.sim.scene.expansion_bridge

.. autosummary::
   :nosignatures:

   SceneExpansionBundle
   SceneExpansionCandidateSource
   prepare_scene_expansion

.. automodule:: embodichain.lab.sim.scene.expansion_bridge
   :members:
   :imported-members:

embodichain.lab.sim.scene.physics
---------------------------------

Capture and restore measured mass, principal inertia and friction baselines for
selected dynamic rigid bodies on Default or Newton. Mass scaling also scales
inertia from the original baseline, so repeated application does not accumulate.
All values are preflighted before writes and checked against backend readback.
These operations do not step physics; native or readback failures require the
host to stop the batch. ``capture_physics_properties`` separately measures
broader material, mass and joint-drive properties for host invariant checks.

.. currentmodule:: embodichain.lab.sim.scene.physics

.. autosummary::
   :nosignatures:

   RigidPhysicsState
   capture_rigid_physics
   apply_rigid_physics
   restore_rigid_physics
   capture_physics_properties

.. automodule:: embodichain.lab.sim.scene.physics
   :members:

embodichain.lab.sim.scene.native_hand
--------------------------------------

These read-only services capture Default cooked convex/box shapes, native
rest/contact offsets and the configured hand stroke through named FK. They reuse
object-backend physical geometry/offset capture and the existing hand-stroke sampler. Capture
requires the exact simulation-owned Robot, registered native UIDs and B1/env0;
subsequent rigid reads reject replaced owners. No query, grasp policy or
experiment revision is selected here.

GraspKit owns discrete geometric qualification through an injected collision
backend. ``SkillPlanningServices`` binds an explicitly supplied geometric policy
and owns query lifetimes. Captured geometry does not establish physical acquisition or release.

.. currentmodule:: embodichain.lab.sim.scene.native_hand

.. autosummary::
   :nosignatures:

   NativeHandGeometry
   capture_native_hand_geometry
   capture_native_rigid_geometry
   capture_native_rigid_obstacles

.. automodule:: embodichain.lab.sim.scene.native_hand
   :members:


Related integrations
--------------------

The Task Program host keeps Gym reset ordering, sensor/observation refresh,
semantic binding recreation, measured task acceptance and persistence gating.
The generic scene services own no task lifecycle or dataset writer.

.. toctree::
   :maxdepth: 1

   embodichain.lab.sim.scene.expansion

See :mod:`embodichain.lab.task_program.integrations.scene_expansion` for task
execution and :mod:`embodichain.compute.geometry` for reusable tensor kernels.
The support, polygon-placement, greedy-packing and SLSQP policies remain private
CPU implementations in ``sim.scene``.

Joint task feasibility
----------------------

See :doc:`embodichain.lab.sim.scene.feasibility` for task-conditioned scene and
robot installation search, independent validation and the configured entry point.

.. toctree::
   :maxdepth: 1

   embodichain.lab.sim.scene.feasibility

Authored collider inputs
------------------------

``LinkMesh`` carries owned link-local source vertices and triangle indices.
Its implementation belongs to ``spawn.source_geometry``; the Scene import
remains available as the same class.
It preserves authored order and dtype, and explicitly permits vertex-only
inputs with an empty triangle array. Native cooked collision geometry and
runtime poses remain separate observations; this value proves neither contact
nor collision freedom.

.. currentmodule:: embodichain.lab.sim.scene.source_geometry

.. autoclass:: LinkMesh
   :members:

Static articulation and control inputs
--------------------------------------

These readers inspect self-contained USD sources without creating a simulator.
``ArticulationGeometry`` measures collider vertices relative to the imported
root body; ``fit_articulation_to_proxy`` explicitly returns a revised physical
declaration. Prismatic discovery preserves stable part-identity order and
requires explicit part selection when several mechanisms exist. Press inspection measures a
selected joint, endpoint and collider; it does not evaluate a press event.

Static readers share the Object/Spawn source reader. Config-based inspections
accept an optional ``source=UsdSourceSnapshot``; path-based inspections also
accept that snapshot directly. This reuses the selected source parse within an assembly while retaining
source-byte and annotation checks at the reader boundaries. Mass lineage
qualification keeps its own original/derived source checks::

    from embodichain.lab.sim.spawn.source_geometry import read_usd_source
    from embodichain.lab.sim.scene.revolute_inputs import inspect_revolute_control
    from embodichain.lab.sim.scene.revolute_geometry import load_twist_geometry
    from embodichain.lab.sim.scene.control_source import capture_revolute_source_seal

    source = read_usd_source(config["fpath"])
    binding = inspect_revolute_control(config, 90, source=source)
    geometry = load_twist_geometry(source, binding)
    seal = capture_revolute_source_seal(source, binding)

Revolute inspection consumes authored joint, grip, pointer and printed-setting
roles. The existing ``gen_sim.twist-control/v1`` annotation format is retained
for frozen assets; no roles are inferred from names. The physical binding does
not select execution chunk counts, recovery rules or acceptance tolerances.
``TwistGeometry`` keeps each body's input mesh and cooking approximation separate,
with scale applied once. Native cooked shapes require their own observation.

``create_mass_source_copy`` performs the existing Default-only compensation:
center of mass scales by the uniform body scale and diagonal inertia by its
square, while mass and all other authored fields remain unchanged. It writes a
content-addressed copy and lineage manifest, leaving the original read-only.
Qualification reconstructs that exact operation and rejects altered artifacts.
``RevoluteSourceSeal`` pins asset, calibration and optional mass-source bytes,
including required sidecar absence. Freshness checks reject drift rather than
re-signing it. The circular-prism proof requires two complete uniform rings and
closed convex topology; it does not establish dynamic path clearance.

.. currentmodule:: embodichain.lab.sim.scene.articulation_geometry

.. autoclass:: ArticulationGeometry
   :members:

.. autofunction:: read_articulation_geometry

.. autofunction:: fit_articulation_to_proxy

.. currentmodule:: embodichain.lab.sim.scene.articulation_inputs

.. autoclass:: PrismaticBinding
   :members:

.. autoclass:: ArticulationPartCandidate
   :members:

.. autofunction:: discover_prismatic_parts

.. autofunction:: inspect_prismatic

.. autofunction:: inspect_prismatic_part

.. autofunction:: handle_mesh

.. currentmodule:: embodichain.lab.sim.scene.control_semantics

.. autoclass:: TwistSemantics
   :members:

.. autoexception:: MissingTwistSemanticsError

.. autoexception:: InvalidTwistSemanticsError

.. autofunction:: resolve_twist_semantics

.. currentmodule:: embodichain.lab.sim.scene.revolute_inputs

.. autoclass:: RevoluteControlBinding
   :members:

.. autofunction:: inspect_revolute_control

.. currentmodule:: embodichain.lab.sim.scene.revolute_geometry

.. autoclass:: TwistGeometry
   :members:

.. autofunction:: load_twist_geometry

.. currentmodule:: embodichain.lab.sim.scene.press_inputs

.. autoclass:: PressBinding
   :members:

.. autofunction:: inspect_press

.. currentmodule:: embodichain.lab.sim.scene.control_mass_source

.. autoclass:: MassSourceCopy
   :members:

.. autofunction:: adjacent_manifest_path

.. autofunction:: qualify_mass_source_copy

.. autofunction:: create_mass_source_copy

.. currentmodule:: embodichain.lab.sim.scene.control_source

.. autoclass:: RevoluteSourceSeal
   :members:

.. autofunction:: capture_revolute_source_seal

.. autofunction:: qualify_revolute_grip_shell

Native planar observations
--------------------------

.. currentmodule:: embodichain.lab.sim.scene.planar_observation

Capture scaled native geometry using exact object UIDs and measure supplied
observation poses. Object replacement invalidates the observer. Unsupported or
missing geometry raises an acquisition error; measured footprint containment
is not evidence of contact support, release, stability or task completion.

.. autosummary::

   NativePlanarPlacement

.. autoclass:: NativePlanarPlacement
   :members:

Exact batched rigid mesh inputs
-------------------------------

.. currentmodule:: embodichain.lab.sim.scene.rigid_mesh

Capture scaled vertices and their original triangle indices without reading a
pose, changing winding, processing a mesh or merging environment rows. The owned
CPU data supports exact silhouette and staged Pour geometry. Input meshes are
not cooked collision shapes or physical contact evidence; consumers retain the
observation pose and native-object lifetime separately. The lightweight scene
mesh-envelope path does not acquire triangles unless explicitly requested by
this separate API.

.. autosummary::

   RigidMeshSnapshot
   capture_rigid_mesh

.. autoclass:: RigidMeshSnapshot
   :members:

.. autofunction:: capture_rigid_mesh

Policy-free scene providers, Gym adapter, Expansion bridge, and GenSim I/O
--------------------------------------------------------------------------

Registered reusable scenes in ``embodichain.scene_registry`` resolve lazily to
policy-free providers under :mod:`embodichain.lab.sim.scene.provider` so Gym
deployments, Expansion Engine hosts, GenSim import/export, and Playground
sessions consume the same physical scene definitions without depending on
``embodichain.lab.policy`` or ``embodichain.extensions.playground``.

embodichain.lab.sim.scene.provider
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: embodichain.lab.sim.scene.provider

.. autosummary::
   :nosignatures:

   SceneArtifactStatus
   PreparedSceneArtifacts
   SceneBuildOptions
   SceneTerrainData
   SceneBuildResult
   SceneProvider
   ProceduralSceneProvider
   ExpandableSceneProvider
   GenSimEditableSceneProvider
   resolve_scene_provider
   clear_scene_provider_cache
   apply_scene_entity_filters
   export_fragment_to_gensim

.. automodule:: embodichain.lab.sim.scene.provider
   :members:

embodichain.lab.sim.scene.providers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: embodichain.lab.sim.scene.providers

.. autosummary::
   :nosignatures:

   UsdSceneProvider
   GenSimSceneProvider
   default_scene_lights
   load_gensim_scene_spec

.. automodule:: embodichain.lab.sim.scene.providers
   :members:

embodichain.lab.sim.scene.gym_adapter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: embodichain.lab.sim.scene.gym_adapter

.. autosummary::
   :nosignatures:

   ResolvedGymScene
   resolve_scene_for_gym

.. automodule:: embodichain.lab.sim.scene.gym_adapter
   :members:

embodichain.lab.sim.scene.expansion_bridge
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: embodichain.lab.sim.scene.expansion_bridge

.. autosummary::
   :nosignatures:

   SceneExpansionBundle
   SceneExpansionCandidateSource
   prepare_scene_expansion

.. automodule:: embodichain.lab.sim.scene.expansion_bridge
   :members:
