Public API Supplement
=====================


.. This page is maintained by the update-api-docs agent skill.
   docs/scripts/check_api_docs.py reads it but never writes it.

This page lists module exports declared through ``__all__`` that are not
covered by a more focused API-reference page. Prefer curated pages for APIs
that need deeper explanations or examples. Sphinx obtains signatures and
summaries here from the canonical Python docstrings.

embodichain.agents.mllm.task_program
--------------------------------------

Strict MLLM entry points that inject host-owned integration settings before
decoding and compiling the constrained Task Program schema surface.

.. currentmodule:: embodichain.agents.mllm.task_program

.. autosummary::

   compile_mllm_task_program
   decode_mllm_task_program

embodichain.cli.affordance
--------------------------

Discover standalone labeling and deployment cache preparation from the command line.

.. currentmodule:: embodichain.cli.affordance

.. autosummary::

   main

embodichain.cli.expansion
-------------------------

Offline job preflight, run, resume and verified inspection commands.

.. currentmodule:: embodichain.cli.expansion

.. autosummary::

   main

embodichain.compute.geometry
----------------------------

Chunked planar distances preserve tensor batch axes, dtype and device.

.. currentmodule:: embodichain.compute.geometry

.. autofunction:: signed_distance_to_polygon

embodichain.compute.geometry.cable
----------------------------------

Pure tensor geometry for ordered cable endpoints, material-coordinate sampling
and slip of the same material point in a moving tool frame.

.. currentmodule:: embodichain.compute.geometry.cable

.. autosummary::

   sample_cable_material
   cable_endpoints
   cable_grasp_slip

embodichain.compute.geometry.particles
--------------------------------------

Deterministic lattice sampling for primitive, revolved and closed mesh fill volumes.

.. autosummary::

   embodichain.compute.geometry.particles.sample_volume_particles

.. autofunction:: embodichain.compute.geometry.particles.sample_volume_particles

embodichain.compute.geometry.polygon
------------------------------------

Signed distances support concave planar outlines and bounded point-edge intermediates.

.. currentmodule:: embodichain.compute.geometry.polygon

.. autofunction:: signed_distance_to_polygon


embodichain.compute.geometry.shading
------------------------------------

Pure float64 triangle/corner-normal consistency for source mesh preparation.
The check uses equally weighted unit-face accumulation and the source strict
negative-dot decision. It does not require a mesh library, runtime object or
simulator, and does not establish collision or manifold validity.

.. currentmodule:: embodichain.compute.geometry.shading

.. autosummary::

   has_inconsistent_shading_normals

.. autofunction:: has_inconsistent_shading_normals


embodichain.compute.geometry.skill_measurements
-----------------------------------------------

Batched, backend-independent reductions of explicit contact actors into opposing-pad and upward-support facts.

.. currentmodule:: embodichain.compute.geometry.skill_measurements

.. autosummary::

   manipulation_contacts

.. autofunction:: embodichain.compute.geometry.skill_measurements.manipulation_contacts


embodichain.compute.kinematics
------------------------------

Fixed-root pose FK consumes the full independent movable-joint order and returns
selected root-relative frames as ``(..., F, 7)`` xyz/xyzw tensors. Construction
reads URDF geometry without loading mesh files, dynamics or a simulation scene.
``BatchedPoseFK`` supports first-order joint-coordinate gradients; its Warp
implementation propagates poses only. ``auto`` selects Torch on CPU and Warp on
CUDA; Warp accepts float32, while Torch also accepts float64.

Ordinary calls return owned results that remain stable across later calls.
``FKWorkspace`` reserves rollout capacity: differentiable calls occupy distinct
slots until backward and context exit. Complete backward inside the context;
an exception abandons its graph. A no-grad workspace cycles through two slots,
so copy borrowed outputs before reuse or persistence. CUDA forward, backward
and consumers use one stream per context; reuse in a later context waits for
the previous stream. Concurrent rollouts require separate workspaces.

URDF gravity feedforward evaluates encoder coordinates in an explicit root frame.

.. currentmodule:: embodichain.compute.kinematics

.. autosummary::

   KinematicModel
   FrameSelection
   BatchedPoseFK
   FKWorkspace

.. autoclass:: KinematicModel
   :members: from_urdf, from_urdf_file

.. autoclass:: FrameSelection

.. autoclass:: BatchedPoseFK
   :members: __call__

.. autoclass:: FKWorkspace
   :members: rollout

.. autoclass:: URDFGravityCompensation
   :members: torques


embodichain.compute.kinematics.gravity
--------------------------------------

Cached URDF kinematics and mass/COM data provide simulator-independent holding torques.

.. currentmodule:: embodichain.compute.kinematics.gravity

.. autoclass:: URDFGravityCompensation
   :members: torques


embodichain.compute.kinematics.ik_path
--------------------------------------

Bounded fixed-time branch search for one Cartesian path. Solver callbacks own
kinematics; this numeric routine preserves serial/batched seed order and accepts
no simulation objects. Failure means the bounded search did not produce a path.

.. currentmodule:: embodichain.compute.kinematics.ik_path

.. autosummary::

   resolve_seeded_ik_path


embodichain.compute.kinematics.pose_fk
--------------------------------------

The implementation module exposes the same scene-independent FK contracts as
``embodichain.compute.kinematics``. Mimic, floating-root and multi-coordinate
joints are rejected; fixed, revolute, continuous and prismatic joints are
supported. Fixed frame attachments and explicit full joint order remain
independent of an application's controlled-joint selection.

.. currentmodule:: embodichain.compute.kinematics.pose_fk

.. autosummary::

   KinematicModel
   FrameSelection
   BatchedPoseFK
   FKWorkspace


embodichain.compute.rewards
---------------------------

Discount-consistent potential differences and executed-prefix aggregation for control-step and action-chunk learners.

.. currentmodule:: embodichain.compute.rewards

.. autosummary::

   potential_shaping
   aggregate_reward_sequence

.. autofunction:: embodichain.compute.rewards.potential_shaping

.. autofunction:: embodichain.compute.rewards.aggregate_reward_sequence


embodichain.compute.trajectory.limits
-------------------------------------

Per-environment sampled joint-speed checks with explicit arrival intervals.
The result checks finite positions and declared speeds; it does not establish
continuous collision freedom or acceleration compliance.
``joint_velocity_diagnostics`` retains the worst row, interval, joint and
original operands, representing nonfinite ratios as None. These diagnostics
do not make an invalid trajectory valid.

.. currentmodule:: embodichain.compute.trajectory.limits

.. autosummary::

   joint_velocity_validity
   joint_velocity_diagnostics
   limit_joint_increments

embodichain.data
----------------

The public data namespace exposes dataset resolution, legacy database locations,
and resource metadata. Its asset namespace loads on first access so extension
asset definitions can import the dataset base without circular initialization.

.. currentmodule:: embodichain.data

.. autosummary::

   assets
   EMBODICHAIN_DEFAULT_DATABASE_ROOT
   database_dir
   database_2d_dir
   database_agent_prompt_dir
   database_demo_dir
   EmbodiChainDataset
   DEFAULT_DATA_MODULES
   get_data_class
   get_data_path
   list_default_materials
   get_default_material_info

Prepared robot snapshots preserve resource trees and source notices for relocatable runs.

.. currentmodule:: embodichain.data

.. autofunction:: snapshot_urdf_resources


embodichain.data.assets.demo_assets
-----------------------------------

Downloadable bundles used by standalone manipulation and deformable-body
demos. Each class resolves one versioned archive into the configured
EmbodiChain data cache.

.. currentmodule:: embodichain.data.assets.demo_assets

.. autosummary::

   CoordinatedPlacementAndPickment
   DeformableDemoData
   DexUniMpmDemoAssets
   DexUniAttachmentFixtures
   DexUniMpmTaskTools
   MultiW1Data
   RubiksCube
   ScoopIceNewEnv
   TabletopFourBases
   Real2SimCarton

``DexUniMpmDemoAssets`` downloads OpenUSD scenes and material points for the
bread-cutting, sand-collapse and chute-fill demos. Resolve
``DexUniMpmDemoAssets/manifest.json`` with
:func:`embodichain.data.get_data_path` to locate each scene and its runtime inputs
in the standard asset cache.

.. autoclass:: DexUniMpmTaskTools

.. autoclass:: DexUniAttachmentFixtures

.. autoclass:: DexUniMpmDemoAssets

``Real2SimCarton`` downloads a checksum-pinned original DROID episode, manual
annotations, two motion-prototype sources and estimated physical proxies. Its
revision-specific cache verifies extracted files. Measured DROID derivatives
retain CC BY 4.0; the bundle is not a generated training dataset or hardware
qualification.

.. autoclass:: Real2SimCarton

embodichain.data.assets.materials
------------------------------------

Material, environment-map and background bundles use the shared asset cache.
``DefaultMaterials`` downloads the pinned 18-preset collection and its auxiliary
soap-film layer; it does not create a simulator World.

.. currentmodule:: embodichain.data.assets.materials

.. autosummary::

   SimResources
   EnvMapHDR
   CocoBackground
   BackgroundTexture
   DefaultMaterials

.. autoclass:: DefaultMaterials
   :members: get_material_path

embodichain.data.assets.policy_assets
-------------------------------------

Resolve one official model ID to a pinned repository snapshot and materialize
its native RUN files inside the model cache. The returned provenance records
the exact repository and revision used for evaluation.

.. currentmodule:: embodichain.data.assets.policy_assets

.. autosummary::

   download_pretrained_policy
   get_pretrained_policy_cache_path

.. autofunction:: download_pretrained_policy

.. autofunction:: get_pretrained_policy_cache_path

embodichain.data.assets.scene_assets
------------------------------------

Download scene bundles through the shared asset registry. The four SimReady
rooms retain their original GLB visuals and separate static USD floor collision.
For example, ``get_data_path("WoodLab/wood_lab/wood_lab.usda")`` resolves the
portable USD entry; keep its sibling ``visual`` and ``collision`` directories.
The new bundles use the shared download lock, verify the archive MD5 and
respect the configured download host, with the official Hub as fallback.

.. currentmodule:: embodichain.data.assets.scene_assets

.. autosummary::

   SceneData
   EmptyRoom
   WoodLab
   IndustrialWorkshop
   DemoStudio
   CleanLab

.. autoclass:: SceneData
.. autoclass:: EmptyRoom
.. autoclass:: WoodLab
.. autoclass:: IndustrialWorkshop
.. autoclass:: DemoStudio
.. autoclass:: CleanLab

Captured Gaussian backgrounds
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These versioned, visual-only packages provide a metre/Z-up USD entry and an
AssetRevision inventory. They preserve upstream point data and licensing
evidence; collision reconstruction and metric-depth certification are separate.

.. autosummary::
   :nosignatures:

   RoboSplatterOfficeGS
   DiscoverseLab3GS
   RoboSimGSTabletopGS

.. autoclass:: RoboSplatterOfficeGS
   :members:

.. autoclass:: DiscoverseLab3GS
   :members:

.. autoclass:: RoboSimGSTabletopGS
   :members:


embodichain.data.assets.solver_assets
-------------------------------------

.. currentmodule:: embodichain.data.assets.solver_assets

.. autosummary::

   download_neural_ik_checkpoint

embodichain.data.assets.task_assets
-----------------------------------

.. currentmodule:: embodichain.data.assets.task_assets

.. autosummary::

   Rj45Fixture

.. autoclass:: Rj45Fixture

embodichain.data.assets.w1_assets
---------------------------------

Versioned W1 URDF archives use the shared data-root and download cache. V021
provides separate body components; V022 and V025 bundle the full robot and
components. V030 packages the standard 20-DOF body without detachable grippers
or wrist-camera attachments. Its component visuals and inertials match the
corrected full-body definition.

.. currentmodule:: embodichain.data.assets.w1_assets

.. autosummary::
   :nosignatures:

   DexforceW1V021
   DexforceW1V022
   DexforceW1V025
   DexforceW1V030
   DexforceW1ChassisV021
   DexforceW1TorsoV021
   DexforceW1EyesV021
   DexforceW1HeadV021
   DexforceW1LeftArmV021
   DexforceW1RightArmV021

.. autoclass:: DexforceW1V021

.. autoclass:: DexforceW1V022

.. autoclass:: DexforceW1V025

.. autoclass:: DexforceW1V030

.. autoclass:: DexforceW1ChassisV021

.. autoclass:: DexforceW1TorsoV021

.. autoclass:: DexforceW1EyesV021

.. autoclass:: DexforceW1HeadV021

.. autoclass:: DexforceW1LeftArmV021

.. autoclass:: DexforceW1RightArmV021

embodichain.data.default_materials
------------------------------------

The wheel includes catalog metadata so these functions work offline without
asset downloads. Both functions are also available from ``embodichain.data``. The 24-preset
catalog combines six built-in parameter definitions and 18 downloadable
resources; metadata identifies their source and download requirement.
Metadata includes compatible renderer names, source revision, dependencies,
auxiliary resources and suggested physical texture dimensions. Dimensions do
not change geometry or UVs.

.. currentmodule:: embodichain.data.default_materials

.. autosummary::

   list_default_materials
   get_default_material_info

.. autofunction:: list_default_materials

.. autofunction:: get_default_material_info

.. currentmodule:: embodichain.data

.. autofunction:: list_default_materials
   :no-index:

.. autofunction:: get_default_material_info
   :no-index:

embodichain.data.resources
--------------------------

Filesystem resource snapshots retain relative mesh, material and texture references without simulator imports.

.. currentmodule:: embodichain.data.resources

.. autofunction:: snapshot_urdf_resources


embodichain.data.robot_asset
----------------------------

Assemble complete URDF trees and explicitly fixed attachments using XML only.
Resources retain their references without loading meshes; source files are
unchanged. ``RobotAssetSpec`` records source hashes, joint identities, resource
references, baked coordinates and the resulting XML hash. Native link/joint
names are preserved and attachment collisions fail explicitly.

``load_robot_asset`` retains original mimic relations unless fixed coordinates
are supplied. ``freeze_robot_asset`` derives fixed mimic followers from their
fixed leaders, validates limits and rejects any remaining dynamic or cyclic
mimic dependency. It preserves the full geometry tree when baking coordinates;
application control order, TCP selection and scene placement remain separate.

.. currentmodule:: embodichain.data.robot_asset

.. autosummary::

   FixedAttachment
   RobotAssetSpec
   load_robot_asset
   freeze_robot_asset

.. autoclass:: FixedAttachment

.. autoclass:: RobotAssetSpec

.. autofunction:: load_robot_asset

.. autofunction:: freeze_robot_asset


embodichain.data_pipeline
-------------------------

The configuration submodule derives bounded pipeline settings without starting
an online worker. Importing the data-pipeline package remains lazy.

.. currentmodule:: embodichain.data_pipeline

.. autosummary::

   configuration

embodichain.data_pipeline.configuration
---------------------------------------

Configure ODS from measured generation and training capacities. A versioned
profile bounds selections per trajectory; the planner never promotes provisional
bounds to qualified ones. Runtime metadata constrains cache storage, refill
latency and short-window consumption. The online engine and consumer must enforce
the returned quota and pacing targets. Measurement helpers preserve the units,
common monotonic window and difference between active and wall-clock rates.

.. currentmodule:: embodichain.data_pipeline.configuration

.. autosummary::

   ODSReuseProfileCfg
   ODSRuntimeCfg
   ODSConfiguration
   configure_ods
   ODSRateMeasurementCfg
   ODSThroughputMeasurement
   measure_ods_throughput

.. autoclass:: ODSReuseProfileCfg
   :members:

.. autoclass:: ODSRuntimeCfg
   :members:

.. autoclass:: ODSConfiguration
   :members:

.. autofunction:: configure_ods

.. autoclass:: ODSRateMeasurementCfg
   :members:

.. autoclass:: ODSThroughputMeasurement
   :members:

.. autofunction:: measure_ods_throughput

embodichain.data_pipeline.depth_video
-------------------------------------

.. currentmodule:: embodichain.data_pipeline.depth_video

.. autosummary::

   DEFAULT_DEPTH_MIN
   DEFAULT_DEPTH_MAX
   DEFAULT_DEPTH_SHIFT
   DEFAULT_DEPTH_USE_LOG
   DEFAULT_DEPTH_PIX_FMT
   DEPTH_METER_UNIT
   DEPTH_MILLIMETER_UNIT
   DEPTH_QMAX

embodichain.data_pipeline.recording.media
-----------------------------------------

Byte-bounded owned frame chunks with checksums, timestamps and final manifests.

.. currentmodule:: embodichain.data_pipeline.recording.media

.. autosummary::

   MediaSpool
   verify_media_manifest


.. autosummary::

   MediaFrameReader

embodichain.data_pipeline.recording.schema
------------------------------------------

Simulation-independent camera dimensions used to reconstruct recording features from frozen evidence.

.. currentmodule:: embodichain.data_pipeline.recording.schema

.. autosummary::

   RecordedCamera

embodichain.extensions.models.policy.partymimic
-----------------------------------------------

Runtime adapter for the official RP1 PartyMimic sparse5 ONNX export. It
assembles observation histories and maps actor output into joint targets.

.. currentmodule:: embodichain.extensions.models.policy.partymimic

.. autosummary::

   PartyMimicPolicy
   PartyMimicState
   sparse5_window

.. autoclass:: PartyMimicPolicy
   :members: from_onnx, joint_indices, reset, step, close

embodichain.extensions.models.policy.anymal_c
---------------------------------------------

ANYmal-C velocity Policy Adapter for the public TorchScript locomotion policy.
The example Motion Profile in ``examples/learning/policy_evaluation/anymal_c``
builds its Policy Spec and names this adapter.

.. currentmodule:: embodichain.extensions.models.policy.anymal_c

.. autosummary::

   AnymalCVelocityAdapter
   DEFAULT_POSITION
   JOINT_NAMES

.. autodata:: DEFAULT_POSITION
.. autodata:: JOINT_NAMES

.. _simready_asset_api:

embodichain.gen_sim.asset_engine.cli.start
-----------------------------------------------

Single-directory entry point for the :doc:`/overview/generative_sim/asset_engine`.
Mesh inputs run normalization and parser
stages; configured direct-copy formats preserve raw files without those stages.

.. currentmodule:: embodichain.gen_sim.asset_engine.cli.start

.. autosummary::

   cli_ingest_single
   main

embodichain.gen_sim.asset_engine.clients
----------------------------------------

Asset-owned service client for generating and downloading articulated USDC assets.
Close the client after use to release its HTTP session.

.. currentmodule:: embodichain.gen_sim.asset_engine.clients

.. autosummary::

   ArticulatedGenerationClient

embodichain.gen_sim.asset_engine.clients.articulated_generation
---------------------------------------------------------------

HTTP generation client with bounded retry attempts, health checks, and validation
of returned articulation artifacts before publication.

.. currentmodule:: embodichain.gen_sim.asset_engine.clients.articulated_generation

.. autosummary::

   ArticulatedGenerationClient

embodichain.gen_sim.asset_engine.configs
----------------------------------------

Read articulated-asset service settings from the shared GenSim dotenv file.
Legacy Scene Engine articulation keys remain accepted as aliases. These service
settings are separate from the general mesh pipeline's ``OPENAI_*`` and JSON
configuration; see :doc:`/overview/generative_sim/asset_engine`.

.. currentmodule:: embodichain.gen_sim.asset_engine.configs

.. autosummary::

   read_asset_engine_env_values

embodichain.gen_sim.asset_engine.configs.environment
----------------------------------------------------

Resolves requested asset-service dotenv keys and reports missing configuration
without mutating process environment variables.

.. currentmodule:: embodichain.gen_sim.asset_engine.configs.environment

.. autosummary::

   read_asset_engine_env_values

embodichain.gen_sim.asset_engine.pipeline
-----------------------------------------

Generate articulated assets from scene-independent asset records. The operation
updates their USDC path and scale metadata after normalization.

.. currentmodule:: embodichain.gen_sim.asset_engine.pipeline

.. autosummary::

   generate_articulated_usdcs

embodichain.gen_sim.asset_engine.pipeline.articulation
------------------------------------------------------

Materializes functional articulated records through the articulated-asset client.
Records provide source observations and coarse scales; the owning scene pipeline
continues to control layout and export.

.. currentmodule:: embodichain.gen_sim.asset_engine.pipeline.articulation

.. autosummary::

   generate_articulated_usdcs

embodichain.gen_sim.asset_engine.utils.geometry_utils
----------------------------------------------------------

File-based OBJ cleanup and simplification through the isolated Blender runtime.
The caller retains ownership of its input and destination asset paths.

.. currentmodule:: embodichain.gen_sim.asset_engine.utils.geometry_utils

.. autosummary::

   process_obj

.. autofunction:: process_obj

embodichain.gen_sim.env
-----------------------

.. currentmodule:: embodichain.gen_sim.env

.. autosummary::

   find_gen_sim_env_file
   get_embodichain_root
   load_gen_sim_env

embodichain.gen_sim.gradio_ui.app_articraft
-------------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.app_articraft

.. autosummary::

   build_articraft_panel
   cleanup_articraft_session
   configure_articraft_environment
   generate_articraft_asset
   reset_articraft_asset

embodichain.gen_sim.gradio_ui.app_asset_engine
----------------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.app_asset_engine

.. autosummary::

   build_asset_engine_panel
   cleanup_asset_engine_session
   prepare_asset_input_preview
   reset_simready_asset
   run_simready_asset

embodichain.gen_sim.gradio_ui.app_commands
------------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.app_commands

.. autosummary::

   build_run_agent_command

embodichain.gen_sim.gradio_ui.app_env
-------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.app_env

.. autosummary::

   ACTION_ENGINE_VISER_PORT
   ARTICULATION_SERVER_BASE_URL
   ARTICULATION_SERVER_POLL_INTERVAL_S
   ARTICULATION_SERVER_TASK_TIMEOUT_S
   ARTICULATION_SERVER_TIMEOUT_S
   ARTICRAFT_CONDA_ENV
   ARTICRAFT_OUTPUT_ROOT
   ARTICRAFT_REPOSITORY_URL
   ARTICRAFT_ROOT
   DIRECT_NO_PROXY_VALUE
   EMBODICHAIN_ROOT
   GRADIO_AUTH_PASSWORD
   GRADIO_AUTH_USERNAME
   PROXY_ENV_KEYS
   SCENE_ENGINE_VISER_PORT
   SERVER_NAME
   SERVER_PORT
   SIMREADY_OPENAI_API_KEY
   SIMREADY_OPENAI_BASE_URL
   SIMREADY_OPENAI_MODEL
   build_gradio_allowed_paths
   build_gradio_blocked_paths
   configure_direct_network_env
   configure_simready_llm_env
   get_inherited_network_env
   get_gradio_auth
   validate_gradio_artifact_root

embodichain.gen_sim.gradio_ui.app_media
---------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.app_media

.. autosummary::

   latest_audience_output_video

embodichain.gen_sim.gradio_ui.app_processes
-------------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.app_processes

.. autosummary::

   SessionProcessRegistry
   build_codex_env
   build_pipeline_env
   build_run_agent_command
   force_stop_all_child_processes
   get_request_session_id
   kill_process_group
   read_process_output
   register_managed_process
   run_agent_cli_supports_robot_profile
   start_pipeline
   terminate_process_group
   redact_sensitive_text

embodichain.gen_sim.gradio_ui.app_services
------------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.app_services

.. autosummary::

   build_app

embodichain.gen_sim.gradio_ui.app_state
---------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.app_state

.. autosummary::

   PHASES
   Phase
   RuntimeState
   SessionRuntimeRegistry
   runtime_lock
   runtime_registry
   set_runtime_phase_locked

embodichain.gen_sim.gradio_ui.app_ui
------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.app_ui

.. autosummary::

   build_app

embodichain.gen_sim.gradio_ui.app_workflows
-------------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.app_workflows

.. autosummary::

   cleanup_workflow_session
   format_status
   preview_editable_scene
   preview_saved_scene
   refresh_saved_scenes
   reset_scene_engine
   run_action_engine_from_current
   run_scene_edit
   run_scene_engine
   stop_action_engine
   ui_snapshot

embodichain.gen_sim.gradio_ui.gradio_app
----------------------------------------

.. currentmodule:: embodichain.gen_sim.gradio_ui.gradio_app

.. autosummary::

   main

embodichain.gen_sim.asset_engine.parser.base
--------------------------------------------

Parser capability dispatch and optional run-scoped model-service injection.

.. currentmodule:: embodichain.gen_sim.asset_engine.parser.base

.. autosummary::

   AssetParser
   ParserManager

.. autoclass:: AssetParser

.. autoclass:: ParserManager

embodichain.gen_sim.asset_engine.pipeline.ingest
------------------------------------------------

Asset ingestion with optional borrowed model services and unchanged parser ownership.

.. currentmodule:: embodichain.gen_sim.asset_engine.pipeline.ingest

.. autosummary::

   ingest_one_asset

.. autofunction:: ingest_one_asset

embodichain.gen_sim.scene_engine.asset_normalization
-----------------------------------------------------

Prepare independent runtime declarations and content-addressed GLB assets from
explicit source objects. Node transforms and source scale are baked using the
original v3 coordinate policy; safe topology is retained, while inconsistent
corner normals trigger vertex splitting. Authored files and declarations remain
unchanged. Invalid geometry is preserved with its original digest and diagnostic
instead of silently substituting a different asset. This stage creates no task
bundle or simulator and does not certify physical validity.

.. currentmodule:: embodichain.gen_sim.scene_engine.asset_normalization

.. autosummary::

   NormalizedSceneAssets
   normalize_source_scene_assets

.. autoclass:: NormalizedSceneAssets
   :members:

.. autofunction:: normalize_source_scene_assets

embodichain.gen_sim.scene_engine.cli.randomization
--------------------------------------------------

Command-line entry point for grouped layout generation from an existing
Scene Engine workspace. Validates the YAML policy, prepares a reusable
baseline and saves successful candidates with a completion manifest.

.. currentmodule:: embodichain.gen_sim.scene_engine.cli.randomization

.. autosummary::

   main

embodichain.gen_sim.scene_engine.cli.start
------------------------------------------

Scene generation and editing command dispatch sharing one model-service run.

.. currentmodule:: embodichain.gen_sim.scene_engine.cli.start

.. autosummary::

   cli_scene_engine
   main

.. autofunction:: cli_scene_engine

.. autofunction:: main

embodichain.gen_sim.scene_engine.configs.environment
----------------------------------------------------

Read Scene Engine settings from the shared GenSim dotenv file through the common
parser, retaining the existing Scene Engine key names.

.. currentmodule:: embodichain.gen_sim.scene_engine.configs.environment

.. autosummary::

   read_scene_engine_env_values

embodichain.gen_sim.scene_engine.core.scene_edit_plan
-----------------------------------------------------

.. currentmodule:: embodichain.gen_sim.scene_engine.core.scene_edit_plan

.. autosummary::

   SceneEditOperation
   SceneEditPlan

embodichain.gen_sim.scene_engine.errors
---------------------------------------

Identifies Scene Engine service failures separately from input or scene-schema
validation failures.

.. currentmodule:: embodichain.gen_sim.scene_engine.errors

.. autosummary::

   SceneServiceError

embodichain.gen_sim.scene_engine.pipeline
-----------------------------------------

Stage-oriented Scene Engine API. Analyze an image or edit into an in-process
blueprint with a persisted audit document, then materialize its assets and layout.
Materialization copies the supplied scene/graph and closes only clients it owns.

.. currentmodule:: embodichain.gen_sim.scene_engine.pipeline

.. autosummary::

   SCENE_BLUEPRINT_SCHEMA
   SCENE_EDIT_BLUEPRINT_SCHEMA
   SceneBlueprintPackage
   SceneEditBlueprintPackage
   SceneMaterialization
   analyze_edit
   analyze_image
   materialize_blueprint
   materialize_edit

embodichain.gen_sim.scene_engine.pipeline.api
---------------------------------------------

Blueprint value objects and their implementation entry points. Image and edit
blueprints have separate versioned schemas and content identities. Materialization
returns the exported scene configuration; it does not construct a Gym task.

.. currentmodule:: embodichain.gen_sim.scene_engine.pipeline.api

.. autosummary::

   SCENE_BLUEPRINT_SCHEMA
   SCENE_EDIT_BLUEPRINT_SCHEMA
   SceneBlueprintPackage
   SceneEditBlueprintPackage
   SceneMaterialization
   analyze_edit
   analyze_image
   materialize_blueprint
   materialize_edit

embodichain.gen_sim.scene_engine.pipeline.editing.scene_edit_asset_preparation
-------------------------------------------------------------------------------

.. currentmodule:: embodichain.gen_sim.scene_engine.pipeline.editing.scene_edit_asset_preparation

.. autosummary::

   prepare_scene_edit_assets

embodichain.gen_sim.scene_engine.pipeline.utils.usd_scene
---------------------------------------------------------

Entity metadata and deterministic UID indexing for schema-v2 USD scene stages.

.. currentmodule:: embodichain.gen_sim.scene_engine.pipeline.utils.usd_scene

.. autosummary::

   USD_SCENE_SCHEMA
   UsdEntityDesc
   UsdSceneIndex

embodichain.gen_sim.scene_engine.randomization.adapter
------------------------------------------------------

.. currentmodule:: embodichain.gen_sim.scene_engine.randomization.adapter

.. autosummary::

   scene_layout_input_from_export
   randomize_scene_export
   convert_layouts

embodichain.gen_sim.scene_engine.randomization.baseline
-------------------------------------------------------

Extracts one table work area, group AABBs and root-relative member poses from
rigid GLB exports. A group contains a direct table child and all descendants.
The baseline cache is reused only when source identity, extraction version,
structure and checksum match; preparation leaves the source export untouched.

.. currentmodule:: embodichain.gen_sim.scene_engine.randomization.baseline

.. autosummary::

   PreparedSceneBaseline
   prepare_scene_baseline

embodichain.gen_sim.scene_engine.randomization.cfg
--------------------------------------------------

Loads a closed, versioned YAML policy and resolves the workspace's
``scene_export/`` input and ``scene_randomization_base.yaml`` baseline path.
The workspace is supplied separately through ``output_root``. For example:

.. code-block:: yaml

   schema_version: 1
   seed: 42
   candidate_count: 10
   max_attempts: 1000
   collision_margin_m: 0.02

Generate and save layouts, then cycle the original scene and saved candidates:

.. code-block:: bash

   embodichain scene-randomization --output_root ./workspace --config policy.yaml
   python -m embodichain.gen_sim.scene_engine.randomization.loading \
       --layout-dir ./workspace/scene_layouts/run_001/layouts --interval 3

Version 3 adds hierarchical member XY/yaw sampling on CPU or CUDA:

.. code-block:: yaml

   schema_version: 3
   backend: batched
   device: cuda:0
   randomize_groups: true
   intra_group:
     targets:
       mug_001:
         xy_offset_bounds_m: null
         yaw_delta_range_deg: [-180, 180]

``randomize_groups: false`` holds group roots fixed. Unselected members retain
parent-relative poses and follow moved ancestors. XY bounds, when supplied as
``[[min_x, min_y], [max_x, max_y]]``, bound the original entity origin's offset
in its parent support frame. A null bound uses the complete feasible region.
Yaw increments rotate around the support normal while retaining authored tilt.
Defaults are 2 mm boundary and sibling margins, 1 mm support gap and 1 mm grid
resolution. ``intra_group.support_overrides`` accepts parent UID entries with
a proper rigid ``parent_from_support`` matrix and GeoJSON ``polygon``; overrides
must have mesh support evidence. Invalid polygons are rejected during policy
loading before scene preparation. Ambiguous automatic layers raise an error.
The positive height deviation of the selected near-planar layer is included in
its conservative support height, retaining the configured minimum gap over
shallow raised geometry.

Content-addressed geometry caches leave the original baseline unchanged.
Hierarchical layouts save v3 root XY translations and full selected member
poses relative to their parents, using JSON or packed storage. Replay validates
source, cache, policy, geometry and identity before exposing lazy variants and
does not sample again. The existing v1/v2 group layouts and earlier v3
hierarchical layouts remain readable. New hierarchical proposals use algorithm
version 2: dynamic group centers are sampled from the remaining free rectangular
area without nested retries. Support caches use extraction version 2 and include
a conservative layer height ceiling; older caches retain their recorded height
semantics on replay. Saving compares the on-disk cache against the generated
snapshot before publishing a completed run.

.. currentmodule:: embodichain.gen_sim.scene_engine.randomization.cfg

.. autosummary::

   MemberRandomizationCfg
   SupportOverrideCfg
   IntraGroupRandomizationCfg
   SceneRandomizationCfg
   load_randomization_config

embodichain.gen_sim.scene_engine.randomization.generation
---------------------------------------------------------

Uses the shared seeded procedural generator and XY layout solver, then expands
every group from the same baseline. Successful candidates contain a full
``SceneFragment`` and a ``SceneVariant``. Group-only sampling preserves authored
orientation and height. Hierarchical sampling changes selected members' support
XY/yaw, aligns their geometric bottom to the support gap and propagates subtrees.
Scale and exported collision hull budgets are preserved. Acceptance checks
conservative support coverage, sibling/group AABBs and table bounds; it does not
establish physical stability or task success.

``budget_exhausted`` is a normal result that retains any successful candidates.
The result records actual parameters, proposal attempts and solver outcomes;
generation does not save candidates until ``save_layouts`` is called.

.. currentmodule:: embodichain.gen_sim.scene_engine.randomization.generation

.. autosummary::

   SceneRandomizationResult
   randomize_scene

embodichain.gen_sim.scene_engine.randomization.loading
------------------------------------------------------

Validates a completed run's candidate files against its manifest, policy,
baseline and unchanged source export, then reconstructs every group member's
absolute pose without generating layouts or rewriting caches. Playback loads
assets once and cycles original and candidate poses without advancing physics.
Runs with no successful candidates cannot be previewed.

.. currentmodule:: embodichain.gen_sim.scene_engine.randomization.loading

.. autosummary::

   LoadedLayouts
   load_layouts
   preview_layouts
   main

embodichain.gen_sim.scene_engine.randomization.persistence
----------------------------------------------------------

Saves each result in a distinct ``scene_layouts/run_NNN/`` directory containing
the resolved policy and candidate group centers. Relative references identify
the existing source export and baseline, so those files must remain available
and unchanged. The completion manifest is published last, including for a run
with zero candidates; interrupted writes may leave a run without that manifest.

.. currentmodule:: embodichain.gen_sim.scene_engine.randomization.persistence

.. autosummary::

   save_layouts

embodichain.gen_sim.scene_providers
-----------------------------------

Provider-neutral, durable references for scene generation jobs. A selected
installed adapter owns transport and provider lifecycle; these contracts do not
import a model runtime or simulator.

.. currentmodule:: embodichain.gen_sim.scene_providers

.. autosummary::

   CancellationReport
   SceneGenerationProvider
   SceneGenerationRequest
   SceneJobRef
   SceneJobStatus
   load_scene_generation_provider

.. autoclass:: CancellationReport

.. autoclass:: SceneGenerationProvider

.. autoclass:: SceneGenerationRequest

.. autoclass:: SceneJobRef

.. autoclass:: SceneJobStatus

.. autofunction:: load_scene_generation_provider

embodichain.gen_sim.services
----------------------------

Run-scoped, replaceable model capabilities, explicit role configuration,
provider-independent artifacts and classified failures. Contracts import lazily;
semantic and physical validation remain with the consuming owners.

.. currentmodule:: embodichain.gen_sim.services

.. autosummary::

   GenSimServicesCfg
   load_services_config
   GenSimServices
   ServiceRegistry
   TextPart
   ImagePart
   ChatMessage
   ChatRequest
   ChatResponse
   ImageGenerationRequest
   ImageArtifact
   SegmentationRequest
   SegmentationResult
   GeometryRequest
   ReconstructedObject
   GeometryResult
   ArticulationRequest
   ArticulationResult
   ChatService
   ImageGenerationService
   SegmentationService
   GeometryReconstructionService
   ArticulationService
   ArticulationJobService
   ServiceError
   ServiceConfigurationError
   CapabilityError
   ServiceTimeout
   ServiceTransportError
   ServiceResponseError
   SubmissionUnknown

.. autoclass:: GenSimServicesCfg

.. autofunction:: load_services_config

.. autoclass:: GenSimServices

.. autoclass:: ServiceRegistry

.. autoclass:: TextPart

.. autoclass:: ImagePart

.. autoclass:: ChatMessage

.. autoclass:: ChatRequest

.. autoclass:: ChatResponse

.. autoclass:: ImageGenerationRequest

.. autoclass:: ImageArtifact

.. autoclass:: SegmentationRequest

.. autoclass:: SegmentationResult

.. autoclass:: GeometryRequest

.. autoclass:: ReconstructedObject

.. autoclass:: GeometryResult

.. autoclass:: ArticulationRequest

.. autoclass:: ArticulationResult

.. autoclass:: ChatService

.. autoclass:: ImageGenerationService

.. autoclass:: SegmentationService

.. autoclass:: GeometryReconstructionService

.. autoclass:: ArticulationService

.. autoclass:: ArticulationJobService

.. autoclass:: ServiceError

.. autoclass:: ServiceConfigurationError

.. autoclass:: CapabilityError

.. autoclass:: ServiceTimeout

.. autoclass:: ServiceTransportError

.. autoclass:: ServiceResponseError

.. autoclass:: SubmissionUnknown

embodichain.gen_sim.workflow
----------------------------

Artifact-based Task Engine planning, external scene-job control, structured
scene qualification and deterministic deployment preparation. Simulation
execution remains with the ordinary task runner.

.. currentmodule:: embodichain.gen_sim.workflow

.. autosummary::

   cancel_scene_generation
   inspect_scene_generation
   load_generated_scene
   load_task_plan
   materialize_scene_generation
   plan_image_task
   prepare_task_deployment
   qualify_task_scene
   resume_scene_generation
   revise_task_plan
   submit_scene_generation

.. autofunction:: cancel_scene_generation

.. autofunction:: inspect_scene_generation

.. autofunction:: load_generated_scene

.. autofunction:: load_task_plan

.. autofunction:: materialize_scene_generation

.. autofunction:: plan_image_task

.. autofunction:: prepare_task_deployment

.. autofunction:: qualify_task_scene

.. autofunction:: resume_scene_generation

.. autofunction:: revise_task_plan
.. autofunction:: submit_scene_generation

embodichain.gen_sim.task_engine.evidence
----------------------------------------

The Task Engine adapter projects frozen role/lineage declarations and explicit
compiled occurrence descriptors into TaskSpec bindings. It verifies source
content identities and retains declared preset/occurrence IDs. Missing compiled
capabilities fail explicitly; projection reads no simulation or physical trace
and decides no predicate outcome.

.. currentmodule:: embodichain.gen_sim.task_engine.evidence

.. autosummary::

   project_placement_evidence_binding
   project_configured_placement_evidence_binding

.. autofunction:: project_placement_evidence_binding

New bundles use ``project_configured_placement_evidence_binding`` with a detached
condition from the configured owner's named settle preset. It requires no
``constraints.json`` or constraints digest and does not write either artifact.
The original projection remains only a frozen B0 source-comparison adapter,
checking that source payload's identity before sharing the same projection.
Neither entry point derives numerical policy values from task or object names.

.. autofunction:: project_configured_placement_evidence_binding

.. _gensim-task-spec-api:

embodichain.gen_sim.task_spec
-----------------------------

See :doc:`/overview/generative_sim/task_spec` for the role of a specification
in planning and evaluation. TaskSpec describes roles, initial and final conditions, invariants,
bounded temporal conditions and ordered milestones; callers supply observations.
Missing evidence remains unavailable and cannot produce a certificate.

``TaskSpec.from_dict`` decodes existing instances through the same semantic-hash
validation as JSON documents and returns independent nested values. Use a new
TaskSpec (for example, ``dataclasses.replace``) when intentionally changing its
normative conditions; mutating a nested value invalidates the previous identity.
Valid documents retain their hashes. Task identifiers, instructions and metadata
are provenance rather than normative identity.

.. currentmodule:: embodichain.gen_sim.task_spec

.. autosummary::

   CANONICALIZATION_VERSION
   EVALUATION_STATUSES
   KNOWN_PREDICATES
   MILESTONE_SCHEMA
   PREDICATE_OPERATORS
   TASK_SPEC_SCHEMA
   EvaluationReport
   EvaluationStatus
   MilestoneSpec
   Predicate
   PredicateEvaluation
   PredicateSpec
   RoleSpec
   TaskRequirement
   TaskSpec
   TaskSpecCache
   TaskSpecCacheError
   TaskSpecRegistry
   TaskSpecValidationError
   TaskTemplate
   TemporalCondition
   TemporalSpec
   canonical_hash
   canonical_json
   canonicalize
   evaluate_predicate
   evaluate_task_spec
   evaluate_task_template
   evaluate_temporal_condition
   json_snapshot
   lookup_observation
   validate_task_spec
   validate_task_template

embodichain.gen_sim.task_spec.canonicalization
----------------------------------------------

Deterministic JSON snapshots and SHA-256 identities. Nonfinite numbers,
callables, byte strings and unordered sets are rejected before serialization.

.. currentmodule:: embodichain.gen_sim.task_spec.canonicalization

.. autosummary::

   CANONICALIZATION_VERSION
   canonical_hash
   canonical_json
   canonicalize
   json_snapshot

embodichain.gen_sim.task_spec.condition_evidence
------------------------------------------------

Sealed state bindings select explicit orientation or articulation endpoint
criteria, native and episode identities, and separate current or recorded input
contracts. Current orientation uses the shared rigid-pose axis computation;
current joints use the declared target tolerance. Neither implies task execution
success. Historical milestones require their full successful occurrence prefix
and the original policy receipts; E6 also verifies the exact semantic operation,
joint validator, target bounds and one-second stability contract.

New raw observations require their complete acquisition channels and cannot
switch to the historical verifier by adding a record. Missing channels, failed
milestone receipts and unbound episodes remain unavailable per environment.
Cold import and binding normalization do not load a simulation or numeric backend.

.. currentmodule:: embodichain.gen_sim.task_spec.condition_evidence

.. autosummary::

   ConditionEvidenceBinding
   evaluate_condition_evidence

.. autoclass:: ConditionEvidenceBinding
   :members:

.. autofunction:: evaluate_condition_evidence


embodichain.gen_sim.task_spec.contracts
---------------------------------------

Logical role requirements for downstream grounding, including cardinality,
affordances, attributes and declared initial state. No simulator handles are
stored in these contracts.

``RoleSpec.is_single_member`` reports whether ``one`` or an explicit
``count=1`` selects one member. It preserves authored cardinality, serialization
and semantic hash; it does not qualify a partial binding or physical evidence.

.. currentmodule:: embodichain.gen_sim.task_spec.contracts

.. autosummary::

   RoleSpec

embodichain.gen_sim.task_spec.control_evidence
----------------------------------------------

Control bindings seal their normative/program identities and source declaration.
Versions 1 (``historical_record``) and 2 (``raw_snapshot``) retain their serialized
fields and hashes. The source declaration is interpreted by the Lab adapter;
TaskSpec imports no Lab, simulator, native SDK or skill event implementation.

First call
:func:`embodichain.lab.task_program.integrations.evidence.normalize_control_evidence`
with the serialized binding, original evidence and program. It validates the
original actor, occurrence, sampling-window and control-event protocol, then
returns source-bound ``PhysicalEvidenceFrame``/``Batch`` JSON. Supply that packet
to :func:`evaluate_control_evidence` or the common physical evidence report.
Direct raw receipts must be normalized before normative evaluation.

The normative evaluator checks the measurement hash, declared source, row and
episode identities, channel validity and the requested physical-effect fact.
Valid negative observations fail; unavailable acquisition stays unavailable.
The Lab adapter retains the original all-active proof requirement, Press event
threshold and coarse-turn versus calibrated-setting rules. A Press event does
not establish device activation. Bindings and historical certificates are never
automatically upgraded or re-signed.

.. currentmodule:: embodichain.gen_sim.task_spec.control_evidence

.. autosummary::

   ControlEvidenceBinding
   evaluate_control_evidence

.. autoclass:: ControlEvidenceBinding
   :members:

.. autofunction:: evaluate_control_evidence


embodichain.gen_sim.task_spec.evidence
--------------------------------------

Placement evidence binds the frozen serialized-program/TaskSpec digests to exact
release, support and boundary occurrences. Binding schema version 2 also seals
``evidence_format``: new runtime snapshots use ``raw_snapshot`` and historical
B0 re-evaluation explicitly selects ``historical_record``. Existing instances
are re-decoded and their content hash is checked, including nested JSON data.
Older binding versions must be rebuilt; the TaskSpec v0.1 identity is unchanged.

Raw snapshots require the complete ``support.com_patch`` acquisition channel,
including values, validity/errors, timestamp, environment IDs, observation
revision and clock domain. Values must agree with the native measurements.
Adding a ``record`` cannot downgrade raw validation, and reports reject mixed
raw/historical input contracts. Explicit version-4 raw sampled timelines seal
the native/program acquisition universe and original substep lineage; a
COM-patch sample cannot substitute for that timeline.

Rigid ``on`` relations retain their explicit legacy ``native_contact_support``
or ``native_stable_reference_support/v2`` sampled-window contract. The separate
``native_supported_placement`` scope requires revision 1 and rechecks the exact
release phase, actor/episode provenance, original stable-clock trace and raw
contact COM patch. Its explicitly declared ``supported_region`` variant also
checks complete planar-footprint measurements for ``on`` or ``inside``; it does
not claim general volume containment. A stronger payload never selects a scope
implicitly. Operation-linked version-3 E4/E5 declarations require the independent
transfer/coordinated-transport proof before the receiver/coordinated release.
Version-5 planar and version-6 directional declarations preserve their explicit
native geometry mode, owners, bounds and unavailable cases. Finite-count
version-7 placement groups retain every declared member/occurrence.

Imports and binding validation use only the standard library; numerical proof
re-evaluation lazily loads the existing shared Torch/NumPy/Shapely algorithms.

The verifier distinguishes unavailable acquisition from measured negatives and
checks measured release receipts independently of plan/segment success. Raw Lab
snapshots require an explicit episode binding and carry no accepted/released
conclusion; TaskSpec computes those results. Historical B0 claims are checked
when supplied. Legacy scope remains legacy even when a timeline is present. Its instantaneous
final observation needs the exact measured release and actual final runtime
boundary, not an unexecuted later wait/park policy. This preserves measured final
negatives when execution stops early, while recorded milestones still require
the full successful prefix and their original support receipt.

``evaluate_placement_evidence_report`` preserves goal/final and milestone/recorded
separation, verifies declared execution prefixes and orders exact boundary slots.
Sparse segment snapshots cannot certify complete temporal windows or continuous
invariants. The ordinary TaskSpec evaluator remains the certificate authority.

.. currentmodule:: embodichain.gen_sim.task_spec.evidence

.. autosummary::

   SupportedPlacementEvidenceBinding
   evaluate_supported_placement_evidence
   evaluate_placement_evidence_report

.. autoclass:: SupportedPlacementEvidenceBinding
   :members:

.. autofunction:: evaluate_supported_placement_evidence

.. autofunction:: evaluate_placement_evidence_report



embodichain.gen_sim.task_spec.evidence_report
---------------------------------------------

Combine verified placement, orientation, joint and historical control evidence using the existing
TaskSpec evaluator. Bindings must share the native row, episode and input-format
contract. Final observations cannot fill past milestones; sparse boundary
observations cannot establish continuous invariants or complete temporal windows.

.. currentmodule:: embodichain.gen_sim.task_spec.evidence_report

.. autosummary::

   evaluate_physical_evidence_report

.. autofunction:: evaluate_physical_evidence_report

embodichain.gen_sim.task_spec.expressions
-----------------------------------------

A finite vocabulary of observation-backed predicates and bounded temporal
conditions. Evaluations distinguish satisfied, failed, unknown, unavailable and
not-run outcomes; an incomplete always-window cannot certify success.

.. currentmodule:: embodichain.gen_sim.task_spec.expressions

.. autosummary::

   EVALUATION_STATUSES
   KNOWN_PREDICATES
   PREDICATE_OPERATORS
   EvaluationStatus
   Predicate
   PredicateEvaluation
   PredicateSpec
   TemporalCondition
   TemporalSpec
   evaluate_predicate
   evaluate_temporal_condition
   lookup_observation

embodichain.gen_sim.task_spec.pour_evidence
-------------------------------------------

Rigid Pour proof retains the source ``measured_tilt_restore/v1`` criterion:
30 degrees of observed tilt, restore error at most 15 degrees, the gravity-top
proxy above the receiver projection, and an independently measured release.
This is not a detected spout or fluid-transfer witness. ``poured`` remains
unqualified by these APIs.

Bindings seal exact compiled segment/invocation IDs, source/receiver/resource
identities, the actual compiled program fingerprint and recording cadence and explicit raw or historical input format.
New Lab snapshots carry synchronized geometry channels; missing validity or
release acquisition remains unavailable per environment. Recorded milestones
also require their full successful occurrence prefix. Core imports and binding
normalization are standard-library-only.

.. currentmodule:: embodichain.gen_sim.task_spec.pour_evidence

.. autosummary::

   PourEvidenceBinding
   evaluate_pour_evidence

.. autoclass:: PourEvidenceBinding
   :members:

.. autofunction:: evaluate_pour_evidence


embodichain.gen_sim.task_spec.publication
-----------------------------------------

Publish a task with independent episode and generalization identities. Scene
providers consume the initial conditions and achievable goals, while expansion
consumers check requested coverage against their available dimensions.

.. currentmodule:: embodichain.gen_sim.task_spec.publication

.. autosummary::

   freeze_task_spec
   decode_task_document
   project_scene_requirements
   project_expansion_requirements
   scene_agent_messages
   evaluate_attempt_observations

.. autofunction:: freeze_task_spec

.. autofunction:: decode_task_document

.. autofunction:: project_scene_requirements

.. autofunction:: project_expansion_requirements

.. autofunction:: scene_agent_messages

.. autofunction:: evaluate_attempt_observations

embodichain.gen_sim.task_spec.registry
--------------------------------------

Validated TaskSpec documents are stored by semantic hash using atomic file
replacement. Reads reject corrupt or mismatched identities. Metadata differences
do not create different semantic identities; existing cache entries are reused
unless replacement is requested.

.. currentmodule:: embodichain.gen_sim.task_spec.registry

.. autosummary::

   TaskSpecCache
   TaskSpecCacheError
   TaskSpecRegistry

embodichain.gen_sim.task_spec.spec
----------------------------------

Normative task models and their canonical JSON form. Milestone dependencies
must form an acyclic graph; each milestone requires its predicates to hold in one
snapshot strictly after its predecessors. ``TaskTemplate`` is an alias of
``TaskSpec`` for callers using the earlier spelling.

.. currentmodule:: embodichain.gen_sim.task_spec.spec

.. autosummary::

   MILESTONE_SCHEMA
   TASK_SPEC_SCHEMA
   MilestoneSpec
   TaskRequirement
   TaskSpec
   TaskTemplate

embodichain.gen_sim.task_spec.validation
----------------------------------------

Validate documents or instances, then evaluate caller-provided snapshots and
trajectories. A certificate is ready only when all required checks are satisfied.
These functions do not acquire physical evidence or execute a task. The template
spellings are aliases of the TaskSpec functions.

.. currentmodule:: embodichain.gen_sim.task_spec.validation

.. autosummary::

   EvaluationReport
   TaskSpecValidationError
   evaluate_task_spec
   evaluate_task_template
   validate_task_spec
   validate_task_template

embodichain.lab.evaluation
--------------------------

.. currentmodule:: embodichain.lab.evaluation

Compile trusted predicate registrations and inert rule declarations into an
immutable graph. A typed deployment binding qualifies the source of each role.
``RuleSession`` advances bounded windows and milestones for one occurrence.
Instantaneous queries and snapshots leave history untouched. Replay consumes
the recorded observations and preserves each row's endpoint and witnesses.

.. autosummary::

   EvaluationStatus
   PredicateSpec
   BooleanRule
   TemporalRule
   MilestoneRule
   EvaluationSpec
   PredicateMeasurement
   PredicateDefinition
   PredicateRegistry
   CompiledEvaluation
   RuleResult
   EvaluationSnapshot
   RuleSession
   builtin_predicates
   evaluate_recorded_rules

embodichain.lab.evaluation.observations
---------------------------------------

.. currentmodule:: embodichain.lab.evaluation.observations

Advance a compiled session with a raw capture and its exact episode owner.
The adapter checks physical descriptors before projecting raw observations
into predicate inputs.

.. autosummary::

   advance_observation

embodichain.lab.expansion
-------------------------

.. currentmodule:: embodichain.lab.expansion

Compatible-cohort orchestration for explicitly supplied host and writer ports.
The engine reuses the canonical session for admission, budgets and receipts.
``ExpansionEngine.from_job(ExpansionRunCfg(...))`` selects the native Gym host,
Task Program with native or pinned prototype motion, bounded media, render-only variants,
and durable episode-boundary recovery. See the offline expansion example.

.. autosummary::

   ExpansionEngine
   ExpansionJobCfg
   ExpansionAssignment
   ExpansionHost
   EpisodeSink
   ExpansionSession

.. autosummary::

   ExpansionRunCfg
   load_expansion_job
   preflight_expansion_job
   run_expansion_job
   inspect_expansion_job
   ArtifactEpisodeSink
   EpisodeCandidate
   ExpertSource
   ExpansionOperator
   ExpansionContext
   OperatorCapability
   PinnedExpertSource
   UniformRangeOperator
   JointSceneSource

.. autosummary::

   ExpansionEpisode


.. autosummary::

   resume_expansion_export
   ExpansionRecipe
   RecipeOperation
   BatchCompatibility
   PreparedEpisodeWorkItem
   ExpansionWorkItem
   ExpansionRecipeSource
   PreparingExpansionHost
   GymExpansionHost
   ExpansionJournal
   RecipeAttempt
   ArtifactReference
   EpisodeArtifactManifest
   load_expansion_episode
   resolve_expansion_job
   build_expansion_report


.. autosummary::

   ExpansionSessionCfg
   ExpansionCoverage
   EpisodeCoverage

.. autosummary::

   ExpansionWorkloadCfg
   WorkloadExecutionCfg
   WorkloadAssignment
   WorkloadRowResult
   WorkloadSource
   WorkloadProgramExecutor
   GymExpansionWorkload
   run_gym_expansion_workloads
   load_task_program_expansion
   load_expansion_viewer
   run_task_program_expansion
   derive_grasp_expansion_deployment
   launch_expansion_preview
   stop_expansion_preview
   preview_expansion_results
   export_expansion_episodes

.. autosummary::

   GymExpansionHostExtensions
   ExpansionRowContext
   ExpansionValidator
   MeasuredExpansionValidator
   MeasuredTrajectory
   record_reference_trajectory
   preview_expansion_comparison
   report_expansion_distribution

Offline distribution reporting validates confirmed native receipts and emits a
complete HTML/JSON/JSONL bundle without opening a physics World. Comparisons
require matching task, robot installation and configured scene domains.

embodichain.lab.expansion.distribution
--------------------------------------

.. currentmodule:: embodichain.lab.expansion.distribution

.. autofunction:: report_expansion_distribution

embodichain.lab.expansion.acceptance
------------------------------------

Measured task and physical acceptance share a host port. Geometry uses independent
Newton queries; native contacts inspect every physical sample and optionally
require sustained finger contact and bounded object drift. Tasks declare all
permissions and thresholds; missing or dropped evidence rejects the trajectory.

.. currentmodule:: embodichain.lab.expansion.acceptance

.. autosummary::

   MeasuredExpansionValidator

.. autoclass:: MeasuredExpansionValidator
   :members:

embodichain.lab.expansion.artifacts
-----------------------------------

Typed content-addressed numeric, media and source references. Paths remain contained within the artifact directory so bundles can move independently of their producing job.

.. currentmodule:: embodichain.lab.expansion.artifacts

.. autosummary::

   ArtifactReference
   EpisodeArtifactManifest
   resolve_artifact_path

embodichain.lab.expansion.comparison
------------------------------------

Reference and accepted expansion recordings share a measured timeline. The
native viewer retains robot/object ghost resources, supports pause and selection,
and publishes render states with physics disabled. Collection is an optional
caller-owned callback, and the environment factory retains task/asset ownership.

.. currentmodule:: embodichain.lab.expansion.comparison

.. autosummary::

   MeasuredTrajectory
   record_reference_trajectory
   preview_expansion_comparison

.. autoclass:: MeasuredTrajectory
   :members:

.. autofunction:: record_reference_trajectory

.. autofunction:: preview_expansion_comparison

embodichain.lab.expansion.configured
------------------------------------

Closed file configuration resolves existing deployments without changing backend ownership.

.. currentmodule:: embodichain.lab.expansion.configured

.. autosummary::

   ExpansionRunCfg
   load_expansion_job
   preflight_expansion_job


.. autosummary::

   resolve_expansion_job

embodichain.lab.expansion.contracts
-----------------------------------

Immutable source, candidate, numerical episode and commit identities shared with motion expansion. Old motion import paths remain compatible.

.. currentmodule:: embodichain.lab.expansion.contracts

.. autosummary::

   EpisodeCandidate
   SceneCase
   MotionSnapshot
   TrajectoryPhase
   TrajectoryTemplate
   CandidateIdentity
   ProposalRequest
   CandidateSpec
   CandidateTrajectoryBatch
   ValidationCheck
   ValidationResult
   ExpertEpisode
   CommitReceipt

.. autosummary::

   ExpansionEpisode

embodichain.lab.expansion.coverage
----------------------------------

Coverage reservations belong to the session lifecycle. The default policy counts confirmed episode identities; trajectory geometry and manipulability require the explicit motion-owned policy.

.. currentmodule:: embodichain.lab.expansion.coverage

.. autosummary::

   ExpansionCoverage
   EpisodeCoverage

embodichain.lab.expansion.engine
--------------------------------

.. currentmodule:: embodichain.lab.expansion.engine

Candidates must be proposed in the supplied session before enqueueing.
``preflight`` groups their existing compatibility keys without changing state.
``run`` reserves payload capacity before invoking the host once per cohort.
The host reports actual starts independently for each row and returns measured
T+1 observations with T submitted commands. Rejected rows do not commit.

Accepted payloads are staged before writes begin. When a submission is ambiguous,
obtain its final receipt from the writer and pass it to ``resolve_receipt``;
``flush`` then submits the remaining staged rows without another physical rollout.
These methods reconcile supplied in-process ports. Configured jobs instead use
``resume`` to verify disk receipts, repair frozen writes and restart interrupted
attempts at episode boundaries. Native failures invalidate the active host.

.. autosummary::

   ExpansionJobCfg
   ExpansionAssignment
   ExpansionHost
   EpisodeSink
   ExpansionEngine


.. autosummary::

   PreparedEpisodeWorkItem
   ExpansionWorkItem
   ExpansionRecipeSource
   PreparingExpansionHost

embodichain.lab.expansion.episode_export
----------------------------------------

.. currentmodule:: embodichain.lab.expansion.episode_export

Export each confirmed qualified trajectory to an independently readable LeRobot
dataset, retaining its portable T+1 evidence, source hashes and recording journal.
Export uses frozen evidence and opens no simulation World.

.. autosummary::

   export_expansion_episodes

.. autofunction:: export_expansion_episodes

embodichain.lab.expansion.export
--------------------------------

Stream confirmed numeric episodes and observation children through the existing LeRobot recorder. A finalized export attests the exact physical and visual episode set. Portable bundles retain relative media, calibration and source references; frame reads do not materialize an entire image trajectory.

.. currentmodule:: embodichain.lab.expansion.export

.. autosummary::

   export_expansion_lerobot

embodichain.lab.expansion.gym_workloads
---------------------------------------

The native workload facade owns one World containing W times B environments.
Task packages supply pinned source declarations and row-local scene/plan ports;
the facade retains native session admission, measured T+1 evidence, physical
acceptance, confirmed receipts and one bounded artifact export thread.
Integration policies may differ while physical topology and cadence must agree.

.. currentmodule:: embodichain.lab.expansion.gym_workloads

.. autosummary::

   GymExpansionWorkload
   run_gym_expansion_workloads

.. autoclass:: GymExpansionWorkload

.. autofunction:: run_gym_expansion_workloads

embodichain.lab.expansion.host
------------------------------

The native Gym adapter owns World preparation, parameter readback and Task Program execution. Admission, receipt handling and retries remain in the common engine.

.. currentmodule:: embodichain.lab.expansion.host

.. autosummary::

   GymExpansionHost

embodichain.lab.expansion.host_extensions
-----------------------------------------

Runtime extension callbacks select collection rendering, a scene source, measured
acceptance, immutable recipe transforms and per-row Task Program plan factories.
The native host continues to own preparation, clocks, state capture and receipts.

.. currentmodule:: embodichain.lab.expansion.host_extensions

.. autosummary::

   ExpansionValidator
   ExpansionRowContext
   GymExpansionHostExtensions

.. autoclass:: ExpansionValidator
   :members:

.. autoclass:: ExpansionRowContext
   :members:

.. autoclass:: GymExpansionHostExtensions
   :members:

embodichain.lab.expansion.journal
---------------------------------

Persist logical recipe identity separately from physical attempt and invocation identity. Resource revisions may change batch capacity without changing sampled conditions.

.. currentmodule:: embodichain.lab.expansion.journal

.. autosummary::

   RecipeAttempt
   ExpansionJournal

embodichain.lab.expansion.persistence
-------------------------------------

Stage immutable numeric evidence and archived source attachments before publishing a confirmed commit receipt. Recovery retries the same artifact without replaying physics.

.. currentmodule:: embodichain.lab.expansion.persistence

.. autosummary::

   ArtifactEpisodeSink


.. autosummary::

   load_expansion_episode

embodichain.lab.expansion.preview
---------------------------------

Launch, wait for or stop a bounded native result-preview service. Status and logs
remain separate from saved episodes; PID ownership is checked before signalling.
Inputs may be native jobs, aggregate scene/motion results or preview plans.
Recorded motion supplies an endpoint when several robot solvers are present.

.. currentmodule:: embodichain.lab.expansion.preview

.. autosummary::

   launch_expansion_preview
   preview_expansion_results
   stop_expansion_preview

.. autofunction:: launch_expansion_preview

.. autofunction:: preview_expansion_results

.. autofunction:: stop_expansion_preview

embodichain.lab.expansion.program
---------------------------------

Drive either one vector Task Program or independently bound source runtimes through one World loop. Finished and unused rows contribute no padding samples.

.. currentmodule:: embodichain.lab.expansion.program

.. autosummary::

   ProgramBatchResult
   collect_program_batch
   collect_vector_program


.. autosummary::

   TaskProgramBatchExecutor

embodichain.lab.expansion.recipes
---------------------------------

Source-pinned, versioned random streams depend on logical candidate identity rather than arena assignment. Operators declare resource scope and return immutable changes.

.. currentmodule:: embodichain.lab.expansion.recipes

.. autosummary::

   ExpansionContext
   ExpertSource
   PinnedExpertSource
   OperatorCapability
   ExpansionOperator
   UniformRangeOperator


.. autosummary::

   BatchCompatibility
   RecipeOperation
   ExpansionRecipe

embodichain.lab.expansion.reporting
-----------------------------------

Report trajectory geometry, actual physical conditions, visual descendants and source ancestry separately. Coverage is diagnostic and does not silently alter admission.

.. currentmodule:: embodichain.lab.expansion.reporting

.. autosummary::

   build_expansion_report

embodichain.lab.expansion.scene
-------------------------------

Reuse complete scene/workspace joint candidates without splitting their conditional geometry. Every applied proposal requires new measured execution evidence.

.. currentmodule:: embodichain.lab.expansion.scene

.. autosummary::

   JointSceneSource
   apply_joint_scene_candidates

embodichain.lab.expansion.session
---------------------------------

Canonical source-independent candidate, budget, evidence and receipt state machine. Legacy motion imports re-export this exact class, and domain configuration adapters preserve their original coverage behavior.

.. currentmodule:: embodichain.lab.expansion.session

.. autosummary::

   ExpansionSession
   SessionConfigAdapter

embodichain.lab.expansion.session_cfg
-------------------------------------

Source-independent session limits. These settings are separate from deployment-owned simulation configuration and from domain-specific trajectory augmentation settings.

.. currentmodule:: embodichain.lab.expansion.session_cfg

.. autosummary::

   ExpansionSessionCfg
   ExpansionExecutionCfg
   ExpansionValidationCfg
   ExpansionCollectionCfg
   ExpansionPersistenceCfg

embodichain.lab.expansion.task_program_jobs
-------------------------------------------

Load closed scene/motion declarations without simulator imports, derive local
grasp policy snapshots and collect through the existing single-World workload
engine. Caller-owned source hashes and runtime versions remain in confirmed
episode evidence. Physical thresholds and protected phase boundaries are retained;
the facade owns configuration binding, preparation, export and optional preview.

.. currentmodule:: embodichain.lab.expansion.task_program_jobs

.. autosummary::

   load_task_program_expansion
   load_expansion_viewer
   run_task_program_expansion
   derive_grasp_expansion_deployment

.. autofunction:: load_task_program_expansion

.. autofunction:: load_expansion_viewer

.. autofunction:: run_task_program_expansion

.. autofunction:: derive_grasp_expansion_deployment

embodichain.lab.expansion.visual
--------------------------------

Load visual profiles for a World cohort and inspect the recorded observation
variants in an output directory.

.. currentmodule:: embodichain.lab.expansion.visual

.. autosummary::

   load_visual_profiles
   inspect_observation_variants

embodichain.lab.expansion.workloads
-----------------------------------

.. currentmodule:: embodichain.lab.expansion.workloads

Rolling Task Program execution in one caller-owned World with capacity
``workload_count * batch_size``. Sources retain task-owned scene proposals and
required physical qualification; native session and sink receipts remain the
authority for admission and committed quotas. Preparing rows settle through
ordinary World steps while live trajectories retain every control boundary.

.. autosummary::

   ExpansionWorkloadCfg
   WorkloadExecutionCfg
   WorkloadAssignment
   WorkloadRowResult
   WorkloadSource
   WorkloadProgramExecutor

.. autoclass:: WorkloadProgramExecutor
   :members:

.. autoclass:: WorkloadSource
   :members:

embodichain.lab.expansion.workflow
----------------------------------

Assemble the common engine, native host, durable journal and independently recoverable render/export stages. Frozen export recovery needs neither source configuration nor a simulator.

.. currentmodule:: embodichain.lab.expansion.workflow

.. autosummary::

   run_expansion_job
   inspect_expansion_job


.. autosummary::

   resume_expansion_export

embodichain.lab.gym.envs.base_env
---------------------------------

.. currentmodule:: embodichain.lab.gym.envs.base_env

.. autosummary::

   BaseEnv
   EnvCfg

embodichain.lab.gym.envs.demo
-----------------------------

.. currentmodule:: embodichain.lab.gym.envs.demo

Collection qualification combines explicitly configured object-motion bounds and
raw numeric observations. The collector combines physical truth with program
completion before persistence.

.. autosummary::

   DEMO_ANNOTATION_KEYS
   DEMO_SCHEMA_VERSION
   DemoExecutionCfg
   DemoQualification
   DemoEpisodeResult
   DemoOutputMode
   DemoSegment
   DemoSegmentOutcomeKind
   DemoSegmentResult
   execute_demo_episode
   resolve_demo_segments

.. autoclass:: DemoQualification
   :members:

embodichain.lab.gym.envs.embodied_env
-------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.embodied_env

.. autosummary::

   EmbodiedEnvCfg
   EmbodiedEnv


embodichain.lab.gym.envs.managers.reward_composition
----------------------------------------------------

Bind skill-owned potentials to canonical raw measurements and expand declarations into ordinary RewardManager terms.

.. currentmodule:: embodichain.lab.gym.envs.managers.reward_composition

.. autosummary::

   ComposedPotentialReward
   compose_reward_terms

.. autoclass:: embodichain.lab.gym.envs.managers.reward_composition.ComposedPotentialReward

.. autofunction:: embodichain.lab.gym.envs.managers.reward_composition.compose_reward_terms



embodichain.lab.gym.envs.managers.reward_context
------------------------------------------------

Carry pre-reset physical acquisition and true task termination into once-per-transition reward computation.

.. currentmodule:: embodichain.lab.gym.envs.managers.reward_context

.. autosummary::

   RewardTransitionContext

.. autoclass:: embodichain.lab.gym.envs.managers.reward_context.RewardTransitionContext



embodichain.lab.gym.envs.managers.skill_objective
-------------------------------------------------

Measure skill goals independently of their planner or policy, including occurrence-local grip and stable-placement windows.

.. currentmodule:: embodichain.lab.gym.envs.managers.skill_objective

.. autosummary::

   SkillObjectiveObservation
   validate_skill_objective

.. autoclass:: embodichain.lab.gym.envs.managers.skill_objective.SkillObjectiveObservation

.. autofunction:: embodichain.lab.gym.envs.managers.skill_objective.validate_skill_objective



embodichain.lab.sim.atomic_skills.reward_profiles
-------------------------------------------------

Discover versioned skill reward templates without constructing an engine; trusted extensions may register named profiles.

.. currentmodule:: embodichain.lab.sim.atomic_skills.reward_profiles

.. autosummary::

   SkillRewardProfile
   default_skill_reward_profile
   register_skill_reward_profile
   skill_reward_profiles

.. autoclass:: embodichain.lab.sim.atomic_skills.reward_profiles.SkillRewardProfile

.. autofunction:: embodichain.lab.sim.atomic_skills.reward_profiles.default_skill_reward_profile

.. autofunction:: embodichain.lab.sim.atomic_skills.reward_profiles.register_skill_reward_profile

.. autofunction:: embodichain.lab.sim.atomic_skills.reward_profiles.skill_reward_profiles


embodichain.lab.sim.cfg.fluid
-----------------------------

Fixed-count fluid sources, physical properties and native particle or surface display.

.. autosummary::

   embodichain.lab.sim.cfg.fluid.FluidSpawnCfg
   embodichain.lab.sim.cfg.fluid.FluidRenderCfg
   embodichain.lab.sim.cfg.fluid.FluidObjectCfg

.. autoclass:: embodichain.lab.sim.cfg.fluid.FluidSpawnCfg

.. autoclass:: embodichain.lab.sim.cfg.fluid.FluidRenderCfg

.. autoclass:: embodichain.lab.sim.cfg.fluid.FluidObjectCfg

embodichain.lab.sim.motion.expansion.session_coverage
-----------------------------------------------------

Adapt legacy phase-aligned geometry, timing and measured manipulability to the canonical session coverage protocol. Existing trajectory configurations select this adapter automatically.

.. currentmodule:: embodichain.lab.sim.motion.expansion.session_coverage

.. autosummary::

   TrajectorySessionCoverage

embodichain.lab.sim.motion.planners.curobo.payload
--------------------------------------------------

Runtime observation values for a fresh cuRobo query. Without payload, queries
support the complete robot environment batch in canonical row order, with a
shared static collision world and identical passive joint locks. Full joint
state and world-to-base transforms belong to the query snapshot. Payload queries
remain B=1; the carried body owns its identity, control part, local spheres and
observed world pose. These values are separate from serialized configuration.
Subsets, reordered environments, and per-environment worlds are unsupported.
An omitted start uses the captured selected joint rows; the motion facade reports
the world as immutable.

The owned motion factory closes backend-local attachments on exit and makes no
skill-phase decisions. Queries require CUDA graphs off, a static snapshot world
and preserved native samples. No-payload exact trajectory checks retain observed
passive locks; arbitrary trajectory checks with payload fail closed because their
separate checker does not own those attachments.

.. currentmodule:: embodichain.lab.sim.motion.planners.curobo.payload

.. autosummary::

   CuroboPayload
   CuroboQuerySnapshot
   curobo_motion_generator

embodichain.lab.sim.objects.fluid
---------------------------------

Scene-owned fluid state snapshots, explicit writes and initial-state restoration.

.. autosummary::

   embodichain.lab.sim.objects.fluid.FluidObject
   embodichain.lab.sim.objects.fluid.FluidObjectData

.. autoclass:: embodichain.lab.sim.objects.fluid.FluidObject

.. autoclass:: embodichain.lab.sim.objects.fluid.FluidObjectData

embodichain.lab.sim.scene.collision_sources
-------------------------------------------

Explicit collision descriptors and same-observation poses become owned planner
providers through one caller-supplied world-to-frame transform. No pose getter
is called and no scale is applied twice. The USD link-box reader preserves
connected-component order and its conservative input-envelope policy.

.. currentmodule:: embodichain.lab.sim.scene.collision_sources

.. autosummary::

   CollisionObjectSnapshot
   read_articulation_link_boxes
   snapshot_collision_sources

embodichain.lab.sim.motion.ik
-----------------------------

Stateful adapters connect the numeric branch search to a MotionGenerator and
Robot. Cartesian target sampling preserves every requested waypoint within an
explicit sample budget. Continuous recovery is restricted to one environment
and restores the caller's RNG state without changing requested timing.

.. currentmodule:: embodichain.lab.sim.motion.ik

.. autosummary::

   resolve_continuous_ik_path
   sample_cartesian_targets

embodichain.lab.sim.motion.limits
---------------------------------

Strictly intersect runtime speed limits with the assembled URDF's named joint
caps. Missing or nonpositive authored limits are rejected rather than replaced
with an inferred default.

.. currentmodule:: embodichain.lab.sim.motion.limits

.. autosummary::

   authored_joint_velocity_limits

embodichain.lab.sim.motion.search
---------------------------------

Explicit call-local search ledgers and cooperative wall deadlines. Nested
scopes reuse the outer ledger, timings may overlap, and native work is not
preempted. Hosts choose budgets; no deadline is enabled by default.

PlanningRandomState captures only explicitly selected Python/NumPy/Torch streams
and restores them without a new seed or draw. It is transient runtime state.

.. currentmodule:: embodichain.lab.sim.motion.search

.. autosummary::

   PlanningBudgetExceeded
   SearchCost
   current_search_cost
   search_cost_scope
   record_search
   measure_search

   PlanningRandomState

embodichain.lab.sim.scene.expansion.layout
------------------------------------------

.. currentmodule:: embodichain.lab.sim.scene.expansion.layout

.. autosummary::

   SceneLayoutInput
   PreparedSceneRandomization
   SceneRandomizationBatch
   SceneVariantApplicationResult
   scene_layout_input_from_sim
   prepare_scene_randomization
   generate_scene_variants
   apply_scene_variants

embodichain.lab.sim.scene.expansion.persistence
-----------------------------------------------

.. currentmodule:: embodichain.lab.sim.scene.expansion.persistence

.. autosummary::

   LoadedSceneVariants
   save_scene_variants
   load_scene_variants

embodichain.lab.sim.sensors.contact.observation
-----------------------------------------------

Standard sensor observers can collect a selected joint alongside native contact
facts in explicit B=1 windows. Substeps reuse the completed contact sample;
initial prepare acquisitions explicitly request one refresh. Joint channels use
actual simulation time and retain independent validity and acquisition errors.
Only valid contact slots are retained, with native loss diagnostics preserved.
Window generations reject delayed callbacks across reset/reuse; completed copies
remain independent. Integrations own invocation/episode binding and action-effect
interpretation. The observer neither computes success nor advances simulation.

.. currentmodule:: embodichain.lab.sim.sensors.contact.observation

.. autosummary::

   JointContactObservation
   JointContactObserver

.. autoclass:: JointContactObservation
   :members:

.. autoclass:: JointContactObserver
   :members:

embodichain.lab.sim.sensors.contact.sampling
---------------------------------------------------------------------

ContactSensor acquisition into the existing PhysicalEvidenceFrame and
PhysicalEvidenceBatch contracts. The first axis follows explicit native environment
IDs; a valid-contact mask accompanies raw actor pairs, Arena-frame positions and
normals, and native impulses. Per-channel validity distinguishes unsupported
capabilities, nonfinite active data, saturation and source drift from measured
negative observations. Native contact revision remains separate from runtime
observation revision. The Default-only revision reader fails explicitly when its
SDK contract is unavailable.

``sample`` keeps frame tensors on its request's environment-ID device. The
``collect`` provider port retains that same device contract. Host observers may
request CPU frames; ``source_device`` records where the original numerical
observation was produced. The common frame has no invocation field.

.. currentmodule:: embodichain.lab.sim.sensors.contact.sampling

.. autosummary::

   CONTACT_ACTOR_IDS
   CONTACT_VALID_MASK
   CONTACT_NORMALS
   CONTACT_IMPULSES
   CONTACT_POSITIONS
   CONTACT_DISTANCES
   DEFAULT_CHANNELS
   ContactEvidenceSample
   ContactEvidenceSampler
   ContactSourceStamp
   native_contact_revision

Signed contact distances require explicit channel selection. Empty requests
retain the original five ``DEFAULT_CHANNELS``; a missing or nonfinite active
distance keeps that requested channel unavailable without invalidating unrelated
contact channels.

embodichain.lab.sim.sensors.contact.timeline
---------------------------------------------------------------------

Bounded raw substep history attached with
``sensor.add_sampling_observer(name, timeline)``. The host supplies a control
clock returning completed steps and elapsed control time, or None while inactive,
and makes the sensor available in its environment sensor suite. BaseEnv.step
then drives the existing begin/substep hooks; the observer never fetches a second
time or advances physics.

Records retain only packed valid contacts on CPU. Reset clears selected
environments and advances their generations, leaving other rows intact. Loss,
missing source revisions, incomplete intervals and capacity exhaustion remain
explicit. The contact-row budget is a soft threshold checked before each whole sample;
no native sample is truncated. With N environments and per-environment sensor
capacity C, charged rows stay below ``max_contact_rows + N*C``. Once the threshold
is reached, the next sample records unavailable capacity loss. Control-step and
substep caps also bound empty histories.
Frontend code owns actor/semantic label maps, serialized report schema IDs and
any task-success evaluation.

.. currentmodule:: embodichain.lab.sim.sensors.contact.timeline

.. autosummary::

   ContactTimeline
   ContactTimelineCfg

embodichain.lab.sim.sensors.support_observation
-----------------------------------------------

Native support acquisition uses a standard borrowed ``ContactSensor`` and the
public sampling observer lifecycle. Each explicit runtime registry owns one
observer per exact native pair. Replacing native instances under the same UID
requires release and rebind; closing an old observer cannot detach a new owner
registered under the same hook name. Borrowed sensors and bodies are never
destroyed by this registry.

Every physical batch has a real timestamp and a collector-owned revision.
Legacy acquisition uses the simulation clock. Strong frames and results use the
bound environment clock and observed substep offset; their fixed mapping to
simulation time is checked, including warmup offsets. Unobserved advancement
cannot be hidden by rebasing that mapping. The bound clock qualifies support contract
revision 1, including native source identity, topology, episode generation and
the complete substep interval. Legacy metadata stays legacy even when sharing
an observer whose strong clock is bound. Its strong-only sample serial and the
all-acquisition frame revision are separate identities.

``NativeSupportResult.support.valid`` must be checked before using its values.
Acquisition errors invalidate the whole pair's witness batch; selected resets
leave the other rows intact. Positive contact patches may persist through
sleep while both body poses remain within the original tolerance. Missing,
overflowed or changed observations invalidate those witnesses. A complete empty
sample is an instantaneous negative, not proof of absent support throughout a
stability window. Normative task acceptance remains outside this module.

.. currentmodule:: embodichain.lab.sim.sensors.support_observation

.. autosummary::

   NATIVE_SUPPORT_CHANNEL
   SupportControlClock
   NativeSupportResult
   NativeSupportObservation
   SupportObservationRegistry
   qualified_support_heights

.. autoclass:: NativeSupportResult
   :members:

.. autoclass:: NativeSupportObservation
   :members:

.. autoclass:: SupportObservationRegistry
   :members:


Qualified contact-height adaptation remains sensor-owned. It uses only a
positive-load COM-qualified patch and returns the highest point; invalid rows
remain NaN. Pure transformed mesh envelopes live in
``compute.geometry.rigid.support_mesh_envelope`` and establish no contact.

.. autofunction:: qualified_support_heights

embodichain.lab.task_program.integrations.simulation.grip_evidence
------------------------------------------------------------------

Target-specific paired-pad observations using explicit semantic/native object
bindings and control-part/pad-link declarations. NativeGripEvidenceFactory uses
the public control-part provider injection API and preserves its provider ID and
revision. Each provider owns its observer and bounded raw-query trace.

``capture_grip_observation`` performs one requested bilateral observation and
returns an owned batch plus the exact query snapshot. The standard simulation
factory forwards this capability through its lifetime and explicit runtime-scope
guards; native sensor and engine ownership are checked around acquisition.
It does not invoke effect collection or refresh a second contact sample.

Physical interpretation revision 1 preserves the opposed positive-impulse
criterion and absent-positive-contact observations. Revision 2 requires explicit
opening calibration and opt-in; its one-sided open-hand release observation is
not geometric separation or acquisition evidence. Driver indices and joint names
are supplied by the robot/profile owner, with no model-name or suffix inference.

Host frames receive all normal public ownership/validity checks. Grip arithmetic
still runs on the original sensor device and BinaryEffectObservation returns on
the caller's context device. Raw trace data remains observational; application
serializers and TaskSpec evaluation belong outside this module.

.. currentmodule:: embodichain.lab.task_program.integrations.simulation.grip_evidence

.. autosummary::

   NativeGripEvidenceCfg
   NativeGripEvidenceFactory
   NativeGripEvidenceProvider
   NativeGripObserver


embodichain.lab.sim.scene.mesh_snapshot
---------------------------------------

Capture scaled rigid visual envelopes and ordered articulation collision-input
components through plain UID/link mappings. Geometry stays in owning frames
until supplied observations are projected. Planner roles are neutral metadata;
missing or unsupported input geometry remains unavailable. These snapshots do
not replace native cooked-shape, rest-offset, contact, or CCD evidence.

.. currentmodule:: embodichain.lab.sim.scene.mesh_snapshot

.. autosummary::

   SceneMeshComponent
   SceneMeshSnapshot
   capture_scene_meshes
   iter_scene_components

embodichain.lab.task_program.integrations.simulation.handover
-------------------------------------------------------------

.. currentmodule:: embodichain.lab.task_program.integrations.simulation.handover

.. autosummary::

   ConfiguredHandOverPoseProvider

embodichain.lab.task_program.integrations.simulation.observations
-----------------------------------------------------------------

Bind the physical collector to an initialized environment and its actual bridge
before the first bridge control step. It uses the bridge's policy session and episode
IDs; later episodes, closed resources and superseded current clock bindings are
rejected. Independent runtime owners retain independent state.

Current capture selects the registered pair/scope and uses the native
rest-envelope COM tolerance. Recorded capture preserves the original policy
parameters and reads the exact seeded end-step slots through an explicitly
injected ``ObservationManager``. The collector binds pose fields from its schema,
reads original values and masks, and converts only qualified arena poses.
Omitting observation history keeps current capture available but rejects historical capture. It never resamples current contacts for
a historical pose or falls back to a live pose/previous frame.
The result owns physical metadata and availability only; TaskSpec and Task Engine
are not dependencies of this Lab collector.

``SimulationStateObservationCollector.capture_current_grip`` requires the explicit
``ObservationManager`` dependency and its current completed row boundaries. It
selects the runtime's declared ``GripEvidenceObservationPort``, retaining raw
validity, acquisition errors, actor identities and query revision. Environment,
episode, robot, object, provider and clock ownership are checked around the read.
Its timestamp describes the collection query clock; it does not claim that native
impulses were refreshed at that time or establish task acceptance.

.. currentmodule:: embodichain.lab.task_program.integrations.simulation.observations

.. autosummary::

   SimulationSupportObservationCollector
   SimulationStateObservationCollector

.. autoclass:: SimulationSupportObservationCollector
   :members:

embodichain.lab.task_program.integrations.simulation.stability
--------------------------------------------------------------

Named geometric conditions share ``SimulationTaskProgramRegistration.settle_presets``
with ordinary dynamic settle monitors. ``SimulationStabilityConditionCfg`` owns
its duration, timeout, pose/axis targets, attachment-drift bounds and optional
native-support declaration. Registration snapshots and fingerprints the complete
configuration; names do not select hidden behavior.

``SimulationJointStabilityConditionCfg`` observes an explicitly bound native
joint, with independently declared target tolerance and full-window drift.
The standard port preserves the initial observed robot hold, counts only
acknowledged ticks after the initial sample, and records the original
``joint_position_and_stability`` receipt. This is joint retention evidence;
it does not qualify contact safety. When an execution clock is bound, the
receipt additionally includes the actual final joint acquisition with per-row
validity, environment IDs and a policy-window sample sequence. ``joint_window``
retains sampled coordinates, validity/errors, actual step/timestamp arrays,
native joint identity and compiled policy/segment identity for independent
reassessment. ``monitor_initial_values`` preserves the pre-sample range anchor
as numerical initialization, separately from the clock-verified acquisitions.
A final sample alone does not establish a complete time window.
Without a clock, no timestamped raw evidence is fabricated.

The default ``invalid_observation_policy="abort_batch"`` retains the source
behavior. Explicit ``isolate_rows`` marks the first invalid active row unavailable
for that execution while other rows continue. The receipt separates execution
termination from per-row condition status; timeout, unavailable observation and
cancellation are not interchangeable. Cancellation preserves partial diagnostic
facts but publishes no post-policy success.

``max_observation_samples`` bounds raw retention, independently of the runtime
condition. The default 4096 comfortably holds the 126 samples from a 5-second
wait at a 0.04-second control period. Longer waits may drop old samples, report
``dropped_samples`` and set ``record_complete=false``; a truncated history must
not certify complete coverage. Storage is O(batch times retained samples), and
conversion to JSON occurs after sampling, without per-step device-to-host trace
copies. Runtime row handling and retention settings remain registration-owned;
``to_condition_dict()`` preserves the original normative parameter fields.

Target, tolerance and range drift use native runtime joint units. Translation
and rotation require their own explicitly selected policy values; the default
0.001 is not a universal physical distance or velocity threshold. Robot holds
retain the source observed posture, and neither this monitor nor the policy
advances environment time itself.

Every environment-adapter bridge obtains fresh policy/validator session state,
including execution without nominal sources. A later bridge supersedes the
earlier session's observation ownership instead of replacing its clock. Captured
position holds use the configured Gym action encoder, supplying zero velocity
targets in ``position_velocity`` mode while retaining the original positions.

Supported conditions declare a standard contact sensor through
``SupportSensorDeclarationCfg``. The scene binding supplies its exact two native
rigid UIDs; the runtime factory creates or reuses the sensor and the environment
suite drives the same instance. Incompatible existing UIDs and missing clock,
geometry or support inputs fail before execution. There is no geometry-only
success fallback for native support.

The standard policy port preserves the source time grid: the initial observation
does not count toward duration, ordinary pose drift resets the anchor/window,
and held-object failures remain latched. It yields controller-target holds and
leaves environment stepping, cancellation and task acceptance with their owners.
Incomplete support windows keep their per-row validity/errors and continue holds;
other valid rows can qualify independently. Metadata includes the physical
``support_acquisition`` channel, missing-observation counts and the latest error
for each row. A failed result following missing evidence retains
``support_result_available=false`` unless a complete successful window is later
established. This distinguishes unavailable outcomes from measured negatives.

.. currentmodule:: embodichain.lab.task_program.integrations.simulation.stability

.. autosummary::

   SupportSensorDeclarationCfg
   SimulationStabilityConditionCfg
   SimulationJointStabilityConditionCfg

.. autoclass:: SupportSensorDeclarationCfg
   :members:

.. autoclass:: SimulationStabilityConditionCfg
   :members:

.. autoclass:: SimulationJointStabilityConditionCfg
   :members:

embodichain.lab.gym.envs.episode_context
----------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.episode_context

Row-local recording eligibility follows the buffered episode, independently of
replaceable demo annotations. Synchronous checks retain pending and rejected
state across internal resets, and snapshots own their JSON provenance.

.. autosummary::
   :nosignatures:

   EpisodeContext

.. autoclass:: EpisodeContext
   :members:

embodichain.lab.gym.envs.managers.action_manager
------------------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.managers.action_manager

.. autosummary::

   ActionTerm
   ActionManager

embodichain.lab.gym.envs.managers.actions
-----------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.managers.actions

.. autosummary::

   DefaultJointPositionAction
   EefPoseAction
   JointEffortAction
   JointPositionAction
   JointPositionToLimitsAction
   JointVelocityAction
   ParallelGripperAction
   RelativeEefDlsAction
   RelativeEefPoseAction
   RelativeJointPositionAction

embodichain.lab.gym.envs.managers.action_types
----------------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.managers.action_types

.. autosummary::

   ActionDescriptor
   ActionTermDescriptor
   ActionTrace

embodichain.lab.gym.envs.managers.observation_manager
-----------------------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.managers.observation_manager

.. autosummary::

   ObservationManager

embodichain.lab.gym.envs.managers.reward_manager
------------------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.managers.reward_manager

.. autosummary::

   RewardManager

embodichain.lab.gym.envs.objectives
-----------------------------------

.. currentmodule:: embodichain.lab.gym.envs.objectives

Optional measured objectives observe ordered stable placement regions independently
of Task Program completion, segment acceptance and dataset persistence. Progress
advances once per control step; snapshots are pure and partial resets are isolated
per environment. Stable region occupancy does not establish gripper detachment.

.. autosummary::

   ConditionResult
   evaluate_near_target
   evaluate_below_height
   GoalRegionCfg
   OrderedPlacementObjectiveCfg
   MeasuredRigidObjectState
   OrderedPlacementObjective

embodichain.lab.gym.envs.objectives.config
------------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.objectives.config

Strict declaration decoding resolves a deployment's objective component relative
to its owning configuration and rejects unknown fields and invalid thresholds.

.. autosummary::

   GoalRegionCfg
   OrderedPlacementObjectiveCfg
   decode_objective
   load_objective_component

embodichain.lab.gym.envs.objectives.ordered_placement
-----------------------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.objectives.ordered_placement

The evaluator consumes measured positions and velocities. Historical milestone
progress remains recorded when final-region truth becomes false; returning to the
final region requires the configured stable hold duration again.

.. autosummary::

   MeasuredRigidObjectState
   OrderedPlacementObjective

embodichain.lab.gym.envs.wrapper.replay
---------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.wrapper.replay

.. autosummary::

   ReplayWrapper

embodichain.lab.gym.utils
-------------------------

.. currentmodule:: embodichain.lab.gym.utils

.. autosummary::

   EnvProfiler
   EnvProfilerCfg
   capture_trajectory_state
   restore_trajectory_state

embodichain.lab.gym.utils.control_timing
----------------------------------------

Resolve the existing integer physics/control grid before environment creation.
BaseEnv uses the same resolver during setup, retaining validation order,
frequency priority and exact representability checks.

.. automodule:: embodichain.lab.gym.utils.control_timing
   :members:

embodichain.lab.gym.utils.gym_utils
-----------------------------------

.. currentmodule:: embodichain.lab.gym.utils.gym_utils

.. autosummary::

   DEFAULT_MANAGER_MODULES
   add_env_launcher_args_to_parser
   assign_data_to_dict
   batch
   build_env_cfg_from_args
   cat_tensor_with_ids
   clip_and_scale_action
   config_to_cfg
   configure_fluid_spacing
   convert_observation_to_space
   dict_array_to_torch_inplace
   fetch_data_from_dict
   flatten_state_dict
   get_dtype_bounds
   get_manager_modules
   init_rollout_buffer_from_config
   init_rollout_buffer_from_gym_space
   map_qpos_to_eef_pose
   merge_args_with_gym_config
   register_manager_modules
   to_cpu_tensor
   to_tensor

embodichain.lab.gym.utils.profiler
----------------------------------

.. currentmodule:: embodichain.lab.gym.utils.profiler

.. autosummary::

   EnvProfilerCfg
   EnvProfiler

embodichain.lab.gym.envs.managers.observation_types
---------------------------------------------------

The observation manager owns source acquisition and the single raw-field schema.
Policy views receive separate tensors before in-place normalization/noise;
ordinary queries do not advance history. The existing rollout writer stores raw observations by canonical field ID.
Indexed reads use those tensors and episode/frame metadata directly, with no
history instance, separate write lifecycle or entity-specific reader. Internal
expert policy observations keep T+1 states; the public rollout remains a
compatible T-transition view and also exposes raw views when enabled. Learner
windows retain their own horizon/device, and reuse does not erase episode data. Contact histories
retain their sensor physics clocks and complete-window contracts.

.. currentmodule:: embodichain.lab.gym.envs.managers.observation_types

.. autosummary::

   ObservationDescriptor
   ObservationSample
   ObservationFrame
   ObservationHistorySnapshot

.. autoclass:: ObservationDescriptor
   :members:

.. autoclass:: ObservationSample
   :members:

.. autoclass:: ObservationFrame
   :members:

.. autoclass:: ObservationHistorySnapshot
   :members:

embodichain.lab.gym.utils.trajectory_state
------------------------------------------

Capture/restore helpers retain the standalone replay surface.
``export_observation_history`` combines numeric history with the observation
manager's schema for file output. Alias state views share the same owned tensor
snapshot. ``trajectory_observation_cfgs`` declares replay state fields as raw observation
functors, preserving full robot/mimic joint order, articulation root states and
rigid velocities. Declaration assembly performs no physical acquisition.
The standard environment recorder uses these functors and shares pose acquisition
with policy ``get_object_pose`` / ``get_rigid_object_pose`` within a boundary.
Particle adapters share the bounded media spool and preserve arena-local positions,
particle velocities and control-frame alignment. Recording admission remains host-owned.

.. currentmodule:: embodichain.lab.gym.utils.trajectory_state

.. autosummary::

   FluidTrajectoryRecorder
   FluidTrajectoryReader
   capture_trajectory_state
   restore_trajectory_state
   trajectory_observation_cfgs
   export_observation_history

.. autofunction:: trajectory_observation_cfgs

.. autofunction:: export_observation_history

.. autoclass:: FluidTrajectoryRecorder
   :members:

.. autoclass:: FluidTrajectoryReader
   :members:

embodichain.lab.scripts.analyze_workspace
-----------------------------------------

.. currentmodule:: embodichain.lab.scripts.analyze_workspace

.. autosummary::

   build_sim_cfg
   build_robot_cfg
   build_preset_robot_cfg
   build_analyzer_config
   preview_cache
   parse_args
   main
   cli

embodichain.lab.scripts.preview_asset
-------------------------------------

.. currentmodule:: embodichain.lab.scripts.preview_asset

.. autosummary::

   build_sim_cfg
   cli
   load_assets
   main
   preview

embodichain.lab.scripts.preview_joint_control
---------------------------------------------

.. currentmodule:: embodichain.lab.scripts.preview_joint_control

.. autosummary::

   ArticulationPreviewController

embodichain.lab.scripts.preview_lerobot_data
--------------------------------------------

.. currentmodule:: embodichain.lab.scripts.preview_lerobot_data

.. autosummary::

   EpisodePreview
   SegmentPreview
   build_episode_preview
   cli
   inspect_dataset
   main
   resolve_dataset_root

embodichain.lab.scripts.preview_material
----------------------------------------

.. currentmodule:: embodichain.lab.scripts.preview_material

Query the default catalog without loading simulation dependencies, or render
presets and parameter variants with fixed preview settings and managed cleanup.

.. autosummary::

   main
   cli

.. autofunction:: main

.. autofunction:: cli


embodichain.lab.scripts.preview_robot
-------------------------------------

.. currentmodule:: embodichain.lab.scripts.preview_robot

Load a catalog robot or a standalone configuration and run a native or Viser
preview with managed control-part Gizmos and optional joint controls.

.. autosummary::

   build_robot_cfg
   cli
   main

.. autofunction:: build_robot_cfg

.. autofunction:: cli

.. autofunction:: main


embodichain.lab.scripts.preview_scene
-------------------------------------

.. currentmodule:: embodichain.lab.scripts.preview_scene

Preview ordinary USD scenes through the Lab import owner. The default preserves
imported initial state without physics steps; explicit simulation, offscreen PNG
output and portable stage diagnostics share the same owned lifecycle.

.. autosummary::

   preview_scene

.. autofunction:: preview_scene


embodichain.lab.scripts.run_task
--------------------------------

.. currentmodule:: embodichain.lab.scripts.run_task

.. autosummary::

   cli
   generate_and_execute_action_list
   generate_function
   main
   preview

embodichain.lab.sim
-------------------

.. currentmodule:: embodichain.lab.sim

.. autosummary::

   VisualMaterialCfg
   VisualMaterial
   VisualMaterialInst
   ReuseSegmentState
   BatchEntity
   UsdImportResult
   SimulationManager
   SimulationManagerCfg
   SIM_CACHE_DIR
   MATERIAL_CACHE_DIR
   CONVEX_DECOMP_DIR
   REACHABLE_XPOS_DIR

embodichain.lab.sim.affordance
------------------------------

Import shared object interaction types, candidate sampling and initial articulation geometry.

.. currentmodule:: embodichain.lab.sim.affordance

.. autosummary::

   Affordance
   AntipodalAffordance
   AxisAlignAffordance
   OpenDoorAffordance
   SlideAffordance
   PressAffordance
   TwistAffordance
   InteractionPoints
   AssembleAffordance
   AffordancePoseCandidates
   AffordanceSample
   AffordanceSamplingContext
   ArticulationAffordanceGeometry
   ArticulationGeometryProvider
   ArticulationJointGeometry
   create_rigidized_articulation_antipodal_affordance
   sample_initial_articulation_geometry

embodichain.lab.sim.affordance.articulation_geometry
----------------------------------------------------

Read initial link meshes and joint kinematics for articulation affordances.

.. currentmodule:: embodichain.lab.sim.affordance.articulation_geometry

.. autosummary::

   ArticulationAffordanceGeometry
   ArticulationGeometryProvider
   ArticulationJointGeometry
   create_rigidized_articulation_antipodal_affordance
   sample_initial_articulation_geometry

embodichain.lab.sim.affordance.grasp.cache
------------------------------------------

Prepare physical labels for a mounted hand and query the matching cache during planning.

.. currentmodule:: embodichain.lab.sim.affordance.grasp.cache

.. autosummary::

   ValidatedGraspCache

embodichain.lab.sim.affordance.grasp.config
-------------------------------------------

Configure stable placements, candidate budgets and non-maximum suppression.

.. currentmodule:: embodichain.lab.sim.affordance.grasp.config

.. autosummary::

   GraspSamplingCfg

embodichain.lab.sim.affordance.grasp.grasp_validation
-----------------------------------------------------

Run independent grasp retention trials on a dynamic target in replicated physics arenas.

.. currentmodule:: embodichain.lab.sim.affordance.grasp.grasp_validation

.. autosummary::

   GraspValidator

.. autoclass:: GraspValidator
   :members: validate, drop_objects, restore_placement, close

embodichain.lab.sim.affordance.grasp.labeling
---------------------------------------------

Sample and validate grasp candidates, checkpoint trials and save their evidence.

.. currentmodule:: embodichain.lab.sim.affordance.grasp.labeling

.. autosummary::

   label_grasps

embodichain.lab.sim.affordance.grasp.visualization
--------------------------------------------------

Replay a deployment's cached grasps in one multi-camera validation batch per hand and target.

.. automodule:: embodichain.lab.sim.affordance.grasp.visualization
   :members: visualize_grasp_labels

.. autosummary::
   :nosignatures:

   visualize_grasp_labels

embodichain.lab.sim.affordance.interactions
-------------------------------------------

Describe object-local regions, contact points, axes and joint limits for interaction.

.. currentmodule:: embodichain.lab.sim.affordance.interactions

.. autosummary::

   Affordance
   AntipodalAffordance
   AxisAlignAffordance
   OpenDoorAffordance
   SlideAffordance
   PressAffordance
   TwistAffordance
   InteractionPoints
   AssembleAffordance

embodichain.lab.sim.affordance.sampling
---------------------------------------

Represent valid candidate poses and reproducible selections across independent scene rows.

.. currentmodule:: embodichain.lab.sim.affordance.sampling

.. autosummary::

   AffordancePoseCandidates
   AffordanceSample
   AffordanceSamplingContext

embodichain.lab.sim.atomic_skills
----------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills

.. autosummary::

   prepare_grasp_request
   SkillPlanningServices
   Affordance
   AffordancePoseCandidates
   AffordanceSample
   AffordanceSamplingContext
   AntipodalAffordance
   AssembleAffordance
   BUILTIN_SKILL_TYPES
   CoordinatedPickmentOptions
   CoordinatedPlacementOptions
   DynamicCollisionMode
   EntityState
   EffectVerifier
   GRASP_COMMAND
   HandOverOptions
   InteractionPoints
   MoveEndEffectorOptions
   MoveHeldObjectOptions
   MoveJointsOptions
   ObservedJointTrajectory
   ObservedJointTrajectorySource
   ObjectSkillGoal
   OPEN_COMMAND
   PickUpOptions
   PlaceOptions
   PoseGoalValue
   PushObject
   PushObjectGoal
   PushObjectOptions
   PushObjectToolCalibration
   RigidObjectSceneProvider
   RigidObjectSceneProviderCfg
   RunnerStepCallback
   SceneProvider
   SceneSnapshotSupplier

embodichain.lab.sim.atomic_skills.affordance
---------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.affordance

.. autosummary::

   Affordance
   AntipodalAffordance
   AxisAlignAffordance
   SlideAffordance
   PressAffordance
   TwistAffordance
   InteractionPoints
   AssembleAffordance

.. automodule:: embodichain.lab.sim.atomic_skills.affordance
   :members:
   :no-index:

embodichain.lab.sim.atomic_skills.affordance_sampling
-------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.affordance_sampling

.. autosummary::

   AffordancePoseCandidates
   AffordanceSample
   AffordanceSamplingContext

.. automodule:: embodichain.lab.sim.atomic_skills.affordance_sampling
   :members:
   :no-index:

embodichain.lab.sim.atomic_skills.bindings
-------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.bindings

.. autosummary::

   SkillBinding
   EndpointBinding
   JointPositionTarget
   RuntimeEndpointTarget

embodichain.lab.sim.atomic_skills.control
------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.control

.. autosummary::

   SkillControlOverrides
   ControlCommand
   ControlPartCommandProfile
   GRASP_COMMAND
   JointPositionCommand
   OPEN_COMMAND
   PARK_COMMAND

embodichain.lab.sim.atomic_skills.core
---------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.core

.. autosummary::

   AtomicSkill
   CompletePlanBuilder
   ObjectSemantics
   SkillDescriptor
   resolve_runtime_device

``SkillDescriptor.supports_segment_motion_recovery`` is derived from the real
Atomic override and cannot be supplied as a constructor or replace claim. Static
semantic preflight validates motion policy against this capability. Canonical
descriptor metadata omits false; enabled capabilities remain fingerprinted.

``CompletePlanBuilder`` keeps complete-request sampling, caller transforms and
final qualification inside the owning engine. A suffix preview retains the exact
observed robot, world stamp, scene, rows, root and binding owner while declaring
an independent occurrence and explicit preview role. Selected-candidate
finalization transforms once and cannot replace the logical recovery proposal.

.. autoclass:: CompletePlanBuilder
   :members:


embodichain.lab.sim.atomic_skills.effects
------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.effects

.. autosummary::

   StateDelta

embodichain.lab.sim.atomic_skills.engine
-----------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.engine

.. autosummary::

   AtomicSkillEngine

embodichain.lab.sim.atomic_skills.execution
--------------------------------------------

An explicit host lifecycle observes owned installed plans before dispatch. A
rejected installation blocks ticks and revisions until the runner completes its
ordinary safe stop and invalidates the lifecycle. Omission preserves execution.

.. currentmodule:: embodichain.lab.sim.atomic_skills.execution

.. autosummary::

   ExecutionEvent
   ExecutionEventKind
   ExecutionPlanAttempt
   ExecutionSession
   ExecutionStatus
   ExecutionTick

   ExecutionPlanLifecycle

embodichain.lab.sim.atomic_skills.verification
------------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.verification

.. autosummary::

   EffectExpectationResult
   EffectVerificationRequest
   EffectVerificationResult
   HeldObjectGuardRequest
   HeldObjectGuardResult
   PhaseEffectGateRequest
   PhaseEffectGateResult

embodichain.lab.sim.atomic_skills.goals
----------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.goals

.. autosummary::

   ObjectSkillGoal
   PoseGoalValue
   SceneEntityPose
   collect_scene_dependencies
   resolve_pose_goal
   validate_pose_goal
   validate_pose_tensor

.. automodule:: embodichain.lab.sim.atomic_skills.goals
   :members:
   :no-index:

embodichain.lab.sim.atomic_skills.invocation
---------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.invocation

.. autosummary::

   SkillInvocation
   SkillOptions
   GoalT
   OptionsT
   PhaseEffectGateRequirement
   ResolvedSkillRequest

embodichain.lab.sim.atomic_skills.plans
----------------------------------------

Qualification masks and immutable recovery proposals carry planned information.
A proposal identifies its invocation and plan, and is never a physical effect
or an automatic state commit. SkillPlan snapshots own these values.

.. currentmodule:: embodichain.lab.sim.atomic_skills.plans

.. autosummary::

   SkillPlan
   CompiledTrajectory
   EffectVerificationRequirement
   PlannerDiagnostics
   PlanningFailure
   TimedTrajectory
   TrajectorySegment
   normalize_success_mask

   PlanQualification
   PlanningRecoveryOutcome

embodichain.lab.sim.atomic_skills.policies
-------------------------------------------

PlanningRecovery is immutable finite scalar/tuple data for an exact skill and
revision. Descriptors validate supported concrete types during static preflight;
unimplemented source kinds remain rejected. PlanningBudget selects a complete
request ledger and optional cooperative wall deadline; nested calls retain the
parent ledger/deadline, while omission preserves ordinary planning.

Whole-action sample retries, per-segment retries and final emitted-speed gates
are independent explicit modes. Best-effort alternatives preserve declared
order, the source Torch-only stream boundary and original-plan exhaustion.
Segment recovery requires fixed-grid sequential IK; unsupported Atomic skills
reject it before request/provider preparation. Final speed rejection retains
its explicit hold or mask-only representation and cannot promote failed rows.

.. currentmodule:: embodichain.lab.sim.atomic_skills.policies

.. autosummary::

   DynamicCollisionMode
   MotionPolicy
   RecoveryPolicy

   PlanningRecovery
   PlanningBudget

embodichain.lab.sim.atomic_skills.primitives
---------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.primitives

.. autosummary::

   BUILTIN_SKILL_TYPES

embodichain.lab.sim.atomic_skills.primitives.pick_up
----------------------------------------------------

PickUp shares motion assembly between rigid-object pickup and contact-only
pickup. Contact goals require explicit physical verification and retain no
fixed object-to-tool relation.

.. currentmodule:: embodichain.lab.sim.atomic_skills.primitives.pick_up

.. autosummary::

   GraspGoal
   ContactGraspGoal
   PickUp
   PickUpOptions

embodichain.lab.sim.atomic_skills.requirements
-----------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.requirements

.. autosummary::

   BATCH_INVERSE_KINEMATICS_CAPABILITY
   CARTESIAN_POSE_CAPABILITY
   DisjointResourceSlots
   DisjointSlotEndpoints
   FORWARD_KINEMATICS_CAPABILITY
   GRASP_CAPABILITY
   INVERSE_KINEMATICS_CAPABILITY
   JOINT_POSITION_CAPABILITY
   SkillBindingContract
   SkillEndpointRequirement
   SkillResourceSlot

embodichain.lab.sim.atomic_skills.runner
-----------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.runner

.. autosummary::

   CommandAckStatus
   CommandAcknowledgement
   CommandDispatch
   CommandOperation
   CommandSink
   EffectVerifier
   ExecutionClock
   ExecutionRunner
   ExecutionRunnerCfg
   HeldObjectGuardVerifier
   MonotonicExecutionClock
   ObservationProvider
   PhaseEffectGateVerifier
   RunnerStatus
   RunnerStep
   RunnerStepCallback

embodichain.lab.sim.atomic_skills.runtime
------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.runtime

.. autosummary::

   SkillPlanningServices

embodichain.lab.sim.atomic_skills.runtime_commands
---------------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.runtime_commands

.. autosummary::

   EndpointCommand
   JointPositionPayload
   RuntimeCommandFrame
   RuntimeCommandPayload
   TimedCommandSequence

embodichain.lab.sim.atomic_skills.scene
----------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.scene

.. autosummary::

   SceneProvider

embodichain.lab.sim.atomic_skills.sim_adapter
----------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.sim_adapter

.. autosummary::

   create_rigidized_articulation_antipodal_semantics
   create_simulation_atomic_skill_engine
   RigidObjectSceneProvider
   RigidObjectSceneProviderCfg
   SceneEntity
   SceneSnapshotSupplier
   SimulationExecutionAdapter

embodichain.lab.sim.atomic_skills.state
----------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.state

.. autosummary::

   EntityState
   HeldObjectState
   PlanningContext
   RobotObservation
   SceneSnapshot
   TaskState

.. automodule:: embodichain.lab.sim.atomic_skills.state
   :members:
   :no-index:

embodichain.lab.sim.atomic_skills.trajectory_ops
-------------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.trajectory_ops

.. autosummary::

   axis_translation_keyframes
   build_joint_plan_states
   build_pose_plan_states
   interpolate_hand_qpos
   interpolate_joint_trajectory
   resolve_joint_target
   resolve_pose_target
   split_three_segments
   to_full_robot_trajectory
   translate_pose_world

embodichain.lab.sim.atomic_skills.transports
---------------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.transports

.. autosummary::

   EndpointCommandRouter
   EndpointCommandTransport

embodichain.lab.sim.diff
------------------------

Public differentiable simulation interfaces: Newton kinematics Warp bridges,
the read-only :class:`DifferentiableDynamicsView` handle for DexUni rigid-body
dynamics, and the managed CUDA 3D Gaussian Splatting differentiable capture
API.

.. currentmodule:: embodichain.lab.sim.diff

.. autosummary::

   DifferentiableDynamicsView
   GaussianAttributeOverride
   GaussianCameras
   GaussianCaptureBinding
   GaussianCaptureInputs
   GaussianPoseBinding
   NewtonStepFunc
   se3_exp
   tape_context

embodichain.lab.sim.diff.bridge
-------------------------------

.. currentmodule:: embodichain.lab.sim.diff.bridge

.. autosummary::

   NewtonStepFunc
   tape_context

embodichain.lab.sim.diff.dynamics_view
--------------------------------------

Read-only public view over DexUni differentiable rigid-body dynamics. Isolates
differentiable Gym tasks from private solver objects while preserving autograd
and CUDA-Graph compatibility.

.. currentmodule:: embodichain.lab.sim.diff.dynamics_view

.. autosummary::

   DifferentiableDynamicsView

.. autoclass:: DifferentiableDynamicsView
   :members:

embodichain.lab.sim.diff.gaussian_capture
-----------------------------------------

Public EmbodiChain wrappers for differentiable CUDA 3D Gaussian Splatting
capture and pose/appearance fitting. Accepts EmbodiChain
:class:`~embodichain.lab.sim.sensors.Camera` sensors, environment indices, and
:class:`~embodichain.lab.sim.objects.VisualObject` targets without exposing
internal DexSim capture types or private scene arena names.

.. currentmodule:: embodichain.lab.sim.diff.gaussian_capture

.. autosummary::

   GaussianAttributeOverride
   GaussianCameras
   GaussianCaptureBinding
   GaussianCaptureInputs
   GaussianPoseBinding
   se3_exp

.. autoclass:: GaussianCameras
   :members:

.. autoclass:: GaussianAttributeOverride
   :members:

.. autoclass:: GaussianCaptureInputs
   :members:

.. autoclass:: GaussianCaptureBinding
   :members:

.. autoclass:: GaussianPoseBinding
   :members:

.. autofunction:: se3_exp

embodichain.lab.sim.cfg.source
-------------------------------

USD source configuration identifies a file and an optional exact prim inside
that file. Source selection is independent of runtime identity, placement and
parent/link attachment. Supply it through ``source`` on a visual, rigid-object
or articulation configuration. Existing mesh and URDF file inputs remain
available; each asset has one file owner.

.. currentmodule:: embodichain.lab.sim.cfg.source

.. autosummary::

   UsdSourceCfg

.. autoclass:: UsdSourceCfg
   :members:

embodichain.lab.sim.cfg.visual_object
-------------------------------------

Render-only geometry or a USD source, and initial visual state.

.. currentmodule:: embodichain.lab.sim.cfg.visual_object

.. autosummary::

   VisualObjectCfg

embodichain.lab.sim.cfg.visuals
-------------------------------

Visual resources and owner-local composition are separate from physical
geometry. Gaussian settings require the qualified native Spawn/Scene APIs;
ordinary Mesh configurations remain compatible.

.. currentmodule:: embodichain.lab.sim.cfg.visuals

.. autosummary::

   GaussianSplatCfg
   VisualElementCfg
   GaussianRenderCfg

.. autoclass:: GaussianSplatCfg
   :members:

.. autoclass:: VisualElementCfg
   :members:

.. autoclass:: GaussianRenderCfg
   :members:

embodichain.lab.sim.diff.runtime
--------------------------------

.. currentmodule:: embodichain.lab.sim.diff.runtime

.. autosummary::

   NewtonDifferentiableRuntime

embodichain.lab.sim.objects.articulation
----------------------------------------

.. currentmodule:: embodichain.lab.sim.objects.articulation

.. autosummary::

   ArticulationData
   Articulation
   ArticulationJointKinematics


embodichain.lab.sim.objects.constraint
--------------------------------------

.. currentmodule:: embodichain.lab.sim.objects.constraint

.. autosummary::

   RigidConstraint
   RigidConstraintData

embodichain.lab.sim.objects.gizmo
---------------------------------

.. currentmodule:: embodichain.lab.sim.objects.gizmo

Native robot targets use DexSim's controller with Newton IK by default.
Set ``GizmoCfg.ik_solver="embodichain"`` to reuse the robot control part's
configured solver, including PinkSolver; Viser uses the same solver adapter.

.. autosummary::

   Gizmo
   GizmoCfg
   create_robot_ik_gizmo_controller

embodichain.lab.sim.objects.rigid_object
----------------------------------------

.. currentmodule:: embodichain.lab.sim.objects.rigid_object

.. autosummary::

   CollisionShapeDesc
   RigidBodyData
   RigidObject
   RigidObjectCfg

embodichain.lab.sim.objects.rigid_object_group
----------------------------------------------

.. currentmodule:: embodichain.lab.sim.objects.rigid_object_group

.. autosummary::

   RigidBodyGroupData
   RigidObjectGroup
   RigidObjectGroupCfg

embodichain.lab.sim.objects.robot
---------------------------------

.. currentmodule:: embodichain.lab.sim.objects.robot

.. autosummary::

   ControlGroup
   Robot


embodichain.lab.sim.objects.visual_object
-----------------------------------------

Batched render-only objects provide pose, visibility and material-assignment operations without physical buffers or collision APIs.

.. currentmodule:: embodichain.lab.sim.objects.visual_object

.. autosummary::

   VisualObject
   VisualObjectCfg

embodichain.lab.sim.physics
---------------------------

Manager-level physics backend selection and lifecycle contracts for the
Default and Newton implementations integrated through DexSim.

.. currentmodule:: embodichain.lab.sim.physics

.. autosummary::

   PhysicsBackend
   DefaultPhysicsBackend
   NewtonPhysicsBackend
   make_physics_backend

embodichain.lab.sim.physics.base
--------------------------------

.. currentmodule:: embodichain.lab.sim.physics.base

.. autosummary::

   PhysicsBackend

embodichain.lab.sim.physics.default
-----------------------------------

.. currentmodule:: embodichain.lab.sim.physics.default

.. autosummary::

   DefaultPhysicsBackend

embodichain.lab.sim.physics.newton
----------------------------------

.. currentmodule:: embodichain.lab.sim.physics.newton

.. autosummary::

   NewtonPhysicsBackend

embodichain.lab.sim.motion.planners.base_planner
------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.planners.base_planner

.. autosummary::

   BasePlannerCfg
   CollisionWorldInfo
   PlanOptions
   BasePlanner
   validate_plan_options

embodichain.lab.sim.motion.planners.curobo.curobo_planner
---------------------------------------------------------

Pose path criteria use serializable position/rotation projectors with independent
scales and physical tolerances. ``CuroboPoseConstraintCfg.linear_motion()`` builds
the same configuration as a convenience preset; native objects remain owned by
the planner runtime and terminal goals remain waypoint-owned.

.. currentmodule:: embodichain.lab.sim.motion.planners.curobo.curobo_planner

.. autosummary::

   CuroboAutoGenCfg
   CuroboPoseConstraintCfg
   CuroboPlanOptions
   CuroboPlanner
   CuroboPlannerCfg
   CuroboWorldCfg

embodichain.lab.sim.motion.planners.curobo.curobo_yaml
------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.planners.curobo.curobo_yaml

.. autosummary::

   generate_curobo_robot_yaml
   generate_curobo_world_scene
   visualize_curobo_collision_models
   visualize_curobo_robot_collision_model
   visualize_curobo_world_collision_model

embodichain.planner_registry
----------------------------

.. currentmodule:: embodichain.planner_registry

The shared, simulator-free factory registry serves MotionGenerator, Task Program
and optional neural providers. Explicit registrations take precedence over
installed ``embodichain.neural_providers`` entry points. The official extensions
register ``nmg``. Discovery lists provider names without loading model code.
Missing or ambiguous providers raise an error when requested.

.. autosummary::

   register_planner_type
   planner_type_names
   resolve_planner_type
   register_neural_provider
   create_neural_provider
   neural_provider_names

.. autofunction:: register_planner_type

.. autofunction:: planner_type_names

.. autofunction:: resolve_planner_type

.. autofunction:: register_neural_provider

.. autofunction:: create_neural_provider

.. autofunction:: neural_provider_names

embodichain.lab.sim.motion.planners.neural_planner
--------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.planners.neural_planner

.. autosummary::

   NeuralPlanner
   NeuralPlannerCfg
   NeuralPlanOptions

embodichain.lab.sim.motion.planners.bezier
------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.planners.bezier

Differentiable quadratic and quintic Bézier geometry, including
HolisticMotion-compatible waypoint blending and path-constraint projection.
Use ``BezierPath.parameter_at_arc_length(distance)`` to convert a scalar
time law's geometric distances to polynomial parameters. Reuse those parameters
for ``evaluate``, ``arc_tangent``, and ``arc_curvature``; normalized arc length
is generally different from the Bézier parameter. Lookup accuracy is controlled
by ``table_count`` independently of the output sample count.

.. autosummary::

   BezierPath
   bezier_arc_length
   bezier_derivative
   bezier_evaluate
   sample_bezier_path

.. automethod:: BezierPath.parameter_at_arc_length

embodichain.lab.sim.motion.planners.toppra_planner
--------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.planners.toppra_planner

Time-optimal joint-path parameterization. The planner solves timing for
waypoint input; :func:`retime_joint_paths` applies the same parameterization to
paths another planner already produced, such as a closed-loop policy rollout
whose samples carry only nominal timing.

.. autosummary::

   ToppraPlanner
   ToppraPlannerCfg
   ToppraPlanOptions
   retime_joint_paths

embodichain.lab.sim.motion.planners.se3
---------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.planners.se3

SE(3) screw interpolation and constrained Cartesian line trajectories with
explicit twist, acceleration, jerk, and timing outputs.

.. autosummary::

   SE3LineResult
   plan_se3_line

embodichain.lab.sim.motion.planners.trapezoidal_planner
-------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.planners.trapezoidal_planner

.. autosummary::

   TrapezoidalPlanOptions
   TrapezoidalPlanner
   TrapezoidalPlannerCfg

embodichain.utils.warp.kinematics.trapezoidal_warp
--------------------------------------------------

.. currentmodule:: embodichain.utils.warp.kinematics.trapezoidal_warp

Warp-accelerated helpers construct scalar trapezoidal or Double-S motion
profiles and compose their sampled path derivatives into batched joint-space
trajectories.

.. autosummary::

   build_profile_warp
   compose_profile_samples_warp

embodichain.lab.sim.motion.planners.utils
-----------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.planners.utils

.. autosummary::

   TrajectorySampleMethod
   MovePart
   MoveType
   PlanState
   PlanResult
   RejectedMotionCandidate
   MotionRecoveryTrace
   normalize_success_mask
   calculate_point_allocations
   interpolate_xpos
   interpolate_xpos_batched

embodichain.lab.sim.robots.dual_arm
-----------------------------------

.. currentmodule:: embodichain.lab.sim.robots.dual_arm

.. autosummary::

   DualArmRobotCfg
   build_dual_arm_cfg
   resolve_mounts

embodichain.lab.sim.sensors.camera
----------------------------------

.. currentmodule:: embodichain.lab.sim.sensors.camera

.. autosummary::

   Camera
   CameraCfg

embodichain.lab.sim.sensors.contact
-----------------------------------

.. currentmodule:: embodichain.lab.sim.sensors.contact

.. autosummary::

   ContactPermissionChecker

embodichain.lab.sim.sensors.contact.permissions
-----------------------------------------------

.. currentmodule:: embodichain.lab.sim.sensors.contact.permissions

Check complete native contact buffers against explicit actor/frame permissions.
The host chooses the original physical sampling rate; unavailable impulse,
unknown actors and dropped evidence cannot pass. Results are owned device-side
row summaries, suitable for every-substep observers without Python contact lists.

.. autosummary::

   ContactPermissionChecker

.. autoclass:: ContactPermissionChecker
   :members:

embodichain.lab.sim.sensors.contact.sensor
------------------------------------------

.. currentmodule:: embodichain.lab.sim.sensors.contact.sensor

.. autosummary::

   ArticulationContactFilterCfg
   ContactSensor
   ContactSensorCfg

embodichain.lab.sim.sensors.stereo
----------------------------------

.. currentmodule:: embodichain.lab.sim.sensors.stereo

Stereo cameras share an environment-level pose and ground visibility policy
across both eyes. ``PairCameraView`` forwards those operations to the borrowed
native views; ``StereoCamera`` owns their sensor lifecycle and image buffers.

.. autosummary::

   StereoCamera
   StereoCameraCfg
   PairCameraView

embodichain.lab.sim.sim_manager
-------------------------------

.. currentmodule:: embodichain.lab.sim.sim_manager

.. autosummary::

   SIM_CACHE_DIR
   MATERIAL_CACHE_DIR
   CONVEX_DECOMP_DIR
   REACHABLE_XPOS_DIR

embodichain.lab.task_program.semantics.calls
------------------------------------------------

.. currentmodule:: embodichain.lab.task_program.semantics.calls

.. autosummary::

   DeclarativeValue
   HandOver
   Pick
   Place
   PlaceRelationTarget
   RegisteredSemanticCall
   SemanticCallCatalog
   SemanticCallDescriptor
   SemanticCallSpec
   SemanticPose
   builtin_semantic_call_catalog

.. automodule:: embodichain.lab.task_program.semantics.calls
   :members:
   :no-index:

embodichain.lab.task_program.semantics.integration
------------------------------------------------------

.. currentmodule:: embodichain.lab.task_program.semantics.integration

.. autosummary::

   BoundSemanticCall
   LinkedSemanticCall
   PathPart
   SceneEntityManifest
   SceneManifest
   SemanticDiagnostic
   SemanticIntegrationManifest
   SemanticValidationError

.. automodule:: embodichain.lab.task_program.semantics.integration
   :members:
   :no-index:

embodichain.lab.task_program.semantics.effects
--------------------------------------------------

.. automodule:: embodichain.lab.task_program.semantics.effects
   :members:
   :no-index:

embodichain.lab.task_program.semantics.evidence
---------------------------------------------------

.. automodule:: embodichain.lab.task_program.semantics.evidence
   :members:
   :no-index:

embodichain.lab.task_program.semantics.profiles
---------------------------------------------------

.. currentmodule:: embodichain.lab.task_program.semantics.profiles

.. autosummary::

   AmbiguousSkillBindingError
   BoundRobotSkillProfile
   ControlPartEndpoint
   ControlPartEndpointAdapter
   EffectAssurance
   EndpointResolution
   ProfileValidationError
   ResourceEndpoint
   ResourceEndpointAdapter
   ResolvedRobotResource
   ResolvedResourceEndpoint
   ResolvedSkillBinding
   ResourceBinding
   ResourceClaim
   RobotResource
   RobotSkillProfile
   SkillPolicyPreset
   UnsupportedSkillError
   WorkflowRecoveryPolicy

embodichain.lab.task_program.semantics.scene
------------------------------------------------

.. currentmodule:: embodichain.lab.task_program.semantics.scene

.. autosummary::

   AmbiguousSceneAffordanceError
   GRASP_AFFORDANCE_CAPABILITY
   PLACE_IN_AFFORDANCE_CAPABILITY
   PLACE_ON_AFFORDANCE_CAPABILITY
   RegistrySceneProvider
   SceneAffordanceRef
   SceneArticulationRef
   SceneCollisionRole
   SceneCollisionWorldMode
   SceneDynamics
   SceneEntityRef
   SceneEntityMetadata
   SceneEntityRegistration
   SceneEntityStateProvider
   SceneGeometryProvider
   SceneLinkRef
   SceneObjectRef
   SceneRegistry
   UnsupportedSceneAffordanceError

.. automodule:: embodichain.lab.task_program.semantics.scene
   :members:
   :no-index:

embodichain.lab.sim.motion.solvers.base_solver
----------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.solvers.base_solver

Shared solver configuration and runtime contracts for IK, FK, joint limits,
and optional continuous batch IK. Continuous selection defaults to unsupported;
implementations opt in through ``supports_continuous_batch_ik`` and implement
the protected ``_select_continuous_ik_path`` hook for batched candidates.

.. autosummary::

   BaseSolver
   SolverCfg

embodichain.lab.sim.motion.solvers.neural_ik_solver
---------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.solvers.neural_ik_solver

.. autosummary::

   NeuralIKSolverCfg
   NeuralIKSolver

embodichain.lab.sim.motion.solvers.null_space_posture_task
----------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.solvers.null_space_posture_task

.. autosummary::

   NullSpacePostureTask

embodichain.lab.sim.motion.solvers.opw_solver
---------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.solvers.opw_solver

Configuration and runtime solver for analytic OPW forward and inverse
kinematics of compatible six-axis manipulators.

.. autosummary::

   OPWSolver
   OPWSolverCfg

embodichain.lab.sim.motion.solvers.pink_solver
----------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.solvers.pink_solver

.. autosummary::

   PinkSolver
   PinkSolverCfg

embodichain.lab.sim.motion.solvers.srs_solver
---------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.solvers.srs_solver

.. autosummary::

   SRSSolver
   SRSSolverCfg

embodichain.lab.sim.spawn
-------------------------

Translation boundary from EmbodiChain object configs and singleton USD assets
into DexSim Spawn descriptors.

.. currentmodule:: embodichain.lab.sim.spawn

.. autosummary::

   articulation_desc_from_cfg
   articulation_desc_from_usd
   rigid_desc_from_cfg
   visual_desc_from_cfg
   rigid_desc_from_usd
   visual_desc_from_usd
   surface_deformable_desc_from_cfg
   volume_deformable_desc_from_cfg

embodichain.lab.sim.spawn.descriptors
-------------------------------------

.. currentmodule:: embodichain.lab.sim.spawn.descriptors

.. autosummary::

   articulation_desc_from_cfg
   configure_articulation_desc
   rigid_desc_from_cfg
   visual_desc_from_cfg
   cable_desc_from_cfg
   surface_deformable_desc_from_cfg
   volume_deformable_desc_from_cfg

embodichain.lab.sim.spawn.scene
-------------------------------

.. currentmodule:: embodichain.lab.sim.spawn.scene

.. autosummary::

   SpawnScene

embodichain.lab.sim.spawn.source
--------------------------------

.. currentmodule:: embodichain.lab.sim.spawn.source

.. autosummary::

   resolve_articulation_source

embodichain.lab.sim.spawn.usd
-----------------------------

.. currentmodule:: embodichain.lab.sim.spawn.usd

.. autosummary::

   articulation_desc_from_usd
   rigid_desc_from_usd
   visual_desc_from_usd

embodichain.lab.sim.spawn.usd_result
-------------------------------------

.. currentmodule:: embodichain.lab.sim.spawn.usd_result

USD import results retain stable source keys for declared facades and logical
resource UIDs. A unique source keeps its prim path as its key. If one prim emits
several resources, keys append ``#0``, ``#1``, and so on in parser order;
``resource_source_paths`` maps each key back to its exact source prim path.
The UID, type and source-path maps use the same keys, independently of namespace
and runtime UID changes. Results share the manager's ``prepare()`` lifecycle and
do not own another object registry or native-resource lifetime.

.. autosummary::

   UsdImportResult

embodichain.lab.sim.utility.dynamic_pybind
------------------------------------------

Install the projective UV helper on DexSim render bodies. The helper projects
vertices across mesh segments and adapts UV storage to the installed DexSim
binding before writing each segment.

.. currentmodule:: embodichain.lab.sim.utility.dynamic_pybind

.. autosummary::

   set_projective_uv
   init_dynamic_pybind

embodichain.lab.sim.utility.render_utils
----------------------------------------

.. currentmodule:: embodichain.lab.sim.utility.render_utils

.. autosummary::

   select_default_renderer

embodichain.lab.sim.motion.workspace.caches.cache_utils
-------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.caches.cache_utils

.. autosummary::

   clean_all_sessions
   clean_session
   format_size
   get_cache_root
   get_dir_size
   list_sessions
   main
   show_session_info
   show_total_size

embodichain.lab.sim.motion.workspace.caches.results_cache
---------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.caches.results_cache

.. autosummary::

   DEFAULT_RESULTS_CACHE_DIR
   ResultsCache
   compute_cache_key
   serialize_results
   deserialize_results

embodichain.lab.sim.motion.workspace.constraints.base_constraint
----------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.constraints.base_constraint

.. autosummary::

   IConstraintChecker
   BaseConstraintChecker

embodichain.lab.sim.motion.workspace.constraints.workspace_constraint
---------------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.constraints.workspace_constraint

.. autosummary::

   WorkspaceConstraintChecker

embodichain.lab.sim.motion.workspace.samplers.base_sampler
----------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.samplers.base_sampler

.. autosummary::

   ISampler
   BaseSampler

embodichain.lab.sim.motion.workspace.samplers.gaussian_sampler
--------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.samplers.gaussian_sampler

.. autosummary::

   GaussianSampler

embodichain.lab.sim.motion.workspace.samplers.halton_sampler
------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.samplers.halton_sampler

.. autosummary::

   HaltonSampler

embodichain.lab.sim.motion.workspace.samplers.importance_sampler
----------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.samplers.importance_sampler

.. autosummary::

   ImportanceSampler

embodichain.lab.sim.motion.workspace.samplers.iniform_sampler
-------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.samplers.iniform_sampler

.. autosummary::

   UniformSampler

embodichain.lab.sim.motion.workspace.samplers.lhs_sampler
---------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.samplers.lhs_sampler

.. autosummary::

   LatinHypercubeSampler

embodichain.lab.sim.motion.workspace.samplers.random_sampler
------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.samplers.random_sampler

.. autosummary::

   RandomSampler

embodichain.lab.sim.motion.workspace.samplers.sobol_sampler
-----------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.samplers.sobol_sampler

.. autosummary::

   SobolSampler

embodichain.lab.sim.motion.workspace.visualizers.axis_visualizer
----------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.visualizers.axis_visualizer

.. autosummary::

   AxisVisualizer

embodichain.lab.sim.motion.workspace.visualizers.base_visualizer
----------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.visualizers.base_visualizer

.. autosummary::

   IVisualizer
   BaseVisualizer

embodichain.lab.sim.motion.workspace.visualizers.manipulability_visualizer
---------------------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.visualizers.manipulability_visualizer

.. autosummary::

   ManipulabilityColorCfg
   ManipulabilityPointSet
   ManipulabilityNormalization
   ManipulabilityColorMapping
   InspectionSelection
   PointInspection
   ManipulabilityVisualizer
   align_manipulability_scores
   normalize_manipulability
   map_manipulability_colors
   select_inspection_indices
   inspect_points
   translational_manipulability_ellipsoid
   ellipsoid_surface

embodichain.lab.sim.motion.workspace.visualizers.point_cloud_visualizer
-----------------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.visualizers.point_cloud_visualizer

.. autosummary::

   PointCloudVisualizer

embodichain.lab.sim.motion.workspace.visualizers.sphere_visualizer
------------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.visualizers.sphere_visualizer

.. autosummary::

   SphereVisualizer

embodichain.lab.sim.motion.workspace.visualizers.visualizer_factory
-------------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.visualizers.visualizer_factory

.. autosummary::

   VisualizerFactory
   create_visualizer

embodichain.lab.sim.motion.workspace.visualizers.voxel_visualizer
-----------------------------------------------------------------

.. currentmodule:: embodichain.lab.sim.motion.workspace.visualizers.voxel_visualizer

.. autosummary::

   VoxelVisualizer

embodichain.lab.visualization.backends
--------------------------------------

.. currentmodule:: embodichain.lab.visualization.backends

.. autosummary::

   VisualizationBackend
   ViserBackend

embodichain.lab.visualization.backends.base
-------------------------------------------

.. currentmodule:: embodichain.lab.visualization.backends.base

.. autosummary::

   VisualizationBackend

embodichain.lab.visualization.backends.viser
--------------------------------------------

.. currentmodule:: embodichain.lab.visualization.backends.viser

.. autosummary::

   ViserBackend

embodichain.lab.visualization.cfg
---------------------------------

.. currentmodule:: embodichain.lab.visualization.cfg

.. autosummary::

   VisualizationCfg
   ViserServerCfg

embodichain.lab.visualization.cli
---------------------------------

.. currentmodule:: embodichain.lab.visualization.cli

.. autosummary::

   add_viser_args_to_parser
   visualization_cfg_from_args

embodichain.lab.visualization.picker
------------------------------------

.. currentmodule:: embodichain.lab.visualization.picker

Browser picking caches triangle geometry and returns the closest node hit by
a world-space ray. The Viser worker pairs this geometry with poses from the
same scene revision before producing a pick command.

.. autosummary::

   ScenePicker

.. autoclass:: ScenePicker
   :members:

embodichain.lab.visualization.protocol
--------------------------------------

.. currentmodule:: embodichain.lab.visualization.protocol

.. autosummary::

   SCHEMA_VERSION
   CameraImage
   CameraImageFrame
   CameraSpec
   DynamicMeshUpdate
   FrameOverlay
   GizmoCommand
   GizmoSpec
   GizmoState
   JointControlCommand
   JointControlProvider
   JointControlSpec
   JointControlState
   MeshGeometry
   MeshMarkerOverlay
   PickCommand
   PointCloudOverlay
   SceneFrame
   SceneManifest
   SceneNode
   SceneOverlays
   TargetOverlay
   TrajectoryOverlay
   estimate_camera_image_frame_bytes
   estimate_frame_bytes
   estimate_manifest_bytes
   pose_to_position_wxyz

embodichain.lab.visualization.markers
-------------------------------------

Render-only marker groups share validated geometry and instance state between
native simulation windows and browser visualization.

.. currentmodule:: embodichain.lab.visualization.markers

.. autosummary::

   MarkerGroupCfg
   MarkerPrototypeCfg
   MarkerGroup

   MarkerFramePublisher

embodichain.lab.visualization.markers.cfg
-----------------------------------------

.. currentmodule:: embodichain.lab.visualization.markers.cfg

.. autosummary::

   MarkerPrototypeCfg
   MarkerGroupCfg

embodichain.lab.visualization.markers.frame
-------------------------------------------

The frame publisher stages multiple marker groups and submits one native visual
batch. Hidden instances retain their resources and actual visibility; later
frames transform only visible instances. Publishing never advances physics.

.. currentmodule:: embodichain.lab.visualization.markers.frame

.. autosummary::

   MarkerFramePublisher

.. autoclass:: MarkerFramePublisher
   :members:

embodichain.lab.visualization.markers.group
-------------------------------------------

.. currentmodule:: embodichain.lab.visualization.markers.group

.. autosummary::

   MarkerGroup

embodichain.lab.visualization.runtime
-------------------------------------

.. currentmodule:: embodichain.lab.visualization.runtime

.. autosummary::

   GizmoCommandQueue
   JointControlCommandQueue
   LatestFrameQueue
   RuntimeHealth
   RuntimeStats
   VisualizationRuntime

embodichain.lab.visualization.scene_exporter
--------------------------------------------

.. currentmodule:: embodichain.lab.visualization.scene_exporter

.. autosummary::

   CameraImageCaptureResult
   CaptureResult
   SceneExporter
   mesh_geometry_id
   safe_path_component

embodichain.learning.inference
------------------------------

Execute a validated ONNX or torch.export graph with named tensor inputs and
outputs. ``TensorSignature`` declares names, dtypes and shapes including
shared symbolic dimensions. The executor validates these against the artifact
and each call. For ONNX, omitting the signature reads it from the loaded graph.
Check the resulting signature against your policy before issuing commands.
PT2 requires an explicit signature. Use ``run_numpy()`` for named arrays on CPU
and tensor calls for CUDA or differentiable PT2 execution.

The model adapter owns observations, normalization and action
scaling. A recurrent locomotion policy can pass hidden states as named
tensors and retain the returned states until the next control tick. Reset
these states at episode boundaries. TorchScript modules and training
checkpoints use their own loaders.

Outputs own storage and remain valid across later calls. ONNX inference does
not provide autograd; PT2 execution preserves Torch's graph for supported
operators. ``GraphCapabilities`` exposes the selected device, signatures' names,
batch restrictions and gradient/ownership behavior. CUDA ONNX binds its compute
stream at construction and establishes dependencies with each caller's current
stream. Inputs must already be ready on that caller stream. Because ``.pt2``
loading relies on ``torch.export.load`` (which may invoke Python ``pickle``
deserialization), only trusted ``.pt2`` artifacts should be executed and
``expected_sha256`` can verify in-memory bytes before deserialization.

.. currentmodule:: embodichain.learning.inference

.. autosummary::

   TensorGraphExecutor
   GraphCapabilities
   TensorSignature
   TensorSpec

.. autoclass:: TensorGraphExecutor
   :members:

.. autoclass:: GraphCapabilities
   :members:

.. autoclass:: TensorSignature

.. autoclass:: TensorSpec


embodichain.learning.inference.executor
---------------------------------------

.. currentmodule:: embodichain.learning.inference.executor

.. autosummary::

   TensorGraphExecutor


embodichain.learning.inference.neural_planning
----------------------------------------------

.. currentmodule:: embodichain.learning.inference.neural_planning

Physical tensor contracts for registered neural planning providers. Requests
carry explicit scene-row identities, synchronized groups and injected FK.
Providers own model semantics and task progression. Model capabilities
separate complete goal capacity from visible window capacity and expose batch
limits. Scene bindings name joints and links, while trajectory options select
nominal sampling or arrival-preserving retiming.

.. autosummary::

   NeuralModelSpec
   NeuralSceneBinding
   NeuralTrajectoryOptions
   NeuralPlanRequest
   NeuralPlanOutput
   NeuralPlanningProvider

.. autoclass:: NeuralModelSpec
   :members:
   :exclude-members: __init__

.. autoclass:: NeuralSceneBinding
   :members:
   :exclude-members: __init__

.. autoclass:: NeuralTrajectoryOptions
   :members:
   :exclude-members: __init__

.. autoclass:: NeuralPlanRequest
   :members:
   :exclude-members: __init__

.. autoclass:: NeuralPlanOutput
   :members:
   :exclude-members: __init__

.. autoclass:: NeuralPlanningProvider
   :members:
   :exclude-members: __init__

embodichain.learning.inference.types
------------------------------------

.. currentmodule:: embodichain.learning.inference.types

.. autosummary::

   TensorSpec
   TensorSignature
   GraphCapabilities


embodichain.learning.rl.algo.apg
--------------------------------

.. currentmodule:: embodichain.learning.rl.algo.apg

.. autosummary::

   APG
   APGCfg
   complete_discounted_return
   segmented_discounted_return

embodichain.learning.rl.algo.apg_actor_critic
---------------------------------------------

.. currentmodule:: embodichain.learning.rl.algo.apg_actor_critic

Short differentiable trajectories use terminal values for actor optimization
and detached lambda returns for critic regression. Actor and critic optimizers
retain separate state in checkpoints.

.. autosummary::

   APGActorCritic
   APGActorCriticCfg
   differentiable_lambda_returns

embodichain.learning.rl.algo.base
---------------------------------

.. currentmodule:: embodichain.learning.rl.algo.base

.. autosummary::

   BaseAlgorithm
   RolloutKind

embodichain.learning.rl.algo.common
-----------------------------------

.. currentmodule:: embodichain.learning.rl.algo.common

.. autosummary::

   compute_gae

embodichain.learning.rl.algo.grpo
---------------------------------

.. currentmodule:: embodichain.learning.rl.algo.grpo

.. autosummary::

   GRPO
   GRPOCfg

embodichain.learning.rl.algo.hybrid_apg
---------------------------------------

.. currentmodule:: embodichain.learning.rl.algo.hybrid_apg

Update-level hybrid first-order APG + zero-order PPO actor-critic over
differentiable rollouts with a shared TD(lambda) critic and separate FO/PPO
actor optimizers.

.. autosummary::

   HybridAPGActorCritic
   HybridAPGActorCriticCfg

embodichain.learning.rl.algo.ppo
--------------------------------

.. currentmodule:: embodichain.learning.rl.algo.ppo

.. autosummary::

   PPO
   PPOCfg
   clipped_policy_loss

embodichain.learning.rl.collector.base
--------------------------------------

.. currentmodule:: embodichain.learning.rl.collector.base

.. autosummary::

   BaseCollector

embodichain.learning.rl.collector.differentiable
------------------------------------------------

.. currentmodule:: embodichain.learning.rl.collector.differentiable

.. autosummary::

   DifferentiableCollector
   DifferentiableRollout
   DifferentiableTransition

embodichain.learning.rl.collector.sync_collector
------------------------------------------------

.. currentmodule:: embodichain.learning.rl.collector.sync_collector

.. autosummary::

   SyncCollector

embodichain.learning.rl.experimental.newton
-------------------------------------------

.. currentmodule:: embodichain.learning.rl.experimental.newton

.. autosummary::

   NewtonPlanarReachEnv
   NewtonPlanarReachEnvCfg

embodichain.learning.rl.experimental.newton.planar_reach
--------------------------------------------------------

.. currentmodule:: embodichain.learning.rl.experimental.newton.planar_reach

.. autosummary::

   NewtonPlanarReachEnv
   NewtonPlanarReachEnvCfg

embodichain.learning.rl.experimental.newton.train_planar_reach
--------------------------------------------------------------

.. currentmodule:: embodichain.learning.rl.experimental.newton.train_planar_reach

.. autosummary::

   NewtonPlanarReachTrainingCfg
   train_planar_reach

embodichain.learning.rl.gradients
---------------------------------

Row-wise action-adjoint clipping and its rollout-level diagnostics.

.. currentmodule:: embodichain.learning.rl.gradients

.. autosummary::

   BatchedGradientNormStats
   clip_batched_gradient_norm

embodichain.learning.rl.policies.actor_critic
---------------------------------------------

.. currentmodule:: embodichain.learning.rl.policies.actor_critic

.. autosummary::

   ActorCritic

embodichain.learning.rl.policies.actor_only
-------------------------------------------

.. currentmodule:: embodichain.learning.rl.policies.actor_only

.. autosummary::

   ActorOnly

embodichain.learning.rl.policies.policy
---------------------------------------

.. currentmodule:: embodichain.learning.rl.policies.policy

.. autosummary::

   Policy

embodichain.learning.rl.normalization
-------------------------------------

.. currentmodule:: embodichain.learning.rl.normalization

.. autosummary::

   RunningObservationNormalizer

embodichain.learning.rl.utils.optimizer
---------------------------------------

.. currentmodule:: embodichain.learning.rl.utils.optimizer

.. autosummary::

   bind_scheduler_horizon
   build_lr_scheduler
   build_optimizer
   coerce_lr_scheduler_cfg
   coerce_optimizer_cfg
   get_registered_lr_scheduler_names
   get_registered_optimizer_names
   scheduler_needs_horizon

embodichain.toolkits.acd
------------------------

.. currentmodule:: embodichain.toolkits.acd

.. autosummary::

   CollisionOptimizationResult
   URDFCollisionOptimizeCfg
   URDFModifider
   generate_urdf_collision_convexes

embodichain.toolkits.acd.cli
----------------------------

.. currentmodule:: embodichain.toolkits.acd.cli

.. autosummary::

   main

embodichain.toolkits.acd.urdf_modifider
---------------------------------------

.. currentmodule:: embodichain.toolkits.acd.urdf_modifider

.. autosummary::

   CollisionOptimizationResult
   URDFCollisionOptimizeCfg
   URDFModifider
   generate_urdf_collision_convexes

embodichain.toolkits.graspkit.pg_grasp.antipodal_sampler
--------------------------------------------------------

.. currentmodule:: embodichain.toolkits.graspkit.pg_grasp.antipodal_sampler

.. autosummary::

   AntipodalSamplerCfg
   AntipodalSampler

embodichain.toolkits.graspkit.pg_grasp.collision_checker
--------------------------------------------------------

.. currentmodule:: embodichain.toolkits.graspkit.pg_grasp.collision_checker

.. autosummary::

   ConvexCollisionCheckerCfg
   ConvexCollisionChecker

embodichain.toolkits.graspkit.pg_grasp.fixed_geometry
-----------------------------------------------------

.. currentmodule:: embodichain.toolkits.graspkit.pg_grasp.fixed_geometry

.. autosummary::

   FixedGripperCollisionGeometry

embodichain.toolkits.graspkit.pg_grasp.gripper_collision_checker
----------------------------------------------------------------

.. currentmodule:: embodichain.toolkits.graspkit.pg_grasp.gripper_collision_checker

.. autosummary::

   GripperCollisionCfg
   GripperCollisionChecker

embodichain.lab.sim.utility.gripper_geometry
---------------------------------------------------

Resolve source geometry and project numerical generator inputs at the Sim boundary.

.. currentmodule:: embodichain.lab.sim.utility.gripper_geometry

.. autosummary::
   :nosignatures:

   GripperOpeningCalibration
   calibrate_gripper_opening
   build_gripper_collision_geometry
   build_gripper_closing_geometry
   grasp_generator_parameters

.. autoclass:: GripperOpeningCalibration
   :members:

.. autofunction:: calibrate_gripper_opening

.. autofunction:: build_gripper_collision_geometry

.. autofunction:: build_gripper_closing_geometry

.. autofunction:: grasp_generator_parameters

embodichain.lab.scripts.annotate_grasp
----------------------------------------------------

.. currentmodule:: embodichain.lab.scripts.annotate_grasp

.. autosummary::

   cli

embodichain.lab.scripts.label_grasps
------------------------------------

Generate object-local parallel-jaw grasps and record candidates that pass
physical validation from a sampled resting placement.

.. currentmodule:: embodichain.lab.scripts.label_grasps

.. autofunction:: cli

embodichain.toolkits.urdf_assembly.component
--------------------------------------------

.. currentmodule:: embodichain.toolkits.urdf_assembly.component

.. autosummary::

   ComponentRegistry
   URDFComponent
   URDFComponentManager

embodichain.toolkits.urdf_assembly.connection
---------------------------------------------

.. currentmodule:: embodichain.toolkits.urdf_assembly.connection

.. autosummary::

   URDFConnectionManager

embodichain.toolkits.urdf_assembly.file_writer
----------------------------------------------

.. currentmodule:: embodichain.toolkits.urdf_assembly.file_writer

.. autosummary::

   URDFFileWriter

embodichain.toolkits.urdf_assembly.logging_utils
------------------------------------------------

.. currentmodule:: embodichain.toolkits.urdf_assembly.logging_utils

.. autosummary::

   URDFAssemblyLogger

embodichain.toolkits.urdf_assembly.mesh
---------------------------------------

.. currentmodule:: embodichain.toolkits.urdf_assembly.mesh

.. autosummary::

   URDFMeshManager

embodichain.toolkits.urdf_assembly.sensor
-----------------------------------------

.. currentmodule:: embodichain.toolkits.urdf_assembly.sensor

.. autosummary::

   SensorRegistry
   SensorAttachment
   URDFSensorManager

embodichain.toolkits.urdf_assembly.signature
--------------------------------------------

.. currentmodule:: embodichain.toolkits.urdf_assembly.signature

.. autosummary::

   URDFAssemblySignatureManager

embodichain.toolkits.urdf_assembly.urdf_assembly_manager
--------------------------------------------------------

.. currentmodule:: embodichain.toolkits.urdf_assembly.urdf_assembly_manager

.. autosummary::

   URDFAssemblyManager

embodichain.extensions.tasks.classic_control.cart_pole
------------------------------------------------------

Cart-pole environment registration under the task-first import path.

.. currentmodule:: embodichain.extensions.tasks.classic_control.cart_pole

.. autosummary::

   CartPoleEnv

embodichain.extensions.tasks.classic_control.point_mass
-------------------------------------------------------

Differentiable lightweight point-mass task and learning-environment registration.

.. currentmodule:: embodichain.extensions.tasks.classic_control.point_mass

.. autosummary::

   PointMassEnv

embodichain.extensions.tasks.configs
------------------------------------

.. currentmodule:: embodichain.extensions.tasks.configs

.. autosummary::

   get_config_path

embodichain.extensions.tasks.locomotion.managers.actions
--------------------------------------------------------

The reference position action combines a policy output with the next motion
frame using the task's per-joint reference weights, then applies encoder bias.

.. automodule:: embodichain.extensions.tasks.locomotion.managers.actions
   :members:

embodichain.extensions.tasks.manipulation.drawer_storage
---------------------------------------------------------

.. currentmodule:: embodichain.extensions.tasks.manipulation.drawer_storage

The single-arena UR5 expert opens the drawer, transfers a cube from a side
table, and checks that it remains inside after closure.

.. autosummary::

   DrawerStorageDexUniEnv

embodichain.extensions.tasks.manipulation.push_cube
---------------------------------------------------

.. currentmodule:: embodichain.extensions.tasks.manipulation.push_cube

.. autosummary::

   PushCubeEnv

.. _embodichain-extensions-tasks-manipulation-repeated-pick-place:

Repeated pick and place
-----------------------

The ``repeated_pick_place`` Task Program moves a cube between two target poses.
It is defined in the task catalog. See the
:doc:`manipulation guide </resources/task/manipulation/index>` for the
available robot deployments and a Franka launch example.

embodichain.extensions.tasks.manipulation.tableware.blocks_ranking_size
-----------------------------------------------------------------------

.. currentmodule:: embodichain.extensions.tasks.manipulation.tableware.blocks_ranking_size

.. autosummary::

   BlocksRankingSizeEnv

embodichain.extensions.tasks.manipulation.tableware.match_object_container
--------------------------------------------------------------------------

.. currentmodule:: embodichain.extensions.tasks.manipulation.tableware.match_object_container

.. autosummary::

   MatchObjectContainerEnv

embodichain.extensions.tasks.manipulation.tableware.place_object_drawer
-----------------------------------------------------------------------

.. currentmodule:: embodichain.extensions.tasks.manipulation.tableware.place_object_drawer

The DexUni UR5 deployment starts with the tabletop drawer open. Its expert
places a toy duck on the liner and checks its position after closing the drawer.

.. autosummary::

   PlaceObjectDrawerEnv
   PlaceObjectDrawerDexUniEnv

embodichain.extensions.tasks.manipulation.tableware.stack_cups
--------------------------------------------------------------

.. currentmodule:: embodichain.extensions.tasks.manipulation.tableware.stack_cups

.. autosummary::

   StackCupsEnv

embodichain.extensions.tasks.special.franka_reach_apg
-----------------------------------------------------

Differentiable Franka FR3 reach environment that demonstrates the explicit
kinematics route used by analytic policy-gradient experiments.

.. currentmodule:: embodichain.extensions.tasks.special.franka_reach_apg

.. autosummary::

   FrankaReachApgEnv

embodichain.extensions.tasks.utils.importer
-------------------------------------------

.. currentmodule:: embodichain.extensions.tasks.utils.importer

.. autosummary::

   import_packages

Standalone simulation command-line options
------------------------------------------

``embodichain.cli.sim`` builds simulation arguments without importing the
simulation runtime. Gym launchers compose these options with configuration
and recording flags. Seed options are opt-in: ``resolve_seed`` resolves ``-1``
to an effective 32-bit seed without changing random streams or deterministic
kernel policy; callers log and apply that seed to their own generators.

.. currentmodule:: embodichain.cli.sim

.. autosummary::

   add_sim_args_to_parser
   add_seed_arg_to_parser
   resolve_seed

.. autofunction:: add_sim_args_to_parser

.. autofunction:: add_seed_arg_to_parser

.. autofunction:: resolve_seed


.. toctree::
   :hidden:

   object_asset_bundles


embodichain.lab.sim.cfg.robot
-----------------------------

Robot construction and complete backend alternatives
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Robot configurations include optional mounted camera declarations.
Standalone simulation initializes them only when ``enable_sensor`` is true;
Gym uses its environment-wide sensor switch, which defaults to enabled.

.. currentmodule:: embodichain.lab.sim.cfg.robot

.. autosummary::
   :nosignatures:

   RobotCfg
   RobotPresetCfg

.. autoclass:: RobotCfg
   :members: sensors, enable_sensor
   :noindex:

.. autoclass:: RobotPresetCfg
   :noindex:


Asset generalization contracts
------------------------------

.. toctree::
   :maxdepth: 2

   asset_generalization

Real-to-simulation motion prototypes
------------------------------------

.. toctree::
   :maxdepth: 2

   real2sim

embodichain.lab.gym.envs.managers.cfg
-------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.managers.cfg

Manager configuration binds named functors and explicit scene entities. RL condition groups aggregate success with conjunction, failure and truncation with disjunction.

.. autosummary::

   FunctorCfg
   ConditionCfg
   RLTaskCfg
   EventCfg
   ObservationCfg
   SceneEntityCfg
   RewardCfg
   ActionTermCfg
   DatasetFunctorCfg

.. autoclass:: FunctorCfg
   :members:

.. autoclass:: ConditionCfg
   :members:

.. autoclass:: RLTaskCfg
   :members:

.. autoclass:: EventCfg
   :members:

.. autoclass:: ObservationCfg
   :members:

.. autoclass:: SceneEntityCfg
   :members:

.. autoclass:: RewardCfg
   :members:

.. autoclass:: ActionTermCfg
   :members:

.. autoclass:: DatasetFunctorCfg
   :members:


embodichain.lab.gym.envs.managers.conditions
--------------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.managers.conditions

Measured manipulation functors bind rigid objects and validate geometric parameters at construction. Calls read live physical state and reset-owned virtual targets. Missing target contexts fail explicitly.

.. autosummary::

   object_near_target
   object_below_height
   evaluation_condition
   program_stage_condition

.. autofunction:: program_stage_condition

.. autoclass:: object_near_target
   :members:
   :special-members: __call__

.. autoclass:: object_below_height
   :members:
   :special-members: __call__

.. autoclass:: evaluation_condition
   :members:
   :special-members: __call__


embodichain.lab.gym.envs.managers.termination_manager
-----------------------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.managers.termination_manager

The termination manager combines condition measurements with a host-supplied time limit once per control transition. It owns the cached Gym flags and task acceptance, resets selected rows and publishes owned snapshots without resampling.

.. autosummary::

   TerminationManager

.. autoclass:: TerminationManager
   :members:


embodichain.lab.gym.envs.objectives.conditions
----------------------------------------------

.. currentmodule:: embodichain.lab.gym.envs.objectives.conditions

Typed physical predicates provide shared distance and height measurements for RL and Task Program adapters. Invalid evidence never satisfies a condition.

.. autosummary::

   ConditionResult
   ObjectMotionMetrics
   evaluate_near_target
   evaluate_below_height

.. autoclass:: ConditionResult
   :members:

.. autoclass:: ObjectMotionMetrics
   :members:

.. autofunction:: evaluate_near_target

.. autofunction:: evaluate_below_height

embodichain.lab.sim.evidence
----------------------------

Shared physical observation values. Atomic public imports refer to these same
classes; sensor acquisition never imports Task Program or Atomic implementation.

.. currentmodule:: embodichain.lab.sim.evidence

.. autosummary::

   PhysicalObservationStamp

   PhysicalEvidenceRequest
   PhysicalEvidenceBatch
   PhysicalEvidenceFrame

``PhysicalObservationStamp`` retains a real host lifetime/source identity, native
revision kind and manager-relative time. Semantic scene versions do not replace
this native source identity. Values are immutable and contain no simulator.

.. autoclass:: PhysicalObservationStamp
   :members:


embodichain.compute.geometry.grip_contacts
------------------------------------------

Pure bilateral contact arithmetic on explicitly supplied actor pairs, normals
and impulses. Invalid or ambiguous data remains distinct from a measured negative.

.. currentmodule:: embodichain.compute.geometry.grip_contacts

.. autosummary::

   classify_contacts

embodichain.lab.sim.atomic_skills.grip_evidence
------------------------------------------------

Shared physical grip interpretation consumes a PhysicalEvidenceRequest and
explicit actor bindings, without Semantic Call or Task Program types. Results
are PhysicalEvidenceBatch values; semantic clause adaptation belongs to integrations.

.. currentmodule:: embodichain.lab.sim.atomic_skills.grip_evidence

.. autosummary::

   GripContactObserver
   DriverOpeningBinding
   GripEvidenceObservationPort

``GripEvidenceObservationPort`` exposes one owned bilateral acquisition and its
exact raw query without exposing the underlying provider or observer. Forwarders
preserve their host and runtime lifetime checks. ``snapshot_latest_query`` rejects
unrecorded or superseded query ordinals instead of substituting an older trace.

.. autoclass:: GripEvidenceObservationPort
   :members:

``DriverOpeningBinding.bind(robot)`` validates the explicit joint order before
creating a per-environment reader. It performs no qpos read during binding;
observations require the entire hand row to be finite and retain the strict
``abs(measured - open_qpos) < tolerance`` driver threshold. This calibration and
release interpretation belong to Atomic, not to a separate sensor or reader
factory. Integrations only select and bind the declared calibration.

The former ``sensors.joint_opening`` module and standalone
``create_joint_opening_reader`` export are removed. Declarations sealing the
qualified DriverOpeningBinding type must be rebuilt with its Atomic owner.

.. autoclass:: DriverOpeningBinding
   :members:

embodichain.toolkits.assembly
-----------------------------

Public assembly generation and portable manifests preserve one physical body with multiple convex collision pieces. Generator dependencies are optional at manifest load time. GenSim and simulation integrations consume this toolkit; its data model does not import either runtime.

See :doc:`Precision Assembly <../features/toolkits/precision_assembly>` for
functional entry points, installation, native demo recordings and research attribution.

.. currentmodule:: embodichain.toolkits.assembly

.. autosummary::

   AssemblyAsset
   AssemblyBody
   AssemblyGeometry
   AssemblyJoint
   MJFIT_REVISION
   build_assembly
   build_many_pegs
   import_mjcf
   sample_assemblies
   load_mjfit




embodichain.toolkits.assembly.native
------------------------------------

Prepare native rigid and hinge configurations from portable assembly assets.
File-backed appearance is optional and preserves source collision ownership.

.. currentmodule:: embodichain.toolkits.assembly.native

.. autosummary::

   to_rigid_config
   to_rigid_configs
   to_articulation_configs
   prepare_native_configs

.. autofunction:: to_rigid_config
.. autofunction:: to_rigid_configs
.. autofunction:: to_articulation_configs
.. autofunction:: prepare_native_configs

embodichain.toolkits.assembly.adapter
-------------------------------------

Pinned public mjfit generation, deterministic sampling and bounded MuJoCo conversion. Source mesh frames and mass tensors are converted at this boundary.

.. currentmodule:: embodichain.toolkits.assembly.adapter

.. autosummary::

   MJFIT_REVISION
   build_assembly
   import_mjcf
   sample_assemblies
   load_mjfit




embodichain.toolkits.assembly.many
----------------------------------

The official many-pegs grid preserves the public sampler's indexed seed,
per-cell configuration and prefixed body ownership in one portable scene.
Optional curved-outline precision settings record both the original sample
and the actual public generator configuration. The grid does not represent
independent simulation arenas.

.. currentmodule:: embodichain.toolkits.assembly.many

.. autosummary::

   build_many_pegs




embodichain.toolkits.assembly.model
-----------------------------------

Self-contained body-local geometry, joint attachment and mass-property records with content-addressed, checksummed serialization. Native configuration conversion is owned by ``embodichain.toolkits.assembly.native``.

.. currentmodule:: embodichain.toolkits.assembly.model

.. autosummary::

   AssemblyGeometry
   AssemblyJoint
   AssemblyBody
   AssemblyAsset




embodichain.extensions.benchmarks.assembly.precision
----------------------------------------------------

Independent USD geometry/mass acceptance and passive source/native simulation measurements. Missing overflow accounting remains unverified rather than a precision certification. ``PrecisionRunCfg.newton_solver`` explicitly selects MuJoCo Warp or DexUni; ``solver`` retains the MuJoCo algorithm. Native results retain the prepared family and actual SDK dispatch.

.. currentmodule:: embodichain.extensions.benchmarks.assembly.precision

.. autosummary::

   PrecisionRunCfg
   compare_usd_geometry
   run_passive_probe




embodichain.extensions.benchmarks.assembly.probes
-------------------------------------------------

Circle/square analytic clearance oracles, state-controlled S0 contact scans and
real slide/hinge S2-S4 equilibrium probes. Native and source runners preserve
the same force/torque and geometry; unmeasured health limits qualification.

.. currentmodule:: embodichain.extensions.benchmarks.assembly.probes

.. autosummary::

   AnalyticPegGeometry
   ConstrainedProbeCfg
   ConstrainedProbeDefinition
   prepare_probe
   run_reference_probe
   run_native_probe
   run_warp_probe

.. toctree::
   :maxdepth: 1

   assembly_robot_reference

embodichain.extensions.tasks.manipulation.assembly.assets
---------------------------------------------------------

Public-generator composition of held pegs, perforated gears and nuts with physically mating fixtures. Task topology changes are recorded in asset provenance.

.. currentmodule:: embodichain.extensions.tasks.manipulation.assembly.assets

.. autosummary::

   build_task_assembly



Shared observation functors
---------------------------

The observation manager resolves general, assembly and locomotion functors
through one package. Assembly contact labels and privileged state are intended
for training; policy configuration controls which observations reach the actor.

.. currentmodule:: embodichain.lab.gym.envs.managers.observations

.. autosummary::

   velocity_locomotion_observation


Assembly task component callables
---------------------------------

.. toctree::
   :maxdepth: 1

   assembly_components


Stability execution ownership
-----------------------------

A simulation factory with native support owns one unfinished bridge at a time.
``validate_runtime_bridge_creation`` rejects overlap before rebinding clocks;
``bind_runtime_bridge`` records the bridge created by the standard adapter.
``TaskProgramDemoBridge.execution_finished`` requires closed segment iteration
and a consumed/validated or explicitly aborted final segment, with no active
action generator. It is distinct from ``program_completed`` and does not certify
success or acknowledge commands. Non-support factories retain existing assembly.

Factory-returned effect providers retain their public IDs/revisions and guard
all collection through the shared lifetime. The same guard protects live scene
snapshots and drive-target holds. Independently owned past reports remain readable.

The source control grid, stability counters and held-failure latch are unchanged.
CPU policy profiling can run with
``python -m scripts.benchmark.task_program.stability --output /tmp/stability``.
This measures constant-pose policy overhead and serialization separately from
native contact acquisition, physical tasks and GPU execution.


embodichain.lab.task_program.runtime.lifecycle
----------------------------------------------

Provider-free runtime factory interfaces select one explicit lifecycle for a
grounded occurrence. Composite factories reject duplicate or competing owners;
construction does not plan, transform commands or start a simulator. Hosts can
pass the selected port to AtomicSkillEngine.start.

.. currentmodule:: embodichain.lab.task_program.runtime.lifecycle

.. autosummary::

   TaskProgramPlanLifecycleFactory
   CompositeTaskProgramPlanLifecycleFactory

.. autoclass:: TaskProgramPlanLifecycleFactory
   :members:

.. autoclass:: CompositeTaskProgramPlanLifecycleFactory
   :members:

State observation acquisition
-----------------------------

``SimulationStateObservationCollector`` binds the actual bridge/session and
collects current poses or explicit joint positions without interpreting task
acceptance. Recorded poses read the canonical ObservationManager's raw history;
invalid finite values remain unavailable and original temporal metadata is kept.
Missing source timestamps remain unavailable per environment. Owner replacement
during capture raises before a packet can be published.
Current reads work without history. Native owners, episodes and clocks cannot be
substituted, and recorded joint claims require the original executed policy.

.. currentmodule:: embodichain.lab.task_program.integrations.simulation.observations

.. autoclass:: SimulationStateObservationCollector
   :members:

.. autofunction:: embodichain.gen_sim.task_engine.evidence.project_condition_evidence_binding

.. autofunction:: embodichain.gen_sim.task_engine.evidence.project_pour_evidence_binding

embodichain.gen_sim.task_spec.condition_group_evidence
------------------------------------------------------

Finite-count orientation and articulation-state proofs retain the unchanged
full TaskSpec and program. The group requires a complete bijection between the
declared count, execution groups and logical/native member channels; articulation
members are identified by both entity and part/joint. No synthetic child spec,
subset selection or unobserved ``all`` universe can stand in for that proof.

Every required member retains its row, episode, occurrence and input-format
identity. Missing members or historical failures remain unavailable; complete
valid negative final measurements remain failed. E1 final upright/vertical facts
are independent of placement, while its original recorded scope remains upright
only. E6 normal multi-part milestone availability is unchanged. Single-member
binding serialization, semantic identity and successful-case hashes remain stable.
The common physical report accepts these condition-group bindings without adding
support for unrelated held/transport evidence.

.. currentmodule:: embodichain.gen_sim.task_spec.condition_group_evidence

.. autosummary::

   ConditionEvidenceGroupBinding
   evaluate_condition_group_evidence

.. autoclass:: ConditionEvidenceGroupBinding
   :members:

.. autofunction:: evaluate_condition_group_evidence

embodichain.gen_sim.task_spec.coordinated_evidence
--------------------------------------------------

Normalized coordinated acceptance uses the sealed manipulation binding.
Lab validates raw actor/query/execution protocols before this evaluator runs.
No runtime monitor output defines normative criteria.

.. currentmodule:: embodichain.gen_sim.task_spec.coordinated_evidence

.. autofunction:: evaluate_coordinated_hold_evidence

embodichain.gen_sim.task_spec.handover_evidence
-----------------------------------------------

Normalized handover acceptance uses the sealed manipulation binding.
Lab validates raw actor/query/execution protocols before this evaluator runs.
No runtime monitor output defines normative criteria.

.. currentmodule:: embodichain.gen_sim.task_spec.handover_evidence

.. autofunction:: evaluate_handover_evidence


embodichain.gen_sim.task_spec.placement_group_evidence
------------------------------------------------------

A complete finite-count declaration binds every member to its exact release,
settle and boundary occurrence. All member outcomes contribute without filling
missing evidence or collapsing native environment identity. This layer evaluates
facts; Lab owns collection and the frontend owns semantic projection.

.. currentmodule:: embodichain.gen_sim.task_spec.placement_group_evidence

.. autoclass:: PlacementEvidenceGroupBinding
   :members:

.. autofunction:: evaluate_placement_group_evidence

embodichain.gen_sim.task_spec.transport_evidence
------------------------------------------------

Normalized transport acceptance uses the sealed manipulation binding.
Lab validates raw actor/query/execution protocols before this evaluator runs.
No runtime monitor output defines normative criteria.

.. currentmodule:: embodichain.gen_sim.task_spec.transport_evidence

.. autofunction:: evaluate_coordinated_transport_evidence



embodichain.compute.geometry.directional
----------------------------------------

Fixed world-axis relation operands are shared by geometric observation adapters.

.. currentmodule:: embodichain.compute.geometry.directional

.. autosummary::

   DIRECTIONAL_RELATION_AXES

.. autodata:: DIRECTIONAL_RELATION_AXES

embodichain.gen_sim.task_spec.manipulation_evidence
---------------------------------------------------

Explicit task criteria are compared with normalized measurements, independently of execution-monitor thresholds. Missing evidence remains unavailable.

Explicit task acceptance compares normalized measurements with sealed bounds. Missing acquisition remains unavailable; valid measured negatives fail. Runtime monitor output never defines task thresholds.

.. currentmodule:: embodichain.gen_sim.task_spec.manipulation_evidence

.. autosummary::

   HoldAcceptanceCriteria
   ManipulationEvidenceBinding
   evaluate_manipulation_evidence

.. autoclass:: HoldAcceptanceCriteria
   :members:

.. autoclass:: ManipulationEvidenceBinding
   :members:

.. autofunction:: evaluate_manipulation_evidence


embodichain.lab.evidence
------------------------

Owned physical values preserve explicit environment rows, validity, errors and observation revisions without importing a simulator.

Owned physical values retain row identity, validity, missing reasons and observation revisions. JSON snapshots are independent and encode nonfinite observations as null without discarding validity.

.. currentmodule:: embodichain.lab.evidence

.. autosummary::

   PhysicalObservationStamp
   PhysicalEvidenceBatch
   PhysicalEvidenceFrame
   PhysicalEvidenceRequest

.. autoclass:: PhysicalObservationStamp
   :members:


.. autoclass:: PhysicalEvidenceBatch
   :members:

.. autoclass:: PhysicalEvidenceFrame
   :members:

.. autoclass:: PhysicalEvidenceRequest
   :members:


embodichain.lab.task_program.integrations.evidence
--------------------------------------------------

Offline runtime adapters validate exact raw acquisition and execution identities, then return normalized facts. They import no normative frontend and acquire no live state.

Offline held-object adapters validate exact execution and acquisition identities, including world-position/orientation receipt consistency and historical boundaries. They emit source-bound measurements and acquire no live state. Task acceptance is evaluated separately.

.. currentmodule:: embodichain.lab.task_program.integrations.evidence

.. autosummary::

   HandOverEvidenceBinding
   normalize_handover_evidence
   CoordinatedHoldEvidenceBinding
   normalize_coordinated_hold_evidence
   CoordinatedTransportEvidenceBinding
   normalize_coordinated_transport_evidence
   held_observation_request
   resolve_hold_observation_condition
   sampled_support_window
   directional_observation_axes
   normalize_control_evidence
   validate_control_declaration
   normalize_placement_evidence
   normalize_pour_release_evidence
   validate_placement_declaration

.. autoclass:: HandOverEvidenceBinding
   :members:

.. autofunction:: normalize_handover_evidence

.. autoclass:: CoordinatedHoldEvidenceBinding
   :members:

.. autofunction:: normalize_coordinated_hold_evidence

.. autoclass:: CoordinatedTransportEvidenceBinding
   :members:

.. autofunction:: normalize_coordinated_transport_evidence

.. autofunction:: held_observation_request

.. autofunction:: resolve_hold_observation_condition

.. autofunction:: sampled_support_window

.. autofunction:: directional_observation_axes

.. autofunction:: normalize_control_evidence
.. autofunction:: validate_control_declaration
.. autofunction:: normalize_placement_evidence

.. autofunction:: normalize_pour_release_evidence

.. autofunction:: validate_placement_declaration


embodichain.lab.task_program.integrations.evidence.control_evidence
-------------------------------------------------------------------

Offline control adapters validate sealed source declarations, recheck original
Press/Twist receipts against their acquired channels and emit normalized physical
facts. Declaration preflight is standard-library-only and reads no physical state.
Normalization uses the existing Lab evidence value contract without importing
TaskSpec, Task Engine or simulator packages.

.. currentmodule:: embodichain.lab.task_program.integrations.evidence.control_evidence

.. autosummary::

   normalize_control_evidence
   validate_control_declaration

.. autofunction:: normalize_control_evidence
.. autofunction:: validate_control_declaration

embodichain.lab.task_program.integrations.evidence.coordinated_evidence
-----------------------------------------------------------------------

Offline runtime adapters validate exact raw acquisition and execution identities, then return normalized facts. They import no normative frontend and acquire no live state.

Offline held-object adapters validate exact execution and acquisition identities, including world-position/orientation receipt consistency and historical boundaries. They emit source-bound measurements and acquire no live state. Task acceptance is evaluated separately.

.. currentmodule:: embodichain.lab.task_program.integrations.evidence.coordinated_evidence

.. autosummary::

   CoordinatedHoldEvidenceBinding
   normalize_coordinated_hold_evidence

.. autoclass:: CoordinatedHoldEvidenceBinding
   :members:

.. autofunction:: normalize_coordinated_hold_evidence


embodichain.lab.task_program.integrations.evidence.handover_evidence
--------------------------------------------------------------------

Offline runtime adapters validate exact raw acquisition and execution identities, then return normalized facts. They import no normative frontend and acquire no live state.

Offline held-object adapters validate exact execution and acquisition identities, including world-position/orientation receipt consistency and historical boundaries. They emit source-bound measurements and acquire no live state. Task acceptance is evaluated separately.

.. currentmodule:: embodichain.lab.task_program.integrations.evidence.handover_evidence

.. autosummary::

   HandOverEvidenceBinding
   normalize_handover_evidence

.. autoclass:: HandOverEvidenceBinding
   :members:

.. autofunction:: normalize_handover_evidence


embodichain.lab.task_program.integrations.evidence.observation_requests
-----------------------------------------------------------------------

Offline runtime adapters validate exact raw acquisition and execution identities, then return normalized facts. They import no normative frontend and acquire no live state.

Offline held-object adapters validate exact execution and acquisition identities, including world-position/orientation receipt consistency and historical boundaries. They emit source-bound measurements and acquire no live state. Task acceptance is evaluated separately.

.. currentmodule:: embodichain.lab.task_program.integrations.evidence.observation_requests

.. autosummary::

   resolve_hold_observation_condition
   held_observation_request
   sampled_support_window
   directional_observation_axes

.. autofunction:: resolve_hold_observation_condition

.. autofunction:: held_observation_request

.. autofunction:: sampled_support_window

.. autofunction:: directional_observation_axes


embodichain.lab.task_program.integrations.evidence.placement_evidence
---------------------------------------------------------------------

Offline runtime adapters validate exact raw acquisition and execution identities, then return normalized facts. They import no normative frontend and acquire no live state.

.. currentmodule:: embodichain.lab.task_program.integrations.evidence.placement_evidence

.. autosummary::

   normalize_placement_evidence
   normalize_pour_release_evidence
   validate_placement_declaration

.. autofunction:: normalize_placement_evidence

.. autofunction:: normalize_pour_release_evidence

.. autofunction:: validate_placement_declaration


embodichain.lab.task_program.integrations.evidence.transport_evidence
---------------------------------------------------------------------

Offline runtime adapters validate exact raw acquisition and execution identities, then return normalized facts. They import no normative frontend and acquire no live state.

.. currentmodule:: embodichain.lab.task_program.integrations.evidence.transport_evidence

.. autosummary::

   CoordinatedTransportEvidenceBinding
   normalize_coordinated_transport_evidence

.. autoclass:: CoordinatedTransportEvidenceBinding
   :members:

.. autofunction:: normalize_coordinated_transport_evidence

embodichain.data_pipeline.real2sim.demo_skill
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Task-specific demonstration contracts preserve raw observed state, submitted commands, manually confirmed interaction events and source mappings. Prepared assets require measured execution qualification before they can count as successful episodes.

.. currentmodule:: embodichain.data_pipeline.real2sim.demo_skill

.. autosummary::

   RobotDemonstration
   DemoSkillRole
   DemoSkillPhase
   DemoSkillEvent
   DemoSkillConstraint
   DemoSkillSpec
   DemoSkillArtifact
   DemoSkillReference
   build_demo_skill
   decode_demo_skill_spec
   retarget_demo_skill

.. autoclass:: RobotDemonstration
   :members:

.. autoclass:: DemoSkillRole
   :members:

.. autoclass:: DemoSkillPhase
   :members:

.. autoclass:: DemoSkillEvent
   :members:

.. autoclass:: DemoSkillConstraint
   :members:

.. autoclass:: DemoSkillSpec
   :members:

.. autoclass:: DemoSkillArtifact
   :members:

.. autoclass:: DemoSkillReference
   :members:

.. autofunction:: build_demo_skill

.. autofunction:: decode_demo_skill_spec

.. autofunction:: retarget_demo_skill


embodichain.data_pipeline.real2sim.demo_skill_io
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Portable, bounded JSON/NPZ bundles retain the raw recording separately from explicitly adapted nominal references. Loading verifies content identity and reconstructs preparation without simulation.

.. currentmodule:: embodichain.data_pipeline.real2sim.demo_skill_io

.. autosummary::

   save_robot_demonstration
   load_robot_demonstration
   save_demo_skill
   load_demo_skill

.. autofunction:: save_robot_demonstration

.. autofunction:: load_robot_demonstration

.. autofunction:: save_demo_skill

.. autofunction:: load_demo_skill


embodichain.lab.sim.atomic_skills.demo_skill
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Scene grounding and per-observation monitoring for one demonstration invocation. Evidence must match the physical row and observation timestamp; absent contact or task evidence cannot establish success.

.. currentmodule:: embodichain.lab.sim.atomic_skills.demo_skill

.. autosummary::

   DemoSkillObservation
   DemoSkillEvidenceProvider
   DemoSkillMonitor
   DemoSkillMotionProvider

.. autoclass:: DemoSkillObservation
   :members:

.. autoclass:: DemoSkillEvidenceProvider
   :members:

.. autoclass:: DemoSkillMonitor
   :members:

.. autoclass:: DemoSkillMotionProvider
   :members:


embodichain.lab.sim.atomic_skills.primitives.execute_demo_skill
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

One Atomic Skill executes a pinned demonstration asset through the ordinary planning, command, tracking and effect-verification lifecycle. Logical roles are resolved through the selected robot profile and scene integration.

.. currentmodule:: embodichain.lab.sim.atomic_skills.primitives.execute_demo_skill

.. autosummary::

   DemoSkillGoal
   ExecuteDemoSkill

.. autoclass:: DemoSkillGoal
   :members:

.. autoclass:: ExecuteDemoSkill
   :members:

Image semantic planning
-----------------------

See :doc:`/overview/generative_sim/task_engine` for the image-to-graph workflow
and :doc:`embodichain/embodichain.gen_sim.task_engine` for the curated image
planning and CLI API entries. Plans use the full canonical call catalog and
retain explicit pending bindings before runtime scene/robot integration.

Deferred image semantic planning
--------------------------------

Image-plan validation is documented in
:doc:`embodichain/embodichain.gen_sim.task_engine`. Semantic validity remains
independent of physical acceptance and runtime readiness.

Semantic Call planning catalog
------------------------------

The following declarations are JSON-only and import without a simulator. They
are shared by the image planner and configured Semantic Call lowerers; live
lowering still validates calibrated scene and route bindings.

.. currentmodule:: embodichain.lab.task_program.language.semantic_contracts

.. autofunction:: semantic_planning_catalog

.. autofunction:: validate_semantic_call_payload

Native WebRTC viewer configuration
----------------------------------

The experimental WebRTC viewer uses a dedicated observation camera in the
existing World. It requires a WebRTC-enabled Linux/NVIDIA DexSim build; its
native listener binds all IPv4 interfaces and lives until World teardown.

.. autoclass:: embodichain.lab.visualization.DexSimWebCfg
   :members:

.. autoclass:: embodichain.lab.visualization.cfg.DexSimWebCfg
   :no-index:


embodichain.data.assets.rl_assets
---------------------------------

Robot, reset-state and frozen-terrain archives use the standard asset cache.

.. currentmodule:: embodichain.data.assets.rl_assets

.. autosummary::

   UnitreeG1Rough
   G1RoughTerrains
   ShadowHandPen
   LeapHandCubeFaceTurn
   LeapHandCube

.. autoclass:: UnitreeG1Rough
   :members:

.. autoclass:: G1RoughTerrains
   :members:

.. autoclass:: ShadowHandPen
   :members:

.. autoclass:: LeapHandCubeFaceTurn
   :members:

.. autoclass:: LeapHandCube
   :members:


embodichain.extensions.tasks.locomotion.velocity.g1_rough
---------------------------------------------------------

The G1 Rough environment registers the 37-action rough-terrain locomotion task with terrain height observations.

.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.g1_rough

.. autosummary::

   UnitreeG1RoughEnv

.. autoclass:: UnitreeG1RoughEnv
   :members:


embodichain.extensions.tasks.locomotion.velocity.rough
------------------------------------------------------

Load rough-terrain velocity task configurations from a supplied scene bundle. The loader validates robot joint order, shared initial states and terrain inputs.

.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.rough

.. autosummary::

   load_rough_env_cfg

.. autofunction:: load_rough_env_cfg


embodichain.extensions.tasks.locomotion.velocity.rough.config
-------------------------------------------------------------

Packaged task definitions retain policy joint order, observation dimensions and fixed physics/control periods.

.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.rough.config

.. autosummary::

   RoughVelocityConfig
   load_config

.. autoclass:: RoughVelocityConfig
   :members:

.. autofunction:: load_config


embodichain.extensions.tasks.locomotion.velocity.rough.curriculum
-----------------------------------------------------------------

Terrain assignment and selected-row curriculum updates use terminal positions and commands before resetting each episode.

.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.rough.curriculum

.. autosummary::

   TerrainCurriculum

.. autoclass:: TerrainCurriculum
   :members:


embodichain.extensions.tasks.locomotion.velocity.rough.environment
------------------------------------------------------------------

Resolve the rough-terrain deployment against exported robot and terrain assets, with optional training randomization and contact generation selection.

.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.rough.environment

.. autosummary::

   load_rough_env_cfg

.. autofunction:: load_rough_env_cfg


embodichain.extensions.tasks.locomotion.velocity.rough.mdp
----------------------------------------------------------

Pure Torch state, action, observation, reward and termination functions share the rough-terrain task definitions. Device constants cache fixed values and reward joint selectors.

.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.rough.mdp

.. autosummary::

   RoughVelocityState
   RoughVelocityReward
   RoughVelocityConstants
   action_target
   observation_terms
   build_observation
   compute_rewards
   compute_termination
   dc_motor_effort
   update_contact_times

.. autoclass:: RoughVelocityState
   :members:

.. autoclass:: RoughVelocityReward
   :members:

.. autoclass:: RoughVelocityConstants
   :members:

.. autofunction:: action_target

.. autofunction:: observation_terms

.. autofunction:: build_observation

.. autofunction:: compute_rewards

.. autofunction:: compute_termination

.. autofunction:: dc_motor_effort

.. autofunction:: update_contact_times


embodichain.extensions.tasks.locomotion.velocity.rough.runtime
--------------------------------------------------------------

The runtime adapts the shared task definitions to EmbodiChain managers, state and sensors. Explicit motors retain the configured outer physics cadence; implicit torque telemetry is sampled before the final physical step.

.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.rough.runtime

.. autosummary::

   RoughVelocityEnv

.. autoclass:: RoughVelocityEnv
   :members:


embodichain.extensions.tasks.locomotion.velocity.rough.terrain
--------------------------------------------------------------

The scanner evaluates 187 torso-relative terrain rays and replays a fixed-buffer CUDA graph when the geometry and buffers remain unchanged.

.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.rough.terrain

.. autosummary::

   HeightScanner

.. autoclass:: HeightScanner
   :members:


embodichain.extensions.tasks.manipulation.dexterous
---------------------------------------------------

USD-native Shadow Hand and LEAP Hand dexterous manipulation RL environments built on ``EmbodiedEnv``.

.. currentmodule:: embodichain.extensions.tasks.manipulation.dexterous

.. autosummary::

   LeapCubeFaceTurnEnv
   LeapCubeReorientEnv
   LeapCubeRotateZAxisEnv
   ShadowPenContinuousEnv
   ShadowPenFixedEnv


embodichain.extensions.tasks.manipulation.dexterous.leap_cube_face_turn
-----------------------------------------------------------------------

LEAP Hand top-layer articulated cube face-turning environment (``LeapCubeFaceTurnRL-v1``).

.. currentmodule:: embodichain.extensions.tasks.manipulation.dexterous.leap_cube_face_turn

.. autosummary::

   LeapCubeFaceTurnEnv

.. autoclass:: LeapCubeFaceTurnEnv
   :members:


embodichain.extensions.tasks.manipulation.dexterous.leap_cube_reorient
----------------------------------------------------------------------

LEAP Hand in-hand cube 3D orientation tracking environment (``LeapCubeReorientRL-v1``).

.. currentmodule:: embodichain.extensions.tasks.manipulation.dexterous.leap_cube_reorient

.. autosummary::

   LeapCubeReorientEnv

.. autoclass:: LeapCubeReorientEnv
   :members:


embodichain.extensions.tasks.manipulation.dexterous.leap_cube_rotate_z
----------------------------------------------------------------------

LEAP Hand continuous cube Z-axis rotation environment (``LeapCubeRotateZAxisRL-v1``).

.. currentmodule:: embodichain.extensions.tasks.manipulation.dexterous.leap_cube_rotate_z

.. autosummary::

   LeapCubeRotateZAxisEnv

.. autoclass:: LeapCubeRotateZAxisEnv
   :members:


embodichain.extensions.tasks.manipulation.dexterous.shadow_pen_continuous
-------------------------------------------------------------------------

Shadow Hand continuous multi-pose pen-spinning environment (``ShadowPenContinuousRL-v1``).

.. currentmodule:: embodichain.extensions.tasks.manipulation.dexterous.shadow_pen_continuous

.. autosummary::

   ShadowPenContinuousEnv

.. autoclass:: ShadowPenContinuousEnv
   :members:


embodichain.extensions.tasks.manipulation.dexterous.shadow_pen_fixed
--------------------------------------------------------------------

Shadow Hand fixed-grasp pen-spinning environment (``ShadowPenFixedRL-v1``).

.. currentmodule:: embodichain.extensions.tasks.manipulation.dexterous.shadow_pen_fixed

.. autosummary::

   ShadowPenFixedEnv

.. autoclass:: ShadowPenFixedEnv
   :members:


Parallel-jaw hand configuration and composition
-----------------------------------------------

Concrete hand configs own physical values. The lightweight catalog resolver
returns detached declarations; collision surfaces and runtime TCP validation
are constructed only by their explicit asset/runtime consumers.

embodichain.data.urdf
^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.data.urdf

.. autosummary::
   :nosignatures:

   materialize_urdf_subtree

.. autofunction:: materialize_urdf_subtree

embodichain.lab.sim.cfg.gripper
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.lab.sim.cfg.gripper

.. autosummary::
   :nosignatures:

   ParallelJawGripperCfg

.. autoclass:: ParallelJawGripperCfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

embodichain.lab.sim.utility.gripper_binding
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.lab.sim.utility.gripper_binding

.. autosummary::
   :nosignatures:

   prepare_robot_grippers

.. autofunction:: prepare_robot_grippers

embodichain.robot_registry
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.robot_registry

.. autosummary::
   :nosignatures:

   resolve_gripper_defaults

.. autofunction:: resolve_gripper_defaults

embodichain.extensions.robots
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots

.. autosummary::
   :nosignatures:

   AgilexNeroCfg
   FrankaPandaHandCfg
   DHPGI14080Cfg
   CobotMagicV100GripperCfg
   PikaGripperCfg
   TianjiMarvinGripperCfg
   RobotiqArg2F85Cfg
   RobotiqArg2F140Cfg

.. autoclass:: AgilexNeroCfg
   :members: from_dict, build_pk_serial_chain
   :show-inheritance:

.. autoclass:: FrankaPandaHandCfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

.. autoclass:: DHPGI14080Cfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

.. autoclass:: CobotMagicV100GripperCfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

.. autoclass:: PikaGripperCfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

.. autoclass:: TianjiMarvinGripperCfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

.. autoclass:: RobotiqArg2F85Cfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

.. autoclass:: RobotiqArg2F140Cfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

embodichain.extensions.robots.agilex.cobotmagic.gripper.cfg
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots.agilex.cobotmagic.gripper.cfg

.. autosummary::
   :nosignatures:

   CobotMagicV100GripperCfg

.. autoclass:: CobotMagicV100GripperCfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

embodichain.extensions.robots.agilex.nero
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots.agilex.nero

.. autosummary::
   :nosignatures:

   AgilexNeroCfg

embodichain.extensions.robots.agilex.nero.assets
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots.agilex.nero.assets

.. autosummary::
   :nosignatures:

   AgilexNero

.. autoclass:: AgilexNero
   :show-inheritance:

embodichain.extensions.robots.agilex.nero.cfg
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots.agilex.nero.cfg

.. autosummary::
   :nosignatures:

   AgilexNeroCfg

embodichain.extensions.robots.agilex.pika.cfg
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots.agilex.pika.cfg

.. autosummary::
   :nosignatures:

   PikaGripperCfg

.. autoclass:: PikaGripperCfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

embodichain.extensions.robots.dh_robotics.pgi_140_80.cfg
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots.dh_robotics.pgi_140_80.cfg

.. autosummary::
   :nosignatures:

   DHPGI14080Cfg

.. autoclass:: DHPGI14080Cfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

embodichain.extensions.robots.franka.hand.cfg
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots.franka.hand.cfg

.. autosummary::
   :nosignatures:

   FrankaPandaHandCfg

.. autoclass:: FrankaPandaHandCfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

embodichain.extensions.robots.robotiq.arg2f140.cfg
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots.robotiq.arg2f140.cfg

.. autosummary::
   :nosignatures:

   RobotiqArg2F140Cfg

.. autoclass:: RobotiqArg2F140Cfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

embodichain.extensions.robots.robotiq.arg2f85.cfg
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots.robotiq.arg2f85.cfg

.. autosummary::
   :nosignatures:

   RobotiqArg2F85Cfg

.. autoclass:: RobotiqArg2F85Cfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

embodichain.extensions.robots.tianji.marvin.gripper.cfg
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.extensions.robots.tianji.marvin.gripper.cfg

.. autosummary::
   :nosignatures:

   TianjiMarvinGripperCfg

.. autoclass:: TianjiMarvinGripperCfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :show-inheritance:

URDF mounting and name normalization
------------------------------------

Single-component standalone hands can request an explicit fixed mounting root.
Physical and semantic bindings share the assembler's native naming policy.

.. currentmodule:: embodichain.lab.sim.cfg.urdf

.. autosummary::
   :nosignatures:

   URDFCfg

.. autoclass:: URDFCfg
   :members:
   :no-index:

.. currentmodule:: embodichain.toolkits.urdf_assembly.name_normalizer

.. autosummary::
   :nosignatures:

   NameNormalizer

.. autoclass:: NameNormalizer
   :members:


embodichain.lab.sim.cfg parallel-jaw facade
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: embodichain.lab.sim.cfg

.. autoclass:: ParallelJawGripperCfg
   :members: model_id, catalog_id, root_link, collision_links, pad_links, root_from_contact_frame, min_opening_width, max_opening_width, grasp_generators, joint_commands, default_root_from_tcp, variant, get_gripper_defaults, from_dict
   :no-index:

GenSim task assets
------------------

The RoboTwin tabletop tasks resolve their generated meshes, room and lighting
from one downloadable bundle.

.. autosummary::

   embodichain.data.assets.task_assets.GenSimRoboTwinAssets

.. autoclass:: embodichain.data.assets.task_assets.GenSimRoboTwinAssets

Fluid task interfaces
---------------------

Use ``PourCupAssets`` for the scene meshes. ``PourCupDemoData`` provides a
recorded trajectory and validation evidence for offline inspection.

.. autosummary::

   embodichain.data.assets.task_assets.PourCupAssets
   embodichain.data.assets.task_assets.PourCupDemoData

.. autoclass:: embodichain.data.assets.task_assets.PourCupAssets

.. autoclass:: embodichain.data.assets.task_assets.PourCupDemoData

Sensor extension contracts
--------------------------

Registration and runtime dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The sensor registry pairs configuration classes with factories for both Python
and YAML. Installed entry points are discovered by name and loaded only when
selected. Context-backed factories acquire owned joint-state snapshots and
read the explicitly selected manager's simulation clock; legacy built-in
constructors retain their existing signatures.

.. currentmodule:: embodichain.lab.sim.sensors

.. autosummary::
   :nosignatures:

   SensorClock
   SensorStateProvider
   SensorContext
   SensorRegistration
   register_sensor
   discover_sensor_plugins
   get_sensor_registration
   list_sensor_types

.. autoclass:: SensorClock
   :members:

.. autoclass:: SensorStateProvider
   :members:

.. autoclass:: SensorContext
   :members:

.. autoclass:: SensorRegistration
   :members:

.. autofunction:: register_sensor

.. autofunction:: discover_sensor_plugins

.. autofunction:: get_sensor_registration

.. autofunction:: list_sensor_types

Implementation module imports
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These are the implementation paths for the same public runtime and registry
contracts. The package-level imports above are the convenient extension API.

.. currentmodule:: embodichain.lab.sim.sensors.context

.. autosummary::
   :nosignatures:

   SensorClock
   SensorStateProvider
   SensorContext

.. currentmodule:: embodichain.lab.sim.sensors.registry

.. autosummary::
   :nosignatures:

   SensorRegistration
   register_sensor
   discover_sensor_plugins
   get_sensor_registration
   list_sensor_types

Task pose coverage
------------------

The task pose coverage adapter counts measured pick/place XY-yaw cells across
scene cases in one explicitly declared experiment domain. Reservations remain
pending until the ordinary ExpansionSession persistence receipt confirms them;
planned candidate poses never contribute to confirmed coverage.

.. autosummary::

   embodichain.lab.expansion.task_pose_coverage.TaskPoseCoverage

.. autoclass:: embodichain.lab.expansion.task_pose_coverage.TaskPoseCoverage
   :members:


Reference state sensors
-----------------------

.. currentmodule:: embodichain.lab.sim.sensors

.. autosummary::

   JointEncoder
   JointEncoderCfg
   FrameTransform
   FrameTransformCfg

.. currentmodule:: embodichain.lab.sim.sensors.state

.. autosummary::

   JointEncoder
   JointEncoderCfg
   FrameTransform
   FrameTransformCfg


Inertial sensors
----------------

PVA and IMU use finite differences by default. Set
``acceleration_source="native"`` for dynamic rigid bodies on CUDA Newton
MuJoCo Warp with RNE enabled. ``"auto"`` selects native acquisition when the
configured target supports it and finite differences otherwise. Native
acceleration is the final solver substep result, transported from the
center of mass to the sensor point. After a reset it becomes valid on the next
sampled physics step. The ``acceleration_valid`` descriptor reports the bound source.

.. currentmodule:: embodichain.lab.sim.sensors

.. autosummary::

   PVA
   PVACfg
   IMU
   IMUCfg

.. currentmodule:: embodichain.lab.sim.sensors.inertial

.. autosummary::

   PVA
   PVACfg
   IMU
   IMUCfg


Joint reaction wrench
---------------------

Enable ``NewtonPhysicsCfg.enable_joint_wrenches`` before preparing a CUDA
Newton MuJoCo Warp scene with RNE enabled. A ``JointWrench`` selects a native
parent/child articulation joint. It reads the final solver substep's reaction
exerted by the parent on the child, expressed at the configured sensor
offset from the child link origin. Force is in newtons and torque in
newton-metres. Both vectors use sensor axes. Check ``wrench_valid`` after
initialization and reset.

.. currentmodule:: embodichain.lab.sim.sensors

.. autosummary::

   JointWrench
   JointWrenchCfg

.. currentmodule:: embodichain.lab.sim.sensors.joint_wrench

.. autosummary::

   JointWrench
   JointWrenchCfg


Planar contact grid
-------------------

Contact grids bin the latest solver contact report into a mounted metric
surface. Use the per-quantity validity fields and the native impulse duration
when consuming the outputs.

.. currentmodule:: embodichain.lab.sim.sensors

.. autosummary::

   ContactGrid
   ContactGridCfg

.. currentmodule:: embodichain.lab.sim.sensors.contact_grid

.. autosummary::

   ContactGrid
   ContactGridCfg


Contact-resultant sensor
------------------------

.. currentmodule:: embodichain.lab.sim.sensors

.. autosummary::

   ContactResultant
   ContactResultantCfg

.. currentmodule:: embodichain.lab.sim.sensors.contact_resultant

.. autosummary::

   ContactResultant
   ContactResultantCfg


Batched triangle ray queries
----------------------------

.. currentmodule:: embodichain.compute.geometry.raycast

.. autosummary::

   TriangleRayMesh
   cast_rays


Tactile indentation
-------------------

Tactile indentation measures geometric overlap along calibrated probes on
planar or curved surfaces. The geometry source and clipped depth are published
independently from contact force or optical images.

.. currentmodule:: embodichain.lab.sim.sensors

.. autosummary::

   TactileIndentation
   TactileIndentationCfg

.. currentmodule:: embodichain.lab.sim.sensors.tactile_indentation

.. autosummary::

   TactileIndentation
   TactileIndentationCfg


Terrain scan
------------

.. currentmodule:: embodichain.lab.sim.sensors

.. autosummary::

   RayScene
   TerrainScan
   TerrainScanCfg
   RayLidar
   RayLidarCfg
   RayDepthCamera
   RayDepthCameraCfg

.. currentmodule:: embodichain.lab.sim.sensors.ray

.. autosummary::

   RayScene
   TerrainScan
   TerrainScanCfg
   RayLidar
   RayLidarCfg
   RayDepthCamera
   RayDepthCameraCfg


.. _official-sensor-presets:

Official sensor presets
-----------------------

.. currentmodule:: embodichain.extensions.sensors

.. autosummary::

   VLP16Cfg

.. currentmodule:: embodichain.extensions.sensors.vlp16

.. autosummary::

   VLP16Cfg
   VLP16_REGISTRATION


Observed contact manipulation
=============================

The existing ``PickUp`` and ``Place`` skills accept explicit contact paths.
These keep one invocation while planning later chunks from fresh measurements;
no rigid held-object relation or independently recoverable sub-skill is implied.
The host must acknowledge commands and acquire the declared physical evidence.
Paths reject offline projection, external trajectory transformations, replay
recovery and mid-operation invocation revisions.

Bounded plan continuation
-------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.continuation

.. autosummary::

   PlanContinuation
   PlanContinuationResult

.. autoclass:: PlanContinuation
   :members:

.. autoclass:: PlanContinuationResult
   :members:

Contact goals and observation sources
-------------------------------------

.. currentmodule:: embodichain.lab.sim.atomic_skills.primitives.contact

The source is registered through ``SkillPlanningServices.register_contact_source``
and remains owned by its episode host. It resolves geometric snapshots and
accepts observed physical boundaries; motion generation and simulation stepping
remain with the engine and host respectively. Snapshots retain owned tensors
and scalar metadata, with explicit batch and row identity.

.. autosummary::

   ContactPhase
   ContactPostcondition
   ContactPickUpGoal
   ContactPlaceGoal
   ContactPhaseSource
   ContactContinuation
   ResolvedContactPhase

.. autoclass:: ContactPhase
   :members:

.. autoclass:: ContactPostcondition
   :members:

.. autoclass:: ContactPickUpGoal
   :members:

.. autoclass:: ContactPlaceGoal
   :members:

.. autoclass:: ContactPhaseSource
   :members:

.. autoclass:: ContactContinuation
   :members:

.. autoclass:: ResolvedContactPhase
   :members:


embodichain.learning.rl.env_checker
-----------------------------------

Offline checks validate sampled learning-environment tensors using a disposable
environment while restoring the caller's existing global random states.

.. automodule:: embodichain.learning.rl.env_checker
   :members: check_learning_env

Physical grasp validation
=========================

Run trials with :class:`~embodichain.lab.sim.affordance.grasp.grasp_validation.GraspValidator`
and summarize the results with the benchmark utilities below.

.. currentmodule:: embodichain.extensions.benchmarks.grasp_pose_generator.metrics

.. autofunction:: summarize

.. currentmodule:: embodichain.extensions.benchmarks.grasp_pose_generator.cli

.. autofunction:: main

Differentiable environment configuration
----------------------------------------

.. currentmodule:: embodichain.lab.differentiation

Scene tasks select the transition and optional named MuJoCo physics parameters
through the Gym configuration.
:class:`~embodichain.learning.rl.env.DifferentiationSpec` is re-exported here
from :mod:`embodichain.learning.rl.env` so simulator and model-only
environments share one rollout capability contract.

.. autosummary::

   DIFF_MUJOCO_PARAM_KEYS
   DiffPhysicsParamSpec
   DifferentiationCfg
   DifferentiationSpec

.. autodata:: DIFF_MUJOCO_PARAM_KEYS

.. autoclass:: DiffPhysicsParamSpec
   :members:
   :no-index:

.. autoclass:: DifferentiationCfg
   :members:

.. autoclass:: DifferentiationSpec
   :members:
   :no-index:

Functional hover task
---------------------

.. currentmodule:: embodichain.extensions.tasks.classic_control.differentiable_hover

The hover deployments use identical observation and reward definitions with
different velocity and force control laws.

.. autosummary::

   DifferentiableHoverEnv

.. autoclass:: DifferentiableHoverEnv
   :members:

Differentiable quadruped velocity tracking task
-----------------------------------------------


.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.terms

.. autosummary::
   :nosignatures:

   action_rate_l2
   angular_tracking
   joint_l2
   joint_limit_cost
   joint_target
   linear_tracking
   planar_l2
   policy_observations

.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.diff_quadruped

An 18-DOF floating-base quadruped velocity tracking task on DexUni MuJoCo
analytic adjoints with 12 actuated leg joints and spherical feet.

.. autosummary::

   DiffQuadrupedTrackEnv

.. autoclass:: DiffQuadrupedTrackEnv
   :members:

Force-controlled box slide task
-------------------------------

.. currentmodule:: embodichain.extensions.tasks.manipulation.force_slide

A force-controlled non-prehensile box sliding task that regulates a constant
normal contact force via differentiable DexUni MuJoCo contact views while
dragging a free box to randomized 2D goals.

.. autosummary::

   ForceSlideEnv

.. autoclass:: ForceSlideEnv
   :members:

Model-Based RL benchmark suite
==============================

Standardized Model-Based RL benchmark package covering the differentiable
physics solver (``dynamics``), learned neural dynamics (``ndm``), and
kinematics transition tracks against model-free baselines across five task
families and seven metric categories.

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl

.. autosummary::

   ActionDimBucket
   BenchmarkReport
   CriterionSpec
   EfficiencySummary
   FidelityRecord
   GradientAuditRecord
   METHOD_REGISTRY
   MethodSpec
   RobustnessRecord
   RunProvenance
   RunRecord
   SCHEMA_VERSION
   StabilitySummary
   SuiteSpec
   TaskSpec
   ThroughputRecord
   ValidationIssue
   action_dim_bucket
   aggregate_records
   compute_rliable_summary
   format_markdown_report
   list_suites
   load_suite
   load_task_registry
   resolve_agent_config
   resolve_method
   resolve_task_config_dir
   run_benchmark_suite
   validate_suite
   validate_task_contract
   write_report_bundle

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.contracts

.. autosummary::

   ActionDimBucket
   BenchmarkReport
   ContactStratum
   CriterionKind
   CriterionSpec
   EfficiencySummary
   FidelityRecord
   GradientAuditRecord
   GradientStratumSummary
   MethodFamily
   MethodRole
   MethodSpec
   RobustnessRecord
   RunProvenance
   RunRecord
   RunStatus
   RuntimeBackend
   SCHEMA_VERSION
   SelectionProtocol
   StabilitySummary
   SuiteSpec
   SuiteTier
   TaskFamily
   TaskOwnership
   TaskSpec
   ThroughputRecord
   TransitionTrack
   VALID_METHOD_FAMILIES
   VALID_RUN_STATUSES
   VALID_RUNTIME_BACKENDS
   VALID_SELECTION_PROTOCOLS
   VALID_TASK_FAMILIES
   VALID_TRANSITION_TRACKS
   action_dim_bucket
   json_safe

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.registry

.. autosummary::

   METHOD_REGISTRY
   list_suites
   load_suite
   load_task_registry
   resolve_agent_config
   resolve_method
   resolve_task_config_dir

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.evaluators

.. autosummary::

   EpisodeTraceCollector
   audit_task_gradients
   bootstrap_iqm
   bootstrap_paired_difference
   build_mass_friction_perturbation_grid
   build_physics_corner_grid
   build_unrun_fidelity_record
   classify_contact_stratum
   compute_efficiency_summary
   compute_stability_summary
   evaluate_policy_checkpoint
   fixed_horizon_auc
   interquartile_mean
   measure_task_throughput
   performance_profile
   probability_of_improvement
   rescore_episode_traces
   summarize_ood_regimes
   summarize_robustness_regimes
   trapezoidal_auc

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.evaluators.efficiency

.. autosummary::

   bootstrap_iqm
   bootstrap_paired_difference
   compute_efficiency_summary
   compute_stability_summary
   fixed_horizon_auc
   interquartile_mean
   performance_profile
   probability_of_improvement
   trapezoidal_auc

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.evaluators.fidelity

.. autosummary::

   build_unrun_fidelity_record

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.evaluators.gradient

.. autosummary::

   audit_task_gradients
   classify_contact_stratum

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.evaluators.robustness

.. autosummary::

   build_mass_friction_perturbation_grid
   build_physics_corner_grid
   summarize_ood_regimes
   summarize_robustness_regimes

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.evaluators.task_eval

.. autosummary::

   EpisodeTraceCollector
   evaluate_policy_checkpoint
   rescore_episode_traces

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.evaluators.throughput

.. autosummary::

   measure_task_throughput

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.reporting

.. autosummary::

   aggregate_records
   compute_rliable_summary
   format_markdown_report
   write_report_bundle

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.runner

.. autosummary::

   collect_environment_metadata
   compute_run_fingerprint
   extract_eval_history_from_run
   run_benchmark_suite

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.validation

.. autosummary::

   ValidationIssue
   validate_suite
   validate_task_contract

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.cli

.. autosummary::

   build_parser
   main

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks

.. autosummary::

   register_tasks

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.articulated_manipulation.diff_franka_drawer

.. autosummary::

   DiffFrankaDrawerEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.articulated_manipulation.diff_openarm_drawer

.. autosummary::

   DiffOpenArmDrawerEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.articulated_manipulation.diff_so101_keyboard

.. autosummary::

   DiffSo101KeyboardEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_peg_insert

.. autosummary::

   DiffPegInsertEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_arl_hover

.. autosummary::

   DiffArlHoverEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_arl_nav

.. autosummary::

   DiffArlNavEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_cartpole

.. autosummary::

   DiffCartPoleEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_cartpole_camera

.. autosummary::

   DiffCartPoleCameraEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_cartpole_showcase

.. autosummary::

   DiffCartPoleShowcaseEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_double_pendulum

.. autosummary::

   DiffCartDoublePendulumEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_fourbar_pole

.. autosummary::

   DiffFourbarPoleEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_allegro_reorient

.. autosummary::

   DiffAllegroReorientEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_bimanual_flip

.. autosummary::

   DiffBimanualFlipEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_inhand_cube

.. autosummary::

   DiffDexInHandCubeEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_kuka_allegro_lift

.. autosummary::

   DiffKukaAllegroLiftEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_kuka_allegro_lift_camera

.. autosummary::

   DiffKukaAllegroLiftCameraEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_kuka_allegro_reorient

.. autosummary::

   DiffKukaAllegroReorientEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_kuka_allegro_reorient_camera

.. autosummary::

   DiffKukaAllegroReorientCameraEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_shadow_handover

.. autosummary::

   DiffShadowHandoverEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_shadow_reorient

.. autosummary::

   DiffShadowReorientEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_shadow_reorient_camera

.. autosummary::

   DiffShadowReorientCameraEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.diff_ant

.. autosummary::

   DiffAntEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.diff_humanoid

.. autosummary::

   DiffHumanoidEnv

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion

.. autosummary::
   :nosignatures:

   velocity

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity

.. autosummary::
   :nosignatures:

   CommandSpec
   DEFAULT_EVAL_INTERVAL_STEPS
   DEFAULT_TOTAL_STEPS
   DRSpec
   IsaacVelocityDiffEnv
   LocoTaskSpec
   RewardSpec
   TASK_REGISTRY
   compute_diff_smooth_v2_terms
   compute_smooth_reward
   get_task_spec
   list_tasks
   resolve_quad_diagonal_pairs

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.actuator_nets

.. autosummary::
   :nosignatures:

   ActuatorNetMLPActuator
   ActuatorNetLSTMActuator

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.actuators

.. autosummary::
   :nosignatures:

   DiffActuator
   IdealPDActuator
   DCMotorActuator
   DelayedPDActuator
   RemotizedPDActuator
   ActuatorNetMLPActuator
   ActuatorNetLSTMActuator
   CompositeDiffActuator
   build_diff_actuator

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.drives

.. autosummary::
   :nosignatures:

   A1_MOTOR
   ANYDRIVE
   GO1_NETWORK
   GO2_MOTOR
   GO2_PD
   SPOT

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.gait

.. autosummary::
   :nosignatures:

   FootHistory
   Gait

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.isaac

.. autosummary::
   :nosignatures:

   ISAACLAB_TASK_MAP
   build_env_and_agent_cfgs
   prepare_evaluation
   stratify_rough_terrain

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.motors

.. autosummary::
   :nosignatures:

   DiffActuator
   IdealPDActuator
   DCMotorActuator
   DelayedPDActuator
   RemotizedPDActuator

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.reward_terms

.. autosummary::
   :nosignatures:

   Joints
   Gait
   joint_regularization
   contact_terms
   spot_terms

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.rewards

.. autosummary::
   :nosignatures:

   compute_diff_smooth_v2_terms
   compute_smooth_reward
   resolve_quad_diagonal_pairs

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.robots

.. autosummary::
   :nosignatures:

   CommandSpec
   RewardSpec
   DRSpec
   LocoTaskSpec
   DEFAULT_TOTAL_STEPS
   DEFAULT_EVAL_INTERVAL_STEPS
   TASK_REGISTRY
   find_matching_indices
   match_regex_map
   resolve_asset_path
   get_task_spec
   list_tasks

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.rotations

.. autosummary::
   :nosignatures:

   quat_wxyz_to_mat
   quat_normalize
   quat_conj
   quat_mul
   quat_exp
   quat_log

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.runtime

.. autosummary::
   :nosignatures:

   build_adjoint
   is_cuda_oom
   runtime_versions

.. currentmodule:: embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.velocity.spec

.. autosummary::
   :nosignatures:

   CommandSpec
   RewardSpec
   DRSpec
   LocoTaskSpec
   DEFAULT_TOTAL_STEPS
   DEFAULT_EVAL_INTERVAL_STEPS
   find_matching_indices
   match_regex_map
   resolve_asset_path
