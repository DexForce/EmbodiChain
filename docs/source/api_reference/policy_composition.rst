Robot-Policy Composition & Playground API
=========================================

EmbodiChain separates lightweight policy catalog discovery from runtime
execution so CLI tools, applications, and DexPilot MCP clients can find
compatible policies for any integrated robot without importing simulation or
inference backends.

* :mod:`embodichain.policy_registry` discovers pure-metadata policy descriptors
  from ``embodichain.policies`` entry points and local YAML manifests, indexes
  them by integrated robot ID, and validates compatibility against
  :mod:`embodichain.robot_registry`.
* :mod:`embodichain.lab.policy` composes a validated robot configuration with a
  policy provider, manages artifact preparation, exposes a unified
  :class:`~embodichain.lab.policy.controller.RobotPolicyController` facade,
  decodes declarative ``RobotPolicyCfg`` YAML files, and launches unified
  Playground sessions.
* :mod:`embodichain.extensions.models.policy.flat_velocity_rl` supplies a
  reusable DexSim ``ControlHub`` session adapter shared by the Playground and
  DexPilot MCP for flat-velocity RL checkpoints.

See :doc:`/guides/policy_playground` for CLI commands, YAML examples, and
DexPilot MCP workflows.

embodichain.policy_registry
---------------------------

Pure-metadata policy catalog discovery, robot-to-policy indexing, compatibility
validation, and manifest loading.

.. currentmodule:: embodichain.policy_registry

.. autosummary::

   RobotBindingSpec
   PolicyInterfaceSpec
   PolicyRuntimeSpec
   PolicyArtifactSpec
   PolicySpec
   CompatibilityResult
   VALID_POLICY_FAMILIES
   list_policy_ids
   list_policy_specs
   get_policy_spec
   find_policies_for_robot
   robot_policy_index
   check_robot_policy_compatibility
   register_policy_spec
   unregister_policy_spec
   clear_policy_registry_cache
   load_policy_manifest

.. autoclass:: RobotBindingSpec
   :members:

.. autoclass:: PolicyInterfaceSpec
   :members:

.. autoclass:: PolicyRuntimeSpec
   :members:

.. autoclass:: PolicyArtifactSpec
   :members:

.. autoclass:: PolicySpec
   :members:

.. autoclass:: CompatibilityResult
   :members:

.. autodata:: VALID_POLICY_FAMILIES

.. autofunction:: list_policy_ids

.. autofunction:: list_policy_specs

.. autofunction:: get_policy_spec

.. autofunction:: find_policies_for_robot

.. autofunction:: robot_policy_index

.. autofunction:: check_robot_policy_compatibility

.. autofunction:: register_policy_spec

.. autofunction:: unregister_policy_spec

.. autofunction:: clear_policy_registry_cache

.. autofunction:: load_policy_manifest

embodichain.scene_registry
--------------------------

Pure-metadata reusable scene catalog discovery, anchor and entity
declarations, five-axis independent capability evidence, compatibility checks,
and manifest loading.

.. currentmodule:: embodichain.scene_registry

.. autosummary::

   SceneAnchorSpec
   SceneRegionSpec
   SceneParamSpec
   SceneControlHintSpec
   SceneExpansionPresetSpec
   ScenePresentationPackSpec
   SceneJointDecl
   SceneEntityDecl
   SceneEvidenceSpec
   SceneArtifactSpec
   SceneRuntimeSpec
   SceneSpec
   SceneCompatibilityResult
   VALID_SCENE_KINDS
   VALID_ENTITY_KINDS
   VALID_EVIDENCE_STATUSES
   VALID_PARAM_TYPES
   VALID_CONTROL_MODES
   list_scene_ids
   list_scene_specs
   get_scene_spec
   check_scene_compatibility
   validate_scene_params
   register_scene_spec
   unregister_scene_spec
   clear_scene_registry_cache
   load_scene_manifest

.. autoclass:: SceneAnchorSpec
   :members:

.. autoclass:: SceneRegionSpec
   :members:

.. autoclass:: SceneParamSpec
   :members:

.. autoclass:: SceneControlHintSpec
   :members:

.. autoclass:: SceneExpansionPresetSpec
   :members:

.. autoclass:: ScenePresentationPackSpec
   :members:

.. autoclass:: SceneJointDecl
   :members:

.. autoclass:: SceneEntityDecl
   :members:

.. autoclass:: SceneEvidenceSpec
   :members:

.. autoclass:: SceneArtifactSpec
   :members:

.. autoclass:: SceneRuntimeSpec
   :members:

.. autoclass:: SceneSpec
   :members:

.. autoclass:: SceneCompatibilityResult
   :members:

.. autodata:: VALID_SCENE_KINDS

.. autodata:: VALID_ENTITY_KINDS

.. autodata:: VALID_EVIDENCE_STATUSES

.. autodata:: VALID_PARAM_TYPES

.. autodata:: VALID_CONTROL_MODES

.. autofunction:: list_scene_ids

.. autofunction:: list_scene_specs

.. autofunction:: get_scene_spec

.. autofunction:: check_scene_compatibility

.. autofunction:: validate_scene_params

.. autofunction:: register_scene_spec

.. autofunction:: unregister_scene_spec

.. autofunction:: clear_scene_registry_cache

.. autofunction:: load_scene_manifest

embodichain.demo_registry
-------------------------

Pure-metadata Playground demo preset discovery, component binding references,
guarded physical assumptions, and pre-launch validation.

.. currentmodule:: embodichain.demo_registry

.. autosummary::

   DemoAssumptionSpec
   DemoPresetSpec
   DemoValidationResult
   list_demo_ids
   list_demo_specs
   get_demo_spec
   validate_demo_preset
   register_demo_spec
   unregister_demo_spec
   clear_demo_registry_cache
   load_demo_manifest

.. autoclass:: DemoAssumptionSpec
   :members:

.. autoclass:: DemoPresetSpec
   :members:

.. autoclass:: DemoValidationResult
   :members:

.. autofunction:: list_demo_ids

.. autofunction:: list_demo_specs

.. autofunction:: get_demo_spec

.. autofunction:: validate_demo_preset

.. autofunction:: register_demo_spec

.. autofunction:: unregister_demo_spec

.. autofunction:: clear_demo_registry_cache

.. autofunction:: load_demo_manifest

embodichain.cli.playground_export
----------------------------------

.. autofunction:: embodichain.cli.playground_export.playground_launch

.. autofunction:: embodichain.cli.playground_export.scene_launch

.. autofunction:: embodichain.cli.playground_export.demo_launch

embodichain.lab.policy
----------------------

Package-level re-exports for composing robots with policies, building unified
controllers, loading declarative YAML compositions, and launching Playground
sessions. Detailed signatures appear in the submodule sections below.

.. currentmodule:: embodichain.lab.policy

.. autosummary::

   ArtifactStatus
   ComposedRobotPolicy
   DirectSceneSession
   JointOrderBridge
   LocalRunResolver
   MotionPolicyAdapterController
   MotionPolicyPlaygroundSession
   NativeGymPlaygroundSession
   PlaygroundArtifactProvider
   PlaygroundResult
   PlaygroundRunOptions
   PlaygroundRuntimeCfg
   PlaygroundSession
   PolicyAction
   PolicyObservation
   PolicyProvider
   PolicySelectionCfg
   PolicyStepResult
   PreparedArtifacts
   PreparedSceneArtifacts
   RobotPolicyCfg
   RobotPolicyController
   RobotSelectionCfg
   SceneArtifactStatus
   SceneBuildOptions
   SceneBuildResult
   ScenePlaygroundResult
   ScenePlaygroundSession
   SceneProvider
   SceneRunOptions
   SceneTerrainData
   SceneValidationReport
   SessionCapabilitySpec
   SimulationPlaygroundSession
   attach_policy_to_robot
   compose_from_yaml
   compose_robot_policy
   default_policy_cache_dir
   iter_registered_providers
   load_robot_policy_config
   resolve_policy_provider
   resolve_scene_provider
   run_demo_playground
   run_playground
   run_scene_playground
   validate_scene_spec

embodichain.lab.policy.provider
-------------------------------

Provider protocol, cache readiness metadata, session capability materialization,
and lazy provider resolution.

.. currentmodule:: embodichain.lab.policy.provider

.. autosummary::

   ArtifactStatus
   PreparedArtifacts
   SessionCapabilitySpec
   PlaygroundRunOptions
   PolicyProvider
   PlaygroundArtifactProvider
   LocalRunResolver
   default_policy_cache_dir
   iter_registered_providers
   resolve_policy_provider

.. autoclass:: ArtifactStatus
   :members:

.. autoclass:: PreparedArtifacts
   :members:

.. autoclass:: SessionCapabilitySpec
   :members:

.. autoclass:: PlaygroundRunOptions

.. autoclass:: PolicyProvider
   :members:

.. autoclass:: PlaygroundArtifactProvider
   :members:

.. autoclass:: LocalRunResolver
   :members:

.. autofunction:: default_policy_cache_dir

.. autofunction:: iter_registered_providers

.. autofunction:: resolve_policy_provider

embodichain.lab.policy.controller
---------------------------------

Unified controller protocol, joint-order translation, and DexSim motion-policy
adapter wrapper for application loops.

.. currentmodule:: embodichain.lab.policy.controller

.. autosummary::

   PolicyObservation
   PolicyAction
   PolicyStepResult
   RobotPolicyController
   JointOrderBridge
   MotionPolicyAdapterController

.. autoclass:: PolicyObservation

.. autoclass:: PolicyAction

.. autoclass:: PolicyStepResult

.. autoclass:: RobotPolicyController
   :members:

.. autoclass:: JointOrderBridge
   :members:

.. autoclass:: MotionPolicyAdapterController
   :members:

embodichain.lab.policy.composition
----------------------------------

Validated composition of an integrated robot configuration with a policy
specification and provider.

.. currentmodule:: embodichain.lab.policy.composition

.. autosummary::

   ComposedRobotPolicy
   compose_robot_policy
   attach_policy_to_robot

.. autoclass:: ComposedRobotPolicy
   :members:

.. autofunction:: compose_robot_policy

.. autofunction:: attach_policy_to_robot

embodichain.lab.policy.config
-----------------------------

Standalone declarative YAML configuration classes (``schema_version: 1``) for
robot-policy composition and Playground defaults.

.. currentmodule:: embodichain.lab.policy.config

.. autosummary::

   RobotSelectionCfg
   PolicySelectionCfg
   PlaygroundRuntimeCfg
   RobotPolicyCfg
   load_robot_policy_config
   compose_from_yaml

.. autoclass:: RobotSelectionCfg

.. autoclass:: PolicySelectionCfg

.. autoclass:: PlaygroundRuntimeCfg

.. autoclass:: RobotPolicyCfg
   :members:

.. autofunction:: load_robot_policy_config

.. autofunction:: compose_from_yaml

embodichain.lab.policy.playground
---------------------------------

Unified Playground session backends and high-level execution orchestrator.

.. currentmodule:: embodichain.lab.policy.playground

.. autosummary::

   PlaygroundResult
   PlaygroundSession
   NativeGymPlaygroundSession
   MotionPolicyPlaygroundSession
   ScenePlaygroundSession
   SimulationPlaygroundSession
   run_playground

.. autoclass:: PlaygroundResult
   :members:

.. autoclass:: PlaygroundSession
   :members:

.. autoclass:: NativeGymPlaygroundSession
   :members:

.. autoclass:: MotionPolicyPlaygroundSession
   :members:

.. autoclass:: ScenePlaygroundSession
   :members:

.. autoclass:: SimulationPlaygroundSession
   :members:

.. autofunction:: run_playground

embodichain.lab.policy.scene_session
------------------------------------

Host-owned scene preview, physics stepping, deterministic state reset, static
and runtime validation, and saved demo preset dispatch.

.. currentmodule:: embodichain.lab.policy.scene_session

.. autosummary::

   SceneArtifactStatus
   PreparedSceneArtifacts
   SceneBuildOptions
   SceneTerrainData
   SceneBuildResult
   SceneRunOptions
   ScenePlaygroundResult
   SceneValidationReport
   SceneProvider
   DirectSceneSession
   resolve_scene_provider
   validate_scene_spec
   run_scene_playground
   run_demo_playground

.. autoclass:: SceneArtifactStatus
   :members:

.. autoclass:: PreparedSceneArtifacts
   :members:

.. autoclass:: SceneBuildOptions
   :members:

.. autoclass:: SceneTerrainData

.. autoclass:: SceneBuildResult

.. autoclass:: SceneRunOptions
   :members:

.. autoclass:: ScenePlaygroundResult
   :members:

.. autoclass:: SceneValidationReport
   :members:

.. autoclass:: SceneProvider
   :members:

.. autoclass:: DirectSceneSession
   :members:

.. autofunction:: resolve_scene_provider

.. autofunction:: validate_scene_spec

.. autofunction:: run_scene_playground

.. autofunction:: run_demo_playground

embodichain.extensions.models.policy.flat_velocity_rl
-----------------------------------------------------

Shared DexSim ``ControlHub`` session adapter for official flat-velocity RL
checkpoints across ``g1_flat``, ``go1_flat``, ``go2_flat``, ``h1_2_flat``,
``anymal_c_flat``, and ``microduck_flat``.

.. currentmodule:: embodichain.extensions.models.policy.flat_velocity_rl

.. autosummary::

   ENV_ID_TO_TASK_KEY
   FlatVelocityRLSessionAdapter

.. autodata:: ENV_ID_TO_TASK_KEY

.. autoclass:: FlatVelocityRLSessionAdapter
   :members:

.. currentmodule:: None
