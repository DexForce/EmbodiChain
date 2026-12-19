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
* :mod:`embodichain.extensions.models.policy.flat_velocity_rl` and
  :mod:`embodichain.extensions.models.policy.microduck` supply reusable
  DexSim ``ControlHub`` session adapters shared by the Playground and DexPilot
  MCP.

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

embodichain.lab.policy
----------------------

Package-level re-exports for composing robots with policies, building unified
controllers, loading declarative YAML compositions, and launching Playground
sessions. Detailed signatures appear in the submodule sections below.

.. currentmodule:: embodichain.lab.policy

.. autosummary::

   ArtifactStatus
   ComposedRobotPolicy
   JointOrderBridge
   MotionPolicyAdapterController
   MotionPolicyPlaygroundSession
   NativeGymPlaygroundSession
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
   RobotPolicyCfg
   RobotPolicyController
   RobotSelectionCfg
   SessionCapabilitySpec
   SimulationPlaygroundSession
   attach_policy_to_robot
   compose_from_yaml
   compose_robot_policy
   default_policy_cache_dir
   load_robot_policy_config
   resolve_policy_provider
   run_playground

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
   default_policy_cache_dir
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

.. autofunction:: default_policy_cache_dir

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

.. autoclass:: SimulationPlaygroundSession
   :members:

.. autofunction:: run_playground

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

embodichain.extensions.models.policy.microduck
----------------------------------------------

Shared DexSim ``ControlHub`` session adapter and command helpers for Pollen
Robotics MicroDuck ONNX locomotion and trick behaviors.

.. currentmodule:: embodichain.extensions.models.policy.microduck

.. autosummary::

   MICRODUCK_JOINTS
   MICRODUCK_HOME
   microduck_command_at
   MicroDuckSessionAdapter

.. autodata:: MICRODUCK_JOINTS

.. autodata:: MICRODUCK_HOME

.. autofunction:: microduck_command_at

.. autoclass:: MicroDuckSessionAdapter
   :members:

.. currentmodule:: None
