embodichain.lab.task_program.language
=====================================

.. automodule:: embodichain.lab.task_program.language
   :no-autosummary:
   :members:
   :undoc-members:
   :exclude-members: SegmentContractCfg, SegmentEvidenceCfg, ConditionValidatorCfg

   Task Program source is represented by executable-free schema values. The
   same package owns strict JSON/YAML decoding, reference validation, bounded
   loading, and pathful configuration errors.

   .. autosummary::

      ArticulationJointPositionValidatorCfg
      BarrierCfg
      ConfigPath
      ConfigPathPart
      CyclicPoseTargetCfg
      PoseTargetCfg
      SceneRelativePoseTargetCfg
      MoveHeldObjectCfg
      HoldPostCfg
      NormalizedTaskProgram
      REGISTERED_CALL_SHORTHANDS
      SCHEMA_KINDS
      build_task_program_json_schema
      dump_concise_yaml
      migrate_deployment_dict
      migrate_integration_dict
      migrate_program_dict
      normalize_task_program
      HandOverCfg
      InvokeCfg
      ObjectNearRelativeTargetValidatorCfg
      ObjectNearTargetValidatorCfg
      ParallelCfg
      PickCfg
      PlaceCfg
      PoseCfg
      RegisteredSemanticCallCfg
      RepeatCfg
      SceneReferenceRole
      SegmentCfg
      ConditionValidatorCfg
      SegmentContractCfg
      SegmentEvidenceCfg
      SequenceCfg
      TargetRefCfg
      TaskProgramCfg
      TaskProgramConfigError
      TaskProgramDecodeError
      TaskProgramIntegrationCfg
      TaskProgramValidationContext
      TaskProgramValidationError
      WaitStablePostCfg
      decode_task_program
      load_task_program
      loads_task_program_json
      parse_task_program_json
      render_config_path
      validate_task_program

Configuration paths and reference roles
---------------------------------------

.. currentmodule:: embodichain.lab.task_program.language

These exported values describe configuration paths and reference categories.

.. autodata:: ConfigPath

.. autodata:: ConfigPathPart

.. autodata:: SceneReferenceRole

Authoring and effective call contracts
--------------------------------------

The normalizer expands shorthand into the same strict AST and retains original
source locations. Deployment catalogs supply Demo Skill aliases and effective
argument contracts; normalization never constructs a simulator.

.. automodule:: embodichain.lab.task_program.language.authoring
   :members:
   :no-index:

.. automodule:: embodichain.lab.task_program.language.json_schema
   :members:
   :no-index:

.. automodule:: embodichain.lab.task_program.language.migrate
   :members:
   :no-index:

.. autoclass:: embodichain.lab.task_program.language.semantic_contracts.SemanticCallContract
   :members:
