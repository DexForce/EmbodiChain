# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Task Program source schema, strict decoding, validation, and loading."""

from __future__ import annotations

from .decoder import (
    ConfigPath,
    ConfigPathPart,
    SceneReferenceRole,
    TaskProgramConfigError,
    TaskProgramDecodeError,
    TaskProgramValidationContext,
    TaskProgramValidationError,
    decode_task_program,
    render_config_path,
    validate_task_program,
)
from .loader import load_task_program, loads_task_program_json, parse_task_program_json
from .schema import (
    ArticulationJointPositionValidatorCfg,
    BarrierCfg,
    ConditionValidatorCfg,
    CyclicPoseTargetCfg,
    HandOverCfg,
    InvokeCfg,
    ObjectNearRelativeTargetValidatorCfg,
    ObjectNearTargetValidatorCfg,
    ObjectLiftedValidatorCfg,
    ObjectRelativePositionValidatorCfg,
    ObjectUprightValidatorCfg,
    ParallelCfg,
    PickCfg,
    PlaceCfg,
    PoseCfg,
    PoseTargetCfg,
    SceneRelativePoseTargetCfg,
    MoveHeldObjectCfg,
    HoldPostCfg,
    RegisteredSemanticCallCfg,
    RepeatCfg,
    SegmentCfg,
    SegmentContractCfg,
    SegmentEvidenceCfg,
    SequenceCfg,
    TargetRefCfg,
    TaskProgramCfg,
    TaskProgramIntegrationCfg,
    WaitStablePostCfg,
)

from .authoring import (
    NormalizedTaskProgram,
    REGISTERED_CALL_SHORTHANDS,
    normalize_task_program,
)
from .json_schema import SCHEMA_KINDS, build_task_program_json_schema
from .migrate import (
    dump_concise_yaml,
    migrate_deployment_dict,
    migrate_integration_dict,
    migrate_program_dict,
)

__all__ = [
    "NormalizedTaskProgram",
    "REGISTERED_CALL_SHORTHANDS",
    "SCHEMA_KINDS",
    "build_task_program_json_schema",
    "dump_concise_yaml",
    "migrate_deployment_dict",
    "migrate_integration_dict",
    "migrate_program_dict",
    "normalize_task_program",
    "PoseTargetCfg",
    "SceneRelativePoseTargetCfg",
    "MoveHeldObjectCfg",
    "HoldPostCfg",
    "ArticulationJointPositionValidatorCfg",
    "BarrierCfg",
    "ConditionValidatorCfg",
    "ConfigPath",
    "ConfigPathPart",
    "CyclicPoseTargetCfg",
    "HandOverCfg",
    "InvokeCfg",
    "ObjectNearRelativeTargetValidatorCfg",
    "ObjectNearTargetValidatorCfg",
    "ObjectLiftedValidatorCfg",
    "ObjectRelativePositionValidatorCfg",
    "ObjectUprightValidatorCfg",
    "ParallelCfg",
    "PickCfg",
    "PlaceCfg",
    "PoseCfg",
    "RegisteredSemanticCallCfg",
    "RepeatCfg",
    "SceneReferenceRole",
    "SegmentCfg",
    "SegmentContractCfg",
    "SegmentEvidenceCfg",
    "SequenceCfg",
    "TargetRefCfg",
    "TaskProgramCfg",
    "TaskProgramConfigError",
    "TaskProgramDecodeError",
    "TaskProgramIntegrationCfg",
    "TaskProgramValidationContext",
    "TaskProgramValidationError",
    "WaitStablePostCfg",
    "decode_task_program",
    "load_task_program",
    "loads_task_program_json",
    "parse_task_program_json",
    "render_config_path",
    "validate_task_program",
]
