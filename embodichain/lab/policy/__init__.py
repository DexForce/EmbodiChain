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

"""Robot-Policy composition, unified controllers, and Playground execution."""

from __future__ import annotations

from .composition import (
    ComposedRobotPolicy,
    attach_policy_to_robot,
    compose_robot_policy,
)
from .config import (
    PlaygroundRuntimeCfg,
    PolicySelectionCfg,
    RobotPolicyCfg,
    RobotSelectionCfg,
    compose_from_yaml,
    load_robot_policy_config,
)
from .controller import (
    JointOrderBridge,
    MotionPolicyAdapterController,
    PolicyAction,
    PolicyObservation,
    PolicyStepResult,
    RobotPolicyController,
)
from .playground import (
    MotionPolicyPlaygroundSession,
    NativeGymPlaygroundSession,
    PlaygroundResult,
    PlaygroundSession,
    ScenePlaygroundSession,
    SimulationPlaygroundSession,
    run_playground,
)
from .provider import (
    ArtifactStatus,
    LocalRunResolver,
    PlaygroundArtifactProvider,
    PlaygroundRunOptions,
    PolicyProvider,
    PreparedArtifacts,
    SessionCapabilitySpec,
    default_policy_cache_dir,
    iter_registered_providers,
    resolve_policy_provider,
)
from .scene_session import (
    DirectSceneSession,
    PreparedSceneArtifacts,
    SceneArtifactStatus,
    SceneBuildOptions,
    SceneBuildResult,
    ScenePlaygroundResult,
    SceneProvider,
    SceneRunOptions,
    SceneTerrainData,
    SceneValidationReport,
    resolve_scene_provider,
    run_demo_playground,
    run_scene_playground,
    validate_scene_spec,
)

__all__ = [
    "ArtifactStatus",
    "ComposedRobotPolicy",
    "DirectSceneSession",
    "JointOrderBridge",
    "LocalRunResolver",
    "MotionPolicyAdapterController",
    "MotionPolicyPlaygroundSession",
    "NativeGymPlaygroundSession",
    "PlaygroundResult",
    "PlaygroundArtifactProvider",
    "PlaygroundRunOptions",
    "PlaygroundRuntimeCfg",
    "PlaygroundSession",
    "PolicyAction",
    "PolicyObservation",
    "PolicyProvider",
    "PolicySelectionCfg",
    "PolicyStepResult",
    "PreparedArtifacts",
    "PreparedSceneArtifacts",
    "RobotPolicyCfg",
    "RobotPolicyController",
    "RobotSelectionCfg",
    "SceneArtifactStatus",
    "SceneBuildOptions",
    "SceneBuildResult",
    "ScenePlaygroundResult",
    "ScenePlaygroundSession",
    "SceneProvider",
    "SceneRunOptions",
    "SceneTerrainData",
    "SceneValidationReport",
    "SessionCapabilitySpec",
    "SimulationPlaygroundSession",
    "attach_policy_to_robot",
    "compose_from_yaml",
    "compose_robot_policy",
    "default_policy_cache_dir",
    "iter_registered_providers",
    "load_robot_policy_config",
    "resolve_policy_provider",
    "resolve_scene_provider",
    "run_demo_playground",
    "run_playground",
    "run_scene_playground",
    "validate_scene_spec",
]
