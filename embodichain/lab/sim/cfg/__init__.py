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

"""Public simulation-configuration facade.

The implementation is split by domain while this package preserves the
historical ``embodichain.lab.sim.cfg`` import surface.
"""

from __future__ import annotations

from typing import Literal

from embodichain.data import get_data_path

from ..shapes import MeshCfg, MeshCollisionApproximation, MeshCollisionCfg, ShapeCfg
from ..motion.workspace.cfg import RobotWorkspaceCfg
from .articulation import (
    ArticulationCfg,
    ArticulationRootPropertiesCfg,
    JointDrivePropertiesCfg,
    LinkPhysicsOverrideCfg,
    MimicComplianceCfg,
    NewtonJointDrivePropertiesCfg,
    _normalize_joint_target_mode,
    _raise_removed_articulation_cfg_fields,
    link_attrs_from_dict,
)
from .attachments import (
    DeformableAttachmentCfg,
    ParticleCurveDriveCfg,
    ParticleSeamReleaseCfg,
)
from .asset import AssetPhysicsMode, ObjectBaseCfg, _resolve_asset_physics_mode
from .fluid import FluidObjectCfg, FluidSpawnCfg, FluidRenderCfg
from .source import UsdSourceCfg
from .cable import (
    CableAttachmentCfg,
    CableObjectCfg,
    CablePhysicsCfg,
    CablePlasticityCfg,
)
from .usd import UsdImportCfg
from .deformable import (
    ClothPlasticityCfg,
    SoftBodyPlasticityCfg,
    MaterialPointModelCfg,
    TetrahedralModelCfg,
    TriangleSurfaceModelCfg,
    SurfaceElementPropertiesCfg,
    VolumeDeformableMeshingCfg,
    VolumeDeformablePhysicsCfg,
    SurfaceDeformablePhysicsCfg,
    DeformableObjectCfg,
    SurfaceDeformableObjectCfg,
    VolumeDeformableObjectCfg,
)

# Compatibility names retained for users of the pre-Spawn soft/cloth API.
SoftObjectCfg = VolumeDeformableObjectCfg
ClothObjectCfg = SurfaceDeformableObjectCfg
from .rigid import (
    CollisionPropertiesCfg,
    DefaultCollisionPropertiesCfg,
    DefaultRigidBodyPropertiesCfg,
    MassPropertiesCfg,
    NewtonCollisionPropertiesCfg,
    NewtonRigidBodyMaterialCfg,
    RigidBodyMaterialCfg,
    RigidBodyPhysicsCfg,
)
from .rigid_object import RigidObjectCfg, RigidObjectGroupCfg
from .visual_object import VisualObjectCfg
from .visuals import GaussianSplatCfg, VisualElementCfg, GaussianRenderCfg
from .scene import LightCfg
from .constraint import BodyRefCfg, RigidConstraintCfg
from .physics import (
    DefaultPhysicsCfg,
    GPUMemoryCfg,
    NewtonCollisionPipelineCfg,
    NewtonPhysicsCfg,
    PhysicsBackendCfg,
    physics_backend_from_cfg,
    physics_cfg_for_backend,
    validate_physics_cfg,
)
from .rendering import DenoisingCfg, DenoisingMode, DLSSCfg, NRDCfg, RenderCfg
from .urdf import URDFCfg
from .viewer import MarkerCfg, WindowCameraPoseCfg, WindowCaptureCfg, WindowRecordCfg

# The renderer selection code intentionally mutates this package-level value.
DEFAULT_RENDERER: Literal["auto", "no-render", "hybrid", "fast-rt", "rt"] = "auto"

# Robot imports are kept last because SolverCfg discovery imports simulation
# modules that themselves rely on the public facade above.
from .robot import RobotCfg, RobotPresetCfg  # noqa: E402
from .gripper import ParallelJawGripperCfg  # noqa: E402

__all__ = [
    "FluidObjectCfg",
    "FluidSpawnCfg",
    "FluidRenderCfg",
    "DEFAULT_RENDERER",
    "AssetPhysicsMode",
    "DenoisingCfg",
    "DenoisingMode",
    "DLSSCfg",
    "NRDCfg",
    "RenderCfg",
    "GPUMemoryCfg",
    "PhysicsBackendCfg",
    "DefaultPhysicsCfg",
    "NewtonCollisionPipelineCfg",
    "NewtonPhysicsCfg",
    "physics_cfg_for_backend",
    "physics_backend_from_cfg",
    "validate_physics_cfg",
    "MarkerCfg",
    "WindowRecordCfg",
    "WindowCaptureCfg",
    "WindowCameraPoseCfg",
    "ShapeCfg",
    "MeshCfg",
    "MeshCollisionApproximation",
    "MeshCollisionCfg",
    "MassPropertiesCfg",
    "DefaultRigidBodyPropertiesCfg",
    "CollisionPropertiesCfg",
    "DefaultCollisionPropertiesCfg",
    "NewtonCollisionPropertiesCfg",
    "RigidBodyMaterialCfg",
    "NewtonRigidBodyMaterialCfg",
    "RigidBodyPhysicsCfg",
    "ObjectBaseCfg",
    "UsdSourceCfg",
    "UsdImportCfg",
    "LightCfg",
    "RigidObjectCfg",
    "VisualObjectCfg",
    "GaussianSplatCfg",
    "VisualElementCfg",
    "GaussianRenderCfg",
    "CableObjectCfg",
    "CablePhysicsCfg",
    "CablePlasticityCfg",
    "ClothPlasticityCfg",
    "SoftBodyPlasticityCfg",
    "CableAttachmentCfg",
    "DeformableAttachmentCfg",
    "ParticleCurveDriveCfg",
    "ParticleSeamReleaseCfg",
    "DeformableObjectCfg",
    "MaterialPointModelCfg",
    "TetrahedralModelCfg",
    "TriangleSurfaceModelCfg",
    "VolumeDeformableObjectCfg",
    "SurfaceDeformableObjectCfg",
    "SoftObjectCfg",
    "ClothObjectCfg",
    "RigidObjectGroupCfg",
    "BodyRefCfg",
    "RigidConstraintCfg",
    "SurfaceElementPropertiesCfg",
    "VolumeDeformableMeshingCfg",
    "VolumeDeformablePhysicsCfg",
    "SurfaceDeformablePhysicsCfg",
    "ArticulationRootPropertiesCfg",
    "MimicComplianceCfg",
    "LinkPhysicsOverrideCfg",
    "link_attrs_from_dict",
    "JointDrivePropertiesCfg",
    "NewtonJointDrivePropertiesCfg",
    "ArticulationCfg",
    "URDFCfg",
    "RobotCfg",
    "RobotPresetCfg",
    "ParallelJawGripperCfg",
    "RobotWorkspaceCfg",
    "get_data_path",
]
