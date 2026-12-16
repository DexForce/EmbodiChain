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

"""Kinematics computations and scalar motion profiles.

Private Warp kernels implement FEP, OPW, SRS, UR, and trapezoidal/Double-S profiles.
Stateful solver interfaces and robot configuration remain in
``embodichain.lab.sim.motion.solvers``.
Pure batched manipulability helpers live in :mod:`.manipulability`.
Differentiable fixed-step IK, SE(3) residuals and serial-chain FK/Jacobians
provide simulation-independent computation for Torch learning layers."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from embodichain.compute.kinematics.manipulability import (
    condition_number,
    select_jacobian_rows,
    yoshikawa_manipulability,
)

from .gravity import URDFGravityCompensation
from .dls import damped_least_squares_step, solve_dls_ik
from .periodic import nearest_periodic_equivalents
from .pose_error import pose_error
from .serial_chain import SerialChainKinematics
from .features import heading_rotation, heading_kinematic_features
from .matrix import matrix_product, matrix_vector_product
from .tree import TreeKinematics, LinkKinematics
from .types import DifferentiableIKCfg, DifferentiableIKResult

__all__ = [
    "KinematicModel",
    "FrameSelection",
    "BatchedPoseFK",
    "FKWorkspace",
    "URDFGravityCompensation",
    "matrix_product",
    "matrix_vector_product",
    "heading_rotation",
    "heading_kinematic_features",
    "TreeKinematics",
    "LinkKinematics",
    "damped_least_squares_step",
    "solve_dls_ik",
    "pose_error",
    "nearest_periodic_equivalents",
    "SerialChainKinematics",
    "DifferentiableIKCfg",
    "DifferentiableIKResult",
    "condition_number",
    "select_jacobian_rows",
    "yoshikawa_manipulability",
]


def __getattr__(name: str) -> Any:
    if name in {"KinematicModel", "FrameSelection", "BatchedPoseFK", "FKWorkspace"}:
        value = getattr(import_module(".pose_fk", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
