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
"""Differentiable simulation interfaces for EmbodiChain.

Exposes task-defined Newton kinematics Warp bridges (:class:`NewtonStepFunc`,
:class:`tape_context`), the read-only :class:`DifferentiableDynamicsView` for
DexUni rigid-body dynamics, and the managed differentiable CUDA 3D Gaussian
Splatting capture API (:class:`GaussianCameras`, :class:`GaussianCaptureInputs`,
:class:`GaussianAttributeOverride`, :class:`GaussianCaptureBinding`,
:class:`GaussianPoseBinding`, :func:`se3_exp`).
"""

from __future__ import annotations

from .bridge import (
    NewtonStepFunc,
    tape_context,
)
from .dynamics_view import DifferentiableDynamicsView
from .protocols import (
    DifferentiableContactProviderProtocol,
    DifferentiableParamSpecProtocol,
    MuJoCoDynamicsServiceProtocol,
    NewtonDynamicsServiceProtocol,
)
from .gaussian_capture import (
    GaussianAttributeOverride,
    GaussianCameras,
    GaussianCaptureBinding,
    GaussianCaptureInputs,
    GaussianPoseBinding,
    se3_exp,
)
from .newton_mujoco import (
    NewtonMuJoCoCodec,
    NewtonMuJoCoFunctionalDynamics,
    NewtonMuJoCoProvider,
    is_newton_mujoco_differentiable,
)

__all__ = [
    "DifferentiableContactProviderProtocol",
    "DifferentiableDynamicsView",
    "DifferentiableParamSpecProtocol",
    "GaussianAttributeOverride",
    "GaussianCameras",
    "GaussianCaptureBinding",
    "GaussianCaptureInputs",
    "GaussianPoseBinding",
    "MuJoCoDynamicsServiceProtocol",
    "NewtonDynamicsServiceProtocol",
    "NewtonMuJoCoCodec",
    "NewtonMuJoCoFunctionalDynamics",
    "NewtonMuJoCoProvider",
    "NewtonStepFunc",
    "is_newton_mujoco_differentiable",
    "se3_exp",
    "tape_context",
]
