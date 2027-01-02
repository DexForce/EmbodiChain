# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Composable open-source differentiable rigid-body physics extension."""

from .collision import (
    NewtonTangentPlaneCollision,
    NoCollision,
    SmoothAnalyticCollision,
    build_collision,
)
from .contact_forces import (
    ModularKelvinVoigtContactForce,
    NativeNewtonContactForce,
    SmoothSoftplusContactForce,
    build_contact_force,
)
from .integrators import (
    FeatherstoneIntegrator,
    MuJoCoWarpDiffIntegrator,
    SemiImplicitIntegrator,
    build_integrator,
)
from .interfaces import (
    DiffCollisionModule,
    DiffContactBatch,
    DiffContactForceModule,
    DiffIntegratorModule,
    DiffParamBinder,
)
from .params import (
    COMPOSABLE_PARAM_KEYS,
    ComposableParamBinder,
    ComposableParamSpec,
)
from .provider import (
    ComposableContactView,
    ComposableDiffFunctionalDynamics,
    ComposableDiffProvider,
    ComposableDiffSolver,
)

__all__ = [
    "COMPOSABLE_PARAM_KEYS",
    "ComposableContactView",
    "ComposableDiffFunctionalDynamics",
    "ComposableDiffProvider",
    "ComposableDiffSolver",
    "ComposableParamBinder",
    "ComposableParamSpec",
    "DiffCollisionModule",
    "DiffContactBatch",
    "DiffContactForceModule",
    "DiffIntegratorModule",
    "DiffParamBinder",
    "FeatherstoneIntegrator",
    "ModularKelvinVoigtContactForce",
    "MuJoCoWarpDiffIntegrator",
    "NativeNewtonContactForce",
    "NewtonTangentPlaneCollision",
    "NoCollision",
    "SemiImplicitIntegrator",
    "SmoothAnalyticCollision",
    "SmoothSoftplusContactForce",
    "build_collision",
    "build_contact_force",
    "build_integrator",
]
