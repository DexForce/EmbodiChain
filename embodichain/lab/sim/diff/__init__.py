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
"""Differentiable Newton kinematics for EmbodiChain.

Bridges task-defined Warp kinematics into PyTorch autograd and exposes a
:class:`tape_context` manager for advanced users composing their own kernels.
The package does not advance the Newton dynamics solver.
"""

from __future__ import annotations

from .bridge import (
    NewtonStepFunc,
    tape_context,
)
from .dynamics_view import DifferentiableDynamicsView

__all__ = [
    "DifferentiableDynamicsView",
    "NewtonStepFunc",
    "tape_context",
]
