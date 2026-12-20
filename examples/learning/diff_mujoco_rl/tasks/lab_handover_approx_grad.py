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
"""Analytic adjoint for the shared-policy handover."""

from __future__ import annotations

from .lab_shadow_approx_grad import ShadowAdjoint
from .lab_handover_approx import Handover, TASK_SPEC

__all__ = ["GradHandover", "TASK_SPEC", "make_env"]


class GradHandover(ShadowAdjoint, Handover):
    pass


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> GradHandover:
    return GradHandover(num_envs, precision_mode, seed)
