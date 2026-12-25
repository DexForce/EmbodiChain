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
"""Unified Differentiable Physics Locomotion Benchmark Suite.

Evaluates APG, SHAC (eager & CUDA-Graph), AHAC, PPO, and SuperMimic on
Isaac Lab v3.0.0-aligned velocity tracking tasks backed by DexSim's native
C++/CUDA ``pure_mujoco`` analytic adjoint.
"""

from __future__ import annotations

from .robots import TASK_REGISTRY, LocoTaskSpec, get_task_spec, list_tasks

__all__ = [
    "LocoTaskSpec",
    "TASK_REGISTRY",
    "get_task_spec",
    "list_tasks",
]
