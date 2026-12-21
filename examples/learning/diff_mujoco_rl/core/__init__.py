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

"""Core differentiable MuJoCo RL benchmark infrastructure."""

from __future__ import annotations

from .base_env import DiffMuJoCoBaseEnv, build_pure_mujoco_solver, make_adjoint_config
from .fk import BatchedMuJoCoFK, axis_angle_to_mat, quat_wxyz_to_mat
from .runner import (
    BenchConfig,
    evaluate_policy,
    run_benchmark,
    verify_env_gradients,
)

__all__ = [
    "BatchedMuJoCoFK",
    "BenchConfig",
    "DiffMuJoCoBaseEnv",
    "axis_angle_to_mat",
    "build_pure_mujoco_solver",
    "evaluate_policy",
    "make_adjoint_config",
    "quat_wxyz_to_mat",
    "run_benchmark",
    "verify_env_gradients",
]
