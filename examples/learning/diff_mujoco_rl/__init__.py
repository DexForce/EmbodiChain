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

"""Differentiable MuJoCo RL benchmark suite and SHAC/AHAC/CG-SHAC vs PPO configs."""

from ._registry import (
    ALL_REGISTERED_ENV_NAMES,
    DIFF_MUJOCO_ENV_SPECS,
    SUPERMIMIC_ENV_SPECS,
    register_all_envs,
)

__all__ = [
    "ALL_REGISTERED_ENV_NAMES",
    "DIFF_MUJOCO_ENV_SPECS",
    "SUPERMIMIC_ENV_SPECS",
    "register_all_envs",
]
