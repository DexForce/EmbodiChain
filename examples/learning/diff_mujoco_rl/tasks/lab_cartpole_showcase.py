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

"""Default Box observations and Box actions of the Isaac Lab cartpole showcase."""

from .lab_cartpole import _LabCartpole, TASK_SPEC

__all__ = ["make_env", "TASK_SPEC"]


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> _LabCartpole:
    """Build the default showcase preset.

    Args:
        num_envs: Number of parallel worlds.
        precision_mode: Suite adjoint precision preset.
        seed: Initial reset seed.

    Returns:
        A vectorized cartpole with the pole observation first.
    """
    return _LabCartpole(num_envs, precision_mode, seed, showcase=True)
