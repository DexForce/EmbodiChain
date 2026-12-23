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

"""Legacy environment ID and imports for managed-scene checkpoints."""

from __future__ import annotations

from embodichain.lab.gym.utils.registration import register_env
from embodichain.utils import configclass

from ._scene import SceneOptions, SceneTrackingEnv

__all__ = ["G1MotionCfg", "UnitreeG1MotionEnv"]


@configclass
class G1MotionCfg(SceneOptions):
    """Retain the original motion archive default for direct config construction."""

    motion_path: str = "LAFAN1G1/motion.npz"


@register_env("UnitreeG1MotionRL-v1", max_episode_steps=500, supports_rl=True)
class UnitreeG1MotionEnv(SceneTrackingEnv):
    """Default profile for untagged G1 deployments."""

    default_profile = "unitree/g1"
