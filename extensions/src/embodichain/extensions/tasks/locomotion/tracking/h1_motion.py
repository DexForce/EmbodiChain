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

"""Legacy environment ID and packed-state imports for the calibrated H1."""

from __future__ import annotations

from embodichain.lab.gym.utils.registration import register_env
from ._packed import PackedTrackingEnv, _state, _pack, _Options

__all__ = ["DexForceH1MotionEnv"]


@register_env(
    "DexForceH1MotionRL-v1",
    max_episode_steps=500,
    supports_rl=True,
    supports_handwritten_demo=False,
)
class DexForceH1MotionEnv(PackedTrackingEnv):
    """Default profile for untagged H1 deployments."""

    default_profile = "dexforce/h1"
