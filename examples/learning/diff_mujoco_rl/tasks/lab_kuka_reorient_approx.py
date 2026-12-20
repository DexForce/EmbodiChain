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
"""Isaac Lab Kuka-Allegro reorient task for forward-only training."""

from __future__ import annotations


from ._lab_kuka import Kuka

TASK_SPEC = {"hidden": (256, 128)}


def make_env(num_envs, precision_mode="fp32", seed=0):
    return Kuka(num_envs, precision_mode, seed, reorient=True)
