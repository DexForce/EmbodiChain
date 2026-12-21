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

"""Registered OpenArm table lift factory."""

from __future__ import annotations

from .table_lift import TableLift

__all__ = ["make_env"]


def make_env(
    num_envs: int = 256,
    precision_mode: str = "fp32_refined",
    seed: int = 0,
    device: str = "cuda:0",
) -> TableLift:
    """Build the OpenArm continuous-action cube lift task."""
    return TableLift(
        "openarm",
        num_envs=num_envs,
        precision_mode=precision_mode,
        seed=seed,
        device=device,
    )
