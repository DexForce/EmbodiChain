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

"""Dexterous grasp synthesis from a triangle mesh and a calibrated hand."""

from __future__ import annotations

from typing import Any

from .config import (
    DexterousFingerCfg,
    DexterousGraspPoseGeneratorCfg,
    DexterousHandCfg,
    DexterousPreshapeCfg,
)

__all__ = [
    "DexterousFingerCfg",
    "DexterousPreshapeCfg",
    "DexterousHandCfg",
    "DexterousGraspPoseGeneratorCfg",
    "DexterousGraspCandidates",
    "DexterousGraspPoseGenerator",
]


def __getattr__(name: str) -> Any:
    if name not in ("DexterousGraspCandidates", "DexterousGraspPoseGenerator"):
        raise AttributeError(name)
    from . import pose_generator

    value = getattr(pose_generator, name)
    globals()[name] = value
    return value
