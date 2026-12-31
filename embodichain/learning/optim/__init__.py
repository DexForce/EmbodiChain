# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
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

"""Shared optimizer configs, builders, parameter ownership, Muon and averaging utilities."""

from __future__ import annotations

from .config import LRSchedulerCfg, OptimizerCfg
from .ema import build_ema, update_ema
from .factory import (
    bind_scheduler_horizon,
    build_lr_scheduler,
    build_optimizer,
    coerce_lr_scheduler_cfg,
    coerce_optimizer_cfg,
    get_registered_lr_scheduler_names,
    get_registered_optimizer_names,
    scheduler_needs_horizon,
)
from .muon import HiddenMuon, enable_muon_graph
from .parameter_groups import bind_parameters, validate_parameter_groups

__all__ = [
    "HiddenMuon",
    "LRSchedulerCfg",
    "OptimizerCfg",
    "bind_parameters",
    "bind_scheduler_horizon",
    "build_ema",
    "build_lr_scheduler",
    "build_optimizer",
    "coerce_lr_scheduler_cfg",
    "coerce_optimizer_cfg",
    "enable_muon_graph",
    "get_registered_lr_scheduler_names",
    "get_registered_optimizer_names",
    "scheduler_needs_horizon",
    "update_ema",
    "validate_parameter_groups",
]
