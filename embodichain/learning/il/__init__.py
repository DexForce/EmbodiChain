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

"""Interactive imitation learning with expert-labelled policy rollouts."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .types import (
    BetaScheduleCfg,
    DaggerCfg,
    ExpertLabels,
    ExpertPolicy,
    PolicyAdapter,
    CollectionRequest,
    CollectionBackend,
    TorchPolicyAdapter,
)

from .dagger import (
    DaggerActions,
    DaggerRound,
    advance_round,
    dagger_actions,
    expert_window_mask,
    mixed_rollout_step,
)

__all__ = [
    "DaggerActions",
    "DaggerRound",
    "advance_round",
    "dagger_actions",
    "expert_window_mask",
    "mixed_rollout_step",
    "BetaScheduleCfg",
    "DaggerCfg",
    "ExpertLabels",
    "ExpertPolicy",
    "PolicyAdapter",
    "CollectionRequest",
    "CollectionBackend",
    "TorchPolicyAdapter",
    "DaggerCollector",
    "DaggerDataset",
    "DaggerDataView",
    "single_step_batch",
    "DaggerTrainer",
    "DaggerPhaseCfg",
    "DaggerPhaseController",
    "StageReplayCfg",
    "StageReplayPolicy",
    "CoverageReleaseCfg",
    "CoverageReleaseLedger",
    "StreamingDaggerCfg",
    "StreamingDaggerTrainer",
    "TaskProgramExpertCfg",
    "TaskProgramExpert",
    "TaskProgramExpertUnavailable",
]


def __getattr__(name: str) -> Any:
    modules = {
        "DaggerCollector": "collector",
        "DaggerDataset": "dataset",
        "DaggerDataView": "dataset",
        "single_step_batch": "dataset",
        "DaggerTrainer": "trainer",
        "DaggerPhaseCfg": "phases",
        "DaggerPhaseController": "phases",
        "StageReplayCfg": "experiments",
        "StageReplayPolicy": "experiments",
        "CoverageReleaseCfg": "experiments",
        "CoverageReleaseLedger": "experiments",
        "StreamingDaggerCfg": "streaming",
        "StreamingDaggerTrainer": "streaming",
        "TaskProgramExpertCfg": "task_program",
        "TaskProgramExpert": "task_program",
        "TaskProgramExpertUnavailable": "task_program",
    }
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(f".{modules[name]}", __name__), name)
    globals()[name] = value
    return value
