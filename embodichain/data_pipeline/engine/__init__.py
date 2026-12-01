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

"""Process-safe shared buffer (``OnlineDataEngine``) that decouples simulation producers from training consumers."""

from __future__ import annotations

from .data import (
    LabelledGroup,
    OnlineDataBudgetExhaustedError,
    OnlineDataEngine,
    OnlineDataEngineCfg,
    OnlineDataEngineState,
    OnlineDataWorkerError,
)

from .language import SharedLanguageRegistry

__all__ = [
    "LabelledGroup",
    "OnlineDataBudgetExhaustedError",
    "OnlineDataEngine",
    "OnlineDataEngineCfg",
    "OnlineDataEngineState",
    "OnlineDataWorkerError",
    "SharedLanguageRegistry",
]
