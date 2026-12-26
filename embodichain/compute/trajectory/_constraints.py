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

"""Temporal constraints for joint trajectories."""

from __future__ import annotations

import numpy as np

__all__: list[str] = []


def limit_rate(x: np.ndarray, limit: float | np.ndarray) -> np.ndarray:
    """Bound adjacent joint increments by averaging both Lipschitz envelopes."""
    if (abs(np.diff(x, axis=0)) <= limit).all():
        return x
    t = np.arange(len(x))[:, None] * limit
    high = np.maximum(
        np.maximum.accumulate(x + t, axis=0) - t,
        np.maximum.accumulate((x - t)[::-1], axis=0)[::-1] + t,
    )
    low = np.minimum(
        np.minimum.accumulate(x - t, axis=0) + t,
        np.minimum.accumulate((x + t)[::-1], axis=0)[::-1] - t,
    )
    return (low + high) * 0.5
