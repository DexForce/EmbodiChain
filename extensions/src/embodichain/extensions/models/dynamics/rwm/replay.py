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

"""Project shared replay windows onto the RWM supervision fields."""

from __future__ import annotations

import torch

from embodichain.learning.dynamics.replay import (
    ReplayWindowSampler,
    TransitionReplay as _TransitionReplay,
)

__all__ = ["TransitionReplay"]


class TransitionReplay(_TransitionReplay):
    """Keep the RWM sampling API on the shared physical transition ring.

    See :class:`embodichain.learning.dynamics.replay.TransitionReplay` for the
    constructor, storage budget, history and snapshot contracts. Tasks bind
    their own selection fields on the shared sampler and gather ``model_fields``.
    """

    model_fields = ("state", "next_state", "action", "context")

    def sample_complete_windows(
        self,
        batch_size: int,
        horizon: int,
        *,
        preferred_frames: torch.Tensor | None = None,
        preferred_count: int = 0,
        consecutive_frames: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Gather only intact supervised windows, respecting ring and reset boundaries.

        Args:
            batch_size: Number of complete windows required.
            horizon: Number of consecutive transitions.
            preferred_frames: Optional Boolean lookup by recorded frame index.
            preferred_count: Slots reserved for preferred starts when available.
            consecutive_frames: Reject jumps in the recorded reference frame.
                Frame lookup requires a scalar int64 field. Optional usable flags
                must be scalar booleans.

        Returns:
            Owned state, successor, action, context and validity tensors. The
            uniform path uses the same draws and order as filtering fourfold
            oversampled windows. A terminal transition may end a window.
        """
        return self.window_sampler(
            batch_size,
            horizon,
            preferred_frames=preferred_frames,
            preferred_count=preferred_count,
            consecutive_frames=consecutive_frames,
        ).sample()

    def window_sampler(
        self,
        batch_size: int,
        horizon: int,
        *,
        preferred_frames: torch.Tensor | None = None,
        preferred_count: int = 0,
        consecutive_frames: bool = False,
    ) -> ReplayWindowSampler:
        """Bind fixed windows using the original RWM metadata conventions.

        Args:
            batch_size: Number of intact windows to gather.
            horizon: Number of transitions per window.
            preferred_frames: Boolean preference lookup indexed by frame.
            preferred_count: Maximum number of priority slots.
            consecutive_frames: Reject discontinuities in reference indices.

        Returns:
            A reusable sampler whose selection and gather can be captured independently.
        """
        if (consecutive_frames or preferred_count) and "frame" not in self.extra_fields:
            raise ValueError("Window selection requires recorded frames")
        return ReplayWindowSampler(
            self,
            batch_size,
            horizon,
            valid_field="usable" if "usable" in self.extra_fields else None,
            index_field="frame",
            consecutive=consecutive_frames,
            preferred_mask=preferred_frames,
            preferred_count=preferred_count,
            fields=self.model_fields,
        )
