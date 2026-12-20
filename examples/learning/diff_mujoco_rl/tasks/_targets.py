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

"""Target state shared by the free-body and linear pushing tasks."""

from __future__ import annotations

import zlib

import torch

from ._models import _ModelEnv

__all__: list[str] = []


class _TargetEnv(_ModelEnv):
    """Keep targets in the same graph checkpoint as the simulated state."""

    def _generator(self, generator: torch.Generator | None) -> torch.Generator | None:
        if generator is not None:
            # The Gym host uses a separate named stream for differentiable resets.
            seed = (generator.initial_seed() + zlib.crc32(b"differentiation")) % (
                2**63 - 1
            )
            self._rng = torch.Generator(device=self.device).manual_seed(seed)
        return None if self.graph_capture_mode else self._rng

    def _reset_task_buffers(self, reset_mask: torch.Tensor | None) -> None:
        self.target = (
            self._next_target
            if reset_mask is None
            else torch.where(reset_mask[:, None], self._next_target, self.target)
        )

    def _extra_checkpoint_tensors(self) -> tuple[torch.Tensor, ...]:
        return (self.target,)

    def _restore_extra_checkpoint_tensors(
        self, extra: tuple[torch.Tensor, ...]
    ) -> None:
        (self.target,) = extra

    def _step_wrench(self, phys_state: torch.Tensor) -> torch.Tensor:
        # Hold the force fixed throughout the four physics substeps.
        return self._force
