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
"""Analytic hand dynamics with a detached online CNN embedding."""

from __future__ import annotations

import torch
from .lab_shadow_approx_grad import ShadowAdjoint
from .lab_shadow_camera_approx import Camera, TASK_SPEC

__all__ = ["GradCamera", "TASK_SPEC", "make_env"]


class GradCamera(ShadowAdjoint, Camera):
    @property
    def graph_capture_mode(self) -> bool:
        return getattr(self, "_building_graph", False)

    @graph_capture_mode.setter
    @torch.no_grad()
    def graph_capture_mode(self, building: bool) -> None:
        if building == self.graph_capture_mode:
            return
        self._building_graph = building
        if not getattr(self, "vision_training", False):
            return

        # Two SHAC capture warmups must not count as real supervision.
        # Restore in place so the replayed graph still uses the same pointers.
        def buffers():
            return [
                v
                for state in self.optim.state.values()
                for v in state.values()
                if torch.is_tensor(v)
            ]

        stream = self.adjoint.capture_stream
        if building:
            self._saved_cnn = [
                v.detach().clone() for v in (*self.encoder.parameters(), *buffers())
            ]
            stream.wait_stream(torch.cuda.current_stream())
        elif hasattr(self, "_saved_cnn"):
            with torch.cuda.stream(stream):
                for i, v in enumerate((*self.encoder.parameters(), *buffers())):
                    if i < len(self._saved_cnn):
                        v.copy_(self._saved_cnn[i])
                        self._saved_cnn[i].record_stream(stream)
                    else:
                        v.zero_()
            torch.cuda.current_stream().wait_stream(stream)
            del self._saved_cnn

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[torch.Tensor, dict[str, object]]:
        self.embedding = None
        return ShadowAdjoint.reset(self, seed=seed, options=options)

    def _extra_checkpoint_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.goal, self.progress, self.embedding

    def _restore_extra_checkpoint_tensors(
        self, state: tuple[torch.Tensor, ...]
    ) -> None:
        self.goal, self.progress, self.embedding = state


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> GradCamera:
    return GradCamera(num_envs, precision_mode, seed)
