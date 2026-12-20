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
"""Differentiable Shadow Hand and state transfer for graph-captured SHAC."""

from __future__ import annotations

import torch
import warp as wp
from ._lab_dex import T
from ._lab_dex_grad import GradEnv
from .lab_shadow_approx import Hand, TASK_SPEC

__all__ = ["GradHand", "TASK_SPEC", "make_env"]


class ShadowAdjoint(GradEnv):
    differentiable = True

    def _bind_chain(self) -> None:
        # The five (or ten) chains are built together in Hand._tip_tables.
        pass

    tip_kinematics = Hand.tip_kinematics
    _phys_state = Hand._phys_state
    detach_state = Hand.detach_state

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[torch.Tensor, dict[str, object]]:
        with torch.no_grad():
            result = Hand.reset(self, seed=seed, options=options)
        self._last_con_out = self.q.new_zeros(self.num_envs, 1, 1)
        self.refresh()
        return result

    def evolve(self, targets: torch.Tensor) -> torch.Tensor:
        x = self._x
        warm = T(self.d.qacc_warmstart)
        for _ in range(self.control_substeps):
            warm.zero_()
            x, _ = self.adjoint.step(
                x, self.ctrl(targets, x, x[:, self.nq :]), None, params=self._params
            )
            self._invalid.add_(1.0 - self.adjoint.last_adjoint_valid.float())
            if torch.cuda.current_stream() == self.adjoint.capture_stream:
                # Reuse the registered Warp handle. A disposable wrapper
                # around this very stream would unregister it on destruction.
                with wp.ScopedStream(
                    self.adjoint._warp_stream, sync_enter=False, sync_exit=False
                ):
                    self._count()
            else:
                self.launch("capacity", self._count)
        return x

    def _extra_checkpoint_tensors(self) -> tuple[torch.Tensor, ...]:
        return self.goal, self.progress

    def _restore_extra_checkpoint_tensors(
        self, state: tuple[torch.Tensor, ...]
    ) -> None:
        self.goal, self.progress = state

    def restore_checkpoint_state(
        self, state_tensors: tuple[torch.Tensor, ...], metadata: dict[str, object]
    ) -> torch.Tensor:
        self._x, self._prev_action, self._last_con_out = state_tensors[:3]
        self._restore_extra_checkpoint_tensors(state_tensors[3:])
        self._step_count = metadata["step_count"].clone()
        self.obs = self.features(self._x, self._prev_action, self.goal, self.progress)
        return self.obs


class GradHand(ShadowAdjoint, Hand):
    pass


def make_env(
    num_envs: int, precision_mode: str = "fp32_refined", seed: int = 0
) -> GradHand:
    return GradHand(num_envs, precision_mode, seed)
