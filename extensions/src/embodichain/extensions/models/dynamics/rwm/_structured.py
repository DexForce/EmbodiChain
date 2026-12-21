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

"""Velocity-driven dynamics for the compact tracking presets."""

from __future__ import annotations

import torch
from torch import nn

from embodichain.compute.kinematics import heading_rotation, matrix_product
from embodichain.learning.models.normalizer import EmpiricalNormalizer
from embodichain.utils import configclass

from .kinematic import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
    integrate_heading_state,
)
from .robot_state import _body, _parts

__all__: list[str] = []


@configclass
class StructuredCfg(KinematicWorldModelCfg):
    """Keep integration and network normalization in checkpoint identity."""

    hidden_norm: str = "layer"
    substeps: int = 4


class StructuredModel(KinematicWorldModel):
    """Fit local corrections to a semi-implicit drift, score full increments."""

    cfg: StructuredCfg

    def _input_features(self) -> int:
        return 13 + 2 * len(self.cfg.joint_names)

    def _network_features(
        self, state: torch.Tensor, features: torch.Tensor | None
    ) -> torch.Tensor:
        if features is not None:
            return features[..., : self._input_features()]
        # Same prefix as heading_kinematic_features, without FK during fitting.
        p, r, v, w, q, qd = _parts(state)
        h = heading_rotation(r)
        orientation = matrix_product(h.transpose(-1, -2), r)
        return torch.cat(
            (
                p[..., 2:3],
                orientation[..., :, :2].transpose(-1, -2).flatten(-2),
                _body(h, v),
                _body(r, w),
                q - self.resting_position,
                qd,
            ),
            -1,
        )

    def _build_network(self) -> None:
        norms = {"layer": nn.LayerNorm, "rms": nn.RMSNorm}
        if self.cfg.hidden_norm not in norms or self.cfg.substeps < 1:
            raise ValueError(
                "Expected layer or rms normalization and positive substeps"
            )
        layers = []
        width = self.input_dim
        for hidden in self.cfg.hidden_dims:
            layers.extend(
                (
                    nn.Linear(width, hidden),
                    norms[self.cfg.hidden_norm](hidden, eps=1e-5),
                    nn.SiLU(),
                )
            )
            width = hidden
        out = nn.Linear(width, self.increment_dim)
        nn.init.zeros_(out.weight)
        nn.init.zeros_(out.bias)
        self.net = nn.Sequential(*layers, out)
        self.increment_normalizer = EmpiricalNormalizer(
            self.increment_dim, 1e-4, variance_epsilon=True
        )

    def _correct(
        self, state: torch.Tensor, delta: torch.Tensor, direction: float
    ) -> torch.Tensor:
        # For n semi-implicit substeps with a linear velocity ramp, average
        # velocity is v0 + (n+1)/(2n) * dv. Work in EC's own increment frames.
        _, r, v, w, q, qd = _parts(state)
        dp, dr, dv, dw, dq, dqd = delta.split(
            (3, 3, 3, 3, q.shape[-1], q.shape[-1]), -1
        )
        a = 0.5 + 0.5 / self.cfg.substeps
        dt = direction * self.cfg.step_dt
        return torch.cat(
            (
                dp + dt * (_body(heading_rotation(r), v) + a * dv),
                dr + dt * (_body(r, w) + a * dw),
                dv,
                dw,
                dq + dt * (qd + a * dqd),
                dqd,
            ),
            -1,
        )

    def _update_output(self, increment: torch.Tensor, state: torch.Tensor) -> None:
        self.increment_normalizer.update(increment.reshape(-1, self.increment_dim))
        super()._update_output(self._correct(state, increment, -1.0), state)

    def _integrate(self, state: torch.Tensor, increment: torch.Tensor) -> torch.Tensor:
        return integrate_heading_state(state, self._correct(state, increment, 1.0))

    def error_scale(self) -> torch.Tensor:
        """Scale the supervised error by full increments, not residuals."""
        return self.increment_normalizer.scale
