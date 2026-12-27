# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Velocity-driven dynamics for the compact tracking presets."""

from __future__ import annotations

import torch
from torch import nn

from embodichain.compute.kinematics import heading_rotation, matrix_product
from embodichain.utils import configclass

from .kinematic import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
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

    def _drift_weight(self) -> float:
        # For n equal substeps and a linear velocity ramp the integrated
        # velocity is v0 + (n+1)/(2n) * dv.
        if self.cfg.semi_implicit is not None:
            return self.cfg.semi_implicit
        if self.cfg.substeps < 1:
            raise ValueError("Expected positive substeps")
        return 0.5 + 0.5 / self.cfg.substeps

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
