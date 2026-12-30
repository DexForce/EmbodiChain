# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Velocity-driven dynamics for the compact tracking presets."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from embodichain.compute.kinematics import heading_rotation, matrix_product
from embodichain.utils import configclass

from .kinematic import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
    _Features,
)
from .robot_state import _body, _parts, robot_state_features

__all__: list[str] = []


@configclass
class StructuredCfg(KinematicWorldModelCfg):
    """Keep integration and network normalization in checkpoint identity."""

    hidden_norm: str = "layer"
    substeps: int = 4
    body_frame: bool = False
    drive_features: tuple[tuple[float, float, float, float], ...] = ()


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
        joints = len(self.cfg.joint_names)
        # Height, local position & velocity, proximity, velocity near ground and PD.
        return (
            (10 if self.body_frame else 13)
            + 2 * joints
            + (12 * joints if self.cfg.drive_features else 0)
        )

    def _network_features(
        self,
        state: torch.Tensor,
        features: _Features | None,
        action: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        if isinstance(features, tuple) and not (
            self.body_frame and self.cfg.drive_features
        ):
            raise ValueError("Local origins require body-frame contact features")
        prefix = (
            robot_state_features(state)
            if self.body_frame
            else self._heading_features(state, features)
        )
        if not self.cfg.drive_features:
            return prefix
        # Propagate relative velocities directly. No yaw projection or subtraction
        # of large world coordinates, even when the pelvis points straight up.
        p, r, v, w, q, qd = _parts(state)
        if isinstance(features, tuple):
            x, u = features
        else:
            tree, moving = self._geometry(state.device)
            zero = torch.zeros_like(v)
            links = tree.evaluate(
                zero, self.identity.expand_as(r), q, zero, _body(r, w), qd
            )
            x = links.position.index_select(-2, moving)
            u = links.linear_velocity.index_select(-2, moving)
        height = p[..., 2:3] + (r[..., None, 2, :] * x).sum(-1)
        near = torch.exp(height.clamp_min(-0.02) * (-1 / 0.03))
        weighted = near.unsqueeze(-1) * (u + _body(r, v).unsqueeze(-2))
        bias = context[..., 1 : 1 + q.shape[-1]]
        scale, kp, kd = self.drive.unbind()
        torque = kp * (self.resting_position + scale * action - bias - q) - kd * qd
        return torch.cat(
            (
                prefix,
                height.clamp(-0.05, 1.5),
                x.flatten(-2),
                u.flatten(-2),
                near,
                weighted.flatten(-2),
                torque.clamp(-1, 1),
            ),
            -1,
        )

    def _heading_features(
        self, state: torch.Tensor, features: torch.Tensor | None
    ) -> torch.Tensor:
        if features is not None:
            return features[..., : 13 + 2 * len(self.cfg.joint_names)]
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

    def get_extra_state(self) -> dict[str, Any]:
        """Preserve the original heading-only checkpoint layout when inactive."""
        state = super().get_extra_state()
        for key in ("body_frame", "drive_features"):
            if not state["config"][key]:
                del state["config"][key]
        return state

    def _build_network(self) -> None:
        if self.cfg.drive_features:
            drive = torch.tensor(self.cfg.drive_features, dtype=torch.float32)
            n = len(self.cfg.joint_names)
            if (
                drive.shape != (n, 4)
                or self.cfg.action_dim != n
                or self.cfg.context_dim < 1 + n
                or not torch.isfinite(drive).all()
                or (drive[:, (0, 3)] <= 0).any()
                or (drive[:, 1:3] < 0).any()
            ):
                raise ValueError(
                    "Expected one finite drive row and one encoder bias per joint"
                )
            scale, kp, kd, effort = drive.unbind(-1)
            self.register_buffer(
                "drive",
                torch.stack((scale, kp / effort, kd / effort)),
                persistent=False,
            )
            self.register_buffer("identity", torch.eye(3), persistent=False)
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
