# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Velocity-driven dynamics for the compact tracking presets."""

from __future__ import annotations

from collections.abc import Callable
from importlib.util import find_spec
from typing import Any, TypeVar

import torch
from torch import nn

from embodichain.compute.kinematics import heading_rotation, matrix_product
from embodichain.learning.models.normalizer import EmpiricalNormalizer
from embodichain.utils import configclass

from .kinematic import (
    KinematicWorldModel,
    KinematicWorldModelCfg,
    _Features,
    integrate_heading_state,
)
from .robot_state import (
    _body,
    _parts,
    integrate_robot_state,
    robot_state_error,
    robot_state_features,
)

__all__: list[str] = []

_BODY_DEVICES: set[torch.device] = set()
_Field = TypeVar("_Field")


def _supports_body_step(state: torch.Tensor) -> bool:
    # The fast path matches CUDA's large-batch FP32 BMM contraction order.
    # Sub-1024 remainders past the grid limit can use a different GEMM.
    if not (
        state.is_cuda
        and state.ndim == 2
        and state.stride(-1) == 1
        and 1024 <= len(state) <= 65535
        and state.dtype == torch.float32
        and not torch.compiler.is_compiling()
        and not torch.is_autocast_enabled("cuda")
        and not torch.are_deterministic_algorithms_enabled()
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad._current_level < 0
    ):
        return False
    if state.device not in _BODY_DEVICES:
        # A resumed run can enter capture without a prior eager step. Do
        # not initialize Warp or compile its first module inside a graph.
        if torch.cuda.is_current_stream_capturing() or find_spec("warp") is None:
            return False
        import warp as wp

        from ._warp import body

        wp.init()
        wp.load_module(module=body, device=str(state.device))
        _BODY_DEVICES.add(state.device)
    return True


def _pack_contacts(
    prefix: torch.Tensor,
    z: torch.Tensor,
    up: torch.Tensor,
    velocity: torch.Tensor,
    x: torch.Tensor,
    u: torch.Tensor,
    q: torch.Tensor,
    qd: torch.Tensor,
    action: torch.Tensor,
    bias: torch.Tensor,
    rest: torch.Tensor,
    drive: torch.Tensor,
) -> torch.Tensor:
    height = z + (up.unsqueeze(-2) * x).sum(-1)
    near = torch.exp(height.clamp_min(-0.02) * (-1 / 0.03))
    weighted = near.unsqueeze(-1) * (u + velocity.unsqueeze(-2))
    scale, kp, kd = drive.unbind()
    torque = kp * (rest + scale * action - bias - q) - kd * qd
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

    def network_fields(
        self,
        *,
        scalar: _Field,
        vector: _Field,
        angular: _Field,
        orientation: _Field,
        joints: _Field,
        links: Callable[[], tuple[_Field, _Field]],
        action: _Field,
        context: _Field,
    ) -> tuple[tuple[_Field, ...], tuple[_Field, ...]]:
        """Describe state, optional contact and control fields in prediction order."""
        attitude = vector if self.body_frame else orientation
        inputs = (scalar, attitude, vector, angular, joints, joints)
        if self.cfg.drive_features:
            # Height, local position and velocity, proximity, velocity near ground, PD.
            point, xyz = links()
            inputs += (point, xyz, xyz, point, xyz, joints)
        inputs += (action,)
        if self.cfg.context_dim:
            inputs += (context,)
        return inputs, (vector, angular, vector, angular, joints, joints)

    def feature_normalizers(
        self, inputs: _Field, outputs: _Field
    ) -> tuple[tuple[EmpiricalNormalizer, _Field], ...]:
        """Both residual and full increment statistics use the output layout."""
        return (
            (self.input_normalizer, inputs),
            (self.output_normalizer, outputs),
            (self.increment_normalizer, outputs),
        )

    def _input_features(self) -> int:
        joints = len(self.cfg.joint_names)
        # The base model accounts for the external action and context widths.
        inputs, _ = self.network_fields(
            scalar=1,
            vector=3,
            angular=3,
            orientation=6,
            joints=joints,
            links=lambda: (joints, 3 * joints),
            action=0,
            context=0,
        )
        return sum(inputs)

    def _integrate(self, state: torch.Tensor, increment: torch.Tensor) -> torch.Tensor:
        if (
            self._first_order
            and self.body_frame
            and _supports_body_step(state)
            and state.shape[1] == self.state_dim
            and increment.dtype == state.dtype
            and increment.shape == (len(state), state.shape[1] - 6)
            and increment.device == state.device
            and not (state.is_inference() or increment.is_inference())
        ):
            from ._warp.body import Step

            # Keep separate autograd edges for the direct update and the
            # drift. A recurrent score can already have contributed to state,
            # so folding those adjoints together would reassociate FP32 sums.
            return Step.apply(state, increment, self, state)
        increment = self._correct(state, increment, 1.0)
        if self.body_frame:
            return integrate_robot_state(state, increment)
        return integrate_heading_state(state, increment)

    def state_error(
        self, predicted: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Measure errors in the same frame as the predicted increments."""
        if self.body_frame:
            return robot_state_error(predicted, target)
        return super().state_error(predicted, target)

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
        fused = (
            self._first_order
            and self.body_frame
            and bool(self.cfg.drive_features)
            and _supports_body_step(state)
            and state.shape[1] == self.state_dim
            and not (self.resting_position.requires_grad or self.drive.requires_grad)
        )
        # Keep the prefix's contribution to the state adjoint after the
        # contact branch even if another branch already wrote a gradient.
        if fused:
            prefix = state.view_as(state)
        else:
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
            tree, _ = self._geometry(state.device)
            x, u = tree.moving_origins(q, qd, _body(r, w))
        bias = context[..., 1 : 1 + q.shape[-1]]
        values = (
            prefix,
            p[..., 2:3],
            r[..., 2, :],
            _body(r, v),
            x,
            u,
            q,
            qd,
            action,
            bias,
            self.resting_position,
            self.drive,
        )
        if fused:
            if x.shape == u.shape == (*q.shape, 3) and all(
                t.device == state.device
                and t.dtype == torch.float32
                and not t.is_inference()
                for t in values
            ):
                from ._warp.body import Contacts

                return Contacts.apply(*values)
            values = (robot_state_features(prefix), *values[1:])
        return _pack_contacts(*values)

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
        norms = {"layer": nn.LayerNorm, "rms": nn.RMSNorm}
        if self.cfg.hidden_norm not in norms or self.cfg.substeps < 1:
            raise ValueError(
                "Expected layer or rms normalization and positive substeps"
            )
        # Average velocity for n equal substeps with a linear velocity ramp.
        self.semi_implicit = 0.5 + 0.5 / self.cfg.substeps
        self.increment_normalizer = EmpiricalNormalizer(
            self.increment_dim, 1e-4, variance_epsilon=True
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

    def _correct(
        self, state: torch.Tensor, delta: torch.Tensor, direction: float
    ) -> torch.Tensor:
        _, r, v, w, q, qd = _parts(state)
        dp, dr, dv, dw, dq, dqd = delta.split(
            (3, 3, 3, 3, q.shape[-1], q.shape[-1]), -1
        )
        a = self.semi_implicit
        dt = direction * self.cfg.step_dt
        return torch.cat(
            (
                dp
                + dt
                * (_body(r if self.body_frame else heading_rotation(r), v) + a * dv),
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

    def error_scale(self) -> torch.Tensor:
        """Scale the supervised error by full increments, not residuals."""
        return self.increment_normalizer.scale
